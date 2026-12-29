"""NVRTC FP64 kernels. Explicit CUDA selection never falls back to CPU."""

from __future__ import annotations

from functools import lru_cache
import copy
from pathlib import Path
import numpy as np

try:
    import cupy as cp
except ImportError as exc:
    raise RuntimeError("CUDA needs CuPy. Install powdercore[cuda12] with an NVIDIA driver.") from exc


@lru_cache(None)
def module(device):
    with cp.cuda.Device(device):
        source = Path(__file__).with_name("kernels.cu").read_text()
        for name in (
            "saxs_kernel.h",
            "tof_kernel.h",
            "molecular_kernel.h",
            "moving_lm.cuh",
            "pose_kernel.h",
            "pair_kernel.h",
            "index_kernel.h",
            "pdf_kernel.h",
            "bragg_kernel.h",
            "small_lm.h",
        ):
            source = source.replace(f'#include "{name}"', Path(__file__).with_name(name).read_text())
        return cp.RawModule(code=source, options=("--std=c++17",))


@lru_cache(None)
def _kernel(device, name):
    return module(device).get_function(name)


def launch(name, count, args, rows=1, threads=128):
    if count <= 0 or rows <= 0:
        return
    if count + threads >= 2**31 or rows >= 65536:
        raise ValueError("CUDA grid exceeds one tile")
    f = _kernel(cp.cuda.Device().id, name)
    f(((count + threads - 1) // threads, rows), (threads,), args)


def _ints(*v):
    return tuple(np.int32(i) for i in v)


def _pinned(shape):
    buf = cp.cuda.alloc_pinned_memory(int(np.prod(shape)) * 8)
    return np.ndarray(shape, dtype=np.float64, buffer=buf)


def _expand(orbit, atoms, directions):
    idx = orbit[:, 0].astype(np.int32)
    rot = orbit[:, 1:10].reshape(-1, 3, 3)
    data = atoms[idx].copy()
    data[:, :3] = np.einsum("nij,nj->ni", rot, data[:, :3]) + orbit[:, 10:13]
    coeff = directions[idx].copy()
    coeff[:, :3] = rot @ coeff[:, :3]
    return tuple(
        cp.asarray(np.ascontiguousarray(v)) for v in (idx, orbit[:, 13:], data, coeff.transpose(2, 0, 1))
    )


class CudaFactors:
    """Resident hkl, orbit and scattering data. Work buffers belong to the caller's stream."""

    def __init__(self, h, s2, atoms, orbits, f0, anom, directions, average, cache):
        self.device = cp.cuda.Device().id
        self.n, self.k = len(h), directions.shape[-1]
        self.average = int(average)
        self.span = 2 * int(np.abs(h).max()) + 1
        if np.shape(f0) != (len(atoms), len(h)) or np.shape(anom) != (len(atoms),):
            raise ValueError("invalid scattering table dimensions")
        if not np.isfinite(f0).all() or not np.isfinite(anom).all():
            raise ValueError("invalid scattering factors")
        fixed = ~np.any(directions != 0, axis=(1, 2)) if cache else np.zeros(len(atoms), bool)
        # Fold constant isotropic Debye-Waller terms into the form-factor table.
        # Each item folded here removes an exp() from every later candidate.
        atom_data = atoms.copy()
        table = np.array(f0, dtype=float, copy=True, order="C")
        folded = (~np.any(directions[:, 4], axis=1)) & (anom == 0)
        dw = -8 * np.pi**2 * s2
        table[folded] *= np.exp(atoms[folded, 4, None] * dw)
        atom_data[folded, 4] = 0.0
        self.h = cp.asarray(np.ascontiguousarray(h.T, np.int32))
        self.dw = cp.asarray(dw, dtype=cp.float64)
        self.f = cp.asarray(table)
        self.imag = cp.asarray(anom, dtype=cp.float64)
        self.extra = "x" if np.any(anom) or np.any(orbits[:, -1]) else ""
        self.fixed = cp.zeros((self.n, 4), dtype=cp.float64)
        mask = fixed[orbits[:, 0].astype(int)]
        self.moving = _expand(orbits[~mask], atom_data, directions)
        self.no = len(self.moving[0])
        self.immutable_bytes = sum(
            a.nbytes for a in (self.h, self.dw, self.f, self.imag, self.fixed, *self.moving)
        )
        self.upload_bytes = self.immutable_bytes - self.fixed.nbytes
        if mask.any():
            static = _expand(orbits[mask], atom_data, directions)
            self.upload_bytes += sum(a.nbytes for a in static)
            self._eval(cp.zeros((1, self.k)), False, False, static)
        self.lookup = self.n > self.span * 4 and self.no > 0
        self.ready = cp.cuda.Event()
        self.ready.record()

    def tile_size(self, lookup=None):
        use = self.lookup if lookup is None else lookup
        nbytes = 8 * (5 * self.no + self.n + self.k) + 16 * (3 * self.span * self.no if use else 0)
        return max(
            1,
            min(
                65536,
                (96 << 20) // nbytes,
                (1 << 29) // max(self.n, self.no * 5, 3 * self.span * self.no if use else 0),
            ),
        )

    def _eval(self, delta, jac, lookup, static=None, state=None):
        if cp.cuda.Device().id != self.device:
            raise RuntimeError("a CUDA plan is bound to its creation device")
        if static is None:
            cp.cuda.get_current_stream().wait_event(self.ready)
        batch = len(delta)
        ids, u, base, coeff = self.moving if static is None else static
        no = len(ids)
        n, k = self.n, self.k
        if state is None:
            state = cp.empty((batch, no, 5))
            launch("states", state.size, (delta, base, coeff, state, *_ints(no, k, batch)))
        mode = "p" if lookup else "d"
        powers = cp.empty((batch, no, 3, self.span, 2)) if lookup else delta
        if lookup:
            launch("harmonics", powers.size // 2, (state, powers, *_ints(self.span, no, batch)))
        out = cp.empty((1 + (k if jac else 0), batch, n))
        amps = self.fixed if static is not None else (cp.empty((batch, n, 4)) if jac and k else out)
        inputs = (self.h, self.dw, self.f, self.imag, ids, u, state, coeff, powers, self.fixed, amps)
        launch(
            "sf_" + mode + self.extra,
            n * batch,
            (
                *inputs,
                out,
                *_ints(
                    n, no, k if jac else 0, self.span, -2 if static is not None else -1, self.average, batch
                ),
            ),
        )
        if jac and k:
            launch(
                "sf_j" + mode + self.extra,
                n * batch,
                (*inputs, out[1:], *_ints(n, no, k, self.span, 0, self.average, batch)),
                rows=k,
            )
        return out

    def device_batch(self, delta, lookup=None):
        a = cp.asarray(delta, dtype=cp.float64, order="C")
        if a.ndim != 2 or a.shape[1] != self.k:
            raise ValueError("bad candidate dimensions")
        return self._eval(a, False, self.lookup if lookup is None else lookup)[0]

    def evaluate(self, delta, derivative=False):
        a = np.ascontiguousarray(delta, float)
        if a.shape != (self.k,) or not np.isfinite(a).all():
            raise ValueError("bad parameter vector")
        block = self._eval(cp.asarray(a[None]), derivative, self.lookup).get()[:, 0]
        return block[0], block[1:]

    def batch(self, delta):
        size = self.tile_size()
        out = np.empty((len(delta), self.n))
        for i in range(0, len(delta), size):
            self.device_batch(delta[i : i + size]).get(out=out[i : i + size])
        return out


class CudaScore:
    """Compiled projected objective. Only parameter deltas and requested scores cross PCIe."""

    def __init__(self, engine, gram, cross, yy, norm):
        self.engine = engine
        self.gram = cp.asarray(np.ascontiguousarray(gram, float))
        self.cross = cp.asarray(np.ascontiguousarray(cross, float))
        self.yy, self.norm = float(yy), float(norm)
        self.ready = cp.cuda.Event()
        self.ready.record()
        self.immutable_upload_bytes = engine.upload_bytes + self.gram.nbytes + self.cross.nbytes
        self.last_payload = {}

    def with_target(self, cross, yy, norm):
        out = copy.copy(self)
        cp.cuda.get_current_stream().wait_event(self.ready)
        out.cross = cp.asarray(cross, dtype=cp.float64)
        out.yy, out.norm = float(yy), float(norm)
        out.ready = cp.cuda.get_current_stream().record()
        out.last_payload = {}
        return out

    def tile_size(self):
        return self.engine.tile_size()

    def device(self, delta):
        cp.cuda.get_current_stream().wait_event(self.ready)
        f = self.engine.device_batch(delta)
        m, n = f.shape
        if n <= 96:
            out = cp.empty(m)
            launch("score_small", m * 32, (f, self.gram, self.cross, out, *_ints(n, m), self.yy, self.norm))
            return out
        # Use a Level 3 CUDA BLAS contraction for larger reflection sets.
        c = cp.maximum(f @ self.cross, 0.0)
        d = cp.einsum("ij,ij->i", f @ self.gram, f)
        return cp.sqrt(cp.maximum(0.0, self.yy - c * c / cp.maximum(d, 1e-300)) / self.norm) * 100

    def solve(self, initial, limits, tol, steps):
        engine = self.engine
        n, k = engine.n, engine.k
        if not (1 <= n <= 256 and 1 <= k <= 8 and initial.shape[1] == k and limits.shape == (2, k)):
            raise ValueError("unsupported CUDA refinement dimensions")
        threads = max(32, ((n + 31) // 32) * 32)
        stream = cp.cuda.get_current_stream()
        stream.wait_event(self.ready)
        stream.wait_event(engine.ready)
        start = cp.asarray(initial, dtype=cp.float64, order="C")
        bounds = cp.asarray(limits, dtype=cp.float64, order="C")
        out = cp.empty((len(start), k + 2))
        _kernel(engine.device, "refine_small")(
            (len(start),),
            (threads,),
            (
                engine.h,
                engine.dw,
                engine.f,
                engine.imag,
                *engine.moving,
                engine.fixed,
                self.gram,
                self.cross,
                start,
                bounds,
                out,
                self.yy,
                float(tol),
                *_ints(steps, n, engine.no, k, engine.average),
            ),
            shared_mem=16 * (k + 1) * n,
        )
        self.last_payload = dict(h2d_bytes=start.nbytes + bounds.nbytes, d2h_bytes=out.nbytes, tiles=1)
        return out.get()

    def run(self, delta, top=None):
        a = np.ascontiguousarray(delta, dtype=float)
        m, k = a.shape
        if not 0 < m <= 2**31 - 1 or k != self.engine.k or not np.isfinite(a).all():
            raise ValueError("invalid batch")
        if top is not None and not (1 <= top <= m):
            raise ValueError("top must be within candidate count")
        size = min(m, self.tile_size())
        # Two pinned staging buffers and independent streams hide the upload
        # of the next tile behind computation of the preceding tile.
        out = cp.empty(m)
        origin = cp.cuda.get_current_stream()
        if size < m and k:
            streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
            host = [_pinned((size, k)) for _ in range(2)]
            dev = [cp.empty((size, k)) for _ in range(2)]
            copied = [cp.cuda.Event() for _ in range(2)]
            for t, i in enumerate(range(0, m, size)):
                lane = t % 2
                if t >= 2:
                    copied[lane].synchronize()
                buf = host[lane][: min(size, m - i)]
                buf[:] = a[i : i + len(buf)]
                with streams[lane]:
                    d = dev[lane][: len(buf)]
                    d.set(buf, stream=streams[lane])
                    copied[lane].record()
                    out[i : i + len(buf)] = self.device(d)
            for s in streams:
                origin.wait_event(s.record())
        else:
            for i in range(0, m, size):
                out[i : i + size] = self.device(cp.asarray(a[i : i + size]))
        self.last_payload = dict(
            h2d_bytes=a.nbytes, d2h_bytes=m * 8 if top is None else top * 16, tiles=(m + size - 1) // size
        )
        if top is None:
            return out.get()
        # Return (original row index, Rwp) only. The caller already owns the ASU vectors.
        ix = cp.argsort(out)[:top]
        selected = cp.stack((ix.astype(cp.float64), out[ix]), axis=1).get()
        return selected[:, 0].astype(np.int64), selected[:, 1]


class CudaDirectScore(CudaScore):
    """Large banks avoid a dense n_hkl squared Gram and any intermediate PCIe transfer."""

    def __init__(self, plan):
        self.engine, self.renderer = plan.factors.engine, plan.renderer
        self.multiplier = cp.asarray(plan.multiplier)
        self.w = cp.asarray(plan.w)
        self.wb = cp.asarray(plan.Bw)
        self.inverse = cp.asarray(plan.bg_inverse)
        self.cross = cp.asarray(plan.target * plan.sqrtw)
        self.yy = float(plan.target @ plan.target)
        self.norm = plan.norm
        self.ready = cp.cuda.get_current_stream().record()
        self.immutable_upload_bytes = self.engine.upload_bytes + sum(
            x.nbytes
            for x in (
                self.multiplier,
                self.w,
                self.wb,
                self.inverse,
                self.cross,
                self.renderer.ptr,
                self.renderer.index,
                self.renderer.values,
            )
        )
        self.last_payload = {}

    def tile_size(self):
        return max(1, min(super().tile_size(), (32 << 20) // (8 * self.renderer.n)))

    def device(self, delta):
        cp.cuda.get_current_stream().wait_event(self.ready)
        f = self.engine.device_batch(delta)
        f *= self.multiplier
        y = self.renderer.device(f)
        numerator = cp.maximum(y @ self.cross, 0.0)
        denominator = cp.sum(y * y * self.w, axis=1)
        if len(self.wb):
            bg = y @ self.wb.T
            denominator -= cp.sum((bg @ self.inverse) * bg, axis=1)
        return 100 * cp.sqrt(
            cp.maximum(0.0, self.yy - numerator**2 / cp.maximum(denominator, 1e-300)) / self.norm
        )


class CudaRender:
    def __init__(self, csr):
        m = csr.tocsr()
        if max(m.nnz, *m.shape) >= 2**31:
            raise ValueError("CSR bank too large")
        self.n, self.m = m.shape
        self.ptr = cp.asarray(m.indptr, dtype=cp.int32)
        self.index = cp.asarray(m.indices, dtype=cp.int32)
        self.values = cp.asarray(m.data, dtype=cp.float64)

    def device(self, amplitudes):
        a = cp.asarray(amplitudes, dtype=cp.float64, order="C")
        if a.ndim != 2 or a.shape[1] != self.m:
            raise ValueError("wrong reflection count")
        out = cp.empty((len(a), self.n))
        launch(
            "render", out.size, (a, self.ptr, self.index, self.values, out, *_ints(self.m, self.n, len(a)))
        )
        return out

    def apply(self, amplitudes):
        return self.device(amplitudes).get()


class CudaDynamic:
    """Keep observations, weights, backgrounds, profile and Jacobian on the GPU."""

    def __init__(self, pattern, bg, k):
        self.x = cp.asarray(pattern.x)
        self.k = k
        self.tail = cp.asarray(np.vstack((bg, pattern.y)))
        self.w = cp.asarray(pattern.weight)
        self.n = len(pattern.x)
        self.all = cp.empty((1 + k + len(self.tail), self.n))
        self.all[k + 1 :] = self.tail

    def begin(self):
        self.all[: self.k + 1].fill(0.0)

    def add(self, spec, amplitude, shape):
        shape = cp.asarray(shape, order="C", dtype=cp.float64)
        a = cp.asarray(amplitude, order="C", dtype=cp.float64)
        m, pitch = spec.shape
        if shape.shape != (self.k, 3, m) or a.shape != (self.k + 1, m):
            raise ValueError("bad CUDA profile dimensions")
        tiles = min(64, max(1, int(np.ceil(np.max(spec[:, 1] - spec[:, 0]) / 128))))
        _kernel(cp.cuda.Device().id, "dynamic_profile")(
            (m, tiles),
            (128,),
            (self.x, cp.asarray(spec), a, shape, self.all, *_ints(self.n, m, self.k, pitch)),
        )

    def gram(self):
        return ((self.all * self.w) @ self.all.T).get()

    def phase(self):
        return self.all[0].get()


def direct_device(x, q, f, ids, occ):
    out = cp.empty(len(q))
    _kernel(cp.cuda.Device().id, "debye_q")(
        (len(q),), (128,), (*[cp.asarray(a) for a in (x, q, f, ids, occ)], out, *_ints(len(x), len(q)))
    )
    return out


def _rules(adaptive):
    """Transfer once per plan. Positive half-range or transformed full-range FCJ rule."""
    if not adaptive:
        from .pattern import quadrature

        return cp.asarray(quadrature(16).T.copy()), cp.asarray(np.array([0, 16], np.int32)), 16
    from scipy.special import roots_legendre

    order = [*range(2, 31, 2), *range(40, 121, 10), *range(140, 301, 20), 400]
    lookup = np.empty((401, 2), np.int32)
    nodes = []
    prev = offset = 0
    for n in order:
        x, w = roots_legendre(n)
        t = np.sqrt(1.0 - x[n // 2 :])
        nodes.append(np.column_stack((t, w[n // 2 :] / t)))
        lookup[prev : n + 1] = offset, n // 2
        prev = n + 1
        offset += n // 2
    return cp.asarray(np.concatenate(nodes)), cp.asarray(lookup), 200


class MovingGraph:
    """A complete single-line Jacobian and normal-matrix evaluation in a CUDA graph."""

    def __init__(self, plan, inst, initial):
        self.plan = plan
        self.dyn = plan.gpu
        self.shl = inst.shl
        self.full = inst.full_tails
        self.adaptive = inst.axial_rule == "gsas"
        self.nodes, self.rules, max_order = _rules(self.adaptive)
        self.spec = cp.empty((plan.n, 9 + 4 * (1 if not self.shl else max_order)))
        self.host_in = _pinned(initial.shape)
        self.host_in[:] = initial
        self.dev_in = cp.asarray(self.host_in)
        self.base = self.dev_in.copy()
        self.fit_graph = None
        self.m = len(self.dyn.all)
        self.fused_gram = plan.n <= 64 and self.m <= 32
        self.tile = min(128, 4096 // self.m // 4 * 4)
        self.tiles = (self.dyn.n + self.tile - 1) // self.tile
        q = plan.k + 1
        self.pairs = q * (2 * self.m + 1 - q) // 2
        self.tri = tuple(r[: self.pairs] for r in np.triu_indices(self.m))
        self.indices = cp.asarray(np.column_stack(self.tri).astype(np.int32))
        self.sqrtw = cp.sqrt(self.dyn.w)
        self.threads = 32 * min(8, (self.pairs + 31) // 32)
        self.normal = np.zeros((self.m, self.m))
        self.normal[q:, q:] = ((self.dyn.tail * self.dyn.w) @ self.dyn.tail.T).get()
        self.partial = cp.empty((self.pairs, self.tiles), dtype=cp.float64)
        self.out = cp.empty(self.pairs, dtype=cp.float64)
        self.host_out = _pinned(self.out.shape)
        self.host_curve = _pinned((self.dyn.n,))
        self.uploaded_bytes = sum(
            v.nbytes for v in (*plan.const, self.nodes, self.rules, self.dyn.w, self.dyn.x, self.dyn.tail)
        )
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.stream.wait_event(cp.cuda.get_current_stream().record())
        # Load modules in this stream before graph capture.
        with self.stream:
            self._evaluate()
            self.stream.begin_capture()
            self._evaluate()
            self.graph = self.stream.end_capture()

    def _evaluate(self):
        p = self.plan
        n, k, no = p.n, p.k, p.no
        row = self.dev_in
        h, m, ff, idx, base, dirs = p.const
        if not self.fused_gram:
            self.dyn.begin()
        launch("states", p.state.size, (row, base, dirs, p.state, *_ints(no, k, 1)))
        args = (
            h,
            m,
            ff,
            idx,
            p.state,
            dirs,
            row[k:],
            row[k + 7 * (k + 1) :],
            p.lines,
            p.coeff,
            p.shape,
            *_ints(n, no, k),
        )
        if no <= 32:
            _kernel(cp.cuda.Device().id, "bragg_warp")((n,), (32 * max(2, k),), args)
        else:
            launch("bragg_kernel", n, args)
        pitch = self.spec.shape[1]
        launch(
            "peak_spec",
            n,
            (
                self.dyn.x,
                p.lines,
                self.spec,
                self.nodes,
                self.rules,
                float(self.shl),
                *_ints(int(self.full), self.dyn.n, n, pitch, int(self.adaptive)),
            ),
        )
        if self.fused_gram:
            _kernel(cp.cuda.Device().id, "profile_gram")(
                (self.tiles,),
                (max(self.tile, self.threads),),
                (
                    self.dyn.x,
                    self.spec,
                    p.coeff,
                    p.shape,
                    self.dyn.all,
                    self.sqrtw,
                    self.indices,
                    self.partial,
                    *_ints(self.dyn.n, n, k, pitch, self.m, self.tile, self.pairs),
                ),
                shared_mem=8 * self.m * (self.tile + 1),
            )
        else:
            _kernel(cp.cuda.Device().id, "dynamic_profile")(
                (n, 16),
                (128,),
                (self.dyn.x, self.spec, p.coeff, p.shape, self.dyn.all, *_ints(self.dyn.n, n, k, pitch)),
            )
            _kernel(cp.cuda.Device().id, "normal_tiles")(
                (self.tiles,),
                (self.threads,),
                (
                    self.dyn.all,
                    self.sqrtw,
                    self.indices,
                    self.partial,
                    *_ints(self.m, self.dyn.n, self.tile, self.pairs),
                ),
                shared_mem=8 * self.m * (self.tile + 1),
            )
        _kernel(cp.cuda.Device().id, "normal_sum")(
            (self.pairs,), (128,), (self.partial, self.out, np.int32(self.tiles))
        )

    def evaluate(self, row):
        self.host_in[:] = row
        with self.stream:
            self.dev_in.set(self.host_in, stream=self.stream)
            self.graph.launch(stream=self.stream)
            self.out.get(out=self.host_out, stream=self.stream, blocking=False)
        self.stream.synchronize()
        if not np.isfinite(self.host_out).all():
            raise ValueError("nonphysical trial profile")
        # Copy only the compact matrix. The next iteration reuses staging memory.
        return self._unpack()

    def _unpack(self):
        normal = self.normal.copy()
        normal[self.tri] = self.host_out
        normal[self.tri[::-1]] = self.host_out
        return normal

    def _step_plan(self, model):
        p = self.plan
        k = p.k
        b = len(model.bg)
        self.limit = _pinned((2,))
        self.limit_dev = cp.empty(2)
        self.status = _pinned((5 + k,))
        self.state = cp.empty(5 + 2 * 16 + 16 * 16)
        self.controls = cp.asarray(
            np.concatenate((model.start, model.lower, model.upper, model._inv.ravel(), model._tt[:-1, -1]))
        )
        yy = float(model.norm - model._tt[-1, :-1] @ model._inv @ model._tt[:-1, -1])
        self.reset = _kernel(cp.cuda.Device().id, "moving_reset")
        step = _kernel(cp.cuda.Device().id, "moving_step")
        self.reset_args = (self.state, self.dev_in, self.base, np.int32(self.dev_in.size))
        args = (
            self.state,
            self.dev_in,
            self.out,
            self.base,
            self.controls,
            self.limit_dev,
            float(model.norm),
            yy,
            *_ints(k, b, next(iter(model.cell_cols), -1)),
        )
        # Four unrolled model/LM steps per graph. The CPU polls only the
        # convergence flag and solution vector, never the detector or Jacobian.
        self.stream.begin_capture()
        for _ in range(4):
            self._evaluate()
            step((1,), (256,), args)
        self.fit_graph = self.stream.end_capture()

    def solve(self, model, iterations, tol):
        if not 0 < tol < 1 or not 1 <= iterations <= 100000 or int(iterations) != iterations:
            raise ValueError("invalid iteration budget or tolerance")
        with self.stream:
            if self.fit_graph is None:
                self._step_plan(model)
            self.limit[:] = tol, iterations
            self.limit_dev.set(self.limit, stream=self.stream)
            self.reset((1,), (256,), self.reset_args)
            for j in range(0, int(iterations), 4):
                self.fit_graph.launch(stream=self.stream)
                self.state[: len(self.status)].get(out=self.status, stream=self.stream, blocking=False)
                self.stream.synchronize()
                if self.status[0] != 0:
                    break
            code = int(self.status[0])
            if code in (-1, -5, 0):
                raise ValueError("unidentified or nonphysical moving profile")
            values = np.clip(model.start + self.status[5:], model.lower, model.upper)
            fresh = bool(self.status[4])
            if fresh:
                self.out.get(out=self.host_out, stream=self.stream, blocking=False)
                self.dyn.all[0].get(out=self.host_curve, stream=self.stream, blocking=False)
                self.stream.synchronize()
        current = model.evaluate(
            values, _normal=self._unpack() if fresh else None, _raw=self.host_curve if fresh else None
        )
        messages = {
            1: "projected gradient converged",
            2: "parameter step converged",
            3: "objective converged",
            4: "bounded stationary point",
            -2: "maximum evaluations reached",
            -3: "no improving step",
            -4: "no admissible trial",
        }
        self.last_payload = dict(
            h2d_bytes=self.limit.nbytes,
            d2h_bytes=(j // 4 + 1) * self.status.nbytes + self.host_out.nbytes + self.dyn.n * 8,
            extra_evaluation=not fresh,
            graphs=j // 4 + 1,
            device_steps=int(self.status[1]),
        )
        if not fresh:
            self.last_payload["h2d_bytes"] += self.host_in.nbytes
        return values, current, code > 0, messages[code], int(self.status[1]) + int(not fresh), True


class CudaPose:
    """Device-side rigid and torsional transforms for global powder search."""

    def __init__(self, engine, fragment, crystal):
        self.base = engine
        self.k = fragment.width
        self.n = engine.n
        self.args = tuple(
            cp.asarray(a)
            for a in (
                *fragment.arrays,
                np.array(crystal.unit.frac.mat),
                np.ascontiguousarray(crystal.orbit[:, 1:13]),
            )
        )
        self.upload_bytes = engine.upload_bytes + sum(a.nbytes for a in self.args)
        self.atoms = len(crystal.sites)
        self.solvent = fragment.solvent
        self.torsions = len(fragment.arrays[1])
        if self.atoms > 1800 or engine.no != len(crystal.orbit):
            raise ValueError("invalid CUDA fragment layout")
        self.ready = cp.cuda.get_current_stream().record()

    def tile_size(self):
        return self.base.tile_size()

    def device_batch(self, poses):
        engine = self.base
        cp.cuda.get_current_stream().wait_event(self.ready)
        cp.cuda.get_current_stream().wait_event(engine.ready)
        positions, axes, mask, inv, sym = self.args
        state = cp.empty((len(poses), engine.no, 5))
        _kernel(engine.device, "pose_states")(
            (len(poses),),
            (min(256, 32 * ((engine.no + 31) // 32)),),
            (
                positions,
                axes,
                mask,
                inv,
                poses,
                engine.moving[0],
                sym,
                engine.moving[2],
                state,
                *_ints(self.atoms, self.torsions, self.solvent, engine.no),
            ),
            shared_mem=24 * self.atoms,
        )
        return engine._eval(poses, False, engine.lookup, state=state)[0]
