"""Small-box PDF structure refinement using physical symmetry images."""

from __future__ import annotations
from dataclasses import replace
from itertools import product

import numpy as np
from scipy.fft import next_fast_len

from . import _native
from .refine import cell_constraints
from .pdf import PeriodicPDF, _fit_pdf, _variance_vector, _sine_window
from .scattering import _uniform, array_module, host, amplitude_table
from .pattern import grid


def isotropic(crystal):
    """Explicit conversion of an anisotropic site to Ueq."""
    import gemmi

    return replace(
        crystal,
        sites=tuple(
            replace(s, uiso=crystal.unit.calculate_u_eq(gemmi.SMat33d(*s.uij)), uij=None) if s.uij else s
            for s in crystal.sites
        ),
    )


def _pairs(c, dirs, rmax, radiation, fixed_metric=False):
    # A single center suffices for each symmetry orbit when the displacements
    # respect the stabilizer. Retain both directions in the ordered pair sum.
    xyz, idx = c.expanded()
    k = dirs.shape[2]
    atoms = c.atoms
    v = c.orbit[:, 1:10].reshape(-1, 3, 3) @ dirs[idx, :3]
    u = dirs[idx, 4]
    count = atoms[idx, 3].sum()
    f = amplitude_table([s.element for s in c.sites], np.array([0.0]), radiation)[:, 0]
    if count <= 0 or abs(f[idx] @ atoms[idx, 3]) < 1e-9:
        raise ValueError("undefined PDF scattering contrast")
    contrast = f * atoms[:, 3] * count / (f[idx] @ atoms[idx, 3])
    limits = np.ceil(rmax * np.sqrt(np.diag(c.metric))).astype(int)
    if np.prod(2.0 * limits + 1) * len(xyz) * len(c.sites) > 8.0e7:
        raise ValueError("reduce pair range or displacement bounds")
    translations = np.array(list(product(*(range(-x, x + 1) for x in limits))), float)
    direct = np.array(c.unit.metric_tensor().as_mat33())
    axial = c.sg.crystal_system_str() in ("hexagonal", "trigonal", "tetragonal") and c.sg.ext != "R"
    cubic = c.sg.crystal_system_str() == "cubic"
    xy_fixed = not np.any(v[:, :2])
    xyz_fixed = not np.any(v)
    buffers = []
    for center, site in enumerate(c.sites):
        p = xyz - np.mod(site.xyz, 1.0)
        weight = c.multiplicity[center] * contrast[center] * contrast[idx] / count
        for start in range(0, len(translations), 256):
            x = translations[start : start + 256, None, :] + p
            d2 = np.sum((x @ direct) * x, axis=-1)
            t, j = np.nonzero((d2 > 1e-12) & (d2 <= rmax * rmax) & (weight[None, :] != 0.0))
            if not len(j):
                continue
            row = np.empty((len(j), k + 1, 4))
            row[:, 0, :3] = x[t, j]
            row[:, 0, 3] = atoms[center, 4] + atoms[idx[j], 4]
            row[:, 1:, :3] = (v[j] - dirs[center, :3]).transpose(0, 2, 1)
            row[:, 1:, 3] = u[j] + dirs[center, 4]
            # For a diagonal metric each axis may be inverted independently.
            # Otherwise use inversion of the entire vector, keeping its tangents.
            if fixed_metric and xyz_fixed:
                row[:, 0, 0] = np.sqrt(d2[t, j] / direct[0, 0])
                row[:, 0, 1:3] = 0.0
            elif cubic and xyz_fixed:
                row[:, 0, 0] = np.sqrt(np.einsum("ij,ij->i", x[t, j], x[t, j]))
                row[:, 0, 1:3] = 0.0
            elif axial and xy_fixed:
                # In-plane rotations leave the basal metric invariant for all
                # admissible lengths. Collapse only when no xy tangent varies.
                b = x[t, j, :2]
                row[:, 0, 0] = np.sqrt(np.sum((b @ direct[:2, :2]) * b, axis=1) / direct[0, 0])
                row[:, 0, 1] = 0.0
                row[:, :, 2] *= np.where(row[:, 0, 2] < 0.0, -1.0, 1.0)[:, None]
            elif np.allclose(direct, np.diag(np.diag(direct)), atol=1e-13):
                sign = np.where(row[:, 0, :3] < 0.0, -1.0, 1.0)
                row[:, :, :3] *= sign[:, None, :]
            else:
                piv = np.argmax(abs(row[:, 0, :3]), axis=1)
                sign = np.sign(row[np.arange(len(j)), 0, piv])
                row[:, :, :3] *= sign[:, None, None]
            buffers.append(np.column_stack((weight[j], row.reshape(len(j), -1))))
    if not buffers:
        raise ValueError("no PDF pairs")
    records = np.vstack(buffers)
    # Coalesce only equivalent parameterized distances. Use an unrounded representative.
    _, first, inv = np.unique(np.round(records[:, 1:], 12), axis=0, return_index=True, return_inverse=True)
    compact = records[first]
    compact[:, 0] = np.bincount(inv.ravel(), weights=records[:, 0])
    return np.ascontiguousarray(compact), float(count)


def _six(g):
    return g[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]


class PairModel:
    """Independent lengths, symmetry-preserving atom shifts, Uiso and resolution.

    Qbroad multiplies pair distance. The optional spherical envelope uses
    the coherent domain diameter in angstrom. Zero diameter means bulk.
    """

    _global = {"qdamp": 7, "delta2": 8, "qbroad": 9, "diameter": 10}
    _sine = PeriodicPDF._sine

    def __init__(
        self,
        crystal,
        r,
        variables,
        *,
        qmax,
        qmin=0.0,
        radiation="xray",
        qdamp=0.03,
        delta2=1.0,
        qbroad=0.0,
        diameter=0.0,
        margin=8.0,
        backend="cpu",
        termination="sine",
        window="none",
    ):
        self.crystal = c = crystal
        self.r = grid(r)
        self.step = dr = float(self.r[1] - self.r[0])
        if termination not in ("sine", "pdffit"):
            raise ValueError("choose sine or pdffit termination")
        self.termination = termination
        compatible = termination == "pdffit"
        self.window_name = window
        if compatible and window != "none":
            raise ValueError("use sine termination for a Lorch window")
        if compatible and qmin != 0.0:
            raise ValueError("PDFfit termination takes a high-Q cutoff only")
        if not (
            _uniform(self.r)
            and self.r[0] > 0
            and abs(self.r[0] / dr - round(self.r[0] / dr)) < 1e-6
            and (0 <= qmin < qmax < np.pi / dr or (compatible and qmax == 0.0))
            and 1 <= margin < 100
        ):
            raise ValueError("positive aligned uniform r and Q below Nyquist required")
        if any(s.uij for s in c.sites):
            raise ValueError("choose isotropic(crystal) explicitly to use equivalent Uiso")
        self.radiation = radiation
        self.backend = backend
        self.qmin, self.qmax = qmin, qmax
        self.xp = xp = array_module(backend)
        self.first = int(round(self.r[0] / dr)) - 1
        if compatible:
            self.end = self.r[-1] + (12 * np.pi / qmax if qmax else 0.0)
            n = int(np.floor(self.end / dr + 0.5))
            self.pad = 1 << (2 * (n - self.first) - 1).bit_length()
            self.cut = int(np.ceil(qmax * (self.pad - 1) * dr / (2 * np.pi)))
        else:
            n = next_fast_len(int(np.ceil((self.r[-1] + margin) / dr))) - 1
            q = np.arange(1, n + 1) * np.pi / ((n + 1) * dr)
            response, self.mode_low, self.mode_high = _sine_window(q, qmin, qmax, window)
            self.window = xp.asarray(response)
            rr = np.arange(1, n + 1) * dr
            self.taper = xp.asarray(
                0.5 * (1.0 + np.cos(np.pi * np.maximum(0.0, (rr - self.r[-1]) / (rr[-1] - self.r[-1]))))
            )
        if not 2 <= n <= 2000000:
            raise ValueError("excessive PDF grid")
        self.n = n
        self.variables = tuple(variables)
        self.k = k = len(self.variables)
        if k > 24 or k != len(set(v.name for v in self.variables)):
            raise ValueError("use up to 24 unique PDF variables")
        self.start = start = np.zeros(k)
        self.lower = np.array([v.lower for v in self.variables])
        self.upper = np.array([v.upper for v in self.variables])
        self.global_values = dict(qdamp=qdamp, delta2=delta2, qbroad=qbroad, diameter=diameter)
        if not np.isfinite(list(self.global_values.values())).all() or min(self.global_values.values()) < 0:
            raise ValueError("invalid PDF controls")
        self.groups = {}
        self.globals = {}
        self.atoms = []
        system = cell_constraints(c)
        for i, v in enumerate(self.variables):
            lab, name = v.name.rsplit(".", 1)
            if lab == "cell":
                if name not in system or name not in ("a", "b", "c") or v.lower <= 0 or v.ties:
                    raise ValueError("use independent conventional cell lengths")
                self.groups[i] = system[name]
                start[i] = c.cell[system[name][0]]
            elif lab == "pdf":
                if name not in self._global or v.lower < 0 or v.ties or (name == "diameter" and v.lower <= 0):
                    raise ValueError("invalid PDF variable")
                self.globals[i] = name
                start[i] = self.global_values[name]
            else:
                self.atoms.append(i)
        a0, ad = c.directions([self.variables[i] for i in self.atoms])
        self.dirs = d = np.zeros((len(c.sites), 5, k))
        d[:, :, self.atoms] = ad
        start[self.atoms] = a0
        if np.any(d[:, 3]) or np.any(start < self.lower) or np.any(start > self.upper):
            raise ValueError("use fixed occupancy and physical starting values")
        # A conservative list radius accounts for the full admissible changes
        # of the metric, coordinates and sigma. No in-loop neighbor rebuild.
        moves = np.maximum(start - self.lower, self.upper - start)
        umax = np.max(c.atoms[:, 4] + np.abs(d[:, 4]) @ moves)
        bmax = max([qbroad] + [self.upper[i] for i, key in self.globals.items() if key == "qbroad"])
        contract = max([0.0] + [moves[i] / start[i] for i in self.groups])
        unit = np.array(c.unit.orth.mat) / np.asarray(c.cell[:3])
        shrink = 1.0 - np.linalg.cond(unit) * contract
        excursion = (
            2
            * max(c.cell[:3])
            * np.linalg.norm(unit, 2)
            * np.max(
                np.linalg.norm(
                    (np.abs(c.orbit[:, 1:10].reshape(-1, 3, 3) @ d[c.orbit[:, 0].astype(int), :3]) @ moves),
                    axis=1,
                )
            )
        )
        spread = 10 * np.sqrt(2 * umax)
        if shrink <= 0.3 or spread * bmax >= 0.8:
            raise ValueError("PDF bounds require an excessive neighbor list")
        reach = self.end + 1.0 if compatible else (rr[-1] + spread) / (1.0 - spread * bmax)
        radius = reach / shrink + excursion
        rows, self.count = _pairs(c, d, radius, radiation, not self.groups)
        self.records = xp.asarray(rows)
        self._direct = np.array(c.unit.metric_tensor().as_mat33())
        self._volume = c.unit.volume
        self._axes = np.zeros((k, 3))
        for i, cols in self.groups.items():
            self._axes[i, list(cols)] = 1.0

        self._squared = tuple(j for j, key in self.globals.items() if key in ("qdamp", "qbroad"))
        self._fit_start, self._fit_lower, self._fit_upper = (
            _variance_vector(a, self._squared) for a in (self.start, self.lower, self.upper)
        )
        self._band = None
        self._graph = None
        self._gradient_axes = np.ascontiguousarray(self._axes / np.where(start == 0, 1.0, start)[:, None])
        if self.xp is np:
            if compatible:
                self._band = _native.PDFBand(
                    n, self.first, len(self.r), self.pad if qmax else 0, 0, self.cut, np.empty(0), np.empty(0)
                )
            else:
                self._band = _native.PDFBand(
                    n,
                    self.first,
                    len(self.r),
                    0,
                    self.mode_low,
                    self.mode_high,
                    self.taper,
                    self.window if window == "lorch" else np.empty(0),
                )

    def _optimized(self, y, weight, initial, iterations, tol):
        if self.xp is np:
            return self._band.fit(
                self.records,
                self._meta(self._fit_start),
                self._gradient_axes,
                self._fit_start,
                initial,
                self._fit_lower,
                self._fit_upper,
                y,
                weight,
                self.step,
                iterations,
                tol,
            )
        if self._graph is None:
            from .pdf_cuda import PairGraph

            self._graph = PairGraph(self)
        return self._graph.fit(y, weight, initial, iterations, tol)

    def _meta(self, v):
        ratio = 1.0 + self._gradient_axes.T @ (v - self._fit_start)
        g = self._direct * ratio[:, None] * ratio
        table = np.zeros((self.k + 1, 13))
        if self.termination == "pdffit":
            table[0, 11:] = max(0.1, self.r[0] - 1.0) ** 2, (self.end + 1.0) ** 2
        table[0, :6] = _six(g)
        table[0, 6] = self.count / (self._volume * np.prod(ratio))
        for key, a in self.global_values.items():
            table[0, self._global[key]] = a * a if key in ("qdamp", "qbroad") else a
        for j, name in self.globals.items():
            table[0, self._global[name]] = v[j]
            table[j + 1, self._global[name]] = 1.0
        for j, cols in self.groups.items():
            axis = self._axes[j] / v[j]
            table[j + 1, :6] = _six(g * (axis[:, None] + axis))
            table[j + 1, 6] = -table[0, 6] * len(cols) / v[j]
        return table

    def updated(self, v):
        cell = list(self.crystal.cell)
        for j, cols in self.groups.items():
            for a in cols:
                cell[a] = float(v[j])
        return replace(self.crystal, cell=tuple(cell)).updated(self.dirs, v - self.start)

    def _raw(self, v, bare=False, *, variance=False):
        xp = self.xp
        v = np.asarray(v, float)
        lo, hi = (self._fit_lower, self._fit_upper) if variance else (self.lower, self.upper)
        if v.shape != self.start.shape or not np.isfinite(v).all() or np.any((v < lo) | (v > hi)):
            raise ValueError("invalid PDF parameter vector")
        meta = self._meta(v if variance else _variance_vector(v, self._squared))
        if not variance:
            for i in self._squared:
                meta[i + 1, self._global[self.globals[i]]] *= 2.0 * v[i]
        if bare:
            meta[0, [7, 10]] = 0.0
        delta = v - (self._fit_start if variance else self.start)
        if xp is np:
            raw = _native.pair_density(self.records, meta, delta, self.n, self.step)
        else:
            from .cuda import _kernel, _ints, launch

            a = xp.asarray(np.r_[delta, meta.ravel()])
            raw = xp.zeros((self.k + 1, self.n))
            _kernel(xp.cuda.Device().id, "pair_scatter")(
                (len(self.records),),
                (128,),
                (self.records, a[self.k :], a, raw, *_ints(self.k, self.n), self.step),
            )
            launch("pair_finish", self.n, (raw, a[self.k :], *_ints(self.k, self.n), self.step))
        return raw

    def _fit_rows(self, v):
        return self._terminate(self._raw(v, variance=True))

    def _rows(self, v):
        return self._terminate(self._raw(v))

    def _terminate(self, raw):
        xp = self.xp
        if self.termination == "pdffit":
            data = raw[:, self.first :]
            if self.qmax:
                if xp is np:
                    from scipy import fft

                    workers = _native.num_threads() if len(data) >= 8 else 1
                    freq = fft.rfft(data, n=self.pad, axis=-1, workers=workers)
                    freq[:, self.cut :] = 0.0
                    data = fft.irfft(freq, n=self.pad, axis=-1, workers=workers)
                else:
                    freq = xp.fft.rfft(data, n=self.pad, axis=-1)
                    freq[:, self.cut :] = 0.0
                    data = xp.fft.irfft(freq, n=self.pad, axis=-1)
            return data[:, : len(self.r)]
        raw *= self.taper
        data = self._sine(self._sine(raw) * self.window) / (2 * (self.n + 1))
        return data[:, self.first : self.first + len(self.r)]

    def calculate(self, v=None, jac=False):
        mat = host(self._rows(self.start if v is None else v))
        if not np.isfinite(mat).all():
            raise ValueError("nonphysical PDF pair")
        return (mat[0], mat[1:]) if jac else mat[0]

    def fit(self, pattern, *, use_sigma=False, start=None, iterations=80, tol=1.0e-9, fused=True):
        initial = self.start if start is None else start
        optimized = self._optimized if fused and self.k and (self.xp is np or self.k <= 16) else None
        info, calc, v = _fit_pdf(
            self,
            pattern,
            self._fit_rows,
            [p.name for p in self.variables],
            initial,
            self.lower,
            self.upper,
            use_sigma,
            iterations,
            tol,
            optimized,
            squared=self._squared,
        )
        info["optimizer"] = (
            "bounded_lm" if not optimized else ("native_lm" if self.xp is np else "cuda_graph_lm")
        )
        if optimized and self.xp is not np:
            info["transfer"] = self._graph.last_payload
        refined = self.updated(v)
        info.update(
            termination=self.termination,
            window=self.window_name,
            cell_A_deg=list(refined.cell),
            pair_rows=len(self.records),
            fixed_pdf={n: y for n, y in self.global_values.items() if n not in self.globals.values()},
        )
        return info, calc, refined


class EnvelopePlan:
    """Repeated resolution and size scans at fixed structure and pair broadening.

    Columns of the candidate matrix are Qdamp in inverse angstrom and the
    spherical diameter in angstrom. Diameter zero selects a bulk material.
    """

    def __init__(self, model, v=None):
        self.model = model
        self.base = model._raw(model.start if v is None else v, bare=True)[0].copy()
        self.backend = model.backend
        self.xp = model.xp
        if not bool(self.xp.isfinite(self.base).all()):
            raise ValueError("nonphysical PDF pair")
        self.tile = min(32768, max(1, (96 << 20) // (48 * getattr(model, "pad", 2 * model.n))))
        self.last_payload = {}

    @staticmethod
    def _validate(params):
        p = np.ascontiguousarray(params, dtype=float)
        if p.ndim != 2 or p.shape[1] != 2 or not len(p) or not np.isfinite(p).all() or np.any(p < 0):
            raise ValueError("use rows of nonnegative Qdamp and diameter")
        return p

    def _blocks(self, p):
        xp = self.xp
        model = self.model
        for start in range(0, len(p), self.tile):
            rows = p[start : start + self.tile]
            from .cuda import launch, _ints

            raw = xp.empty((len(rows), model.n))
            launch(
                "envelope_rows",
                model.n,
                (self.base, xp.asarray(rows), raw, float(model.step), *_ints(model.n)),
                rows=len(rows),
            )
            yield start, model._terminate(raw)

    def calculate(self, params):
        params = self._validate(params)
        if len(params) * len(self.model.r) > 5.0e7:
            raise ValueError("split the request into smaller batches or use scores")
        if self.xp is np:
            return self.model._band.envelope(self.base, params, self.model.step, np.empty(0), np.empty(0))
        result = np.empty((len(params), len(self.model.r)))
        for start, block in self._blocks(params):
            result[start : start + len(block)] = host(block)
        if self.backend == "cuda":
            self.last_payload = dict(h2d_bytes=16 * len(result), d2h_bytes=result.nbytes)
        return result

    def scores(self, params, pattern, *, use_sigma=False):
        """Positive projected amplitudes and Rw without downloading the full scan."""
        if not np.array_equal(pattern.x, self.model.r) or (use_sigma and pattern.sigma is None):
            raise ValueError("matching PDF axes and requested weights required")
        xp = self.xp
        w = pattern.weight if use_sigma else np.ones_like(pattern.y)
        norm = float(w @ pattern.y**2)
        if not norm > 0.0:
            raise ValueError("zero weighted PDF")
        params = self._validate(params)
        if xp is np:
            result = self.model._band.envelope(self.base, params, self.model.step, pattern.y, w)
            return result[:, 0], result[:, 1]
        wy = xp.asarray(w * pattern.y)
        weight = xp.asarray(w)
        out = xp.empty((len(params), 2))
        for i, block in self._blocks(params):
            num = xp.maximum(block @ wy, 0.0)
            den = xp.sum(block * block * weight, axis=1)
            amp = num / xp.maximum(den, 1.0e-300)
            out[i : i + len(block), 0] = 100 * xp.sqrt(xp.maximum(0.0, norm - amp * num) / norm)
            out[i : i + len(block), 1] = amp
        if self.backend == "cuda":
            self.last_payload = dict(h2d_bytes=16 * len(params) + 16 * len(pattern.x), d2h_bytes=out.nbytes)
        res = host(out)
        return res[:, 0], res[:, 1]
