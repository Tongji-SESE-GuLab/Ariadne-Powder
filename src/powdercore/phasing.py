"""Multistart charge flipping with orbit expansion and origin alignment."""

from __future__ import annotations
import gemmi
import numpy as np
from scipy.fft import next_fast_len
from scipy import fft
from . import _native
from scipy.optimize import minimize
from scipy.ndimage import maximum_filter
from .crystal import scattering_table
from .scattering import array_module, host


def _expand(sg, hkl, f):
    records = {}
    for h, value in zip(hkl, f):
        for op in sg.operations().sym_ops:
            u = np.array(op.apply_to_hkl(h.tolist()), int)
            for sign in (1, -1):
                records[tuple(sign * u)] = value
    return np.array(list(records), np.int32), np.array(list(records.values()), float)


def _grid(h, cell, spacing):
    low = np.maximum(2 * abs(h).max(0) + 1, np.ceil(np.asarray(cell[:3]) / spacing).astype(int))
    return tuple(2 * next_fast_len(int((n + 1) // 2)) for n in low)


def _scatter(shape, h, f):
    out = np.zeros(shape, dtype=complex)
    out[tuple(h.T)] = f
    return out


def align_origin(h, f, group, cell):
    """Find the origin that maximizes the Fourier correlation of symmetry mates."""
    sg = gemmi.SpaceGroup(group)
    ref = {tuple(q): j for j, q in enumerate(h)}
    terms = []
    for op in sg.operations().sym_ops:
        rt = np.array(op.float_seitz())
        rot = rt[:3, :3]
        if np.array_equal(rot, np.eye(3)):
            continue
        u = np.rint(h @ rot).astype(int)
        idx = np.array([ref[tuple(q)] for q in u])
        t = h @ rt[:3, 3]
        g = f[idx] * f.conj() * np.exp(-2j * np.pi * t)
        terms.append((rot, idx, t, g))
    if not terms:
        return np.zeros(3), f, 1.0
    rot, _, _, g = max(terms, key=lambda x: np.linalg.matrix_rank(np.eye(3) - x[0]))
    shape = _grid(h, cell, 0.13)
    c = np.fft.fftn(_scatter(shape, h, g)).real
    shift = np.array(np.unravel_index(np.argmax(c), shape)) / shape
    u0 = np.linalg.lstsq(np.eye(3) - rot, shift, rcond=None)[0]
    # Refine continuously, avoiding grid snapping of the molecular origin.
    A = 2 * np.pi * np.vstack([h @ (np.eye(3) - r) for r, _, _, _ in terms])
    b = np.concatenate([u[-1] for u in terms])
    b /= np.sum(abs(b))

    def merit(u):
        z = b * np.exp(-1j * (A @ u))
        return -float(z.real.sum()), -z.imag @ A

    sol = minimize(merit, u0, jac=True, method="BFGS", options=dict(gtol=1.0e-9, maxiter=50))
    u = sol.x
    corrected = f * np.exp(2j * np.pi * (h @ u))
    total = corrected.copy()
    for _, idx, t, _ in terms:
        total += corrected[idx] * np.exp(-2j * np.pi * t)
    return u, total / (len(terms) + 1), -float(sol.fun)


def density_peaks(cell, group, h, f, *, count, spacing=0.10, separation=1.0):
    """Symmetry-unique maxima with sub-grid refinement using the Fourier series."""
    sg = gemmi.SpaceGroup(group)
    unit = gemmi.UnitCell(*cell)
    orth = np.array(unit.orth.mat)
    shape = _grid(h, cell, spacing)
    rho = np.fft.ifftn(_scatter(shape, h, f)).real
    sigma = rho.std()
    if not sigma > 0:
        raise ValueError("empty phased density")
    rho /= sigma
    ids = np.array(np.where((maximum_filter(rho, 3, mode="wrap") == rho) & (rho > 1.0))).T
    heights = rho[tuple(ids.T)]
    ops = np.array([op.float_seitz() for op in sg.operations()])
    chosen = []
    images = []
    q = 2 * np.pi * h

    def value(x):
        z = f * np.exp(1j * (q @ x)) / (sigma * np.prod(shape))
        return -float(z.real.sum()), z.imag @ q

    for row in ids[np.argsort(-heights)]:
        point = row / shape
        if images:
            delta = point - np.vstack(images)
            if np.min(np.linalg.norm((delta - np.rint(delta)) @ orth.T, axis=1)) < separation:
                continue
        r = minimize(value, point, method="BFGS", jac=True, options={"gtol": 1e-6})
        x = r.x % 1.0
        if images:
            delta = x - np.vstack(images)
            if np.min(np.linalg.norm((delta - np.rint(delta)) @ orth.T, axis=1)) < separation:
                continue
        images.append(ops[:, :3, :3] @ x + ops[:, :3, 3])
        chosen.append(dict(xyz=x.tolist(), sigma=-float(r.fun)))
        if len(chosen) >= count:
            break
    return chosen, rho


class ChargeFlip:
    """Powder amplitudes to a periodic P1 Fourier map. Symmetry is applied after phase recovery."""

    def __init__(self, cell, group, hkl, f2, *, normalize=None, spacing=0.30, backend="cpu"):
        self.cell = tuple(cell)
        self.group = group
        self.backend = backend
        self.xp = xp = array_module(backend)
        raw = np.asarray(hkl)
        f2 = np.asarray(f2, float)
        if (
            raw.ndim != 2
            or raw.shape[1] != 3
            or f2.shape != (len(raw),)
            or not np.isfinite(f2).all()
            or np.any(f2 < 0)
            or not np.any(f2 > 0)
            or not np.isfinite(raw).all()
            or np.any(raw != np.rint(raw))
            or np.any((raw == 0).all(1))
            or not 0.05 <= spacing <= 2.0
        ):
            raise ValueError("require integer nonzero hkl and nonnegative F² values")
        hkl = np.ascontiguousarray(raw, dtype=np.int32)
        unit = gemmi.UnitCell(*cell)
        sg = gemmi.SpaceGroup(group)
        if not unit.is_compatible_with_spacegroup(sg, 1e-5):
            raise ValueError("cell/space-group mismatch")
        self.h, self.f = _expand(sg, hkl, np.sqrt(f2))
        if normalize:
            s2 = unit.calculate_1_d2_array(self.h) * 0.25
            form = scattering_table([normalize], s2)[0][0]
            self.f /= form
        self.shape = _grid(self.h, cell, spacing)
        if int(np.prod(self.shape, dtype=float)) > 30000000:
            raise ValueError("excessive charge-flipping grid")
        half = self.shape[:-1] + (self.shape[-1] // 2 + 1,)
        self.half = half
        # Map each negative l to the conjugate mate at -h,-k,-l. The
        # l=0 plane includes both signs, counted once. l=Nyquist is empty.
        neg = self.h[:, 2] < 0
        hk = np.where(neg[:, None], -self.h, self.h)
        flat = np.ravel_multi_index(tuple(hk.T), half, mode="wrap")
        target = np.zeros(np.prod(half), dtype=float)
        target[flat] = self.f
        index = np.flatnonzero(target > 0).astype(np.int32)
        self.neg = neg
        self.flat = flat
        self.index = index
        self.indices = xp.asarray(index)
        self.target = xp.asarray(target[index])
        self.weight = xp.asarray(np.where(index % half[2] == 0, 1.0, 2.0))
        self.sigma = float(np.linalg.norm(self.f) / np.prod(self.shape))
        self.norm = float(np.sum(self.f))

    @classmethod
    def from_pawley(cls, fit, **kwargs):
        if any(line["f2"] is None for line in fit["lines"]):
            raise ValueError("overlapping groups need an explicit intensity partition")
        return cls(
            fit["cell"],
            fit["space_group"],
            [r["hkl"][0] for r in fit["lines"]],
            [r["f2"] for r in fit["lines"]],
            **kwargs,
        )

    def solve(
        self,
        *,
        cycles=400,
        starts=8,
        seed=137,
        threshold=0.10,
        ceiling=18.0,
        count=24,
        separation=1.0,
        fused=True,
    ):
        if (
            not isinstance(cycles, int)
            or not isinstance(starts, int)
            or not 1 <= cycles <= 50000
            or not 1 <= starts <= 512
            or not 0 < threshold <= 1.2
            or not threshold < ceiling < np.inf
            or count < 1
            or not 0 < separation < np.inf
            or np.prod(self.shape, dtype=float) * starts > 3.0e7
        ):
            raise ValueError("invalid or excessive charge-flipping batch")
        xp = self.xp
        initial = xp.asarray(np.random.default_rng(seed).standard_normal((starts, *self.shape)))
        lo, hi = threshold * self.sigma, ceiling * self.sigma
        if fused and xp is np:
            best, error, at = _native.flip_cycles(
                initial, self.index, self.target, self.weight, self.norm, lo, hi, cycles
            )
        elif fused:
            from .flip_cuda import flip_cycles

            best, error, at = flip_cycles(self, initial, lo, hi, cycles)
        else:
            best, error, at = self._standard(initial, lo, hi, cycles)
        residual = host(error)
        scores = []
        for rank, i in enumerate(np.argsort(residual)[: min(4, starts)]):
            partial = np.zeros(np.prod(self.half), dtype=complex)
            partial[self.index] = host(best[i])
            field = partial[self.flat]
            field[self.neg] = field[self.neg].conj()
            origin, corrected, agreement = align_origin(self.h, field, self.group, self.cell)
            scores.append((agreement - residual[i], i, origin, corrected, agreement))
        _, i, origin, corrected, agreement = max(scores, key=lambda v: v[0])
        peaks, volume = density_peaks(
            self.cell, self.group, self.h, corrected, count=count, separation=separation
        )
        info = dict(
            backend=self.backend,
            cell=list(self.cell),
            space_group=self.group,
            grid=list(self.shape),
            independent_seed=seed,
            cycles=cycles,
            starts=starts,
            threshold=threshold,
            ceiling=ceiling,
            selected_start=int(i),
            best_cycle=int(host(at)[i]),
            flip_residual=float(residual[i]),
            residuals=residual.tolist(),
            symmetry_correlation=agreement,
            origin_shift=origin.tolist(),
            peaks=peaks,
        )
        return info, volume

    def _standard(self, initial, lo, hi, cycles):
        xp = self.xp
        axes = (-3, -2, -1)
        if xp is np:
            workers = _native.num_threads()

            def forward(a):
                return fft.rfftn(a, axes=axes, workers=workers).reshape(starts, -1)

            def inverse(a):
                return fft.irfftn(a.reshape((starts, *self.half)), s=self.shape, axes=axes, workers=workers)
        else:
            from .cuda import launch, _ints

            def forward(a):
                return xp.ascontiguousarray(xp.fft.rfftn(a, axes=axes)).reshape(starts, -1)

            def inverse(a):
                return xp.fft.irfftn(a.reshape((starts, *self.half)), s=self.shape, axes=axes)

        starts = len(initial)
        y = forward(initial)
        f = xp.zeros_like(y)
        amplitude = xp.empty((starts, len(self.index)))
        previous = xp.empty(amplitude.shape, dtype=xp.complex128)
        best = xp.empty_like(previous)

        def project(y, measure):
            if xp is np:
                _native.flip_step(y, f, self.index, self.target, amplitude, previous, measure)
            else:
                launch(
                    "flip_step",
                    len(self.index),
                    (
                        y,
                        f,
                        self.indices,
                        self.target,
                        amplitude,
                        previous,
                        *_ints(len(self.index), f.shape[-1], measure),
                    ),
                    rows=starts,
                )

        project(y, False)
        del y, initial
        error = xp.full(starts, xp.inf)
        at = xp.zeros(starts, dtype=xp.int32)
        for j in range(cycles):
            density = inverse(f)
            if xp is np:
                _native.flip_density(density, lo, hi)
            else:
                launch("flip_density", density.size, (density, float(lo), float(hi), *_ints(density.size)))
            measure = (j + 1) % 5 == 0 or j + 1 == cycles
            project(forward(density), measure)
            if measure:
                scale = self.norm / xp.maximum(amplitude @ self.weight, 1.0e-20)
                r = abs(amplitude * scale[:, None] - self.target) @ self.weight / self.norm
                choose = r < error
                best = xp.where(choose[:, None], previous, best)
                error = xp.minimum(r, error)
                at = xp.where(choose, j + 1, at)
        return best, error, at


def difference_map(plan, result, instrument, *, count=12, separation=1.0):
    """Residual Fourier map using local weighted area corrections and calculated phases.

    The matched-filter estimates are correlated when peaks overlap. This map
    serves to propose missing sites for a subsequent full-profile test.
    """
    c = result.crystal
    if any(s.uij for s in c.sites) or len(plan.variables) or instrument.wavelength2 is not None:
        raise ValueError("use a fixed, isotropic, monochromatic plan at the final coordinates")
    if c != plan.factors.crystal or not np.array_equal(result.pattern.y, plan.data.y):
        raise ValueError("use the final model and observations for map synthesis")
    h = plan.factors.hkl
    xyz, idx = c.expanded()
    s2 = plan.factors.s2
    f = scattering_table(
        [s.element for s in c.sites],
        s2,
        instrument.radiation,
        instrument.wavelength if instrument.anomalous else None,
    )[0]
    f *= c.atoms[:, 3, None] * np.exp(-8 * np.pi**2 * c.atoms[:, 4, None] * s2)
    F = (np.exp(-2j * np.pi * (xyz @ h.T)) * f[idx]).sum(0)
    f2 = plan.factors.evaluate()
    # Only the diagonal is needed. Do not form a detector-by-detector matrix.
    from .pattern import to_csr

    matrix = to_csr(plan.bank, len(plan.w))
    diag = np.asarray(matrix.power(2).T @ plan.w).ravel()
    numerator = plan.bank.adjoint(plan.w * (plan.data.y - result.calculated))
    divisor = diag * plan.multiplier * result.params["scale"]
    delta = np.divide(numerator, divisor, out=np.zeros_like(f2), where=divisor > 0)
    df = np.sqrt(np.maximum(f2 + delta, 0.0)) - np.sqrt(f2)
    coeff = df * F / np.maximum(abs(F), 1.0e-10)
    out = {}
    for op in c.sg.operations().sym_ops:
        rt = np.array(op.float_seitz())[:3]
        hm = (h @ rt[:, :3]).round().astype(int)
        phase = coeff * np.exp(2j * np.pi * (h @ rt[:, 3]))
        for a, b in zip(hm, phase):
            out[tuple(a)] = b
            out[tuple(-a)] = b.conjugate()
    return density_peaks(
        c.cell, c.group, np.array(list(out)), np.array(list(out.values())), count=count, separation=separation
    )
