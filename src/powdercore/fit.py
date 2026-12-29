"""Variable projection for Rietveld refinement. No peak picking or data thinning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import copy

import numpy as np
from scipy.optimize import least_squares

from .crystal import StructurePlan
from .pattern import Pattern, background, profiles, to_csr


def weighted_rwp(y, calculated, w):
    y = np.asarray(y, float)
    norm = w @ (y * y)
    if not norm > 0:
        raise ValueError("zero weighted signal")
    return float(100 * np.sqrt((w @ ((calculated - y) ** 2)) / norm))


def covariance(normal, variance):
    # Scale to correlation units before testing numerical rank.
    d = np.sqrt(np.maximum(np.diag(normal), 0.0))
    if np.any(d == 0):
        return None
    g = normal / d[:, None] / d
    if np.linalg.cond(g) > 1.0e12:
        return None
    return variance * (np.linalg.inv(g) / d[:, None] / d)


@dataclass
class Result:
    pattern: Pattern
    calculated: np.ndarray
    background: np.ndarray
    params: dict
    rwp: float
    chi2: float
    cov: np.ndarray | None
    crystal: object
    converged: bool
    message: str
    evaluations: int
    at_bound: list
    geometry: list
    backend: str

    def summary(self):
        esd = (
            None
            if self.cov is None
            else dict(zip(self.params, np.sqrt(np.maximum(0, np.diag(self.cov))).tolist()))
        )
        return dict(
            backend=self.backend,
            points=len(self.pattern.x),
            range_deg=self.pattern.x[[0, -1]].tolist(),
            weighting="unit" if self.pattern.sigma is None else "inverse_variance",
            rwp_percent=self.rwp,
            weighted_sse=self.chi2,
            parameters=self.params,
            conditional_esd=esd,
            converged=self.converged,
            message=self.message,
            evaluations=self.evaluations,
            at_bound=self.at_bound,
            chemistry=self.geometry,
            cell=list(self.crystal.cell),
            space_group=self.crystal.group,
            unit_cell_composition=self.crystal.composition,
        )

    def write(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=False)
        (path / "fit.json").write_text(json.dumps(self.summary(), indent=2, allow_nan=False) + "\n")
        self.crystal.write(path / "refined.cif")
        if self.cov is not None:
            np.savetxt(
                path / "covariance.csv", self.cov, delimiter=",", header=",".join(self.params), comments=""
            )
        x, y = self.pattern.x, self.pattern.y
        np.savetxt(
            path / "profile.csv",
            np.column_stack(
                (x, y, self.calculated, self.background, self.pattern.weight, y - self.calculated)
            ),
            delimiter=",",
            fmt="%.15g",
            header="two_theta_deg,y_observed,y_calculated,y_background,weight,difference",
            comments="",
        )


def solve_nonlinear(fun, variables, start, iterations, tol):
    """Reuse the value/Jacobian within a single optimizer callback pair."""
    if len(variables) == 0:
        return np.array([]), True, "linear solution", 1, []
    prev = None
    cache = None

    def update(x):
        nonlocal prev, cache
        if prev is None or not np.array_equal(x, prev):
            cache = fun(x)
            prev = x.copy()
        return cache

    lo = np.array([p.lower for p in variables])
    hi = np.array([p.upper for p in variables])
    r = least_squares(
        lambda x: update(x)[0],
        start,
        jac=lambda x: update(x)[1],
        bounds=(lo, hi),
        x_scale="jac",
        ftol=tol,
        xtol=tol,
        gtol=tol,
        max_nfev=iterations,
    )
    bound = [p.name for p, val in zip(variables, r.active_mask) if val]
    return r.x, bool(r.success), r.message, int(r.nfev), bound


def variable_projection(a, da, y):
    """Scalar phase scale constrained nonnegative, including its exact derivative."""
    d = a @ a
    if d <= 0 or not np.isfinite(d):
        raise ValueError("unidentifiable scale")
    scale = max(float(a @ y) / d, 0.0)
    if scale == 0.0:
        return -y, np.zeros((len(a), len(da))), scale
    ds = da @ (y - 2 * scale * a) / d
    return scale * a - y, (scale * da + ds[:, None] * a).T, scale


class FixedPlan:
    """A compiled single-phase model. The x/grid, shape, cell, wavelength and weights are fixed."""

    def __init__(self, pattern, structure, bank, multiplier, bg, *, bonds=(), compress=True, renderer=None):
        self.data = pattern
        self.factors = structure
        self.variables = structure.variables
        self.start = structure.start
        self.backend = structure.backend
        self.multiplier = np.asarray(multiplier, float)
        self.bank = bank
        self.B = np.ascontiguousarray(bg, float)
        self.bonds = tuple(bonds)
        self.w = w = pattern.weight
        self.norm = float(w @ (pattern.y**2))
        n = len(self.multiplier)
        if not self.norm > 0 or len(self.B) + len(self.start) + 1 >= len(w):
            raise ValueError("insufficient observations or zero signal")
        if self.B.ndim != 2 or self.B.shape[1] != len(w) or n != len(structure.hkl):
            raise ValueError("inconsistent profile dimensions")
        self.renderer = renderer if renderer is not None else bank
        if self.backend == "cuda" and renderer is None:
            from .cuda import CudaRender

            self.renderer = CudaRender(to_csr(bank, len(w)))
        self.Bw = self.B * w
        self.D = self.Bw @ self.B.T
        if len(self.B) and np.linalg.cond(self.D) > 1e12:
            raise ValueError("rank-deficient background")
        self.bg_inverse = np.linalg.inv(self.D) if len(self.B) else self.D
        self.bgy = self.Bw @ self.data.y
        self.bg_y = self.bg_inverse @ self.bgy
        self.compressed = bool(compress and n <= 1200)
        self.score_gpu = None
        if self.compressed:
            self._compress()
        if not self.compressed:
            self.sqrtw = np.sqrt(w)
            self.target = self.sqrtw * (self.data.y - self.bg_y @ self.B)
            self.L = None
            if self.backend == "cuda":
                from .cuda import CudaDirectScore

                self.score_gpu = CudaDirectScore(self)

    @classmethod
    def build(
        cls, pattern, crystal, instrument, variables=(), *, terms=6, bonds=(), backend="cpu", compress=True
    ):
        h, m = instrument.reflections(crystal, pattern.x)
        if instrument.wavelength2 is not None:
            from .spectrum import SpectralFactors, doublet_bank

            plan = SpectralFactors(crystal, h, variables, instrument, backend)
            bank, c = doublet_bank(pattern.x, crystal, h, m, instrument)
            return cls(pattern, plan, bank, c, background(pattern.x, terms), bonds=bonds, compress=compress)
        plan = StructurePlan(
            crystal,
            h,
            variables,
            radiation=instrument.radiation,
            backend=backend,
            wavelength=instrument.wavelength if instrument.anomalous else None,
        )
        p, s, g, c = instrument.peaks(crystal, h, m)
        bank = profiles(
            pattern.x,
            p,
            s,
            g,
            instrument.shl,
            full=instrument.full_tails,
            order=0 if instrument.axial_rule == "gsas" else 16,
        )
        return cls(pattern, plan, bank, c, background(pattern.x, terms), bonds=bonds, compress=compress)

    def _compress(self):
        # Raw intensities enter linearly once profile shape is frozen. Eliminate
        # background analytically and retain exact cross terms of overlapping peaks.
        g, c = self.bank.gram(self.w, np.vstack((self.B, self.data.y)))
        m = self.multiplier
        c *= m[:, None]
        self.raw_g = g * m[:, None] * m
        self.raw_c = c[:, :-1]
        self.bg_a = self.raw_c @ self.bg_inverse
        projected = self.raw_g - self.bg_a @ self.raw_c.T
        self.G = (projected + projected.T) * 0.5
        self.cross = c[:, -1] - self.raw_c @ self.bg_y
        self.yy = self.norm - self.bgy @ self.bg_y
        # Form a small square root for the residual solver. Rescale *before*
        # rank detection so weak lines are retained. Exact coincidences share rank.
        s = np.sqrt(np.maximum(np.diag(self.G), 0.0))
        s[s == 0.0] = 1.0
        ev, vec = np.linalg.eigh(self.G / s[:, None] / s)
        cutoff = np.finfo(float).eps * len(ev) * max(1.0, ev[-1])
        if ev[0] < -10 * cutoff or ev[-1] <= 0:
            self.compressed = False
            return
        keep = ev > cutoff
        root = np.sqrt(ev[keep])
        self.L = np.ascontiguousarray(root[:, None] * vec[:, keep].T * s)
        self._to_target = vec[:, keep].T / root[:, None] / s
        self.target = self._to_target @ self.cross
        self.orthogonal = self.yy - self.target @ self.target
        if self.orthogonal < -1.0e-10 * self.norm:
            self.compressed = False
            return
        if self.backend == "cuda":
            from .cuda import CudaScore

            self.score_gpu = CudaScore(self.factors.engine, self.G, self.cross, self.yy, self.norm)

    def with_observations(self, pattern):
        """Replace intensities on an identical grid with identical weights; share immutable operators."""
        if not np.array_equal(pattern.x, self.data.x) or not np.array_equal(pattern.weight, self.w):
            raise ValueError("changed grid or weights require rebuilding the plan")
        new = copy.copy(self)
        new.data = pattern
        new.norm = float(self.w @ (pattern.y**2))
        if not new.norm > 0:
            raise ValueError("zero observed signal")
        new.bgy = self.Bw @ pattern.y
        new.bg_y = self.bg_inverse @ new.bgy
        if self.compressed:
            new.cross = self.multiplier * self.bank.adjoint(self.w * pattern.y) - self.raw_c @ new.bg_y
            new.yy = new.norm - new.bgy @ new.bg_y
            new.target = self._to_target @ new.cross
            new.orthogonal = new.yy - new.target @ new.target
            if new.orthogonal < -1.0e-10 * new.norm:
                raise ValueError("unstable projection, rebuild without compression")
            if self.score_gpu:
                new.score_gpu = self.score_gpu.with_target(new.cross, new.yy, new.norm)
        else:
            new.target = self.sqrtw * (pattern.y - new.bg_y @ self.B)
            if self.score_gpu:
                from .cuda import CudaDirectScore

                new.score_gpu = CudaDirectScore(new)
        return new

    def _jacobian(self, values):
        f, j = self.factors.evaluate(values, True)
        if self.compressed:
            a = self.L @ f
            da = j @ self.L.T
        else:
            raw = self.renderer.apply(np.vstack((f, j)) * self.multiplier)
            proj = (raw - ((raw @ self.Bw.T) @ self.bg_inverse) @ self.B) * self.sqrtw
            a, da = proj[0], proj[1:]
        r, jac, scale = variable_projection(a, da, self.target)
        if self.bonds:
            rr, jj, _ = restraints(
                self.factors.crystal, self.factors.directions, values - self.start, self.bonds
            )
            return np.r_[r, rr], np.vstack((jac, jj))
        return r, jac

    def profile(self, values, scale=1.0, coefficients=None):
        f = self.factors.evaluate(values)
        y = self.renderer.apply((f * self.multiplier)[None])[0] * scale
        if coefficients is not None:
            y += np.asarray(coefficients) @ self.B
        return y

    def scores(self, values, top=None):
        """Scale/background optimized profile Rwp for each candidate, with no geometry penalty."""
        v = np.asarray(values, float)
        if v.ndim != 2 or v.shape[1] != len(self.start) or not len(v) or not np.isfinite(v).all():
            raise ValueError("invalid candidate dimensions")
        if top is not None and (int(top) != top or not 1 <= top <= len(v)):
            raise ValueError("invalid number of requested candidates")
        if self.bonds:
            raise ValueError("batch Rwp does not include restraints. Use fit() to enforce bonds.")
        for col, p in enumerate(self.variables):
            if v[:, col].min() < p.lower or v[:, col].max() > p.upper:
                raise ValueError(f"candidate outside bounds for {p.name}")
        if self.score_gpu:
            return self.score_gpu.run(v - self.start, top)
        size = max(
            1,
            min(32768, (32 << 20) // (8 * max(len(self.multiplier), 1 if self.compressed else len(self.w)))),
        )
        scores = np.empty(len(v))
        for i in range(0, len(v), size):
            f = self.factors.batch(v[i : i + size])
            if self.compressed:
                num = f @ self.cross
                den = np.einsum("ij,ij->i", f @ self.G, f)
                yy = self.yy
            else:
                y = self.renderer.apply(f * self.multiplier)
                y = (y - ((y @ self.Bw.T) @ self.bg_inverse) @ self.B) * self.sqrtw
                num = y @ self.target
                den = np.einsum("ij,ij->i", y, y)
                yy = self.target @ self.target
            scores[i : i + size] = 100 * np.sqrt(
                np.maximum(0.0, yy - np.maximum(num, 0.0) ** 2 / np.maximum(den, 1.0e-300)) / self.norm
            )
        if top is not None:
            best = np.argsort(scores, kind="stable")[:top]
            return best, scores[best]
        return scores

    @property
    def can_fuse(self):
        return (
            self.compressed
            and isinstance(self.factors, StructurePlan)
            and not self.bonds
            and 0 < len(self.start) <= 8
            and len(self.multiplier) <= 256
            and self.yy > 0
        )

    def multistart(self, starts, *, iterations=100, tol=1e-11):
        """Independent projected LM solves. Return final parameters, status and evaluations."""
        if not self.can_fuse:
            raise ValueError("use fit() for large or restrained models")
        a = np.ascontiguousarray(starts, float)
        b = np.array([[v.lower for v in self.variables], [v.upper for v in self.variables]])
        if (
            a.ndim != 2
            or a.shape[1] != len(self.start)
            or not len(a)
            or not np.isfinite(a).all()
            or np.any(a < b[0])
            or np.any(a > b[1])
            or not 0 < iterations <= 100000
            or not 0 < tol < 1
        ):
            raise ValueError("invalid starts, limits or stopping rule")
        if self.score_gpu:
            result = self.score_gpu.solve(a - self.start, b - self.start, tol, iterations)
        else:
            result = self.factors.engine.solve(
                a - self.start, b - self.start, self.G, self.cross, self.yy, tol, iterations
            )
        return result[:, :-2] + self.start, result[:, -2].astype(int), result[:, -1].astype(int)

    def fit(self, *, start=None, iterations=100, tol=1e-11, fused=True):
        guess = self.start if start is None else np.asarray(start, float)
        if (
            guess.shape != self.start.shape
            or not 0 < tol < 1
            or not 0 < iterations <= 100000
            or not np.isfinite(guess).all()
            or np.any(guess < self.factors.lower)
            or np.any(guess > self.factors.upper)
        ):
            raise ValueError("invalid initial values, iteration count or tolerance")
        completed = False
        if self.can_fuse and fused:
            vs, code, counts = self.multistart(guess[None], iterations=iterations, tol=tol)
            if code[0] == 1:
                completed = True
                v, ok, msg, nfev = vs[0], True, "projected LM converged", int(counts[0])
                bounds = [p.name for p, a in zip(self.variables, v) if min(a - p.lower, p.upper - a) < tol]
        if not completed:
            v, ok, msg, nfev, bounds = solve_nonlinear(self._jacobian, self.variables, guess, iterations, tol)
        f, j = self.factors.evaluate(v, True)
        if self.compressed:
            scale = max(0.0, float(f @ self.cross / (f @ self.G @ f)))
            bg = self.bg_y - scale * (f @ self.bg_a)
            z = np.vstack((scale * j, f))
            cross = z @ self.raw_c
            normal = np.block([[z @ self.raw_g @ z.T, cross], [cross.T, self.D]])
            phase = self.renderer.apply((f * self.multiplier)[None])[0]
        else:
            raw = self.renderer.apply(np.vstack((f, j)) * self.multiplier)
            phase = raw[0]
            a = (phase - (self.bg_inverse @ (self.Bw @ phase)) @ self.B) * self.sqrtw
            scale = variable_projection(a, np.empty((0, len(a))), self.target)[2]
            bg = self.bg_inverse @ (self.Bw @ (self.data.y - scale * phase))
            deriv = np.vstack((scale * raw[1:], phase, self.B))
            normal = (deriv * self.w) @ deriv.T
        if scale <= 0 or not np.isfinite(scale):
            raise ValueError("unidentifiable phase scale")
        bkg = bg @ self.B
        model = scale * phase + bkg
        residual = model - self.data.y
        chi = float(self.w @ (residual * residual))
        values = {p.name: float(x) for p, x in zip(self.variables, v)}
        values.update(scale=scale)
        values.update({f"bg{i}": float(x) for i, x in enumerate(bg)})
        rr, jj, geometry = restraints(
            self.factors.crystal, self.factors.directions, v - self.start, self.bonds
        )
        if self.bonds:
            normal[: len(v), : len(v)] += jj.T @ jj
            if not all(b["accepted"] for b in geometry):
                ok = False
                msg = "bond tolerance exceeded"
        variance = (chi + rr @ rr) / (len(self.w) + len(rr) - len(values))
        cov = covariance(normal, variance)
        refined = self.factors.crystal.updated(self.factors.directions, v - self.start)
        return Result(
            self.data,
            model,
            bkg,
            values,
            100 * np.sqrt(chi / self.norm),
            chi,
            cov,
            refined,
            ok,
            msg,
            nfev,
            bounds,
            geometry,
            self.backend,
        )


@dataclass(frozen=True)
class Bond:
    """Distance to a specified symmetry image of the second atom, in angstrom."""

    first: str
    second: str
    target: float
    sigma: float
    image: tuple[int, int, int] = (0, 0, 0)
    op: str = "x,y,z"
    max_error: float | None = None

    def __post_init__(self):
        if not (self.target > 0 and self.sigma > 0 and np.isfinite([self.target, self.sigma]).all()):
            raise ValueError("invalid bond restraint")
        if len(self.image) != 3 or not all(float(x).is_integer() for x in self.image):
            raise ValueError("bond translation must be an integer triple")
        if self.max_error is not None and not 0 < self.max_error < np.inf:
            raise ValueError("invalid bond tolerance")


def restraints(crystal, directions, delta, bonds):
    if not bonds:
        return np.empty(0), np.empty((0, len(delta))), []
    import gemmi

    xyz = crystal.atoms[:, :3] + directions[:, :3] @ delta
    orth = np.array(crystal.unit.orth.mat)
    values = []
    deriv = []
    geometry = []
    valid = {op.triplet() for op in crystal.sg.operations()}
    for b in bonds:
        op = gemmi.Op(b.op)
        if op.triplet() not in valid:
            raise ValueError(f"{b.op} is not a symmetry operation of this cell")
        matrix = np.array(op.float_seitz())[:3]
        rot = matrix[:, :3]
        i, j = crystal.labels[b.first], crystal.labels[b.second]
        dx = orth @ (rot @ xyz[j] + matrix[:, 3] + b.image - xyz[i])
        d = np.linalg.norm(dx)
        if d < 1.0e-9:
            raise ValueError("zero distance in restraint")
        diff = d - b.target
        values.append(diff / b.sigma)
        deriv.append(dx @ orth @ (rot @ directions[j, :3] - directions[i, :3]) / (d * b.sigma))
        geometry.append(
            dict(
                atoms=[b.first, b.second],
                operation=b.op,
                translation=list(b.image),
                distance_A=float(d),
                target_A=b.target,
                sigma_A=b.sigma,
                accepted=bool(b.max_error is None or abs(diff) <= b.max_error),
            )
        )
    return np.array(values), np.asarray(deriv), geometry
