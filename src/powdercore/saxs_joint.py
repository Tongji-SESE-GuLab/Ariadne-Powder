"""Joint small-angle analysis with a common particle size distribution."""

from __future__ import annotations

import numpy as np
from . import _native
from .fit import covariance, weighted_rwp
from .optimize import bounded_lm
from .pattern import grid, Pattern
from .saxs import sphere_amplitude
from .scattering import array_module

NAMES = (
    "median_radius_A",
    "log_sigma",
    "effective_hard_sphere_radius_A",
    "effective_volume_fraction",
    "power_exponent",
    "unmodulated_I0",
    "low_q_amplitude",
    "background",
)


class JointSAXS:
    """Fit one size distribution and local structure factors, scales and backgrounds.

    The objective is the sum of inverse-variance weighted squared residuals.
    For interactions=False, keep both the low-Q power law and flat background.
    The fit coordinates use logarithms for the two intensity amplitudes.
    """

    def __init__(
        self,
        patterns,
        radii,
        *,
        backend="cpu",
        interactions=True,
        median=140.0,
        sigma=0.1,
        radius=160.0,
        fraction=0.1,
        power=4.0,
        starts=None,
        _plan=None,
    ):
        self.patterns = dict(patterns)
        self.labels = list(self.patterns)
        if not 1 <= len(patterns) <= 128 or not all(
            k.isidentifier() and isinstance(v, Pattern) for k, v in self.patterns.items()
        ):
            raise ValueError("use one to 128 named SAXS patterns")
        starts = starts or {}
        if set(starts) - set(patterns):
            raise ValueError("unknown SAXS bank in starts")
        self.backend = backend
        self.interactions = interactions
        xp = array_module(backend)
        self.r = grid(radii)
        if not self.r[0] > 0 or not self.r[0] <= median <= self.r[-1] or not 0.015 <= sigma <= 0.55:
            raise ValueError("check SAXS radius nodes and initial distribution")
        self.columns = np.arange(8) if interactions else np.array([0, 1, 4, 5, 6, 7])
        self.names = list(NAMES[:2])
        initial = [median, sigma]
        lo = [max(self.r[0], 0.2 * median), 0.015]
        hi = [min(self.r[-1], 5 * median), 0.55]
        self.maps = []
        self.offset = [0]
        data = []
        self.norm = 0.0
        for name, p in self.patterns.items():
            if p.x[0] <= 0 or len(p.x) <= len(self.columns):
                raise ValueError("supply positive Q and enough channels per pattern")
            opt = starts.get(name, {})
            if set(opt) - set(("radius", "fraction", "power", "I0", "amplitude", "background")):
                raise ValueError("unrecognized local starting parameter")
            imax = float(abs(p.y).max())
            if not imax > 0:
                raise ValueError("zero SAXS signal")
            guesses = [
                opt.get("radius", radius),
                opt.get("fraction", fraction),
                opt.get("power", power),
                np.log(opt.get("I0", max(1.0, np.median(p.y)))),
                np.log(opt.get("amplitude", max(1.0, p.y[0]))),
                opt.get("background", max(0.0, p.y[-1])),
            ]
            lower = [0.2 * median, 0.0, 1.0, -25.0, -25.0, 0.0]
            upper = [5 * median, 0.55, 6.0, 45.0, 45.0, max(1.0, imax * 2.0)]
            ix = [0, 1]
            for col in self.columns[2:]:
                self.names.append(name + "." + NAMES[col])
                ix.append(len(initial))
                initial.append(guesses[col - 2])
                lo.append(lower[col - 2])
                hi.append(upper[col - 2])
            self.maps.append(np.asarray(ix))
            self.offset.append(self.offset[-1] + len(p.x))
            data.append(np.array([p.x, p.y, np.sqrt(p.weight), np.log(p.x[0] / p.x)]))
            self.norm += p.weight @ (p.y**2)
        self.start = np.asarray(initial, float)
        self.lower = np.asarray(lo)
        self.upper = np.asarray(hi)
        if not (
            np.isfinite(self.start).all()
            and np.all(self.start >= self.lower)
            and np.all(self.start <= self.upper)
        ):
            raise ValueError("SAXS starting values outside bounds")
        self.n = self.offset[-1]
        if self.n >= 66000000 or self.n * len(self.r) > 250000000:
            raise ValueError("split a large SAXS series into batches")
        self.parts = [slice(a, b) for a, b in zip(self.offset, self.offset[1:])]
        raw = np.concatenate(data, axis=1)
        if _plan is not None:
            if (
                len(patterns) != 1
                or _plan.backend != backend
                or not np.array_equal(_plan.pattern.x, raw[0])
                or not np.array_equal(_plan.r, self.r)
            ):
                raise ValueError("incompatible precomputed sphere response")
            self.kernel = _plan.kernel
        else:
            self.kernel = sphere_amplitude(raw[0], self.r, backend, device=True) ** 2
        lr = np.log(self.r)
        self.logr = xp.asarray(lr)
        self.logw = xp.asarray(np.log(np.gradient(lr)))
        self.data = xp.asarray(raw)
        self.bank = xp.asarray(np.repeat(np.arange(len(patterns), dtype=np.int32), np.diff(self.offset)))
        self.graph = None
        if backend == "cuda":
            from .saxs_cuda import SphereGraph

            self.graph = SphereGraph(self)

    def pack(self, v):
        v = np.asarray(v, float)
        if (
            v.shape != self.start.shape
            or not np.isfinite(v).all()
            or np.any(v < self.lower)
            or np.any(v > self.upper)
        ):
            raise ValueError("invalid SAXS parameters")
        p = np.zeros(2 + 6 * len(self.maps))
        p[:2] = v[:2]
        for i, mapping in enumerate(self.maps):
            p[2 + 6 * i] = v[0]
            p[self.columns[2:] + 6 * i] = v[mapping[2:]]
        return p

    def _evaluate(self, v, full=False):
        p = self.pack(v)
        if self.graph is not None:
            return self.graph.evaluate(p, full)
        median, sd = p[:2]
        delta = self.logr - np.log(median)
        logw = self.logw + 6.0 * self.logr - 0.5 * (delta / sd) ** 2
        w = np.exp(logw - logw.max())
        w /= w.sum()
        sq = delta**2
        weights = np.stack((w, w * (delta - w @ delta) / (sd * sd * median), w * (sq - w @ sq) / (sd**3)))
        form = weights @ self.kernel.T
        tangent = _native.sas_tangent(self.data, form, self.bank, p[2:].reshape(-1, 6))
        if full:
            return tangent
        return np.stack([tangent[:, ix] @ tangent[:, ix].T for ix in self.parts])

    def evaluate(self, v):
        small = self._evaluate(v)
        if not np.isfinite(small).all():
            raise ValueError("nonfinite SAXS trial")
        g = np.zeros(len(self.start))
        H = np.zeros((len(g), len(g)))
        for mapping, gram in zip(self.maps, small):
            block = gram[1:, 1:][np.ix_(self.columns, self.columns)]
            g[mapping] += gram[1:, 0][self.columns]
            H[np.ix_(mapping, mapping)] += block
        return dict(g=g, H=H, cost=float(small[:, 0, 0].sum()), fixed=np.diag(H) == 0.0)

    def fit(self, *, start=None, iterations=300, tol=1.0e-11):
        v = self.start if start is None else np.asarray(start, float)
        self.pack(v)
        v, z, ok, msg, count, _ = bounded_lm(
            self.evaluate, v, self.lower, self.upper, self.norm, iterations, tol
        )
        if self.graph is not None:
            residual = self.graph.evaluate(self.pack(v), residual_only=True)
        else:
            residual = self._evaluate(v, full=True)[0]
        estimates = v.copy()
        d = np.ones(len(v))
        for mapping in self.maps:
            ii = mapping[-3:-1]
            estimates[ii] = np.exp(v[ii])
            d[ii] = estimates[ii]
        cov = covariance(z["H"], z["cost"] / (self.n - len(v)))
        if cov is not None:
            cov *= d[:, None] * d
        esd = None if cov is None else dict(zip(self.names, np.sqrt(np.maximum(0, np.diag(cov))).tolist()))
        rows = {}
        curves = {}
        bounds = np.minimum(v - self.lower, self.upper - v) < tol
        for (label, pattern), ix, s in zip(self.patterns.items(), self.maps, self.parts):
            calc = pattern.y + residual[s] / np.sqrt(pattern.weight)
            curves[label] = calc
            parameters = {NAMES[c]: float(estimates[j]) for c, j in zip(self.columns, ix)}
            rows[label] = dict(
                parameters=parameters,
                reference_q_A_inverse=float(pattern.x[0]),
                rwp_percent=weighted_rwp(pattern.y, calc, pattern.weight),
                points=len(calc),
                backend=self.backend,
                q_range_A_inverse=pattern.x[[0, -1]].tolist(),
                weighted_sse=float(residual[s] @ residual[s]),
                converged=ok,
                message=msg,
                evaluations=count,
                at_bound=[NAMES[c] for c, j in zip(self.columns, ix) if bounds[j]],
            )
        meta = dict(
            backend=self.backend,
            points=self.n,
            model="lognormal_spheres_Percus_Yevick_and_power_law"
            if self.interactions
            else "lognormal_spheres_and_power_law",
            parameters=dict(zip(self.names, estimates.tolist())),
            shared=self.names[:2],
            conditional_esd=esd,
            weighted_sse=z["cost"],
            rwp_percent=float(100 * np.sqrt(z["cost"] / self.norm)),
            converged=ok,
            message=msg,
            evaluations=count,
            at_bound=[k for k, b in zip(self.names, bounds) if b],
            datasets=rows,
        )
        if self.graph is not None:
            meta["iteration_transfer_bytes"] = dict(
                h2d=self.graph.host_in.nbytes, d2h=self.graph.host_out.nbytes
            )
            meta["final_residual_bytes"] = 8 * self.n
        return meta, curves
