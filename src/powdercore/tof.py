"""Constant-bank time-of-flight Pawley calibration and specimen broadening."""

from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from functools import lru_cache
import numpy as np
from scipy.linalg import cho_solve
from scipy.special import roots_legendre, roots_laguerre

from . import _native
from .pdf import _variance_vector
from .fit import weighted_rwp, covariance
from .optimize import bounded_lm
from .pattern import Pattern, background
from .pawley import _linear
from .scattering import array_module, host


def read_tof(path, limits, *, packed=False):
    """Measured clock units are preserved. Packed XYE allows multiple triplets per line."""
    raw = np.loadtxt(path, ndmin=2)
    if not (raw.shape[1] == 3 or (packed and raw.shape[1] % 3 == 0)):
        raise ValueError("expected time intensity sigma triplets")
    rows = raw.reshape(-1, 3)
    if not np.isfinite(rows).all() or np.any(np.diff(rows[:, 0]) <= 0):
        raise ValueError("invalid time-of-flight series")
    lo, hi = limits
    sel = rows[(rows[:, 0] >= lo) & (rows[:, 0] <= hi)]
    return Pattern(*sel.T)


@lru_cache(12)
def quadrature(order):
    if not isinstance(order, int) or not 16 <= order <= 512:
        raise ValueError("TOF quadrature order must be an integer from 16 through 512")
    x, w = roots_legendre(order)
    t = (x + 1.0) * 15
    nodes = np.vstack((np.column_stack(roots_laguerre(4)), np.column_stack((t, 15 * w * np.exp(-t)))))
    nodes[4:, 1] /= nodes[4:, 1].sum()
    return nodes


def _tch(g, l):
    return (
        g**5 + 2.69269 * g**4 * l + 2.42843 * g**3 * l**2 + 4.47163 * g**2 * l**3 + 0.07842 * g * l**4 + l**5
    ) ** 0.2


@dataclass(frozen=True)
class TOFInstrument:
    """Use the same time unit for data and profile settings. Distances in Å.

    t0 + t1*d + t2*d^2 + tb/d is the unshifted peak center. Lower- and
    higher-time exponential lengths vary as a constant plus a term in d.
    g/l are Gaussian and Lorentzian FWHM coefficients. Quadratic in d sample
    terms add as a Gaussian variance and a Lorentzian width, respectively.
    """

    t1: float
    t0: float = 0.0
    t2: float = 0.0
    tb: float = 0.0
    g0: float = 0.0
    g1: float = 0.0
    g2: float = 0.0
    l0: float = 0.0
    l1: float = 0.0
    l2: float = 0.0
    left0: float = 0.0
    left1: float = 0.0
    right0: float = 0.0
    right1: float = 0.0

    def shape(self, d, *, gauss=0.0, lorentz=0.0, strain_g=0.0, strain_l=0.0, variances=None):
        pos = self.t0 + self.t1 * d + self.t2 * d * d + self.tb / d
        sq = variances if variances is not None else {}
        g = np.sqrt(
            sq.get("g0", self.g0**2)
            + (sq.get("g1", self.g1**2) + sq.get("strain_g", strain_g**2)) * d**2
            + (sq.get("g2", self.g2**2) + sq.get("gauss", gauss**2)) * d**4
        )
        l = self.l0 + (self.l1 + strain_l) * d + (self.l2 + lorentz) * d * d
        h = _tch(g, l)
        r = l / h
        mix = r * (1.36603 + r * (-0.47719 + 0.11116 * r))
        return np.column_stack((pos, h, mix, self.left0 + self.left1 * d, self.right0 + self.right1 * d))


class TOFPawley:
    """Exact projection of nonnegative reflection areas at a single cell metric.

    Crystallographic coincidences stay merged under uniform cell dilation.
    TOF conversion and cell scale are calibrated in separate stages.
    """

    def __init__(
        self,
        pattern,
        crystal,
        instrument,
        variables,
        *,
        d_range,
        backend="cpu",
        terms=6,
        order=256,
        estimate_t1=False,
        sample=None,
    ):
        self.pattern = pattern
        self.crystal = crystal
        self.backend = backend
        self.xp = xp = array_module(backend)
        self.variables = tuple(variables)
        self.k = k = len(self.variables)
        self.names = names = [v.name for v in self.variables]
        if len(set(names)) != k or any(v.ties for v in self.variables):
            raise ValueError("use unique independent TOF parameters")
        if "dilation" in names and set(names) & {"t0", "t1", "t2", "tb"}:
            raise ValueError("calibrate flight times with a known cell before refining dilation")
        if any(
            s in names and key in names
            for s, key in [("g2", "gauss"), ("l2", "lorentz"), ("g1", "strain_g"), ("l1", "strain_l")]
        ):
            raise ValueError("fix equivalent instrumental broadening before fitting specimen size")
        lo, hi = d_range
        h, _ = crystal.reflections(lo, hi)
        inv = crystal.unit.calculate_1_d2_array(h)
        _, idx, index = np.unique(np.round(inv, 12), return_index=True, return_inverse=True)
        self.d = 1.0 / np.sqrt(inv[idx])
        self.groups = [h[index.ravel() == i].tolist() for i in range(len(idx))]
        n = len(pattern.x)
        self.m = m = len(self.d)
        if m > 512 or m * n > 25_000_000 or m + k + terms >= n:
            raise ValueError("select a narrower TOF bank or d-spacing interval")
        self.bg = background(pattern.x, terms)
        self.sqrtw = np.sqrt(pattern.weight)
        self.tail = xp.asarray(np.vstack([self.bg, pattern.y]) * self.sqrtw)
        self.norm = float(pattern.weight @ (pattern.y**2))
        self.order = order
        self.grid = (xp.asarray(pattern.x), xp.asarray(self.sqrtw), xp.asarray(quadrature(order)))
        self.instrument = instrument
        if estimate_t1:
            if "t1" not in names:
                raise ValueError("t1 must be a variable to estimate its starting point")
            times = instrument.shape(self.d)[:, 0]
            peaks = []
            for ti, di in zip(times, self.d):
                a, b = np.searchsorted(pattern.x, ti * np.array([0.996, 1.004]))
                if b - a >= 5:
                    j = a + np.argmax(pattern.y[a:b])
                    if a < j < b - 1:
                        peaks.append(instrument.t1 + (pattern.x[j] - ti) / di)
            if len(peaks) < 3:
                raise ValueError("fewer than three calibrant peaks")
            self.instrument = replace(instrument, t1=float(np.median(peaks)))
        self.sample = dict(dilation=1.0, gauss=0.0, lorentz=0.0, strain_g=0.0, strain_l=0.0)
        if sample is not None:
            if set(sample) - self.sample.keys():
                raise ValueError("invalid sample parameters")
            self.sample.update(sample)
        init = {**asdict(self.instrument), **self.sample}
        self.start = np.array([init[key] for key in names], float)
        self.lower = np.array([v.lower for v in self.variables], float)
        self.upper = np.array([v.upper for v in self.variables], float)
        self.squared = tuple(
            j for j, name in enumerate(names) if name in ("g0", "g1", "g2", "gauss", "strain_g")
        )
        self._data = None
        self.shape(self.start)

    def geometry(self, v):
        sample = self.sample.copy()
        change = {}
        for name, t in zip(self.names, v):
            if name in sample:
                sample[name] = t
            else:
                change[name] = t
        return replace(self.instrument, **change), sample

    def shape(self, v, *, variance=False):
        i, s = self.geometry(v)
        d = self.d * s["dilation"]
        if not np.iscomplexobj(v):
            if (
                min(s.values()) < 0.0
                or min(d) <= 0
                or min(i.g0, i.g1, i.g2) < 0.0
                or min(i.t1 + 2 * i.t2 * d - i.tb / d**2) <= 0
                or min(i.l0 + i.l1 * d + (i.l2 + s["lorentz"]) * d * d) < 0
            ):
                raise ValueError("nonphysical calibration or specimen constants")
        sq = {self.names[j]: v[j] for j in self.squared} if variance else None
        spec = i.shape(
            d,
            gauss=s["gauss"],
            lorentz=s["lorentz"],
            strain_g=s["strain_g"],
            strain_l=s["strain_l"],
            variances=sq,
        )
        if not np.iscomplexobj(v):
            if (
                not np.isfinite(spec).all()
                or np.any(spec[:, [1, 3, 4]] <= 0)
                or np.any((spec[:, 2] < 0) | (spec[:, 2] > 1))
            ):
                raise ValueError("invalid TOF peak shape")
        return spec

    def bank(self, spec):
        x, w, rule = self.grid
        if self.xp is np:
            return _native.tof_rows(x, w, spec, rule)
        from .cuda import launch, _ints

        if self._data is None:
            self._data = self.xp.empty((6, self.m, len(x)), dtype=self.xp.float64)
        launch(
            "tof_rows",
            len(x),
            (x, w, self.xp.asarray(spec), rule, self._data, *_ints(len(x), self.m, self.order)),
            rows=self.m,
        )
        return self._data

    def evaluate(self, v):
        k, m = self.k, self.m
        xp = self.xp
        spec = self.shape(v, variance=True)
        phi = self.bank(spec)
        design = xp.vstack([phi[0], self.tail])
        # First contraction eliminates heights and smooth background. The
        # second eliminates their derivatives from the nonlinear tangent.
        gram = host(design @ design.T)
        coef, ix, d, chol = _linear(gram[:-1, :-1], gram[:-1, -1], m)
        scale = np.r_[coef, -1.0]
        cost = max(0.0, float(scale @ gram @ scale))
        if cost < 1.0e-10 * self.norm:
            e = xp.asarray(scale) @ design
            cost = float(e @ e)
        if k:
            # Complex-step derivatives on the compact (n_peaks,5) geometry
            # table. The actual convolution derivatives are analytic.
            shape = np.stack([self.shape(v + 1.0e-22j * t, variance=True).imag * 1.0e22 for t in np.eye(k)])
            mat = np.ascontiguousarray(shape.transpose(0, 2, 1) * coef[None, None, :m])
            jac = xp.asarray(mat.reshape(k, -1)) @ phi[1:].reshape(5 * m, -1)
            stat = host(xp.hstack([jac @ design.T, jac @ jac.T]))
            cross = stat[:, : len(scale)]
            g = cross @ scale
            z = cross[:, ix] / d[ix]
            normal = stat[:, len(scale) :] - z @ cho_solve(chol, z.T, check_finite=False)
        else:
            g, normal = np.empty(0), np.empty((0, 0))
        return dict(cost=cost, g=g, H=normal, coef=coef, ix=ix)

    def fit(self, *, start=None, iterations=100, tol=1.0e-10, scherrer_k=None):
        v = self.start if start is None else np.array(start, float)
        if v.shape != self.start.shape:
            raise ValueError("wrong TOF parameter count")
        start_fit, lo, hi = (_variance_vector(a, self.squared) for a in (v, self.lower, self.upper))
        v, z, ok, msg, calls, _ = bounded_lm(self.evaluate, start_fit, lo, hi, self.norm, iterations, tol)
        factors = np.ones_like(v)
        for j in self.squared:
            v[j] = np.sqrt(v[j])
            factors[j] = 2.0 * v[j]
        spec = self.shape(v)
        inst, sample = self.geometry(v)
        coef = z["coef"]
        bg = coef[self.m :] @ self.bg
        y = host(self.xp.asarray(coef[: self.m]) @ self.bank(spec)[0]) / self.sqrtw + bg
        cell = list(self.crystal.cell)
        cell[:3] = [float(a * sample["dilation"]) for a in cell[:3]]
        se = None
        if self.k:
            cov = covariance(
                z["H"] * factors * factors[:, None], z["cost"] / (len(y) - len(z["ix"]) - self.k)
            )
            if cov is not None:
                se = dict(zip(self.names, np.sqrt(np.maximum(np.diag(cov), 0.0)).tolist()))
        rec = dict(
            backend=self.backend,
            points=len(y),
            order=self.order,
            cell_A_deg=cell,
            space_group=self.crystal.group,
            sample=sample,
            instrument=asdict(inst),
            initial=dict(zip(self.names, self.start.tolist())),
            parameters=dict(zip(self.names, v.tolist())),
            conditional_esd=se,
            converged=ok,
            message=msg,
            rwp_percent=weighted_rwp(self.pattern.y, y, self.pattern.weight),
            weighted_sse=z["cost"],
            at_bound=[
                name for name, b in zip(self.names, np.minimum(v - self.lower, self.upper - v) < tol) if b
            ],
            evaluations=calls,
            background_coefficients=coef[self.m :].tolist(),
            lines=[
                dict(
                    hkl=hkl,
                    area=float(a),
                    d_A=float(d * sample["dilation"]),
                    t=float(p[0]),
                    FWHM=float(p[1]),
                    eta=float(p[2]),
                    tau_minus=float(p[3]),
                    tau_plus=float(p[4]),
                )
                for hkl, a, d, p in zip(self.groups, coef, self.d, spec)
            ],
        )
        if scherrer_k is not None:
            if not 0 < scherrer_k < 5:
                raise ValueError("invalid Scherrer shape factor")
            size_width = _tch(sample["gauss"], sample["lorentz"])
            if size_width > 0:
                # Linearize t(d) at each actual reflection. For a TCH
                # specimen FWHM = B*d^2, D = K*d^2/delta_d = K*t'(d)/B.
                d = self.d * sample["dilation"]
                slope = inst.t1 + 2 * inst.t2 * d - inst.tb / d**2
                diameter = 0.1 * scherrer_k * slope / size_width
                rec["apparent_domain"] = dict(
                    shape_factor=scherrer_k,
                    method="Scherrer, TCH FWHM",
                    size_FWHM_per_d2=float(size_width),
                    median_nm=float(np.median(diameter)),
                    reflection_range_nm=[float(diameter.min()), float(diameter.max())],
                )
        if self.backend == "cuda":
            m, k = self.m, self.k
            n = m + len(self.bg) + 1
            rec["iteration_transfer_bytes"] = dict(
                geometry_and_tangents_to_device=8 * 5 * m * (1 + k),
                normal_matrices_to_host=8 * (n * n + k * (n + k)),
            )
        return rec, y, bg
