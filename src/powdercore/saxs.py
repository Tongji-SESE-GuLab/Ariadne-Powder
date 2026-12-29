"""Small-angle scattering from dilute spheres with a number-weighted size distribution."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from . import _native
from .fit import covariance, variable_projection, weighted_rwp
from .pattern import grid
from .scattering import array_module, host


def sphere_amplitude(q, radii, backend="cpu", *, device=False):
    q = np.ascontiguousarray(q, float)
    r = np.ascontiguousarray(radii, float)
    if (
        q.ndim != 1
        or r.ndim != 1
        or not q.size
        or not r.size
        or q.min() < 0
        or r.min() <= 0
        or not np.isfinite(q).all()
        or not np.isfinite(r).all()
    ):
        raise ValueError("require Q>=0 and positive radii")
    xp = array_module(backend)
    if xp is np:
        return _native.spheres(q, r)
    from .cuda import launch, _ints

    out = xp.empty((len(q), len(r)))
    launch("spheres", out.size, (xp.asarray(q), xp.asarray(r), out, *_ints(len(q), len(r))))
    return out if device else out.get()


def response(q, radii, contrast2=1.0, backend="cpu"):
    """GSAS-II G matrix (radius x Q), contrast2 in (10^-6 angstrom^-2)^2."""
    if not np.isfinite(contrast2) or contrast2 < 0:
        raise ValueError("invalid squared contrast")
    xp = array_module(backend)
    a = sphere_amplitude(q, radii, backend, device=True)
    volume = 4 * np.pi / 3 * xp.asarray(radii, dtype=float) ** 3
    return host((1.0e-4 * contrast2 * volume * a * a).T)


class SpherePlan:
    """Compile fixed radius nodes and instrument Q once. Fit I(0) and flat background analytically."""

    def __init__(self, pattern, radii, *, backend="cpu"):
        self.pattern = pattern
        self.backend = backend
        self.r = grid(radii)
        self.xp = xp = array_module(backend)
        self.kernel = sphere_amplitude(pattern.x, self.r, backend, device=True) ** 2
        self.logr = xp.asarray(np.log(self.r))
        self.logw = xp.asarray(np.log(np.gradient(np.log(self.r))))
        w = pattern.weight
        self.mean_y = w @ pattern.y / w.sum()
        self.sqrtw = np.sqrt(w)
        self.y = (pattern.y - self.mean_y) * self.sqrtw
        self.wmean = xp.asarray(w / w.sum())
        self.w = xp.asarray(self.sqrtw)
        self.target = xp.asarray(self.y)
        self.norm = w @ pattern.y**2
        if self.norm <= 0:
            raise ValueError("zero observed signal")
        self.r_limits = (float(self.r[0]), float(self.r[-1]))

    def _weights(self, median, sigma):
        if not self.r_limits[0] <= median <= self.r_limits[1] or not 0 < sigma <= 2:
            raise ValueError("set radius within grid and positive log width up to 2")
        xp = self.xp
        d = self.logr - np.log(median)
        # Number probability per dlogR times volume squared. The fitted
        # amplitude is I(0), hence normalize the scattering weights to unity.
        logp = self.logw + 6 * self.logr - 0.5 * (d / sigma) ** 2
        p = xp.exp(logp - xp.max(logp))
        p /= p.sum()
        da = d / sigma**2 / median
        db = d * d / sigma**3
        return xp.stack((p, p * (da - da @ p), p * (db - db @ p)))

    def model(self, median, sigma, amplitude, background):
        a = self._weights(median, sigma)[0]
        return host(amplitude * (self.kernel @ a) + background)

    def fit(self, median=100.0, sigma=0.15, *, bounds=None):
        if bounds is None:
            bounds = ([self.r[0], 0.02], [self.r[-1], 0.6])
        state = {}

        def fun(v):
            if "v" not in state or np.any(v != state["v"]):
                raw = self._weights(*v) @ self.kernel.T
                means = raw @ self.wmean
                mat = host((raw - means[:, None]) * self.w)
                r, j, a = variable_projection(mat[0], mat[1:], self.y)
                state.update(v=v.copy(), r=r, j=j, scale=a, raw=raw)
            return state

        sol = least_squares(
            lambda v: fun(v)["r"],
            [median, sigma],
            jac=lambda v: fun(v)["j"],
            x_scale="jac",
            bounds=bounds,
            gtol=1.0e-11,
            ftol=1.0e-11,
            xtol=1.0e-11,
        )
        state = fun(sol.x)
        a = state["scale"]
        if not a > 0:
            raise ValueError("size distribution is unidentifiable at zero amplitude")
        raw = host(state["raw"])
        b = float(self.mean_y - a * (self.pattern.weight @ raw[0]) / self.pattern.weight.sum())
        calc = a * raw[0] + b
        der = np.vstack((a * raw[1:], raw[0], np.ones_like(raw[0])))
        w = self.pattern.weight
        sse = float(w @ (self.pattern.y - calc) ** 2)
        cov = covariance((der * w) @ der.T, sse / (len(w) - 4)) if len(w) > 4 else None
        m, s = map(float, sol.x)
        params = dict(median_radius_A=m, log_sigma=s, I0=a, background=b)
        result = dict(
            backend=self.backend,
            model="dilute_lognormal_number_spheres",
            points=len(w),
            q_range_A_inverse=list(self.pattern.x[[0, -1]]),
            parameters=params,
            mean_radius_A=m * np.exp(0.5 * s * s),
            rwp_percent=weighted_rwp(self.pattern.y, calc, w),
            conditional_esd=None if cov is None else dict(zip(params, np.sqrt(np.diag(cov)).tolist())),
            weighted_sse=sse,
            converged=bool(sol.success),
            evaluations=int(sol.nfev),
            at_bound=[n for n, flag in zip(params, sol.active_mask) if flag],
            radius_nodes=len(self.r),
            radius_range_A=list(self.r_limits),
        )
        return result, calc

    def grid_scores(self, params):
        """Evaluate many (median radius, sigma_log) pairs, returning only Rwp."""
        xp = self.xp
        p = np.asarray(params, float)
        if (
            p.ndim != 2
            or p.shape[1] != 2
            or not np.isfinite(p).all()
            or np.any((p[:, 0] < self.r[0]) | (p[:, 0] > self.r[-1]) | (p[:, 1] <= 0) | (p[:, 1] > 2))
        ):
            raise ValueError("invalid size parameters")
        result = xp.empty(len(p))
        batch = max(1, (16 << 20) // (8 * max(len(self.pattern.x), len(self.r))))
        y2 = float(self.y @ self.y)
        for i in range(0, len(p), batch):
            sub = xp.asarray(p[i : i + batch])
            d = (self.logr - xp.log(sub[:, 0, None])) / sub[:, 1, None]
            w = self.logw + 6 * self.logr - 0.5 * d * d
            y = xp.exp(w - w.max(axis=1, keepdims=True)) @ self.kernel.T
            y = (y - (y @ self.wmean)[:, None]) * self.w
            dot = xp.maximum(y @ self.target, 0.0)
            den = xp.einsum("ij,ij->i", y, y)
            val = xp.maximum(0.0, y2 - dot * dot / xp.maximum(den, 1e-300))
            result[i : i + len(sub)] = 100 * xp.sqrt(val / self.norm)
        return host(result)

    def distribution(self, penalty):
        """Nonnegative I(0) by radius bin, with a second-difference penalty on a log grid."""
        if not np.isfinite(penalty) or penalty < 0 or len(self.r) < 3:
            raise ValueError("need at least three bins and a nonnegative smoothness weight")
        h = np.diff(np.log(self.r))
        if not np.allclose(h, h[0]):
            raise ValueError("use equally spaced log radii for the smoothness penalty")
        a = host(self.kernel)
        D = np.diff(np.eye(len(self.r)), n=2, axis=0)
        B = np.c_[a, np.ones(len(self.pattern.x))]
        M = np.vstack((B * self.sqrtw[:, None], np.c_[np.sqrt(penalty) * D, np.zeros(len(D))]))
        rhs = np.r_[self.pattern.y * self.sqrtw, np.zeros(len(D))]
        fit = lsq_linear(M, rhs, bounds=(np.r_[np.zeros(len(self.r)), -np.inf], np.inf), method="bvls")
        if not fit.success:
            raise RuntimeError(fit.message)
        return fit.x[:-1], float(fit.x[-1]), B @ fit.x


def hard_sphere_sf(q, radius, fraction, *, backend="cpu"):
    """Percus-Yevick monodisperse hard-sphere structure factor including Q=0."""
    xp = array_module(backend)
    if not 0 <= fraction < 0.64 or not 0 < radius < np.inf:
        raise ValueError("invalid effective radius or hard sphere volume fraction")
    q = xp.asarray(q, dtype=float)
    x = 2 * radius * q
    # Direct correlation c(t) = -(A + B t + C t^3), t from zero to one.
    f = fraction
    a = (1 + 2 * f) ** 2 / (1 - f) ** 4
    b = -6 * f * (1 + 0.5 * f) ** 2 / (1 - f) ** 4
    c = 0.5 * f * a
    h = xp.where(abs(x) < 0.5, 1.0, x)
    s = xp.sin(h)
    t = xp.cos(h)
    # I_n = integral_0^1 t^n sinc(x t) dt. Use a convergent even series
    # near the origin instead of subtracting nearly equal trigonometric terms.
    i2 = (s - h * t) / h**3
    i3 = (-h * h * t + 2 * h * s + 2 * (t - 1)) / h**4
    i5 = (-(h**4) * t + 4 * h**3 * s + 12 * h * h * t - 24 * h * s + 24 * (1 - t)) / h**6
    z = x * x

    def series(n):
        return 1.0 / (n + 1) + z * (
            -1.0 / (6 * (n + 3))
            + z
            * (
                1.0 / (120 * (n + 5))
                + z * (-1.0 / (5040 * (n + 7)) + z * (1.0 / (362880 * (n + 9)) - z / (39916800 * (n + 11))))
            )
        )

    u = xp.where(abs(x) < 0.5, a * series(2) + b * series(3) + c * series(5), a * i2 + b * i3 + c * i5)
    return 1.0 / (1.0 + 24 * f * u)


def fit_interacting(
    plan,
    median=140.0,
    sigma=0.1,
    *,
    radius=160.0,
    fraction=0.01,
    power=4.0,
    interactions=True,
    iterations=300,
    tol=1.0e-11,
):
    """Fit size, correlations, and a low-Q power law using exact derivatives."""
    from .saxs_joint import JointSAXS

    solver = JointSAXS(
        {"sample": plan.pattern},
        plan.r,
        backend=plan.backend,
        median=median,
        sigma=sigma,
        radius=radius,
        fraction=fraction,
        power=power,
        interactions=interactions,
        _plan=plan,
    )
    record, curves = solver.fit(iterations=iterations, tol=tol)
    result = record["datasets"]["sample"]
    result["model"] = record["model"]
    for k in ("iteration_transfer_bytes", "final_residual_bytes"):
        if k in record:
            result[k] = record[k]
    esd = record["conditional_esd"]
    result["conditional_esd"] = None if esd is None else {k.split(".")[-1]: v for k, v in esd.items()}
    return result, curves["sample"]
