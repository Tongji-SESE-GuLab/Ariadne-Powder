"""Periodic reduced PDFs using explicit translation images and finite-Q termination."""

from __future__ import annotations

import numpy as np
from scipy.fft import dst, next_fast_len
from .optimize import bounded_lm
from scipy.spatial import cKDTree

from .fit import covariance, weighted_rwp
from . import _native


def _sine_window(q, qmin, qmax, window):
    """DST-I frequency response. Index 0 corresponds to the first positive Q mode."""
    keep = (q >= qmin) & (q <= qmax)
    ii = np.flatnonzero(keep)
    if not len(ii):
        raise ValueError("empty Q window")
    if window == "lorch":
        keep = np.where(keep, np.sinc(q / qmax), 0.0)
    elif window != "none":
        raise ValueError("Fourier window must be none or lorch")
    return keep, int(ii[0]), int(ii[-1]) + 1


def _variance_vector(x, columns):
    """Widths in inverse angstrom have a zero Jacobian at zero. Fit their squares."""
    y = np.array(x, dtype=float, copy=True)
    if y.ndim != 1 or (len(columns) and max(columns) >= len(y)):
        raise ValueError("invalid PDF parameter dimensions")
    for j in columns:
        if not 0 <= y[j] < 1.0e150:
            raise ValueError("resolution controls must be finite and nonnegative")
        y[j] *= y[j]
    return y


def _fit_pdf(
    plan, pattern, rows, names, initial, lower, upper, use_sigma, iterations, tol, optimized=None, squared=()
):
    """Variable projection of a positive PDF amplitude, shared by both models."""
    if not np.array_equal(pattern.x, plan.r) or len(plan.r) <= len(names) + 1:
        raise ValueError("need matching PDF axes with enough points")
    initial = np.asarray(initial, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if initial.shape != (len(names),):
        raise ValueError("invalid starting vector for PDF fit")
    if use_sigma and pattern.sigma is None:
        raise ValueError("uncertainties required for inverse-variance weighting")
    xp = plan.xp
    weight = pattern.weight if use_sigma else np.ones_like(plan.r)
    norm = float(weight @ pattern.y**2)
    if not (
        0 < tol < 1.0
        and 1 <= iterations <= 100000
        and int(iterations) == iterations
        and norm > 0.0
        and np.isfinite(norm)
        and np.isfinite(initial).all()
        and np.all((initial >= lower) & (initial <= upper))
    ):
        raise ValueError("invalid PDF start, tolerance, signal or iteration limit")
    if squared:
        initial, lower, upper = (_variance_vector(a, squared) for a in (initial, lower, upper))
    if optimized is not None:
        v, normal, curve, code, nfev = optimized(pattern.y, weight, initial, int(iterations), tol)
        if not np.isfinite(normal).all() or not (normal[0, 0] > 0.0 and normal[0, -1] > 0.0):
            raise ValueError("unidentified PDF scale")
        z = dict(matrix=normal[:, :-1], amp=normal[0, -1] / normal[0, 0], calculated=curve)
        success = code > 0
        msg = {
            1: "projected gradient converged",
            2: "parameter step converged",
            3: "objective converged",
            4: "bounded stationary point",
            0: "maximum evaluations reached",
            -2: "maximum evaluations reached",
            -3: "no improving step",
            -4: "no admissible trial",
        }[code]
    else:
        obs = xp.asarray(pattern.y)
        w = xp.asarray(weight)

        # Keep observed points, weights and full Jacobian on the same device.
        # Only (k+2)^2 FP64 numbers return to the host for the bounded step.
        def evaluate(v):
            data = rows(v)
            m = xp.vstack((data, obs))
            normal = host((m * w) @ m.T)
            a, b = normal[:-1, :-1], normal[:-1, -1]
            if not np.isfinite(normal).all() or min(a[0, 0], b[0]) <= 0:
                raise ValueError("unidentified PDF scale or invalid pair width")
            amp = b[0] / a[0, 0]
            r = amp * a[1:, 0] - b[1:]
            H = amp**2 * (a[1:, 1:] - np.outer(a[1:, 0], a[1:, 0]) / a[0, 0]) + np.outer(r, r) / a[0, 0]
            return dict(
                cost=max(0.0, norm - amp * b[0]), H=H, g=amp * r, amp=amp, calculated=data[0], matrix=a
            )

        v, z, success, msg, nfev, _ = bounded_lm(evaluate, initial, lower, upper, norm, iterations, tol)
    amp = float(z["amp"])
    calc = amp * host(z["calculated"])
    sse = float(weight @ (calc - pattern.y) ** 2)
    v = np.array(v, copy=True)
    # Map both parameters and the normal matrix back to width units.
    # A zero-bound width has no local symmetric uncertainty.
    for j in squared:
        v[j] = np.sqrt(max(0.0, v[j]))
        lower[j], upper[j] = np.sqrt(lower[j]), np.sqrt(upper[j])
    params = {"amplitude": amp, **dict(zip(names, map(float, v)))}
    factors = np.r_[1.0, np.full(len(names), amp)]
    for j in squared:
        factors[j + 1] *= 2.0 * v[j]
    cov = covariance(z["matrix"] * factors * factors[:, None], sse / (len(plan.r) - len(params)))
    info = dict(
        backend=plan.backend,
        radiation=plan.radiation,
        points=len(plan.r),
        parameters=params,
        weighted_sse=sse,
        Rw_percent=weighted_rwp(pattern.y, calc, weight),
        evaluations=nfev,
        converged=success,
        message=msg,
        space_group=plan.crystal.group,
        conditional_esd=None
        if cov is None
        else dict(zip(params, np.sqrt(np.maximum(0.0, np.diag(cov))).tolist())),
        weighting="inverse_variance" if use_sigma else "unit",
        at_bound=[name for name, b in zip(names, np.minimum(v - lower, upper - v) < tol) if b],
        r_range_A=list(plan.r[[0, -1]]),
        Q_range_A_inverse=[plan.qmin, plan.qmax],
    )
    return info, calc, v


from .pattern import grid
from .scattering import amplitude_table, array_module, host, _uniform


def shells(crystal, r_max, radiation="xray"):
    """Ordered center-neighbor pairs per atom, with scattering contrast and occupations."""
    xyz, index = crystal.expanded()
    orth = np.array(crystal.unit.orth.mat)
    base = xyz @ orth.T
    occ = crystal.atoms[index, 3]
    elements = [s.element for s in crystal.sites]
    # Constant contrast approximation for a mixture. Exact cancellation for a single species.
    f = amplitude_table(elements, np.array([0.0]), radiation)[:, 0][index]
    mean = f @ occ / occ.sum()
    if not np.isfinite(mean) or abs(mean) < 1.0e-8:
        raise ValueError("zero mean scattering amplitude")
    coeff = occ * f / mean
    limits = np.ceil(r_max * np.sqrt(np.diag(crystal.metric))).astype(int)
    axes = [np.arange(-n, n + 1) for n in limits]
    if np.prod([len(a) for a in axes], dtype=float) * len(xyz) > 1.0e7:
        raise ValueError("use a smaller PDF range for this cell")
    translations = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    all_points = (base[None, :, :] + (translations @ orth.T)[:, None, :]).reshape(-1, 3)
    tree = cKDTree(all_points)
    distances = []
    weights = []
    for i, r in enumerate(base):
        ids = np.asarray(tree.query_ball_point(r, r_max))
        d = np.linalg.norm(all_points[ids] - r, axis=1)
        take = d > 1.0e-7
        distances.append(d[take])
        weights.append(coeff[i] * coeff[ids[take] % len(xyz)] / occ.sum())
    d = np.concatenate(distances)
    a = np.concatenate(weights)
    # Coalesce crystallographically equal distances. At most 5e-10 A grouping error.
    centers, idx = np.unique(np.rint(d * 1.0e9).astype(np.int64), return_inverse=True)
    out = np.bincount(idx, weights=a)
    return centers * 1.0e-9, out, float(occ.sum() / crystal.unit.volume)


class PeriodicPDF:
    """Uniform cell dilation, shared Uiso, Qdamp, correlated motion and Qbroad."""

    def __init__(
        self, crystal, r, *, qmax, qmin=0.0, radiation="xray", backend="cpu", margin=10.0, window="none"
    ):
        self.crystal = crystal
        self.r = grid(r)
        self.step = float(self.r[1] - self.r[0])
        if (
            not _uniform(self.r)
            or self.r[0] <= 0
            or abs(r[0] / self.step - round(r[0] / self.step)) > 1.0e-6
            or not 0 <= qmin < qmax < np.pi / self.step
            or not 1 <= margin < 100
        ):
            raise ValueError("use a uniform positive r grid aligned to zero, and physical Q limits")
        self.xp = xp = array_module(backend)
        self.backend = backend
        self.qmax, self.qmin = qmax, qmin
        self.radiation = radiation
        self.start = int(round(r[0] / self.step)) - 1
        n = next_fast_len(int(np.ceil((self.r[-1] + margin) / self.step))) - 1
        rmax = (n + 1) * self.step
        self.rr = xp.arange(1, n + 1, dtype=xp.float64) * self.step
        q = np.arange(1, n + 1) * np.pi / rmax
        self.window_name = window
        self.window = xp.asarray(_sine_window(q, qmin, qmax, window)[0])
        # d - 10 sqrt(2 U (1 + b^2 d^2)) <= rmax for a contributing shell.
        # Evaluate a conservative upper bound over the full optimizer box.
        spread = 10 * np.sqrt(2 * 0.05)
        d, w, self.rho = shells(crystal, (rmax + spread) / ((1.0 - spread * 0.15) * 0.95), radiation)
        if len(d) == 0:
            raise ValueError("no pairs in PDF range")
        self.min_d = float(d.min())
        self.dist = xp.asarray(d)
        self.weight = xp.asarray(w)

        t = xp.maximum(0.0, (self.rr - self.r[-1]) / (self.rr[-1] - self.r[-1]))
        self.taper = 0.5 * (1.0 + xp.cos(np.pi * t))

    def _sine(self, y):
        if self.xp is np:
            return dst(y, type=1, axis=-1, workers=_native.num_threads() if len(y) >= 8 else 1)
        # cuFFT applied to the odd extension is DST-I. All six transforms
        # share the same cuFFT plan and launch.
        xp = self.xp
        tmp = xp.zeros((len(y), 2 * (y.shape[1] + 1)), dtype=xp.float64)
        tmp[:, 1 : y.shape[1] + 1] = y
        tmp[:, y.shape[1] + 2 :] = -y[:, ::-1]
        return -xp.fft.rfft(tmp, axis=-1).imag[:, 1:-1]

    def _rows(self, scale, uiso, qdamp2, delta2, qbroad2):
        if not (
            0.95 <= scale <= 1.05
            and 0 < uiso <= 0.05
            and 0 <= qdamp2 < np.inf
            and 0 <= qbroad2 <= 0.15**2
            and 0 <= delta2 < (self.min_d * scale) ** 2
        ):
            raise ValueError("invalid periodic PDF parameters")
        xp = self.xp
        n = len(self.rr)
        v = xp.array([scale, uiso, qdamp2, delta2, qbroad2], dtype=xp.float64)
        if xp is np:
            y = _native.pdf_rows(self.dist, self.weight, n, self.step, self.rho, v)
        else:
            from .cuda import launch, _ints

            y = xp.empty((6, n))
            launch(
                "pdf_rows",
                n,
                (self.dist, self.weight, *_ints(n, len(self.dist)), float(self.step), self.rho, v, y),
            )
        y *= self.taper
        result = self._sine(self._sine(y) * self.window) / (2 * (n + 1))
        return result[:, self.start : self.start + len(self.r)]

    def calculate(self, scale=1.0, uiso=0.005, qdamp=0.03, delta2=0.0, qbroad=0.0):
        return host(self._rows(*_variance_vector([scale, uiso, qdamp, delta2, qbroad], [2, 4]))[0])

    def fit(
        self, pattern, *, use_sigma=False, start=(1.0, 0.005, 0.03, 1.5, 0.005), iterations=100, tol=1e-10
    ):
        names = ("cell_scale", "Uiso_A2", "Qdamp_A_inverse", "delta2_A2", "Qbroad_A_inverse")
        lower = [0.95, 0.0001, 0.0, 0.0, 0.0]
        upper = [1.05, 0.05, 0.2, 0.90 * self.min_d**2, 0.15]
        info, calc, v = _fit_pdf(
            self,
            pattern,
            lambda x: self._rows(*x),
            names,
            start,
            lower,
            upper,
            use_sigma,
            iterations,
            tol,
            squared=(2, 4),
        )
        info["cell_A_deg"] = [*(np.asarray(self.crystal.cell[:3]) * v[0]), *self.crystal.cell[3:]]
        info["amplitude"] = info["parameters"].pop("amplitude")
        info["optimizer_esd"] = info["conditional_esd"]
        info["pair_rows"] = len(self.dist)
        info["window"] = self.window_name
        return info, calc
