"""Joint and multiphase PDF refinement by blockwise variable projection.

Every pattern has its own positive scales. Local nonlinear parameters may be
linked across phases and data sets by name. Only Gram matrices move to the CPU
during a CUDA fit. The final, separated contributions are copied out once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

import numpy as np
from scipy.optimize import nnls

from .fit import weighted_rwp
from .optimize import bounded_lm
from .pair import PairModel
from .pattern import Pattern
from .pdf import _variance_vector
from .scattering import host


@dataclass(frozen=True)
class PDFPhase:
    name: str
    model: PairModel
    share: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PDFDataset:
    name: str
    pattern: Pattern
    phases: tuple[PDFPhase, ...]
    weight: float = 1.0
    use_sigma: bool = False

    @property
    def weights(self):
        return self.pattern.weight if self.use_sigma else np.ones_like(self.pattern.y)


def _names(items):
    names = [item.name for item in items]
    if (
        not names
        or len(names) != len(set(names))
        or not all(
            isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) for name in names
        )
    ):
        raise ValueError("use unique, nonempty dataset and phase identifiers")


def _unit(name):
    field = name.rsplit(".", 1)[-1]
    if name.startswith("cell.") or name == "pdf.diameter":
        return "length"
    if field in ("x", "y", "z"):
        return "fractional"
    return field


def _project(gram, maps, n):
    """Reduced cost and exact projected Jacobian normal for one active set.

    Gram row order is [f_i, df_i/dtheta_i, ..., observation]. For r=Fa-y,
    dr = (I-P) dF a - F (F'WF)^(-1) dF'Wr. Its two terms are orthogonal.
    """
    if not np.isfinite(gram).all():
        raise ValueError("nonfinite PDF partials")
    rows = np.cumsum([0] + [1 + len(idx) for idx in maps])[:-1]
    ff = gram[np.ix_(rows, rows)]
    fy = gram[rows, -1]
    norms = np.sqrt(np.maximum(np.diag(ff), 0.0))
    if np.any(norms == 0):
        raise ValueError("zero phase PDF")
    corr = ff / norms[:, None] / norms
    if np.linalg.cond(corr) > 1.0e12:
        raise ValueError("linearly dependent phase PDFs")
    lower = np.linalg.cholesky(corr)
    alpha = nnls(lower.T, np.linalg.solve(lower, fy / norms))[0] / norms
    active = np.flatnonzero(alpha > 0)
    if not len(active):
        raise ValueError("no positive phase amplitude")
    arows = rows[active]
    # Work entirely in the small feature space spanned by rows of the Gram.
    residual = gram[:, rows] @ alpha - gram[:, -1]
    coeff = np.zeros((n, len(gram)))
    cross = np.zeros((n, len(active)))
    live = np.zeros(n, dtype=bool)
    for i, j in enumerate(active):
        idx = maps[j]
        derivatives = np.arange(rows[j] + 1, rows[j] + 1 + len(idx))
        live[idx] = True
        coeff[idx, derivatives] += alpha[j]
        np.add.at(cross[:, i], idx, residual[derivatives])
    p = coeff @ gram
    coupling = p[:, arows]
    F = gram[np.ix_(arows, arows)]
    H = p @ coeff.T - coupling @ np.linalg.solve(F, coupling.T) + cross @ np.linalg.solve(F, cross.T)
    cost = max(0.0, gram[-1, -1] - alpha @ fy)
    return cost, coeff @ residual, 0.5 * (H + H.T), alpha, live


class JointPDF:
    """Fit one or more G(r) curves, each with one or more pair models.

    Parameter names are dataset.phase.variable unless explicitly shared.
    The objective is the weighted mean of the *squared fractional* Rw values.
    A phase at zero amplitude does not identify its local variables.
    """

    def __init__(self, datasets):
        self.datasets = tuple(datasets)
        _names(self.datasets)
        keys, index, units = [], {}, {}
        start, low, high, squared = [], [], [], []
        self.maps = []
        self.data = []
        self.backend = None
        for d in self.datasets:
            _names(d.phases)
            if not np.isfinite(d.weight) or d.weight <= 0:
                raise ValueError("positive data set weights required")
            if d.use_sigma and d.pattern.sigma is None:
                raise ValueError("inverse variance requires experimental uncertainties")
            norm = d.weights @ d.pattern.y**2
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("zero weighted PDF signal")
            maps = []
            for phase in d.phases:
                m = phase.model
                if not isinstance(m, PairModel) or not np.array_equal(m.r, d.pattern.x):
                    raise ValueError("each pair model needs the matching PDF axis")
                if self.backend is None:
                    self.backend = m.backend
                    self.xp = m.xp
                if self.backend != m.backend:
                    raise ValueError("all phases must use the same backend")
                if set(phase.share) - {var.name for var in m.variables}:
                    raise ValueError("share entries must refer to refinable parameters")
                local = []
                for j, var in enumerate(m.variables):
                    name = f"{d.name}.{phase.name}.{var.name}"
                    if var.name in phase.share:
                        alias = phase.share[var.name]
                        if not isinstance(alias, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", alias):
                            raise ValueError("invalid shared parameter name")
                        name = f"@{alias}"
                    if name not in index:
                        index[name] = len(keys)
                        keys.append(name)
                        units[name] = _unit(var.name)
                        start.append(m.start[j])
                        low.append(var.lower)
                        high.append(var.upper)
                        if j in m._squared:
                            squared.append(index[name])
                    k = index[name]
                    if (
                        units[name] != _unit(var.name)
                        or (k in squared) != (j in m._squared)
                        or abs(start[k] - m.start[j]) > 1.0e-12
                    ):
                        raise ValueError(f"inconsistent units or initial values for {name}")
                    low[k], high[k] = max(low[k], var.lower), min(high[k], var.upper)
                    if low[k] >= high[k] or not low[k] <= start[k] <= high[k]:
                        raise ValueError(f"incompatible parameter limits for {name}")
                    local.append(k)
                maps.append(np.array(local, dtype=int))
            self.maps.append(maps)
            self.data.append((self.xp.asarray(d.pattern.y), self.xp.asarray(d.weights / norm)))
        if len(keys) + sum(len(d.phases) for d in self.datasets) >= sum(
            len(d.pattern.y) for d in self.datasets
        ):
            raise ValueError("insufficient data to fit requested parameters")
        self.weights = np.array([d.weight for d in self.datasets], float)
        self.weights /= self.weights.sum()
        self.squared = tuple(squared)
        self.names = keys
        self.start, self.lower, self.upper = (np.asarray(x, float) for x in (start, low, high))
        self._lengths = [1 + sum(1 + len(i) for i in maps) for maps in self.maps]
        self._bytes = 8 * sum(k * k for k in self._lengths)

    def _evaluate(self, v):
        xp = self.xp
        grams, basis = [], []
        for d, indices, (obs, weights) in zip(self.datasets, self.maps, self.data):
            rows = [phase.model._fit_rows(v[idx]) for phase, idx in zip(d.phases, indices)]
            mat = xp.vstack([*rows, obs])
            grams.append(((mat * weights) @ mat.T).reshape(-1))
            basis.append([a[0] for a in rows])
        buf = host(xp.concatenate(grams))
        n = len(self.names)
        H, g, live = np.zeros((n, n)), np.zeros(n), np.zeros(n, dtype=bool)
        amps = []
        cost = 0.0
        pos = 0
        for length, maps, w in zip(self._lengths, self.maps, self.weights):
            gram = buf[pos : pos + length**2].reshape(length, length)
            pos += length**2
            sse, gradient, normal, scale, seen = _project(gram, maps, n)
            if sse < 1.0e-10:
                # A noiseless match may lose all precision in yWy - a.T FWy.
                obs, weights = self.data[len(amps)]
                y = xp.asarray(scale) @ xp.stack(basis[len(amps)])
                sse = float(weights @ ((y - obs) ** 2))
            cost += w * sse
            g += w * gradient
            H += w * normal
            live |= seen
            amps.append(scale)
        return dict(cost=cost, H=H, g=g, fixed=~live, amplitudes=amps, basis=basis)

    def fit(self, *, start=None, iterations=100, tol=1.0e-11):
        initial = self.start if start is None else np.asarray(start, float)
        if initial.shape != self.start.shape or not isinstance(iterations, int):
            raise ValueError("invalid starting vector or iteration limit")
        initial, lo, hi = (_variance_vector(x, self.squared) for x in (initial, self.lower, self.upper))
        v, res, ok, msg, calls, _ = bounded_lm(self._evaluate, initial, lo, hi, 1.0, iterations, tol)
        v = v.copy()
        for k in self.squared:
            v[k] = np.sqrt(max(0.0, v[k]))
        at = [
            name for k, name in enumerate(self.names) if min(v[k] - self.lower[k], self.upper[k] - v[k]) < tol
        ]
        info = dict(
            backend=self.backend,
            optimizer="projected_nnls_lm",
            parameters=dict(zip(self.names, v.tolist())),
            converged=ok,
            message=msg,
            evaluations=calls,
            at_bound=at,
            datasets={},
            inactive_variables=[name for name, f in zip(self.names, res["fixed"]) if f],
            points=sum(len(d.pattern.y) for d in self.datasets),
            amplitude_convention="nonnegative coefficients of phase G(r) curves",
            gram_bytes_to_host_per_evaluation=self._bytes if self.backend == "cuda" else 0,
        )
        profiles, crystals = {}, {}
        rw2 = 0.0
        for j, d in enumerate(self.datasets):
            scale = res["amplitudes"][j]
            curves = scale[:, None] * host(self.xp.stack(res["basis"][j]))
            rw = weighted_rwp(d.pattern.y, curves.sum(0), d.weights)
            rw2 += self.weights[j] * rw**2
            profiles[d.name] = curves
            crystals[d.name] = {}
            phases = {}
            for phase, idx, amplitude in zip(d.phases, self.maps[j], scale):
                m = phase.model
                c = m.updated(v[idx])
                crystals[d.name][phase.name] = c
                phases[phase.name] = dict(
                    amplitude=float(amplitude),
                    active=bool(amplitude > 0.0),
                    parameters={var.name: float(x) for var, x in zip(m.variables, v[idx])},
                    radiation=m.radiation,
                    Q_range_A_inverse=[m.qmin, m.qmax],
                    window=m.window_name,
                    pair_rows=len(m.records),
                    cell_A_deg=list(c.cell),
                    space_group=c.group,
                )
            info["datasets"][d.name] = dict(
                Rw_percent=rw,
                phases=phases,
                weight=float(self.weights[j]),
                weighting="inverse_variance" if d.use_sigma else "unit",
                points=len(d.pattern.x),
                r_range_A=d.pattern.x[[0, -1]].tolist(),
            )
        info["Rw_percent"] = float(np.sqrt(rw2))
        return info, profiles, crystals
