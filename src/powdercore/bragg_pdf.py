"""Simultaneous constant-wavelength Bragg and real-space PDF refinement."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from .fit import weighted_rwp
from .joint import _project
from .optimize import bounded_lm
from .pair import PairModel
from .pdf import _variance_vector
from .refine import MovingModel
from .scattering import host


class BraggPDF:
    """One crystalline phase observed in an angular histogram and a PDF.

    Structural variables may be shared by name. Nuisance parameters are local.
    Each data term is divided by its own weighted signal power. `fit_range`
    masks the PDF loss without changing the Fourier grid or the calculated PDF.
    """

    def __init__(self, bragg, pair, pattern, shared, *, weights=(1.0, 1.0), use_sigma=False, fit_range=None):
        if not isinstance(bragg, MovingModel) or not isinstance(pair, PairModel):
            raise TypeError("provide MovingModel and PairModel plans")
        if bragg.backend != pair.backend or not np.array_equal(pair.r, pattern.x):
            raise ValueError("require one backend and the same PDF evaluation grid")
        if bragg.bonds:
            raise ValueError("Bragg-PDF accepts data terms only")
        a, c = bragg.crystal, pair.crystal
        if a.sites != c.sites or a.cell != c.cell or a.sg.xhm() != c.sg.xhm():
            raise ValueError("both models must start from the same crystal and site labels")
        self.bragg, self.pair, self.pattern = bragg, pair, pattern
        self.backend = pair.backend
        self.shared = tuple(shared)
        if len(set(self.shared)) != len(self.shared):
            raise ValueError("shared variables must be distinct")
        self.weights = np.array(weights, dtype=float)
        if self.weights.shape != (2,) or not np.isfinite(self.weights).all() or np.any(self.weights <= 0):
            raise ValueError("positive Bragg and PDF weights required")
        self.weights /= self.weights.max()
        self.weights /= self.weights.sum()
        if np.any(self.weights == 0):
            raise ValueError("data weights too far apart")
        self.use_sigma = use_sigma
        if use_sigma and pattern.sigma is None:
            raise ValueError("PDF inverse variance requires positive uncertainties")
        self.pdf_weights = pattern.weight if use_sigma else np.ones_like(pattern.x)
        self.selection = np.ones_like(pattern.x, dtype=bool)
        if fit_range is not None:
            active = pattern.select(*fit_range).x
            self.selection = (pattern.x >= active[0]) & (pattern.x <= active[-1])
            self.pdf_weights[~self.selection] = 0.0
        if self.selection.sum() <= pair.k + 1:
            raise ValueError("too few PDF points in training window")
        self.pdf_norm = float(self.pdf_weights @ (pattern.y**2))
        if not np.isfinite(self.pdf_norm) or not self.pdf_norm > 0:
            raise ValueError("zero or nonfinite training signal")
        self.names = []
        index = {}
        self.maps = []
        initial, lower, upper = [], [], []
        for scope, plan in (("bragg", bragg), ("gr", pair)):
            model_names = {v.name for v in plan.variables}
            if not set(self.shared) <= model_names or len(model_names) != len(plan.variables):
                raise ValueError("shared variables must occur once in both models")
            local = []
            for i, v in enumerate(plan.variables):
                name = v.name if v.name in self.shared else scope + "." + v.name
                if name in self.shared and name.startswith(("instrument.", "pdf.")):
                    raise ValueError("share crystallographic variables only")
                if name in index:
                    j, previous = index[name]
                    if name not in self.shared or previous != v or initial[j] != plan.start[i]:
                        raise ValueError("shared variables require matching initial values, bounds and ties")
                else:
                    j = len(self.names)
                    index[name] = (j, v)
                    self.names.append(name)
                    initial.append(plan.start[i])
                    lower.append(v.lower)
                    upper.append(v.upper)
                local.append(j)
            self.maps.append(np.array(local, int))
        self.start, self.lower, self.upper = (np.asarray(a, float) for a in (initial, lower, upper))
        self.squared = tuple(self.maps[1][i] for i in pair._squared)
        self._start, self._lower, self._upper = (
            _variance_vector(a, self.squared) for a in (self.start, self.lower, self.upper)
        )
        self.graph = None
        self._pdf_indices = np.arange(pair.k)
        w = self.pdf_weights / self.pdf_norm
        if self.backend == "cuda" and 0 < pair.k <= 16:
            from .pdf_cuda import PairGraph

            self.graph = PairGraph(pair, observations=(pattern.y, w))
        else:
            self._data = pair.xp.asarray(pattern.y)
            self._weight = pair.xp.asarray(w)

    def _evaluate(self, v):
        bidx, pidx = self.maps
        graph = self.graph
        if graph:
            graph.enqueue_normal(v[pidx])
        try:
            bp = self.bragg.evaluate(v[bidx])
        finally:
            # A bound or a nonphysical width can reject the Bragg trial while
            # the PDF stream is still reading its pinned parameter buffer.
            if graph:
                gram = graph.normal_result()
        if graph:
            f = graph.signal[0]
        else:
            rows = self.pair._fit_rows(v[pidx])
            mat = self.pair.xp.vstack((rows, self._data))
            gram = host((mat * self._weight) @ mat.T)
            f = rows[0]
        sse, pg, pH, scale, _ = _project(gram, [self._pdf_indices], self.pair.k)
        if sse < 1.0e-10:
            if graph:
                obs, w = graph.signal[-1], graph.weight
            else:
                obs, w = self._data, self._weight
            sse = float(w @ ((f * scale[0] - obs) ** 2))
        wb = self.weights[0] / self.bragg.norm
        wp = self.weights[1]
        n = len(self.names)
        g, H = np.zeros(n), np.zeros((n, n))
        g[bidx] += wb * bp["g"]
        g[pidx] += wp * pg
        H[np.ix_(bidx, bidx)] += wb * bp["H"]
        H[np.ix_(pidx, pidx)] += wp * pH
        return dict(
            cost=wb * max(bp["cost"], 0.0) + wp * sse, g=g, H=H, bragg=bp, scale=float(scale[0]), shape=f
        )

    def fit(self, *, start=None, iterations=120, tol=1.0e-11):
        """Return a combined summary, the Bragg result, G(r), and the PDF crystal."""
        initial = self._start if start is None else _variance_vector(start, self.squared)
        if initial.shape != self.start.shape or not isinstance(iterations, int):
            raise ValueError("invalid initial vector or evaluation limit")
        v, z, ok, msg, calls, fresh = bounded_lm(
            self._evaluate, initial, self._lower, self._upper, 1.0, iterations, tol
        )
        if self.backend == "cuda" and not fresh:
            z = self._evaluate(v)
            calls += 1
        v = v.copy()
        for i in self.squared:
            v[i] = np.sqrt(max(0.0, v[i]))
        bi, pi = self.maps
        bragg = self.bragg._finish(v[bi], z["bragg"], ok, msg, calls, tol)
        # A standalone histogram covariance would misrepresent the joint model.
        bragg.cov = None
        calc = z["scale"] * host(z["shape"])
        if not np.isfinite(calc).all():
            raise ValueError("nonphysical PDF")
        rw = weighted_rwp(self.pattern.y, calc, self.pdf_weights)
        combined = float(np.sqrt(self.weights @ np.square([bragg.rwp, rw])))
        if not np.isclose(combined**2 / 1e4, z["cost"], atol=2e-11, rtol=1e-9):
            raise ArithmeticError("joint objective disagrees with saved curves")
        active = np.minimum(v - self.lower, self.upper - v) < tol
        params = dict(zip(self.names, v.tolist()))
        crystal = self.pair.updated(v[pi])
        xp = self.pattern.x
        settings = dict(self.pair.global_values)
        settings.update({name: float(v[pi[i]]) for i, name in self.pair.globals.items()})
        info = dict(
            backend=self.backend,
            converged=ok,
            evaluations=calls,
            message=msg,
            shared=list(self.shared),
            parameters=params,
            at_bound=[key for key, at in zip(self.names, active) if at],
            Rw_percent=combined,
            points=int(len(bragg.pattern.x) + self.selection.sum()),
            objective="weighted mean of independently normalized squared residuals",
            weights=dict(bragg=float(self.weights[0]), gr=float(self.weights[1])),
            bragg=dict(
                rwp_percent=bragg.rwp,
                points=len(bragg.pattern.x),
                instrument=asdict(self.bragg._instrument(v[bi])),
                parameters=bragg.params,
            ),
            gr=dict(
                Rw_percent=rw,
                scale=z["scale"],
                points=len(xp),
                fit_points=int(self.selection.sum()),
                fit_range_A=xp[self.selection][[0, -1]].tolist(),
                r_range_A=xp[[0, -1]].tolist(),
                Q_range_A_inverse=[self.pair.qmin, self.pair.qmax],
                radiation=self.pair.radiation,
                termination=self.pair.termination,
                window=self.pair.window_name,
                resolution=settings,
                weighting="inverse_variance" if self.use_sigma else "unit",
                parameters={var.name: float(a) for var, a in zip(self.pair.variables, v[pi])},
                cell_A_deg=crystal.cell,
                at_bound=[var.name for var, i in zip(self.pair.variables, pi) if active[i]],
            ),
        )
        if self.graph is not None:
            g = self.graph
            info["cuda"] = dict(
                pdf_observation_bytes=16 * g.nr,
                pdf_parameters_per_step_bytes=8 * g.k,
                pdf_normal_per_step_bytes=8 * g.count,
                pdf_partitions=g.parts,
                final_pdf_bytes=calc.nbytes,
            )
            bg = self.bragg.graph
            if bg is not None:
                info["cuda"].update(
                    bragg_parameters_per_step_bytes=bg.host_in.nbytes,
                    bragg_normal_per_step_bytes=bg.host_out.nbytes,
                    final_bragg_bytes=bragg.calculated.nbytes,
                    streams=2,
                )
        return info, bragg, calc, crystal
