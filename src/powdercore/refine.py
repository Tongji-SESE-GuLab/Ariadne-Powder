"""Rietveld refinement with varying metric, preferred orientation and peak shapes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import _native
from .crystal import StructurePlan
from .fit import FixedPlan, Result, covariance, restraints
from .pattern import background, profiles, quadrature

_CELL = ("a", "b", "c", "alpha", "beta", "gamma")
_INST = {"zero", "U", "V", "W", "X", "Y", "Z", "size_um", "microstrain", "md", "ratio", "displacement_mm"}


def cell_constraints(crystal):
    """Independent conventional-cell degrees of freedom, respecting the actual setting."""
    system = crystal.sg.crystal_system_str()
    if system == "cubic":
        return {"a": (0, 1, 2)}
    if system in {"tetragonal", "hexagonal", "trigonal"}:
        if system == "trigonal" and crystal.sg.ext == "R":
            return {"a": (0, 1, 2), "alpha": (3, 4, 5)}
        return {"a": (0, 1), "c": (2,)}
    groups = {"a": (0,), "b": (1,), "c": (2,)}
    if system == "monoclinic":
        angle = {"a": 3, "b": 4, "c": 5}[crystal.sg.monoclinic_unique_axis()]
        groups[_CELL[angle]] = (angle,)
    if system == "triclinic":
        groups.update(alpha=(3,), beta=(4,), gamma=(5,))
    return groups


class MovingModel:
    """The Jacobian is formed in peak space, followed by a single profile contraction."""

    def __init__(
        self,
        pattern,
        crystal,
        instrument,
        variables,
        *,
        terms=6,
        bonds=(),
        backend="cpu",
        margin=0.35,
        _gpx_tables=None,
    ):
        self.pattern, self.crystal, self.inst = pattern, crystal, instrument
        self.variables = tuple(variables)
        self.bonds = tuple(bonds)
        self.backend = backend
        self.bg = background(pattern.x, terms)
        self.weights = pattern.weight
        self.norm = float(self.weights @ (pattern.y**2))
        self.k = len(variables)
        if self.norm <= 0 or len(pattern.x) <= terms + self.k + 1:
            raise ValueError("invalid data or insufficient degrees of freedom")
        if len(set(p.name for p in variables)) != self.k:
            raise ValueError("duplicate variable")
        if margin < 0 or not np.isfinite(margin):
            raise ValueError("invalid reflection margin")
        self._external_ff = None
        if _gpx_tables is None:
            self.h, self.mult = instrument.reflections(crystal, pattern.x, margin)
        else:
            self.h, self.mult, self._external_ff = _gpx_tables
            if (
                self.h.shape != (len(self.mult), 3)
                or not len(self.mult)
                or self._external_ff.shape != (len(crystal.sites), 10)
                or not np.isfinite(self._external_ff).all()
                or not np.isfinite(self.mult).all()
            ):
                raise ValueError("invalid GSAS-II reflection or scattering tables")
        self.cell_groups = cell_constraints(crystal)
        self.cell_cols = {}
        self.inst_cols = {}
        self.atom_cols = []
        start = np.zeros(self.k)
        for i, p in enumerate(self.variables):
            prefix, key = p.name.rsplit(".", 1)
            if prefix == "cell":
                if key not in self.cell_groups or p.ties:
                    raise ValueError(f"cell variables for this setting: {list(self.cell_groups)}")
                self.cell_cols[i] = self.cell_groups[key]
                start[i] = crystal.cell[self.cell_cols[i][0]]
            elif prefix == "instrument":
                if key not in _INST or p.ties or getattr(instrument, key) is None:
                    raise ValueError(f"unsupported or missing instrument field {key}")
                if key == "ratio" and instrument.wavelength2 is None:
                    raise ValueError("ratio requires a second line")
                self.inst_cols[i] = key
                start[i] = getattr(instrument, key)
            else:
                self.atom_cols.append(i)
        self.av = [self.variables[i] for i in self.atom_cols]
        self.a0, self.ad = crystal.directions(self.av)
        start[self.atom_cols] = self.a0
        self.start = start
        self.lower = np.array([p.lower for p in variables])
        self.upper = np.array([p.upper for p in variables])
        if np.any(start < self.lower) or np.any(start > self.upper):
            raise ValueError("initial value outside bounds")
        self.lines = (False, True) if instrument.wavelength2 is not None else (False,)
        self.gpu = None
        if backend == "cuda":
            from .cuda import CudaDynamic

            self.gpu = CudaDynamic(pattern, self.bg, self.k)
        elif backend != "cpu":
            raise ValueError("unknown backend")
        self._fixed_factors = {}
        self.compiled = {}
        if (
            self.k <= 16
            and instrument.md == 1.0
            and "md" not in self.inst_cols.values()
            and all(s.uij is None for s in crystal.sites)
        ):
            from .bragg import MovingReflections

            self.compiled = {line: MovingReflections(self, line) for line in self.lines}
        elif not self.cell_cols:
            for line in self.lines:
                self._fixed_factors[line] = self._plan(crystal, line, self.av)
        if self._external_ff is not None and not self.compiled:
            raise ValueError("GPX moving refinement needs the compiled reflection path")
        self.graph = None
        if (
            self.gpu
            and not instrument.variable_slit
            and self.compiled
            and len(self.lines) == 1
            and len(self.h) <= 8000
        ):
            from .cuda import MovingGraph

            first = self.compiled[False]
            metric, instr = first.tables(crystal, instrument)
            self.graph = MovingGraph(
                first, instrument, np.r_[np.zeros(self.k), metric.ravel(), instr.ravel()]
            )
        self._tail = np.vstack((self.bg, pattern.y))
        self._tailw = np.ascontiguousarray(self._tail * self.weights)
        self._tt = self._tailw @ self._tail.T
        if len(self.bg) and np.linalg.cond(self._tt[:-1, :-1]) > 1e12:
            raise ValueError("rank-deficient background")
        self._inv = np.linalg.inv(self._tt[:-1, :-1])

    def _cell(self, v):
        if not self.cell_cols:
            return self.crystal
        cell = list(self.crystal.cell)
        for i, group in self.cell_cols.items():
            for j in group:
                cell[j] = float(v[i])
        return replace(self.crystal, cell=tuple(cell))

    def _instrument(self, v):
        return replace(self.inst, **{key: float(v[i]) for i, key in self.inst_cols.items()})

    def _plan(self, c, line, av):
        lam = self.inst.wavelength2 if line else self.inst.wavelength
        return StructurePlan(
            c,
            self.h,
            av,
            radiation=self.inst.radiation,
            wavelength=lam if self.inst.anomalous else None,
            backend=self.backend,
        )

    def _res(self, c, v):
        return restraints(c, self.ad, v[self.atom_cols] - self.a0, self.bonds)

    def _stencil(self, i, v):
        # Differentiate only the small reflection arrays. No differencing of
        # detector profiles. A box edge uses the admissible one-sided direction.
        eps = min(1e-5 * max(abs(v[i]), 0.01), 0.1 * (self.upper[i] - self.lower[i]))
        a, b = v.copy(), v.copy()
        a[i] = max(a[i] - eps, self.lower[i])
        b[i] = min(b[i] + eps, self.upper[i])
        return a, b, b[i] - a[i]

    def evaluate(self, v, *, _normal=None, _raw=None):
        c = self._cell(v)
        inst = self._instrument(v)
        x = self.pattern.x
        h = self.h
        m = len(h)
        q = self.k + 1
        compressed = not self.gpu and len(self.lines) == 1 and m <= 4000
        compact = None
        if _normal is not None:
            normal = _normal
        elif self.graph:
            metric, instr = self.compiled[False].tables(c, inst)
            normal = self.graph.evaluate(np.concatenate((v - self.start, metric.ravel(), instr.ravel())))
        elif self.gpu:
            self.gpu.begin()
        elif not compressed:
            raw = np.zeros((q, len(x)))
        rr, ja, geo = self._res(c, v)
        jb = np.zeros((len(rr), self.k))
        if self.bonds:
            jb[:, self.atom_cols] = ja
        if self.graph and self.bonds:
            for i in self.cell_cols:
                a, b, step = self._stencil(i, v)
                jb[:, i] = (self._res(self._cell(b), b)[0] - self._res(self._cell(a), a)[0]) / step
        for secondary in () if self.graph or _normal is not None else self.lines:
            if self.compiled:
                (pos, sig, gam), coeff, shape = self.compiled[secondary].evaluate(c, inst, v)
                if self.bonds:
                    for i in self.cell_cols:
                        a, b, step = self._stencil(i, v)
                        jb[:, i] = (self._res(self._cell(b), b)[0] - self._res(self._cell(a), a)[0]) / step
            else:
                plan = self._fixed_factors.get(secondary) or self._plan(c, secondary, self.av)
                f, j = plan.evaluate(v[self.atom_cols], True)
                pos, sig, gam, corr = inst.peaks(c, h, self.mult, secondary=secondary)
                coeff = np.zeros((q, m))
                coeff[0] = f * corr
                coeff[np.array(self.atom_cols, dtype=int) + 1] = j * corr
                shape = np.zeros((self.k, 3, m))
                for i in (*self.cell_cols, *self.inst_cols):
                    a, b, step = self._stencil(i, v)
                    ca, cb = self._cell(a), self._cell(b)
                    ma = self._instrument(a).peaks(ca, h, self.mult, secondary=secondary)
                    mb = self._instrument(b).peaks(cb, h, self.mult, secondary=secondary)
                    shape[i] = (np.asarray(mb[:3]) - np.asarray(ma[:3])) / step
                    if i in self.cell_cols:
                        fa = self._plan(ca, secondary, self.av).evaluate(v[self.atom_cols])
                        fb = self._plan(cb, secondary, self.av).evaluate(v[self.atom_cols])
                        if self.bonds:
                            jb[:, i] = (self._res(cb, b)[0] - self._res(ca, a)[0]) / step
                    else:
                        fa = fb = f
                    coeff[i + 1] = (fb * mb[3] - fa * ma[3]) / step
            order = 0 if inst.axial_rule == "gsas" else 16
            if self.gpu:
                spec = _native.shape_spec(x, pos, sig, gam, inst.shl, quadrature(order), inst.full_tails)
                self.gpu.add(spec, coeff, shape)
            else:
                bank = profiles(
                    x, pos, sig, gam, inst.shl, derivatives=True, full=inst.full_tails, order=order
                )
                if compressed:
                    small = bank.normal(coeff, shape, self.weights, self._tailw)
                    compact = (bank, coeff[:1].copy())
                else:
                    raw += bank.apply(coeff)
                    keys = list(self.cell_cols) + list(self.inst_cols)
                    if keys:
                        raw[np.array(keys) + 1] += bank.shape_jac(shape[keys] * coeff[0])
        if _normal is not None:
            normal = _normal
        elif self.gpu:
            if not self.graph:
                normal = self.gpu.gram()
        elif compressed:
            normal = np.empty((small.shape[1], small.shape[1]))
            normal[:q] = small
            normal[q:, :q] = small[:, q:].T
            normal[q:, q:] = self._tt
        else:
            cross = raw @ self._tailw.T
            normal = np.block([[(raw * self.weights) @ raw.T, cross], [cross.T, self._tt]])
        # Eliminate background, then phase scale. This is the exact reduced
        # Jacobian for this residual, including the derivative of the best scale.
        z = normal[:q, q:-1]
        aa = normal[:q, :q] - z @ self._inv @ z.T
        ay = normal[:q, -1] - z @ self._inv @ normal[q:-1, -1]
        yy = self.norm - normal[q:-1, -1] @ self._inv @ normal[q:-1, -1]
        scale = ay[0] / aa[0, 0]
        if not scale > 0 or not np.isfinite(scale):
            raise ValueError("nonpositive or unidentified scale")
        chi = yy - scale * ay[0]
        r = scale * aa[1:, 0] - ay[1:]
        gradient = scale * r + jb.T @ rr
        hess = (
            scale**2 * (aa[1:, 1:] - np.outer(aa[1:, 0], aa[1:, 0]) / aa[0, 0])
            + np.outer(r, r) / aa[0, 0]
            + jb.T @ jb
        )
        bg = self._inv @ (normal[q:-1, -1] - scale * z[0])
        return dict(
            cost=chi + rr @ rr,
            g=gradient,
            H=hess,
            scale=scale,
            bg=bg,
            normal=normal,
            raw=_raw if (self.gpu or compressed) else raw[0],
            compact=compact,
            geometry=geo,
            restr_j=jb,
        )

    @property
    def _can_fuse(self):
        return (
            bool(self.compiled)
            and len(self.lines) == 1
            and not self.inst.variable_slit
            and self.k > 0
            and not self.bonds
            and len(self.bg) <= 16
            and (not self.cell_cols or self.compiled[False].cubic)
            and "size_um" not in self.inst_cols.values()
            and all(self.lower[i] >= 0.0 for i, key in self.inst_cols.items() if key == "microstrain")
            and all(self.lower[i] > 0.0 for i in self.cell_cols)
        )

    @property
    def device_steps(self):
        return self.graph is not None and self._can_fuse

    def _cpu_fit(self, iterations, tol):
        r = self.compiled[False]
        metric, instr = r.tables(self.crystal, self.inst)
        yy = float(self.norm - self._tt[-1, :-1] @ self._inv @ self._tt[:-1, -1])
        v, small, phase, code, nfev = _native.moving_cpu(
            r.h,
            r.mult,
            r.table,
            r.idx,
            r.base,
            r.dirs,
            metric,
            instr,
            next(iter(self.cell_cols), -1),
            self.start,
            self.lower,
            self.upper,
            self.pattern.x,
            self.weights,
            self._tailw,
            self._inv,
            self._tt[:-1, -1],
            self.norm,
            yy,
            quadrature(0 if self.inst.axial_rule == "gsas" else 16),
            self.inst.shl,
            self.inst.full_tails,
            iterations,
            tol,
        )
        q = self.k + 1
        normal = np.empty((small.shape[1], small.shape[1]))
        normal[:q] = small
        normal[q:, :q] = small[:, q:].T
        normal[q:, q:] = self._tt
        current = self.evaluate(v, _normal=normal, _raw=phase[0])
        messages = {
            1: "projected gradient converged",
            2: "parameter step converged",
            3: "objective converged",
            4: "bounded stationary point",
            0: "maximum evaluations reached",
            -3: "no improving step",
            -4: "no admissible trial",
        }
        return v, current, code > 0, messages[code], nfev, True

    def fit(self, *, iterations=80, tol=1.0e-9, fused=True):
        from .optimize import bounded_lm

        if self.device_steps and fused:
            v, current, ok, msg, nfev, fresh = self.graph.solve(self, iterations, tol)
        elif fused and not self.gpu and self._can_fuse and len(self.h) <= 4000:
            v, current, ok, msg, nfev, fresh = self._cpu_fit(iterations, tol)
        else:
            v, current, ok, msg, nfev, fresh = bounded_lm(
                self.evaluate, self.start, self.lower, self.upper, self.norm, iterations, tol
            )
        if self.gpu and not fresh:
            current = self.evaluate(v)
            nfev += 1
        return self._finish(v, current, ok, msg, nfev, tol)

    def _finish(self, v, current, ok, msg, nfev, tol):
        scale = current["scale"]
        bg = current["bg"] @ self.bg
        if current["compact"]:
            bank, a = current["compact"]
            calc = scale * bank.apply(a)[0] + bg
        else:
            calc = scale * (self.gpu.phase() if current["raw"] is None else current["raw"]) + bg
        chi = float(self.weights @ (calc - self.pattern.y) ** 2)
        pars = {p.name: float(y) for p, y in zip(self.variables, v)}
        pars.update(scale=float(scale))
        pars.update({f"bg{i}": float(y) for i, y in enumerate(current["bg"])})
        d = np.ones(len(pars))
        d[1 : 1 + self.k] = scale
        N = current["normal"][:-1, :-1] * np.outer(d, d)
        perm = [*range(1, 1 + self.k), 0, *range(1 + self.k, len(pars))]
        N = N[np.ix_(perm, perm)]
        N[: self.k, : self.k] += current["restr_j"].T @ current["restr_j"]
        cov = covariance(N, current["cost"] / (len(calc) + len(self.bonds) - len(pars)))
        ref = self._cell(v).updated(self.ad, v[self.atom_cols] - self.a0)
        if not all(item["accepted"] for item in current["geometry"]):
            msg = "bond tolerance exceeded"
            ok = False
        bounds = [p.name for p, t in zip(self.variables, v) if min(abs(t - p.lower), abs(t - p.upper)) < tol]
        return Result(
            self.pattern,
            calc,
            bg,
            pars,
            100 * np.sqrt(chi / self.norm),
            chi,
            cov,
            ref,
            ok,
            msg,
            nfev,
            bounds,
            current["geometry"],
            self.backend,
        )


def refine(
    pattern,
    crystal,
    instrument,
    variables=(),
    *,
    backend="cpu",
    terms=6,
    bonds=(),
    iterations=100,
    tol=1e-10,
    margin=0.35,
):
    if not any(v.name.startswith(("cell.", "instrument.")) for v in variables):
        model = FixedPlan.build(
            pattern, crystal, instrument, variables, terms=terms, bonds=bonds, backend=backend
        )
    else:
        model = MovingModel(
            pattern, crystal, instrument, variables, terms=terms, bonds=bonds, backend=backend, margin=margin
        )
    return model.fit(iterations=iterations, tol=tol)
