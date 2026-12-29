"""Whole-pattern Pawley fitting with nonnegative profile areas and a free linear background."""

from __future__ import annotations
from dataclasses import replace, asdict

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .crystal import Crystal, Site
from .pattern import background, profiles, to_csr, quadrature
from .refine import cell_constraints
from .fit import weighted_rwp
from .optimize import bounded_lm
from . import _native


def _linear(g, r, n, *, ridge=1e-12):
    """Column-scaled nonnegative active set for the first n coefficients."""
    d = np.sqrt(np.maximum(np.diag(g), 0.0))
    if np.any(d[n:] <= 0):
        raise ValueError("singular background")
    valid = d > 0
    d[~valid] = 1.0
    a = 0.5 * (g + g.T) / d[:, None] / d
    a.flat[:: len(a) + 1] += ridge
    b = r / d
    active = valid.copy()
    z = np.zeros_like(b)
    count = 0
    for step in range(3 * len(g) + 1):
        ix = np.flatnonzero(active)
        block = a[np.ix_(ix, ix)]
        try:
            factor = cho_factor(block, check_finite=False)
        except np.linalg.LinAlgError as exc:
            raise ValueError("singular peak or background columns") from exc
        z.fill(0.0)
        z[ix] = cho_solve(factor, b[ix], check_finite=False)
        negative = np.flatnonzero(z[:n] < 0)
        if len(negative):
            if count < 10:
                active[negative] = False
            else:
                active[negative[np.argmin(z[negative])]] = False
            count += 1
            continue
        gradient = b[:n] - a[:n] @ z
        add = np.flatnonzero(~active[:n] & valid[:n] & (gradient > 2e-11 * max(1.0, np.max(abs(b)))))
        if not len(add):
            return z / d, ix, d, factor
        if count < 10:
            active[add] = True
        else:
            active[add[np.argmax(gradient[add])]] = True
        count += 1
    raise ValueError("Pawley active set did not converge")


class PawleyPlan:
    def __init__(self, pattern, cell, group, instrument, variables=(), *, backend="cpu", terms=6, extra=None):
        self.doublet = instrument.wavelength2 is not None
        self.pattern = pattern
        self.backend = backend
        self.c = c = Crystal(tuple(cell), group, (Site("X", "C", (0.181, 0.273, 0.356)),), "metric")
        self.inst = instrument
        self.variables = tuple(variables)
        h, m = instrument.reflections(c, pattern.x)
        pos, *_ = instrument.peaks(c, h, m)
        # Symmetry equivalents are already reduced. Combine equal d only if
        # their metric coefficients agree for all allowed length changes.
        rows = np.c_[
            h[:, 0] ** 2, h[:, 1] ** 2, h[:, 2] ** 2, h[:, 0] * h[:, 1], h[:, 0] * h[:, 2], h[:, 1] * h[:, 2]
        ]
        sys = c.sg.crystal_system_str()
        if sys == "cubic":
            rows = rows[:, :3].sum(1)[:, None]
        elif sys == "tetragonal":
            rows = np.c_[rows[:, :2].sum(1), rows[:, 2]]
        elif sys == "orthorhombic":
            rows = rows[:, :3]
        elif sys == "monoclinic" and c.sg.monoclinic_unique_axis() == "b":
            rows = rows[:, [0, 1, 2, 4]]
        elif sys in ("hexagonal", "trigonal") and c.sg.ext != "R":
            rows = np.c_[rows[:, :2].sum(1) + rows[:, 3], rows[:, 2]]
        _, ix, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
        order = np.argsort(ix)
        self.groups = [h[inverse.ravel() == j].tolist() for j in order]
        self.h, self.m = h[ix[order]], m[ix[order]]
        self.bg = background(pattern.x, terms)
        if extra is not None:
            self.bg = np.vstack((self.bg, extra))
        self.k = k = len(self.variables)
        if len(self.h) > 2600 or len(pattern.x) <= k + len(self.bg) + len(self.h):
            raise ValueError("select a smaller angular interval or use iterative Le Bail")
        self.lower = np.array([v.lower for v in self.variables])
        self.upper = np.array([v.upper for v in self.variables])
        self.start = np.zeros(k)
        self.groups_cell = {}
        self.instrument_cols = {}
        for i, var in enumerate(self.variables):
            part, key = var.name.split(".")
            if var.ties:
                raise ValueError("use independent metric and width parameters")
            if part == "cell" and key in cell_constraints(c):
                group = cell_constraints(c)[key]
                self.groups_cell[i] = group
                self.start[i] = cell[group[0]]
            elif part == "instrument" and key in ("zero", "U", "V", "W", "X", "Y", "Z", "displacement_mm"):
                self.instrument_cols[i] = key
                self.start[i] = getattr(instrument, key)
            else:
                raise ValueError(f"unknown Pawley parameter {var.name}")
        if len(set(v.name for v in self.variables)) != k:
            raise ValueError("duplicate Pawley parameter")
        self.w = pattern.weight
        self.tail = np.vstack((self.bg, pattern.y))
        self.base = (self.tail * self.w) @ self.tail.T
        self.norm = float(self.base[-1, -1])
        self.device = None
        if backend == "cuda":
            from .cuda import CudaDynamic

            self.device = CudaDynamic(pattern, self.bg, k)
        elif backend != "cpu":
            raise ValueError("expected cpu or cuda")

    def geometry(self, v):
        cell = list(self.c.cell)
        for i, cols in self.groups_cell.items():
            for j in cols:
                cell[j] = float(v[i])
        c = replace(self.c, cell=tuple(cell))
        inst = replace(self.inst, **{key: float(v[j]) for j, key in self.instrument_cols.items()})
        return c, inst

    def peaks(self, v):
        c, inst = self.geometry(v)
        primary = inst.peaks(c, self.h, self.m)
        if not self.doublet:
            return np.array(primary[:3])
        secondary = inst.peaks(c, self.h, self.m, secondary=True)
        return np.array([*primary[:3], *secondary[:3], secondary[3] / primary[3]])

    def evaluate(self, v):
        pattern = self.pattern
        n, k = len(self.h), self.k
        peaks = self.peaks(v)
        inst = self.inst
        order = 0 if inst.axial_rule == "gsas" else 16

        def channel(rows):
            return profiles(
                pattern.x,
                *rows,
                inst.shl,
                full=inst.full_tails,
                derivatives=not self.device and k > 0,
                order=order,
            )

        first = channel(peaks[:3])
        bank = first
        if self.doublet:
            second = channel(peaks[3:6])
            bank = first.combined(second, peaks[6])
        g, tail = bank.gram(self.w, self.tail)
        combined = np.block([[g, tail], [tail.T, self.base]])
        coef, ix, d, factor = _linear(combined[:-1, :-1], combined[:-1, -1], n)
        areas = coef[:n]
        bg = coef[n:] @ self.bg
        raw = bank.apply(areas[None])[0]
        resid = raw + bg - pattern.y
        cost = float(self.w @ resid**2)
        if k:
            shape = np.empty((k, len(peaks), n))
            for i in range(k):
                h = min(0.1 * (self.upper[i] - self.lower[i]), 1.0e-5 * max(abs(v[i]), 0.01))
                a, b = v.copy(), v.copy()
                a[i] = max(self.lower[i], v[i] - h)
                b[i] = min(self.upper[i], v[i] + h)
                shape[i] = (self.peaks(b) - self.peaks(a)) / (b[i] - a[i])
            if self.device:
                from .cuda import CudaRender, cp

                spec = _native.shape_spec(pattern.x, *peaks[:3], inst.shl, quadrature(order), inst.full_tails)
                a = np.zeros((k + 1, n))
                a[0] = areas
                self.device.begin()
                self.device.add(spec, a, shape[:, :3])
                if self.doublet:
                    spec = _native.shape_spec(
                        pattern.x, *peaks[3:6], inst.shl, quadrature(order), inst.full_tails
                    )
                    b = np.vstack((peaks[6], shape[:, 6])) * areas
                    self.device.add(spec, b, shape[:, 3:6])
                weighted = self.device.all[1 : k + 1] * self.device.w
                proj = CudaRender(to_csr(bank, len(pattern.x)).T).device(weighted)
                joint = weighted @ self.device.all.T
                stat = cp.hstack((proj, joint)).get()
                cross = np.c_[stat[:, :n], stat[:, n + 1 + k : -1]]
                gram = stat[:, n + 1 : n + 1 + k]
                gradient = stat[:, n] + stat[:, n + 1 + k : -1] @ coef[n:] - stat[:, -1]
            else:
                jac = first.shape_jac(shape[:, :3] * areas)
                if self.doublet:
                    jac += second.shape_jac(shape[:, 3:6] * (areas * peaks[6]))
                    jac += second.apply(shape[:, 6] * areas)
                weighted = jac * self.w
                gradient = weighted @ resid
                gram = weighted @ jac.T
                cross = np.c_[np.stack([bank.adjoint(y) for y in weighted]), weighted @ self.bg.T]
            z = cross[:, ix] / d[ix]
            # Kaufman projected Gauss-Newton matrix for the active linear set.
            H = gram - z @ cho_solve(factor, z.T, check_finite=False)
        else:
            gradient = np.empty(0)
            H = np.empty((0, 0))
        return dict(
            cost=cost,
            g=gradient,
            H=H,
            areas=areas,
            bg=bg,
            coefficients=coef[n:],
            calculated=raw + bg,
            peaks=peaks,
        )

    def fit(self, *, start=None, iterations=60, tol=1e-8):
        v = self.start if start is None else np.asarray(start, float)
        if v.shape != self.start.shape:
            raise ValueError("wrong Pawley start dimensions")
        v, z, ok, msg, nfev, _ = bounded_lm(
            self.evaluate, v, self.lower, self.upper, self.norm, iterations, tol
        )
        c, i = self.geometry(v)
        pos, sig, gam, corr = i.peaks(c, self.h, self.m)
        info = dict(
            backend=self.backend,
            cell=list(c.cell),
            space_group=c.group,
            points=len(self.pattern.x),
            parameters={t.name: float(x) for t, x in zip(self.variables, v)},
            instrument=asdict(i),
            rwp_percent=weighted_rwp(self.pattern.y, z["calculated"], self.w),
            background_coefficients=z["coefficients"].tolist(),
            converged=ok,
            message=msg,
            evaluations=nfev,
            at_bound=[t.name for t, x in zip(self.variables, v) if min(x - t.lower, t.upper - x) < tol],
            lines=[
                dict(
                    hkl=group,
                    position_deg=float(p),
                    area=float(area),
                    correction=float(mult),
                    f2=float(area / mult) if len(group) == 1 and mult > 0 else None,
                )
                for group, p, area, mult in zip(self.groups, pos, z["areas"], corr)
            ],
        )
        return info, z["calculated"], z["bg"]
