"""Intramolecular reduced interference functions in the high-Q regime."""

from __future__ import annotations

from collections import Counter
import numpy as np

from . import _native
from .fit import weighted_rwp
from .optimize import bounded_lm
from .pattern import grid
from .scattering import amplitude_table, array_module, host


class MolecularPDF:
    """Refine the distances and pair widths of a finite molecule against F(Q).

    Each unordered pair occurs exactly once. A common distance times a fixed
    ratio can generate several classes, as for the edges and diagonals of an
    octahedron. Widths are Gaussian standard deviations of projected relative
    displacements, not individual isotropic atomic displacement parameters.
    """

    def __init__(self, q, composition, distances, pairs, *, radiation="neutron", backend="cpu"):
        self.q = grid(q)
        self.radiation = radiation
        self.backend = backend
        xp = self.xp = array_module(backend)
        self.names = list(distances)
        self.pairs = tuple(pairs)
        self.k, self.m = len(distances), len(self.pairs)
        if not (self.q[0] >= 0.0 and 1 <= self.k <= self.m <= 256):
            raise ValueError("need positive pair counts, distances and a nonnegative Q grid")
        atoms = list(composition)
        if not atoms or not all(isinstance(v, int) and 0 < v <= 100000 for v in composition.values()):
            raise ValueError("provide the atom counts of one molecule")
        total = sum(composition.values())
        scatter = amplitude_table(atoms, self.q, radiation)
        mean2 = (np.asarray(list(composition.values())) @ scatter / total) ** 2
        if np.min(mean2) < 1.0e-14:
            raise ValueError("vanishing mean scattering amplitude")
        count = Counter()
        ids, ratios, weights, ranges = [], [], [], list(distances.values())
        for row in self.pairs:
            a, b = row["elements"]
            factor = row.get("ratio", 1.0)
            n = row["multiplicity"]
            if not (np.isfinite(factor) and factor > 0.0 and isinstance(n, int) and n > 0):
                raise ValueError("positive integer multiplicities and positive ratios required")
            count[tuple(sorted([a, b]))] += n
            ids.append(self.names.index(row["distance"]))
            ratios.append(factor)
            weights.append(2 * n * scatter[atoms.index(a)] * scatter[atoms.index(b)] / (total * mean2))
            ranges.append(row["sigma_A"])
        for i, a in enumerate(atoms):
            for b in atoms[i:]:
                na, nb = composition[a], composition[b]
                expected = na * (na - 1) // 2 if a == b else na * nb
                if count[tuple(sorted([a, b]))] != expected:
                    raise ValueError(f"expected {expected} unordered {a}-{b} pairs")
        self.names += ["sigma." + a["name"] for a in self.pairs]
        if set(ids) != set(range(self.k)) or len(self.names) != len(set(self.names)):
            raise ValueError("unused distance group or repeated parameter")
        self.lower, self.start, self.upper = np.asarray(ranges, float).T.copy()
        if not (
            np.isfinite(ranges).all()
            and np.all(self.lower > 0)
            and np.all(self.lower <= self.start)
            and np.all(self.start <= self.upper)
            and np.all(self.lower < self.upper)
        ):
            raise ValueError("specify positive [low, start, high] values")
        self.id = np.asarray(ids, dtype=np.int32)
        self.ratio = np.array(ratios, float)
        self.args = (
            xp.asarray(self.q),
            xp.asarray(np.stack(weights)),
            xp.asarray(self.id),
            xp.asarray(self.ratio),
        )

    def _rows(self, v):
        if self.xp is np:
            return _native.molecule_rows(*self.args, v)
        from .cuda import launch, _ints

        data = self.xp.empty((len(v) + 1, len(self.q)))
        launch(
            "molecule_rows",
            len(self.q),
            (*self.args, self.xp.asarray(v), data, *_ints(len(self.q), self.m, self.k)),
        )
        return data

    def calculate(self, values=None, *, jac=False):
        v = self.start if values is None else np.asarray(values, float)
        if v.shape != self.start.shape or not np.all((v >= self.lower) & (v <= self.upper)):
            raise ValueError("molecular parameter vector outside allowed range")
        rows = host(self._rows(v))
        return (rows[0], rows[1:]) if jac else rows[0]

    def fit(self, pattern, *, q_range, use_sigma=False, iterations=100, tol=1.0e-11):
        if not np.array_equal(pattern.x, self.q) or (use_sigma and pattern.sigma is None):
            raise ValueError("need matching Q axis and valid weights")
        qmin, qmax = q_range
        active = (self.q >= qmin) & (self.q <= qmax)
        if active.sum() <= len(self.start) + 1:
            raise ValueError("insufficient Q coverage")
        weight = np.where(active, pattern.weight if use_sigma else 1.0, 0.0)
        norm = weight @ pattern.y**2
        if norm <= 0 or not np.isfinite(norm):
            raise ValueError("nonzero interference signal required")
        xp = self.xp
        w, obs = xp.asarray(weight / norm), xp.asarray(pattern.y)

        def evaluate(v):
            mat = xp.vstack((self._rows(v), obs))
            G = host((mat * w) @ mat.T)
            if not np.isfinite(G).all() or min(G[0, 0], G[0, -1]) <= 0.0:
                raise ValueError("no positive interference amplitude")
            scale = G[0, -1] / G[0, 0]
            cross = G[1:-1, 0]
            d = scale * cross - G[1:-1, -1]
            H = scale**2 * (G[1:-1, 1:-1] - np.outer(cross, cross) / G[0, 0]) + np.outer(d, d) / G[0, 0]
            # Normal-equation subtraction loses every significant digit for
            # an almost exact match. In that regime evaluate the residual norm
            # directly on device and return just one additional scalar.
            cost = G[-1, -1] - G[0, -1] * scale
            if cost < 1.0e-10:
                cost = float(w @ ((scale * mat[0] - obs) ** 2))
            return dict(cost=cost, g=scale * d, H=H, curve=mat[0], scale=scale)

        values, z, ok, msg, calls, _ = bounded_lm(
            evaluate, self.start, self.lower, self.upper, 1.0, iterations, tol
        )
        calc = host(z["curve"]) * z["scale"]
        pairs = [
            dict(
                name=p["name"],
                elements=p["elements"],
                multiplicity=p["multiplicity"],
                distance_A=float(self.ratio[j] * values[self.id[j]]),
                sigma_A=float(values[self.k + j]),
            )
            for j, p in enumerate(self.pairs)
        ]
        info = dict(
            backend=self.backend,
            radiation=self.radiation,
            points=int(active.sum()),
            pairs=pairs,
            model="intramolecular Gaussian Debye",
            parameters=dict(zip(self.names, values.tolist()), amplitude=float(z["scale"])),
            Q_range_A_inverse=self.q[active][[0, -1]].tolist(),
            Rw_percent=weighted_rwp(pattern.y, calc, weight),
            converged=ok,
            message=msg,
            evaluations=calls,
            at_bound=[
                a for a, h in zip(self.names, np.minimum(values - self.lower, self.upper - values)) if h < tol
            ],
            gram_bytes_to_host_per_evaluation=8 * (len(values) + 2) ** 2 if xp is not np else 0,
        )
        return info, calc, weight
