"""Multiple constant-wavelength Rietveld histograms for one shared structure."""

from __future__ import annotations
from dataclasses import asdict
import numpy as np

from .fit import covariance
from .optimize import bounded_lm
from .refine import MovingModel


class JointRietveld:
    """Share selected atom and cell parameters and keep a local instrument per bank.

    Input models must have the same site order and fractional coordinates.
    A variable in 'shared' maps by name across all powder patterns. Each
    pattern scale and background is projected out at every trial.
    """

    def __init__(self, models, shared, weights=None):
        self.models = dict(models)
        names = list(self.models)
        if (
            len(names) < 2
            or not all(k.isidentifier() for k in names)
            or not all(isinstance(m, MovingModel) for m in self.models.values())
        ):
            raise ValueError("provide at least two named moving profiles")
        self.shared = list(shared)
        if not shared or len(set(shared)) != len(shared) or any(n.startswith("instrument.") for n in shared):
            raise ValueError("share one or more distinct structural variables")
        ref = next(iter(self.models.values()))
        self.backend = ref.backend
        self.weights = dict.fromkeys(names, 1.0)
        if weights is not None:
            if set(weights) - set(names):
                raise ValueError("unknown data set weight")
            self.weights.update(weights)
        groups = {}
        self.maps = {}
        self.variables = {}
        self.norm = 0.0
        for key, m in self.models.items():
            if m.backend != self.backend or not 0.0 < self.weights[key] < np.inf:
                raise ValueError("use positive weights and one numerical backend")
            if m.crystal.sites != ref.crystal.sites or m.crystal.group != ref.crystal.group or m.bonds:
                raise ValueError("joint refinement requires identical initial sites and no local restraints")
            if set(self.shared) - {v.name for v in m.variables}:
                raise ValueError("all histograms must include shared variables")
            local = []
            for k, v in enumerate(m.variables):
                if v.name not in self.shared and not v.name.startswith(("cell.", "instrument.")):
                    raise ValueError("use shared atomic variables")
                label = v.name if v.name in self.shared else key + "." + v.name
                if label in groups and (groups[label] != m.start[k] or self.variables[label] != v):
                    raise ValueError(
                        f"shared variable {label} requires common initial values, ties and bounds"
                    )
                groups[label] = m.start[k]
                self.variables[label] = v
                local.append(label)
            self.maps[key] = np.array([list(groups).index(v) for v in local])
            self.norm += self.weights[key] * m.norm
        self.names = list(groups)
        self.start = np.asarray(list(groups.values()), float)
        self.lower = np.asarray([v.lower for v in self.variables.values()], float)
        self.upper = np.asarray([v.upper for v in self.variables.values()], float)
        self.size = sum(len(m.pattern.x) for m in self.models.values())

    def evaluate(self, v):
        n = len(self.names)
        cost, g, H = 0.0, np.zeros(n), np.zeros((n, n))
        parts = {}
        for key, model in self.models.items():
            ix = self.maps[key]
            block = model.evaluate(v[ix])
            w = self.weights[key]
            cost += w * block["cost"]
            g[ix] += w * block["g"]
            H[np.ix_(ix, ix)] += w * block["H"]
            parts[key] = block
        return dict(cost=cost, g=g, H=H, parts=parts)

    def fit(self, *, iterations=120, tol=1.0e-10):
        v, z, ok, msg, nfev, fresh = bounded_lm(
            self.evaluate, self.start, self.lower, self.upper, self.norm, iterations, tol
        )
        if self.backend == "cuda" and not fresh:
            # A rejected step may have overwritten device work buffers.
            z = self.evaluate(v)
            nfev += 1
        results = {}
        parameters = dict(zip(self.names, v.tolist()))
        mapping = {}
        instruments = {}
        for key, m in self.models.items():
            ix = self.maps[key]
            block = z["parts"][key]
            result = m._finish(v[ix], block, ok, msg, nfev, tol)
            results[key] = result
            instruments[key] = asdict(m._instrument(v[ix]))
            linear = list(result.params)[m.k :]
            offset = len(parameters)
            mapping[key] = np.r_[ix, np.arange(offset, offset + len(linear))]
            parameters.update({key + "." + x: result.params[x] for x in linear})
        normal = np.zeros((len(parameters), len(parameters)))
        for key, m in self.models.items():
            stat = z["parts"][key]
            s = np.ones(len(mapping[key]))
            s[1 : 1 + m.k] = stat["scale"]
            block = stat["normal"][:-1, :-1] * s * s[:, None]
            perm = [*range(1, 1 + m.k), 0, *range(m.k + 1, len(s))]
            ix = mapping[key]
            normal[np.ix_(ix, ix)] += self.weights[key] * block[np.ix_(perm, perm)]
        sse = sum(self.weights[key] * r.chi2 for key, r in results.items())
        cov = covariance(normal, sse / (self.size - len(parameters)))
        esd = None if cov is None else dict(zip(parameters, np.sqrt(np.maximum(np.diag(cov), 0.0)).tolist()))
        for key, result in results.items():
            ids = mapping[key]
            result.cov = None if cov is None else cov[np.ix_(ids, ids)]
        bounds = [name for name, b in zip(self.names, np.minimum(v - self.lower, self.upper - v) < tol) if b]
        info = dict(
            backend=self.backend,
            points=self.size,
            parameters=parameters,
            conditional_esd=esd,
            at_bound=bounds,
            shared=self.shared,
            weights=self.weights,
            weighted_sse=sse,
            rwp_percent=float(100 * np.sqrt(sse / self.norm)),
            converged=ok,
            evaluations=nfev,
            message=msg,
            instruments=instruments,
            profiles={key: r.rwp for key, r in results.items()},
        )
        return info, results, cov
