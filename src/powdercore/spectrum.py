"""Joint wavelength channels for laboratory-source structure searches."""

import numpy as np

from .crystal import StructurePlan
from .pattern import profiles


class SpectralFactors:
    """Two anomalous scattering tables, one crystal and one candidate batch."""

    def __init__(self, crystal, hkl, variables, instrument, backend):
        self.crystal = crystal
        self.variables = tuple(variables)
        self.backend = backend
        self.lines = tuple(
            StructurePlan(
                crystal,
                hkl,
                variables,
                radiation=instrument.radiation,
                wavelength=lam if instrument.anomalous else None,
                backend=backend,
            )
            for lam in (instrument.wavelength, instrument.wavelength2)
        )
        a = self.lines[0]
        self.start, self.directions = a.start, a.directions
        self.lower, self.upper = a.lower, a.upper
        self.hkl = np.vstack((hkl, hkl))
        self.n, self.k = len(self.hkl), len(self.start)
        self.engine = self
        if backend == "cuda":
            self.upload_bytes = sum(line.engine.upload_bytes for line in self.lines)

    def evaluate(self, values=None, jac=False):
        parts = [line.evaluate(values, jac=jac) for line in self.lines]
        if not jac:
            return np.concatenate(parts)
        return tuple(np.concatenate(v, axis=-1) for v in zip(*parts))

    def batch(self, values):
        return np.hstack([line.batch(values) for line in self.lines])

    def tile_size(self):
        return min(v.engine.tile_size() for v in self.lines)

    def device_batch(self, delta):
        from .cuda import cp

        return cp.hstack([line.engine.device_batch(delta) for line in self.lines])


def doublet_bank(x, c, h, m, inst):
    """Pack both K-alpha supports in channel order. No resampling or K-alpha2 stripping."""
    spec = []
    for line in (False, True):
        spec.append(inst.peaks(c, h, m, secondary=line))
    pos, sig, gam, corr = (np.concatenate(v) for v in zip(*spec))
    bank = profiles(
        x, pos, sig, gam, inst.shl, full=inst.full_tails, order=0 if inst.axial_rule == "gsas" else 16
    )
    return bank, corr
