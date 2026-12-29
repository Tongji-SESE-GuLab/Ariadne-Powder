"""Whole-pattern simulation and indexed line lists."""

import numpy as np

from .crystal import StructurePlan
from .decompose import _bank
from .pattern import Pattern, grid, to_csr, background as basis


def simulate(crystal, instrument, x, *, scale=1.0, background=(), backend="cpu"):
    x = grid(x)
    coeff = np.asarray(background, float)
    if not 0 <= scale < np.inf or coeff.ndim != 1 or not np.isfinite(coeff).all():
        raise ValueError("invalid scale or background")
    y = coeff @ basis(x, len(coeff))
    h, banks = _bank(Pattern(x, y), crystal, instrument)
    rows = []
    for j, (renderer, mult, pos) in enumerate(banks):
        wavelength = instrument.wavelength2 if j else instrument.wavelength
        f2 = StructurePlan(
            crystal,
            h,
            radiation=instrument.radiation,
            backend=backend,
            wavelength=wavelength if instrument.anomalous else None,
        ).evaluate()
        if backend == "cuda":
            from .cuda import CudaRender

            renderer = CudaRender(to_csr(renderer, len(x)))
        area = scale * mult * f2
        y += renderer.apply(area[None])[0]
        rows.extend(
            dict(
                hkl=hk.tolist(),
                wavelength_A=wavelength,
                two_theta_deg=float(p),
                F2=float(f),
                integrated_area=float(a),
            )
            for hk, p, f, a in zip(h, pos, f2, area)
        )
    return y, sorted(rows, key=lambda r: r["two_theta_deg"])
