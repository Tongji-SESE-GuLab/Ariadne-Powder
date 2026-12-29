"""Neutron RMCProfile interference functions, barns and angstroms."""

from pathlib import Path
import numpy as np

from .pattern import grid
from .scattering import pdf_transform


def read_rmc(path):
    """Read a count line, title and exactly that many x,y pairs."""
    path = Path(path)
    with path.open(encoding="utf-8-sig") as f:
        count = int(f.readline().strip())
        title = f.readline().strip()
        a = np.loadtxt(f, ndmin=2)
    if a.shape != (count, 2) or not np.isfinite(a).all():
        raise ValueError(f"expected {count} finite x,y pairs in {path.name}")
    return grid(a[:, 0]), a[:, 1], title


def _low_q(r, q0, value):
    """2/pi times integral Q * value * sin(Qr) for Q from zero to q0."""
    t = q0 * r
    small = np.abs(t) < 1.0e-3
    y = np.empty_like(t)
    z = t[small]
    y[small] = z * (1.0 / 3.0 - z * z * (1.0 / 30.0 - z * z / 840.0))
    z = t[~small]
    y[~small] = (np.sin(z) - z * np.cos(z)) / (z * z)
    return (2.0 / np.pi) * value * q0 * q0 * y


def _relative(reference, calculated, region):
    scale = np.linalg.norm(reference[region])
    return float(np.linalg.norm((calculated - reference)[region]) / scale) if scale else None


def rmc_transform(
    fq,
    gr=None,
    *,
    bbar2_barn,
    number_density,
    backend="cpu",
    method="auto",
    window="none",
    compare_range=None,
    r=None,
    low_q="omit",
):
    """Transform <b>²[S(Q)-1] and optionally compare with a weighted g(r)-1 file.

    The first measured interference value can be continued down to Q=0.
    The reference is used only for diagnostics, never to replace the result.
    """
    if not 0 < bbar2_barn < np.inf or not 0 < number_density < np.inf:
        raise ValueError("positive squared mean neutron scattering length (barn) and atoms/A^3 required")
    if low_q not in ("constant", "omit") or (window != "none" and low_q == "constant"):
        raise ValueError("low_q must be omit or constant. Constant extrapolation requires window=none")
    if (gr is None) == (r is None):
        raise ValueError("provide exactly one reference or explicit r grid")
    q, interference, qname = read_rmc(fq)
    if gr is not None:
        r, weighted_g, rname = read_rmc(gr)
    else:
        r = grid(r)
        if compare_range is not None:
            raise ValueError("compare_range needs a real-space reference")
    reduced = q * interference / bbar2_barn
    raw = pdf_transform(q, reduced, r, kind="fq", window=window, backend=backend, method=method)
    calc = raw
    if low_q == "constant":
        calc = raw + _low_q(r, q[0], interference[0] / bbar2_barn)
    info = dict(
        backend=backend,
        input_kind="RMCProfile neutron interference",
        fq_title=qname,
        q_points=len(q),
        Q_range_A_inverse=q[[0, -1]].tolist(),
        low_q=low_q,
        r_points=len(r),
        r_range_A=r[[0, -1]].tolist(),
        bbar2_barn=bbar2_barn,
        number_density_A_minus3=number_density,
        window=window,
    )
    if gr is None:
        return info, q, reduced, r, None, calc
    obs = 4 * np.pi * r * number_density * weighted_g / bbar2_barn
    lo, hi = (r[0], r[-1]) if compare_range is None else compare_range
    region = (lo <= r) & (r <= hi)
    if region.sum() < 3 or np.std(obs[region]) == 0.0 or np.std(calc[region]) == 0.0:
        raise ValueError("select a nonconstant PDF range")
    info.update(
        gr_title=rname,
        compare_points=int(region.sum()),
        compare_range_A=r[region][[0, -1]].tolist(),
        measured_interval_only_l2=_relative(obs, raw, region),
        relative_l2=_relative(obs, calc, region),
        correlation=float(np.corrcoef(obs[region], calc[region])[0, 1]),
    )
    # Consecutive zero pair probabilities in the reference are characteristic
    # of an imposed exclusion interval. Keep these in the whole-range metric.
    idx = np.flatnonzero(np.isclose(weighted_g, -bbar2_barn, atol=1e-8, rtol=0.0))
    spans = [block for block in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(block) >= 3]
    info["reference_zero_pair_intervals_A"] = [r[a[[0, -1]]].tolist() for a in spans]
    info["by_distance"] = []
    splits = [lo] + [a for a in (3.2, 6.0, 12.0) if lo < a < hi] + [hi]
    for a, b in zip(splits, splits[1:]):
        sub = (r >= a) & ((r < b) if b != hi else (r <= b))
        if not np.any(sub) or np.linalg.norm(obs[sub]) == 0.0:
            continue
        diff = calc[sub] - obs[sub]
        info["by_distance"].append(
            dict(
                low_A=a,
                high_A=b,
                relative_l2=_relative(obs, calc, sub),
                largest_error_r_A=float(r[sub][np.argmax(abs(diff))]),
            )
        )
    if np.any(region & (r >= 3.2)):
        info["relative_l2_from_3p2_A"] = _relative(obs, calc, region & (r >= 3.2))
    return info, q, reduced, r, obs, calc
