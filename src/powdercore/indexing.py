"""Low-angle powder indexing from observed peak centers and trial space groups."""

from __future__ import annotations
from itertools import combinations, product
from math import ceil
from functools import lru_cache

import gemmi
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

from . import _native


def peak_list(pattern, *, snr=8.0, separation=0.025, smoothing=1.0, maximum=64):
    """Smoothed prominence filter and a local sub-bin parabola for indexing."""
    x, y = pattern.x, pattern.y
    if not (snr > 0 and separation > 0 and smoothing >= 0 and maximum > 0):
        raise ValueError("invalid peak filter")
    dx = np.median(np.diff(x))
    if pattern.sigma is None:
        sigma = np.median(abs(np.diff(y) - np.median(np.diff(y)))) / 0.9538725524
        sigma = max(sigma, 1e-12 * np.max(abs(y)))
    else:
        sigma = pattern.sigma
    z = gaussian_filter1d(y, smoothing) if smoothing else y
    indices, prop = find_peaks(z, prominence=snr * sigma, distance=max(1, int(round(separation / dx))))
    result = []
    for i, value in zip(indices[:maximum], prop["prominences"]):
        xx = x[i - 1 : i + 2] - x[i]
        a, b, _ = np.polyfit(xx, z[i - 1 : i + 2], 2)
        pos = x[i] + (np.clip(-0.5 * b / a, xx[0], xx[2]) if a < 0 else 0.0)
        result.append((pos, value))
    return np.array(result).reshape(-1, 2)


@lru_cache(32)
def _rows(sg, hmax):
    system = sg.crystal_system_str()
    if system == "monoclinic" and sg.monoclinic_unique_axis() != "b":
        raise ValueError("use unique axis b")
    if system == "trigonal" and sg.ext == "R":
        raise ValueError("use the hexagonal setting")
    ops = sg.operations()
    records = {}
    for h, k, l in product(range(hmax + 1), range(hmax + 1), range(-hmax, hmax + 1)):
        if h == k == l == 0 or ops.is_systematically_absent([h, k, l]):
            continue
        if system == "cubic":
            row = (h * h + k * k + l * l,)
        elif system == "tetragonal":
            row = (h * h + k * k, l * l)
        elif system in ("trigonal", "hexagonal"):
            row = (h * h + h * k + k * k, l * l)
        elif system == "orthorhombic":
            row = (h * h, k * k, l * l)
        elif system == "monoclinic":
            row = (h * h, k * k, l * l, h * l)
        else:
            raise ValueError(
                "index using a conventional cell with at most four independent metric parameters"
            )
        norm = h * h + k * k + l * l
        if row not in records or (norm, -l) < (records[row][0], -records[row][1][2]):
            records[row] = (norm, (h, k, l))
    order = sorted(records, key=lambda v: (records[v][0], v))
    return (
        np.array(order, np.int32),
        np.array([records[r][1] for r in order], np.int32),
        np.array([records[r][0] for r in order]),
    )


def _cell(u, system):
    if len(u) == 1:
        return (1 / np.sqrt(u[0]),) * 3 + (90.0,) * 3
    if len(u) == 2:
        hexag = system != "tetragonal"
        return ((2.0 / np.sqrt(3.0) if hexag else 1.0) / np.sqrt(u[0]),) * 2 + (
            1 / np.sqrt(u[1]),
            90.0,
            90.0,
            120.0 if hexag else 90.0,
        )
    c = -u[3] / (2.0 * np.sqrt(u[0] * u[2])) if len(u) == 4 else 0.0
    if abs(c) >= 1.0:
        raise ValueError("invalid metric")
    f = np.sqrt(1.0 - c * c)
    a, b, l = 1.0 / np.sqrt(u[:3])
    return (a / f, b, l / f, 90.0, float(np.rad2deg(np.arccos(c))), 90.0)


def _polish(u, rows, obs, delta, lower_q, dim):
    for repeat in range(6):
        calc = rows @ u
        order = np.argsort(calc)
        mid = (calc[order[:-1]] + calc[order[1:]]) * 0.5
        ix = order[np.searchsorted(mid, obs)]
        deviation = (calc[ix] - obs) / delta
        mask = abs(deviation) < (1.45 if repeat < 2 else 1.0)
        if mask.sum() <= dim:
            return None
        weights = 1.0 / delta[mask] / np.sqrt(1.0 + deviation[mask] ** 2)
        nxt, _, rank, _ = np.linalg.lstsq(rows[ix[mask]] * weights[:, None], obs[mask] * weights, rcond=None)
        if rank < dim or min(nxt[:3]) <= 0:
            return None
        if np.max(abs(u - nxt)) < 1.0e-12:
            break
        u = nxt
    calc = rows @ u
    order = np.argsort(calc)
    ix = order[np.searchsorted((calc[order[:-1]] + calc[order[1:]]) * 0.5, obs)]
    deviation = (calc[ix] - obs) / delta
    mask = abs(deviation) < 1
    lines = np.count_nonzero((calc <= obs[-1] + delta[-1]) & (calc >= lower_q))
    # Do not reward assigning multiple observations to a single predicted line.
    ids = np.flatnonzero(mask)
    score = 2.0 * (len(set(ix[ids])) - 0.4 * np.sum(deviation[ids] ** 2)) / (len(obs) + lines)
    return u, ix, mask, int(lines), float(score)


def index_peaks(
    angles,
    wavelength,
    group,
    *,
    backend="cpu",
    tolerance=0.007,
    seed_count=6,
    max_norm=5,
    max_peaks=28,
    lengths=(3.0, 26.0),
    volumes=(50.0, 3500.0),
    beta_max=132.0,
    low_angle=0.0,
    top=8,
    score_norm=22,
):
    """Enumerate low-index metric hypotheses and polish the best by weighted d^-2 matching.

    The score is a soft F1 of indexed vs predicted lines, with position mismatch penalties.
    The space group and cell search interval are inputs. The zero offset is held fixed.
    """
    angles = np.asarray(angles, float)
    if angles.ndim != 1 or not np.isfinite(angles).all() or not len(angles) or np.any(np.diff(angles) <= 0):
        raise ValueError("need sorted, distinct experimental angles")
    if not (
        0 <= low_angle <= angles[0]
        and angles[0] > 0
        and angles[-1] < 180
        and 0 < wavelength < np.inf
        and 0 < tolerance < 1
        and 1 <= top <= 200
        and 1 <= max_norm <= 32
        and 1 <= score_norm <= 1024
        and 1 <= max_peaks <= 32
        and 90 <= beta_max < 179
        and 0 < lengths[0] < lengths[1]
        and 0 < volumes[0] < volumes[1]
    ):
        raise ValueError("invalid indexing settings")
    angles = angles[:max_peaks]
    sg = gemmi.SpaceGroup(group)
    q = lambda v: (2 * np.sin(np.deg2rad(v * 0.5)) / wavelength) ** 2
    obs = q(angles)
    delta = q(angles + tolerance) - obs
    hmax = max(5, ceil(np.sqrt(obs[-1]) * lengths[1]), ceil(np.sqrt(max_norm)))
    if hmax > 32:
        raise ValueError("lower indexing angle limit or use a smaller maximum edge")
    rows, hkl, norm = _rows(sg, hmax)
    dim = rows.shape[1]
    if not dim <= seed_count <= min(10, len(angles)) or len(angles) <= dim:
        raise ValueError("insufficient peaks or invalid seed count")
    seeds = np.array(list(combinations(obs[:seed_count], dim)), float)
    small = int((norm <= max_norm).sum())
    tasks = len(seeds) * small**dim
    if small < dim or tasks >= 1900000000:
        raise ValueError("change low-index bound or seed count")
    limits = np.asarray(
        [
            1 / lengths[1] ** 2,
            1 / lengths[0] ** 2,
            1 / volumes[1] ** 2,
            1 / volumes[0] ** 2,
            np.sin(np.deg2rad(beta_max)) ** 2 if dim == 4 else 0.99,
            q(low_angle),
        ]
    )
    if sg.crystal_system_str() in ("trigonal", "hexagonal"):
        limits[:4] *= [1.0, 4 / 3, 4 / 3, 4 / 3]
    # Only low-index rows are needed for hypothesis scoring. Final ranking uses all rows.
    # Long cells may give strong 00l lines beyond the seed sphere. Include
    # them in the score without inflating the combinatorial seed cost.
    subset = rows[norm <= max(score_norm, max_norm)]
    block = 256 if tasks > 100000 else (16 if tasks > 1000 else 1)
    if backend == "cpu":
        pool = _native.index_metrics(seeds, subset, small, obs, delta, limits, block)
    elif backend == "cuda":
        from .cuda import cp, _kernel, _ints

        pool = cp.empty(((tasks + block - 1) // block, dim + 1))
        _kernel(cp.cuda.Device().id, "index_metrics")(
            (len(pool),),
            (block,),
            (
                cp.asarray(seeds),
                cp.asarray(subset),
                cp.asarray(obs),
                cp.asarray(delta),
                cp.asarray(limits),
                pool,
                *_ints(dim, small, len(seeds), len(subset), len(obs), tasks),
            ),
        )
        pool = pool[cp.argsort(-pool[:, 0])[:256]].get()
    else:
        raise ValueError("expected cpu or cuda")
    found = []
    seen = set()
    for j in np.argsort(-pool[:, 0], kind="stable")[:256]:
        if pool[j, 0] <= 0:
            break
        u = pool[j, 1:].copy()
        if dim == 3 and sg.number in (16, 19, 22, 23):
            u = np.sort(u)[::-1]
        if dim == 4 and sg.number in (3, 4) and u[0] > u[2]:
            u[[0, 2]] = u[[2, 0]]
        key = tuple(np.round(u, 8))
        if key in seen:
            continue
        seen.add(key)
        refined = _polish(u, rows, obs, delta, limits[-1], dim)
        if refined is None:
            continue
        u, ix, mask, count, score = refined
        if score <= 0 or (dim == 4 and u[3] < -1.0e-7):
            continue
        try:
            cell = _cell(u, sg.crystal_system_str())
        except ValueError:
            continue
        volume = gemmi.UnitCell(*cell).volume
        if not (
            volumes[0] <= volume <= volumes[1]
            and min(cell[:3]) >= lengths[0]
            and max(cell[:3]) <= lengths[1]
            and cell[4] <= beta_max
        ):
            continue
        preds = np.rad2deg(
            2 * np.arcsin(np.clip(np.sqrt(np.maximum(0.0, rows[ix] @ u)) * wavelength / 2, 0, 1))
        )
        ids = np.flatnonzero(mask)
        if not len(ids):
            continue
        rms = float(np.sqrt(np.mean((angles[mask] - preds[mask]) ** 2)))
        found.append(
            dict(
                cell=list(cell),
                volume_A3=float(volume),
                merit=score,
                matched=len(ids),
                predicted=count,
                rms_deg=rms,
                assignments=[
                    dict(
                        hkl=hkl[ix[i]].tolist(), observed_deg=float(angles[i]), predicted_deg=float(preds[i])
                    )
                    for i in ids
                ],
            )
        )
    solutions = []
    for candidate in sorted(
        found, key=lambda z: (-round(z["merit"], 8), round(z["rms_deg"], 8), sum(z["cell"][:3]))
    ):

        def equivalent(a, b):
            if dim == 3 and sg.number in (16, 19, 22, 23):
                return np.allclose(sorted(a[:3]), sorted(b[:3]), rtol=0.0002)
            return np.allclose(a, b, rtol=0.0002)

        if not any(equivalent(candidate["cell"], s["cell"]) for s in solutions):
            solutions.append(candidate)
        if len(solutions) >= top:
            break
    return dict(
        backend=backend,
        space_group=sg.xhm(),
        wavelength_A=wavelength,
        observed_deg=angles.tolist(),
        hypotheses=tasks,
        tolerance_deg=tolerance,
        solutions=solutions,
    )


_SYSTEMS = ("cubic", "tetragonal", "trigonal", "hexagonal", "orthorhombic", "monoclinic")


def _extension(sg, cell, observed, tolerance, wavelength):
    """Prediction after the last fitted peak, with one match per line."""

    def d(angle):
        return wavelength / (2 * np.sin(np.deg2rad(angle * 0.5)))

    lo, hi = observed[0] - tolerance, observed[-1] + tolerance
    if lo <= 0 or hi >= 180:
        raise ValueError("invalid held-out angular range")
    unit = gemmi.UnitCell(*cell)
    h = gemmi.make_miller_array(unit, sg, d(hi), d(lo), unique=True)
    lines = np.empty(0)
    if len(h):
        theta = 2 * np.rad2deg(
            np.arcsin(np.clip(wavelength * 0.5 * np.sqrt(unit.calculate_1_d2_array(h)), 0, 1))
        )
        lines = np.unique(np.round(theta, 9))
    i, j = 0, 0
    errors = []
    while i < len(observed) and j < len(lines):
        if abs(observed[i] - lines[j]) <= tolerance:
            errors.append(float(observed[i] - lines[j]))
            i += 1
            j += 1
        elif observed[i] < lines[j]:
            i += 1
        else:
            j += 1
    return dict(
        observed=len(observed),
        matched=len(errors),
        predicted=len(lines),
        f1=2 * len(errors) / (len(observed) + len(lines)),
    )


def rank_space_groups(search, *, recall_beta=3.0, molecular_crystal=None):
    """Re-rank the same shortlist and retain the unfiltered scores.

    Missing weak reflections are common. Beta > 1 places more weight on
    indexing observed peaks than on accounting for every allowed line.
    The optional molecular prior assumes intact formula units on general
    positions. A density check never discards the original diffraction rank.
    """
    if not 0.1 <= recall_beta <= 10.0:
        raise ValueError("set recall_beta between 0.1 and 10")
    if molecular_crystal is not None:
        lo, hi = molecular_crystal["density_g_cm3"]
        formula = molecular_crystal["formula"]
        zprime = molecular_crystal["zprime"]
        if (
            not 0 < lo < hi
            or not isinstance(zprime, int)
            or zprime < 1
            or not formula
            or any(
                not isinstance(n, int) or n <= 0 or not gemmi.Element(k).atomic_number
                for k, n in formula.items()
            )
        ):
            raise ValueError("whole molecular formula, Z prime and positive density range required")
        mass = sum(gemmi.Element(k).weight * n for k, n in formula.items())
    beta2 = recall_beta**2
    n = len(search["observed_deg"])
    items = []
    for s in search["solutions"]:
        p = s["predicted"]
        score = s["merit"] * (1.0 + beta2) * (n + p) / (2.0 * (beta2 * n + p))
        groups = s["compatible_groups"]
        densities = {}
        if molecular_crystal is not None:
            densities = {
                key: 1.660539067 * mass * zprime * len(gemmi.SpaceGroup(key).operations()) / s["volume_A3"]
                for key in groups
            }
            groups = [key for key in groups if lo <= densities[key] <= hi]
        items.append(
            dict(
                s,
                recall_merit=score,
                density_g_cm3=densities,
                selected_groups=groups,
                admissible=bool(groups),
            )
        )
    # Near-identical merit values caused by axis permutations remain ties.
    # Metric assignments and coordinates use the representative setting.
    for key, stat in (
        ("rank_f1", "merit"),
        ("rank_recall", "recall_merit"),
        ("rank_selected", "recall_merit"),
    ):
        if key == "rank_selected":
            for s in items:
                s[key] = None
        seq = sorted(
            (s for s in items if key != "rank_selected" or s["admissible"]), key=lambda s: -round(s[stat], 8)
        )
        prev = None
        for j, s in enumerate(seq, 1):
            val = round(s[stat], 8)
            if val != prev:
                rank = j
                prev = val
            s[key] = rank
    items.sort(key=lambda s: (not s["admissible"], s["rank_recall"], s["rms_deg"], s["space_group"]))
    return dict(
        search,
        solutions=items,
        molecular_crystal=molecular_crystal,
        recall_beta=recall_beta,
        admissible_solutions=sum(s["admissible"] for s in items),
    )


def screen_space_groups(
    angles,
    wavelength,
    *,
    systems=None,
    space_groups=None,
    backend="cpu",
    top_per_class=3,
    recall_beta=3.0,
    molecular_crystal=None,
    **settings,
):
    """Rank compatible powder metrics and extinction classes before phasing.

    Use reference settings for a whole crystal system or pass conventional
    settings explicitly. Equivalent extinction patterns remain tied. Any
    peaks past max_peaks are withheld from both the search and the ordering.
    """
    if (systems is None) == (space_groups is None):
        raise ValueError("specify either systems or space_groups")
    if systems is not None:
        if not systems or set(systems) - set(_SYSTEMS):
            raise ValueError(f"choose at least one system from {_SYSTEMS}")
        groups = [
            g
            for g in gemmi.spacegroup_table()
            if g.is_reference_setting() and g.crystal_system_str() in systems
        ]
    else:
        if not space_groups:
            raise ValueError("empty space group list")
        groups = [gemmi.SpaceGroup(name) for name in dict.fromkeys(space_groups)]
    angles = np.asarray(angles, float)
    n = min(len(angles), settings.get("max_peaks", 28))
    if n < 3 or angles.ndim != 1 or np.any(np.diff(angles) <= 0):
        raise ValueError("provide ordered observed angles")
    if not (0 < wavelength < np.inf and np.isfinite(angles).all() and angles[0] > 0 and angles[-1] < 180):
        raise ValueError("invalid wavelength or peak centers")
    hmax = max(
        5,
        ceil(
            2 * np.sin(np.deg2rad(angles[n - 1] * 0.5)) * settings.get("lengths", (3.0, 26.0))[1] / wavelength
        ),
        ceil(np.sqrt(settings.get("max_norm", 5))),
    )
    if hmax > 32:
        raise ValueError("reduce max_peaks or maximum cell edge")
    classes = {}
    for g in groups:
        rows, _, norm = _rows(g, hmax)
        system = g.crystal_system_str()
        kind = "hexagonal" if system == "trigonal" else system
        classes.setdefault((kind, rows.tobytes(), norm.tobytes()), []).append(g)
    full = list(classes.values())
    results = []
    failures = []
    total = 0
    tol = settings.get("tolerance", 0.007)
    top = settings.pop("top", top_per_class)
    for tied in full:
        g = tied[0]
        labels = [s.xhm() for s in tied]
        fields = dict(
            space_group=g.xhm(),
            compatible_groups=labels,
            group_numbers=[s.number for s in tied],
            system=g.crystal_system_str(),
        )
        try:
            block = index_peaks(angles, wavelength, g.xhm(), backend=backend, top=top, **settings)
        except ValueError as exc:
            if str(exc) != "change low-index bound or seed count":
                raise
            failures.append(dict(**fields, reason=str(exc)))
            continue
        total += block["hypotheses"]
        if not block["solutions"]:
            failures.append(dict(**fields, reason="no admissible cell"))
        for j, s in enumerate(block["solutions"]):
            item = dict(**fields, **s, class_rank=j + 1)
            if n < len(angles):
                item["additional_peaks"] = _extension(g, s["cell"], angles[n:], tol, wavelength)
            results.append(item)
    results.sort(
        key=lambda r: (-round(r["merit"], 8), round(r["rms_deg"], 8), sum(r["cell"][:3]), r["space_group"])
    )
    search = dict(
        backend=backend,
        space_groups=len(groups),
        extinction_classes=len(full),
        wavelength_A=wavelength,
        observed_deg=angles[:n].tolist(),
        held_out_deg=angles[n:].tolist(),
        hypotheses=total,
        tolerance_deg=tol,
        solutions=results,
        failed_classes=failures,
    )
    return rank_space_groups(search, recall_beta=recall_beta, molecular_crystal=molecular_crystal)
