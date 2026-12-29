"""Build a flexible fragment outwards from a distinctive electron-density maximum."""

from itertools import permutations
import numpy as np
from scipy.stats import qmc
from scipy.spatial.transform import Rotation

from . import _native
from .crystal import Crystal, Site
from .chemistry import neighbors
from .scattering import array_module, host


def _orientations(fragment, info, anchor, samples, rotation_deg, seed, tolerance):
    """Match the two bond vectors at a heavy center, trying either assignment."""
    xyz, axes, mask = fragment.arrays
    a = anchor - 1
    if not 0 <= a < fragment.n or fragment.solvent or "H" in fragment.elements:
        raise ValueError("use a 1-based anchor in one heavy-atom fragment")
    arms = np.flatnonzero(fragment.connect[a])
    if len(arms) != 2:
        raise ValueError("use a two-connected anchor")
    if any(m[a] or any(m[i] and i != j - 1 for i in arms) for m, (_, j) in zip(mask, fragment.torsions)):
        raise ValueError("orient both branches away from the anchor")
    p = info["peaks"]
    if len(p) < 3:
        raise ValueError("not enough density peaks")
    center = np.asarray(p[0]["xyz"])
    c = Crystal(
        tuple(info["cell"]),
        info["space_group"],
        tuple(Site(str(i), "C", tuple(peak["xyz"])) for i, peak in enumerate(p)),
    )
    orth = np.array(c.unit.orth.mat)
    inv = np.array(c.unit.frac.mat)
    u = xyz[arms] - xyz[a]
    if np.linalg.matrix_rank(u) < 2:
        raise ValueError("the two selected bond directions are collinear")
    lengths = np.linalg.norm(u, axis=1)
    close = neighbors(c, center, float(max(lengths) + tolerance))
    jitter = qmc.Sobol(3, scramble=True, seed=seed).random_base2((samples - 1).bit_length())[:samples]
    jitter[0] = 0.5
    delta = Rotation.from_rotvec(np.deg2rad(rotation_deg) * (2 * jitter - 1))
    inputs = []
    matches = []
    for pair in permutations(close, 2):
        if any(abs(v["distance_A"] - length) > tolerance for v, length in zip(pair, lengths)):
            continue
        other = np.array([v["xyz"] for v in pair])
        target = (other - center) @ orth.T
        if np.linalg.matrix_rank(target) < 2:
            continue
        rotation, cost = Rotation.align_vectors(target, u)
        if cost > 1.5 * tolerance:
            continue
        orient = delta * rotation
        poses = np.zeros((samples, fragment.width))
        poses[:, :3] = center - orient.apply(xyz[a]) @ inv.T
        poses[:, 3:6] = orient.as_euler("ZYZ")
        inputs.append(poses)
        matches.append(dict(bond_vectors_error_A=float(cost), neighbors=list(pair)))
    if not inputs or len(inputs) > 64:
        raise ValueError("adjust the bond tolerance or choose a resolved density peak")
    return inputs, matches, inv, orth


def density_beam(
    fragment,
    info,
    volume,
    *,
    anchor,
    beam=128,
    angles=24,
    samples=32,
    seed=709,
    rotation_deg=5.0,
    bond_tolerance=0.34,
    min_nonbonded=2.4,
    backend="cpu",
):
    """Sequential torsion scan, retaining a diverse beam by periodic map score.

    Each torsion fixes a new subset of heavy atoms. Only fixed atoms contribute
    to the partial score. Clashes exclude bonded atoms and 1-3 neighbors.
    Rietveld profile optimization and periodic packing checks follow this step.
    """
    xp = array_module(backend)
    n = fragment.n
    nt = len(fragment.torsions)
    if not (
        2 <= n <= 256
        and 1 <= nt <= 128
        and 1 <= beam <= 4096
        and 4 <= angles <= 180
        and 1 <= samples <= beam
        and 0 <= rotation_deg <= 90
        and 0 < bond_tolerance <= 1
        and 0 <= min_nonbonded < 10
    ):
        raise ValueError("invalid density screen")
    volume = np.ascontiguousarray(volume, dtype=float)
    if volume.ndim != 3 or not 0 < volume.size <= 30000000 or not np.isfinite(volume).all():
        raise ValueError("expected a finite 3-D unit-cell density grid")
    inputs, matches, inv, orth = _orientations(
        fragment, info, anchor, samples, rotation_deg, seed, bond_tolerance
    )
    graph = fragment.connect.astype(int)
    ii, jj = np.nonzero(np.triu((graph + graph @ graph) == 0, 1))
    affected = fragment.arrays[2].copy()
    # Every axis goes through its second atom. This atom already has a
    # determined position even before assigning that torsion.
    for i, (_, j) in enumerate(fragment.torsions):
        affected[i, j - 1] = 0
    meta = []
    common = tuple(xp.asarray(q) for q in (*fragment.arrays, inv, orth))
    density = xp.asarray(volume)
    h2d = sum(q.nbytes for q in common) + density.nbytes + sum(q.nbytes for q in inputs)
    for t in reversed(range(nt)):
        fixed = ~np.any(affected[:t], axis=0)
        sel = fixed[ii] & fixed[jj]
        rows = np.column_stack((ii[sel], jj[sel])).astype(np.int32)
        meta.append((t, xp.asarray(fixed, dtype=xp.int32), xp.asarray(rows)))
        h2d += fixed.size * 4 + rows.nbytes
    if xp is not np:
        from .cuda import _kernel, _ints

        kernel = _kernel(xp.cuda.Device().id, "dock_scores")
    step = xp.arange(angles, dtype=xp.float64) * (2 * np.pi / angles)
    result = []
    candidates = 0
    for data, record in zip(inputs, matches):
        poses = xp.asarray(data)
        for t, active, pairs in meta:
            poses = xp.repeat(poses, angles, axis=0)
            poses[:, 6 + t] = xp.tile(step, len(poses) // angles)
            candidates += len(poses)
            args = (*common, poses, density, active, pairs)
            if xp is np:
                score = _native.dock_scores(*args, float(min_nonbonded**2))
            else:
                score = xp.empty(len(poses))
                kernel(
                    (len(poses),),
                    (32,),
                    (*args, score, float(min_nonbonded**2), *_ints(n, nt, len(pairs), *volume.shape)),
                    shared_mem=24 * n,
                )
            order = xp.argsort(-score, kind="stable")
            # Skip equivalent scores to retain alternative branch orientations.
            # Prefix sums and fixed-size gather avoid a device sync per step.
            keys = xp.rint(1000 * score[order])
            flags = xp.empty(len(order), dtype=xp.int32)
            flags[0] = 1
            flags[1:] = keys[1:] != keys[:-1]
            idx = xp.searchsorted(xp.cumsum(flags), xp.arange(1, beam + 1))
            idx = xp.where(idx < len(order), idx, xp.minimum(xp.arange(beam), len(order) - 1))
            poses = poses[order[idx]]
        result.append(poses)
        record["peak_score"] = score[order[0]]
    values = xp.vstack(result)
    best = host(xp.stack([record["peak_score"] for record in matches]))
    for record, z in zip(matches, best):
        record["peak_score"] = float(z)
    log = dict(
        anchor=anchor,
        anchor_element=fragment.elements[anchor - 1],
        map_points=int(volume.size),
        anchor_peak=info["peaks"][0],
        orientations=matches,
        beam=beam,
        angles=angles,
        scored=candidates,
        retained=len(values),
        min_nonbonded_A=min_nonbonded,
    )
    if xp is not np:
        log["screen_payload"] = dict(h2d_bytes=h2d, d2h_bytes=values.nbytes + best.nbytes)
    return host(values), log
