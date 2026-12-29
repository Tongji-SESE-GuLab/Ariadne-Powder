"""Post-hoc coordinate checks. References are loaded only after a solution is written."""

from pathlib import Path
from itertools import product
import csv
import numpy as np
from scipy.optimize import linear_sum_assignment


def reference_match(crystal, reference):
    with Path(reference).open() as src:
        rows = list(csv.DictReader(src))
    return match_rows(crystal, rows)


def match_rows(crystal, rows):
    wanted = [row["element"] for row in rows]
    y = np.array([[row[k] for k in "xyz"] for row in rows], float)
    sites = [s for s in crystal.sites if s.element != "H"]
    elements = [s.element for s in sites]
    if sorted(elements) != sorted(wanted):
        raise ValueError("reference and solution have different heavy atom compositions")
    x = np.array([s.xyz for s in sites])
    mismatch = np.not_equal.outer(elements, wanted)
    orth = np.array(crystal.unit.orth.mat)
    ops = list(crystal.sg.operations())
    polar = np.all(abs(crystal.operations[:, :, :3] - np.eye(3)) < 1.0e-9, axis=(0, 1))
    # Test origin changes compatible with the supplied setting only. The
    # orientation of the polar c-axis in Pna21 can be reversed without
    # changing its unpolarized Friedel-merged profile.
    if crystal.sg.number not in (4, 14, 33):
        raise ValueError("reference matching is configured for #4, #14 and #33")
    best = None
    for op in ops:
        a = np.array(op.float_seitz())
        for sign in [1, -1] if crystal.sg.number == 33 else [1]:
            f = sign * (x @ a[:3, :3].T + a[:3, 3])
            for shift in product(*[(0.0,) if p else (0.0, 0.5) for p in polar]):
                origin = np.array(shift)
                if polar.any():
                    origin[polar] = y[:, polar].mean(0) - f[:, polar].mean(0)
                d = f[:, None] + origin - y
                # Fractional wrapping alone can fail for oblique cells.
                d -= np.rint(d)
                cost = np.full(d.shape[:2], np.inf)
                moves = (
                    [(0.0, 0.0, 0.0)] if np.allclose(crystal.cell[3:], 90) else product((-1, 0, 1), repeat=3)
                )
                for u in moves:
                    v = (d + u) @ orth.T
                    cost = np.minimum(cost, np.einsum("ijk,ijk->ij", v, v))
                cost[mismatch] = np.inf
                ii, jj = linear_sum_assignment(cost)
                dist = np.sqrt(cost[ii, jj])
                rms = float(np.sqrt(np.mean(dist**2)))
                if best is None or rms < best["rms_A"]:
                    best = dict(
                        rms_A=rms,
                        max_A=float(dist.max()),
                        operation=op.triplet(),
                        sign=sign,
                        origin=origin.tolist(),
                        sites=len(ii),
                        assignments=[
                            dict(label=sites[i].label, reference=rows[j]["label"], distance_A=float(dd))
                            for i, j, dd in zip(ii, jj, dist)
                        ],
                    )
    return best


def full_cell_match(candidate, reference):
    """Orthogonal cells only. Match all equivalent images under axis and origin changes."""
    from itertools import permutations

    if not (np.allclose(candidate.cell[3:], 90) and np.allclose(reference.cell[3:], 90)):
        raise ValueError("full-cell reference check requires orthogonal axes")
    if candidate.composition != reference.composition:
        raise ValueError("composition mismatch")
    xyz, i = candidate.expanded()
    ref, j = reference.expanded()
    symbols = np.array([candidate.sites[q].element for q in i])
    elements = np.array([reference.sites[q].element for q in j])
    mismatch = symbols[:, None] != elements
    best = None
    for perm in permutations(range(3)):
        axis = np.array(candidate.cell[:3])[list(perm)]
        if not np.allclose(axis, reference.cell[:3], rtol=0.01):
            continue
        for sign in product((-1.0, 1.0), repeat=3):
            for shift in product((0.0, 0.5), repeat=3):
                sep = (xyz[:, perm] * sign + shift)[:, None] - ref
                sep -= np.rint(sep)
                cost = np.linalg.norm(sep * np.asarray(reference.cell[:3]), axis=2)
                cost[mismatch] = np.inf
                ii, jj = linear_sum_assignment(cost)
                dist = cost[ii, jj]
                rms = float(np.sqrt(np.mean(dist**2)))
                if best is None or rms < best["rms_A"]:
                    by_element = {
                        str(e): float(np.sqrt(np.mean(dist[symbols[ii] == e] ** 2)))
                        for e in np.unique(symbols)
                    }
                    best = dict(
                        axes=list(perm),
                        sign=sign,
                        shift=shift,
                        sites=len(dist),
                        rms_A=rms,
                        element_rms_A=by_element,
                        max_A=float(dist.max()),
                    )
    if best is None:
        raise ValueError("no matching lattice permutation")
    return best
