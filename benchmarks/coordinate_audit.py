"""Post-solution crystal comparisons, using only the final CIFs and independent references.

A signed permutation and an origin map the reference setting onto the observed
cell. The comparison is between complete non-hydrogen orbits. No least-squares
rotation of molecules or coordinate refinement is performed.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path

import gemmi
import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from powdercore import Crystal, Site
from powdercore.jobs import dump

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
# The first record is the primary comparison. Secondary records are retained
# even when the corresponding temperature or setting is closer to the powder.
REFERENCES = {
    "aminoquinoline": ("2236168",),
    "lactose": ("2206486", "2300456"),
    "jadarite": ("2102838",),
    "sucrose": ("2300557", "2300264"),
    "sucrose-8714": ("2300557", "2300264"),
    "pbso4": ("cpd/PbSO4-Wyckoff.cif",),
    "y2o3": ("1513300",),
    "rutile": ("rutile.cif",),
    "rod": ("validation/rod.csv",),
    "cimetidine": ("validation/cimetidine.csv",),
}
DURHAM = {
    "rod": ("P n a 21", (6.12227, 7.47209, 33.00831, 90.0, 90.0, 90.0)),
    "cimetidine": ("P 1 21/a 1", (10.39534, 18.82114, 6.82562, 90.0, 106.43711, 90.0)),
}
SUGARS = {"sucrose", "sucrose-8714", "lactose"}


@lru_cache(None)
def reference(key):
    path = EX / ("validation/cod/" + key + ".cif" if key.isdigit() else key)
    metadata = dict(path=path.relative_to(ROOT).as_posix(), identifier="COD " + key if key.isdigit() else key)
    if path.suffix == ".csv":
        group, cell = DURHAM[path.stem]
        with path.open() as f:
            sites = tuple(
                Site(t["label"], t["element"], tuple(float(t[k]) for k in "xyz")) for t in csv.DictReader(f)
            )
        return Crystal(cell, group, sites), metadata
    b = gemmi.cif.read(str(path)).sole_block()
    if key.isdigit() and b.name != key:
        raise ValueError("COD record mismatch")
    # Some legacy CIFs, including Baur's rutile, quote the international number.
    for tag in ("_symmetry_Int_Tables_number", "_space_group_IT_number"):
        value = b.find_value(tag)
        if value and gemmi.cif.as_string(value).isdigit():
            b.set_pair(tag, gemmi.cif.as_string(value))
    st = gemmi.make_small_structure_from_block(b)
    if st.spacegroup is None or st.check_spacegroup():
        raise ValueError(f"invalid reference setting: {key}")
    for k, field in (("doi", "_journal_paper_doi"), ("temperature_K", "_cell_measurement_temperature")):
        val = b.find_value(field)
        if val:
            metadata[k] = gemmi.cif.as_number(val) if field.startswith("_cell") else gemmi.cif.as_string(val)
    # Ion labels in the yttria reference specify elemental identity only for
    # this coordinate comparison. Neither ADPs nor form factors enter the cost.
    sites = tuple(Site(t.label, t.element.name, tuple(t.fract), t.occ) for t in st.sites)
    c = Crystal(tuple(st.cell.parameters), st.spacegroup.xhm(), sites)
    check = st.get_all_unit_cell_sites()
    x, idx = c.expanded()
    if len(x) != len(check) or not all(abs(t.occ - 1) < 1e-8 for t in st.sites):
        raise ValueError("ambiguous reference multiplicity or occupancy")
    # Independently enumerate these orbits using Gemmi's small-structure API.
    other = np.array([tuple(t.fract) for t in check])
    d = x[:, None, :] - other
    dist = np.linalg.norm((d - np.rint(d)) @ np.array(c.unit.orth.mat).T, axis=2)
    labels = np.array([c.sites[i].label for i in idx])
    dist[labels[:, None] != [t.label for t in check]] = np.inf
    ii, jj = linear_sum_assignment(dist)
    metadata["orbit_check_max_A"] = float(dist[ii, jj].max())
    if dist[ii, jj].max() > 1e-7:
        raise ArithmeticError(f"reference orbit mismatch in {path}")
    return c, metadata


def non_hydrogen(c):
    xyz, idx = c.expanded()
    mask = np.array([c.sites[j].element != "H" for j in idx])
    keys = [c.sites[j] for j in idx[mask]]
    return xyz[mask], np.array([k.element for k in keys]), np.array([k.label for k in keys])


def operators(group):
    ops = list(group.operations())
    return np.array([op.rot for op in ops], int) // gemmi.Op.DEN, np.array([op.tran for op in ops], int)


@lru_cache(None)
def settings(target, source):
    """Admissible reindexings for the conventional cells in the reference cases."""
    a, b = gemmi.SpaceGroup(target), gemmi.SpaceGroup(source)
    if a.number != b.number or a.number not in {4, 14, 19, 33, 62, 136, 206}:
        raise ValueError("unexpected pair of space groups")
    R, t = operators(a)
    U, v = operators(b)
    eye = np.eye(3, dtype=int)
    den = gemmi.Op.DEN
    free = np.flatnonzero(np.all(R == eye, axis=(0, 1)))
    if len(free) > 1:
        raise ValueError("unsupported continuous origin")
    polar = int(free[0]) if len(free) else None
    # Test all translations of the quarter lattice modulo the space group.
    # Screw axes may move by a quarter-period under permutations (P212121).
    possible = np.array(list(product(*[(0,) if j == polar else range(0, den, den // 4) for j in range(3)])))
    lookup = {}
    for r, tr in zip(R, t):
        lookup.setdefault(r.tobytes(), []).append(tr % den)
    allowed = []
    for perm in permutations(range(3)):
        for sign in product((1, -1), repeat=3):
            M = eye[list(perm)] * np.array(sign)[:, None]
            choices = possible
            # Conjugate the full affine group. A candidate origin o must give
            # (M U M^-1, M v + (I-M U M^-1) o) in the target space group.
            for r, tr in zip(M @ U @ M.T, v @ M.T):
                translations = lookup.get(r.tobytes())
                if translations is None:
                    choices = ()
                    break
                trial = (tr + choices @ (eye - r).T) % den
                ok = np.any(np.all(trial[:, None, :] == translations, axis=2), axis=1)
                choices = choices[ok]
                if len(choices) == 0:
                    break
            for origin in choices:
                allowed.append((M, origin / den, int(round(np.linalg.det(M)))))
    if not allowed:
        raise ValueError("no symmetry-compatible origin or axis transformation")
    return polar, allowed


def basis(c):
    return np.asarray(c.unit.orth.mat)


def components(A):
    lengths = np.linalg.norm(A, axis=0)
    normal = A / lengths
    i, j = [1, 2, 0], [2, 0, 1]
    angles = np.degrees(np.arccos(np.clip((normal.T @ normal)[i, j], -1, 1)))
    return np.r_[lengths, angles]


def metric_cost(delta, A):
    """Nearest-image distances in orthogonal and unique-b monoclinic cells."""
    d = delta - np.rint(delta)
    q = A.T @ A
    if abs(q[0, 1]) + abs(q[1, 2]) > 1.0e-8:
        raise ValueError("requires b perpendicular to a and c")
    cost = np.einsum("...i,i->...", d * d, np.diag(q))
    if abs(q[0, 2]) > 1.0e-8:
        # Bound the necessary integer offsets by the reciprocal row norms and
        # the largest rounded-image length in the oblique a-c plane.
        g = q[np.ix_([0, 2], [0, 2])]
        radius = 0.5 * np.sqrt(g.trace() + 2 * abs(g[0, 1]))
        n = np.floor(0.5 + radius * np.sqrt(np.diag(np.linalg.inv(g))) + 1.0e-10).astype(int)
        ac = np.full(d.shape[:-1], np.inf)
        for i, j in product(range(-n[0], n[0] + 1), range(-n[1], n[1] + 1)):
            x, z = d[..., 0] + i, d[..., 2] + j
            ac = np.minimum(ac, g[0, 0] * x * x + g[1, 1] * z * z + 2 * g[0, 1] * x * z)
        cost = ac + q[1, 1] * d[..., 1] ** 2
    return cost


def align(candidate, ref, *, chiral, label_map=None):
    """Minimize a one-to-one squared-distance assignment, including origin freedom."""
    from ase.geometry import find_mic

    x, kind, label = non_hydrogen(candidate)
    y, symbol, ref_label = non_hydrogen(ref)
    if sorted(kind) != sorted(symbol):
        raise ValueError("non-H unit-cell formula mismatch")
    A = basis(candidate)
    cell = np.asarray(candidate.cell)
    polar, settings_list = settings(candidate.group, ref.group)
    n = len(x)
    mismatch = kind[:, None] != symbol
    if label_map is not None:
        if set(label_map) != set(label) or set(label_map.values()) != set(ref_label):
            raise ValueError("incomplete molecular correspondence")
        mismatch |= np.array([label_map[s] for s in label])[:, None] != ref_label
    best = {}
    B = basis(ref)
    for M, origin, det in settings_list:
        converted = components(B @ M.T)
        if np.max(abs(converted[:3] / cell[:3] - 1)) > 0.025 or np.max(abs(converted[3:] - cell[3:])) > 1.0:
            continue
        transformed = y @ M.T + origin
        sep = x[:, None, :] - transformed
        if polar is not None:
            # For fixed image choices the derivative along an orthogonal free
            # axis vanishes at mean(x-y) + k/N. Its N residues cover all
            # assignments since any matching uses every point exactly once.
            if np.max(np.abs(np.delete((A.T @ A)[polar], polar))) > 1.0e-8:
                raise ValueError("coupled origin")
            delta = sep[:, :, polar].copy()
            sep[:, :, polar] = 0.0
            shifts = (x[:, polar].mean() - transformed[:, polar].mean() + np.arange(n) / n) % 1.0
        else:
            shifts = (0.0,)
        fixed = metric_cost(sep, A)
        fixed[mismatch] = np.inf
        for shift in shifts:
            if polar is None:
                costs = fixed
            else:
                u = delta - shift
                costs = fixed + (cell[polar] * (u - np.rint(u))) ** 2
            limit = best[det][0] if det in best else np.inf
            if costs.min(axis=1).sum() >= limit:
                continue
            ii, jj = linear_sum_assignment(costs)
            d2 = costs[ii, jj]
            if d2.sum() < limit:
                o = origin.copy()
                if polar is not None:
                    o[polar] = shift
                best[det] = (d2.sum(), M, o, jj, d2, converted)
    if not best or (chiral and 1 not in best):
        raise ValueError("no compatible cell")
    chosen = 1 if chiral else min(best, key=lambda k: (round(float(best[k][0]), 11), -k))
    _, M, o, jj, d2, converted = best[chosen]
    ref_in_solution = y[jj] @ M.T + o
    delta, dist = find_mic((ref_in_solution - x) @ A.T, cell=A.T, pbc=True)
    np.testing.assert_allclose(d2, dist**2, rtol=1.0e-9, atol=1.0e-10)
    # Represent every asymmetric site by its nearest mapped reference image.
    # The fit itself used all copies in the unit cell, including special sites.
    selected = {}
    assignments = []
    for i, r in enumerate(jj):
        s = str(label[i])
        t = str(ref_label[r])
        if s in selected:
            if selected[s]["reference"] != t or not np.isclose(
                selected[s]["distance_A"], dist[i], atol=1.0e-7
            ):
                raise ValueError(f"assignment splits the symmetry orbit {s}")
            selected[s]["multiplicity"] += 1
        else:
            selected[s] = dict(
                label=s, reference=t, element=str(kind[i]), multiplicity=1, distance_A=float(dist[i])
            )
        assignments.append(
            dict(
                label=s,
                reference=t,
                element=str(kind[i]),
                observed_fractional=x[i].tolist(),
                reference_fractional=y[r].tolist(),
                reference_minus_observed_A=delta[i].tolist(),
                distance_A=float(dist[i]),
            )
        )
    if len({r["reference"] for r in selected.values()}) != len(selected):
        raise ValueError("multiple orbits assigned to the same reference site")
    return dict(
        rms_A=float(np.sqrt(d2.mean())),
        max_A=float(dist.max()),
        sites=n,
        element_rms_A={str(k): float(np.sqrt(d2[kind == k].mean())) for k in np.unique(kind)},
        axis_matrix=M.tolist(),
        origin=o.tolist(),
        determinant=chosen,
        require_proper_transform=chiral,
        proper_rms_A=float(np.sqrt(best[1][0] / n)) if 1 in best else None,
        improper_rms_A=float(np.sqrt(best[-1][0] / n)) if -1 in best else None,
        reference_cell_A_deg=ref.cell,
        transformed_reference_cell_A_deg=converted.tolist(),
        solution_cell_A_deg=candidate.cell,
        relative_axis_change=(cell[:3] / converted[:3] - 1).tolist(),
        angle_change_deg=(cell[3:] - converted[3:]).tolist(),
        asymmetric_sites=list(selected.values()),
        assignments=assignments,
    )


def compare_sample(key, solution):
    c = Crystal.read(solution)
    results = []
    for idx, name in enumerate(REFERENCES[key]):
        ref, info = reference(name)
        record = align(c, ref, chiral=key in SUGARS)
        results.append(dict(primary=idx == 0, source=info, **record))
    return results


def known_transforms():
    """Exercise origin freedom, an odd axis permutation, wrapping and a mirror decoy."""
    tests = {}
    for name, key, M, origin in [
        ("P21_polar", "2206486", np.diag([-1, 1, -1]), [0.5, 0.371925, 0]),
        ("P212121_axes", "2236168", np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]]), [0.25] * 3),
        ("P21_inverted", "2300557", -np.eye(3), [0.5, 0.134636, 0.5]),
    ]:
        c = reference(key)[0]
        transformed = Crystal(
            tuple(components(basis(c) @ M.T)),
            c.group,
            tuple(replace(s, xyz=tuple((M @ s.xyz + origin) % 1)) for s in reversed(c.sites)),
        )
        stats = align(transformed, c, chiral=True)
        proper, inverse = stats["proper_rms_A"], stats["improper_rms_A"]
        if np.linalg.det(M) < 0:
            if not (inverse < 1e-9 and proper > 0.5 and stats["determinant"] == 1):
                raise ArithmeticError("mirror was accepted as a proper transformation")
        elif proper > 1e-9:
            raise ArithmeticError(f"failed to recover {name}")
        tests[name] = dict(proper_rms_A=proper, improper_rms_A=inverse)
    return tests


def compare_all(root):
    variants = {
        "macos-cpu": ("macos", ""),
        "workstation-cpu": ("workstation", "-cpu"),
        "workstation-cuda": ("workstation", "-cuda"),
    }
    output = {}
    rows = []
    for variant, (host, suffix) in variants.items():
        output[variant] = {}
        for key in REFERENCES:
            suite = (
                "repeat" + suffix + "/8714" if key == "sucrose-8714" else "structures" + suffix + "/" + key
            )
            solution = root / host / suite / "final/refined.cif"
            records = compare_sample(key, solution)
            output[variant][key] = records
            for row in records:
                source = row["source"]
                rows.append(
                    dict(
                        variant=variant,
                        sample=key,
                        reference=source["identifier"],
                        primary=row["primary"],
                        temperature_reference_K=source.get("temperature_K"),
                        non_H_sites=row["sites"],
                        rms_A=row["rms_A"],
                        max_A=row["max_A"],
                        determinant=row["determinant"],
                        proper_rms_A=row["proper_rms_A"],
                        improper_rms_A=row["improper_rms_A"],
                        max_cell_length_change_percent=100.0
                        * max(abs(v) for v in row["relative_axis_change"]),
                        max_angle_change_deg=max(abs(v) for v in row["angle_change_deg"]),
                        doi=source.get("doi"),
                    )
                )
    return output, rows


def write_all(root):
    tests = known_transforms()
    data, rows = compare_all(root)
    with (root / "coordinates.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(root / "coordinate_detail.json", data)
    dump(root / "coordinate_transforms.json", tests)
    return data, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "results")
    with threadpool_limits(1, user_api="blas"):
        data, table = write_all(p.parse_args().root)
        for k, v in data["macos-cpu"].items():
            for q in v:
                print(k, q["source"]["identifier"], q["sites"], q["rms_A"], q["max_A"], q["determinant"])
