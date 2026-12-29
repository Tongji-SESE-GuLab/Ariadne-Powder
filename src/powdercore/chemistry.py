"""Periodic coordination, connected molecular images, and optional geometric riding hydrogens."""

from __future__ import annotations
from dataclasses import replace
from itertools import product

import numpy as np
from .crystal import Site, Variable
from .fit import Bond


def neighbors(c, xyz, cutoff):
    """All distinct crystallographic images near a fractional point, including its own orbit."""
    if not (0 < cutoff < np.inf):
        raise ValueError("invalid search radius")
    p = np.asarray(xyz, float)
    orth = np.array(c.unit.orth.mat)
    idx = c.orbit[:, 0].astype(int)
    R = c.orbit[:, 1:10].reshape(-1, 3, 3)
    tr = c.orbit[:, 10:13]
    rest = np.einsum("ijk,ik->ij", R, c.atoms[idx, :3]) + tr
    limit = cutoff * np.sqrt(np.diag(c.metric))
    lo = np.ceil(p - rest - limit).astype(int)
    hi = np.floor(p - rest + limit).astype(int)
    codes = list(c.sg.operations())
    found = []
    for j in np.flatnonzero((lo <= hi).all(axis=1)):
        op = next(
            k
            for k, a in enumerate(c.operations)
            if np.array_equal(a[:, :3], R[j]) and np.array_equal(a[:, 3], tr[j])
        )
        for t in product(*(range(a, b + 1) for a, b in zip(lo[j], hi[j]))):
            x = rest[j] + t
            d = float(np.linalg.norm(orth @ (x - p)))
            if 1.0e-7 < d <= cutoff:
                atom = c.sites[idx[j]]
                found.append(
                    dict(
                        label=atom.label,
                        element=atom.element,
                        operation=codes[op].triplet(),
                        image=list(t),
                        xyz=x.tolist(),
                        distance_A=d,
                    )
                )
    return sorted(found, key=lambda v: v["distance_A"])


def coordination(c, cutoffs):
    """Explicit element-pair cutoffs given as e.g. {'Si-O': 1.9, 'Na-O': 3.1}."""
    out = []
    for atom in c.sites:
        limits = {
            key.split("-")[1]: value for key, value in cutoffs.items() if key.startswith(atom.element + "-")
        }
        if not limits:
            continue
        contacts = [
            a
            for a in neighbors(c, atom.xyz, max(limits.values()))
            if a["distance_A"] <= limits.get(a["element"], 0)
        ]
        out.append(dict(site=atom.label, coordination_number=len(contacts), contacts=contacts))
    return out


def unwrap_molecule(crystal, cutoffs):
    """Trace one connected molecule across symmetry operators and cell translations."""
    first = crystal.sites[0]
    positions = {first.label: first.xyz}
    edges = set()
    todo = [first.label]
    while todo:
        key = todo.pop()
        atom = crystal.sites[crystal.labels[key]]
        for other in neighbors(crystal, positions[key], max(cutoffs.values())):
            a, b = atom.element, other["element"]
            if other["distance_A"] > cutoffs.get(a + "-" + b, cutoffs.get(b + "-" + a, 0)):
                continue
            target = other["label"]
            if target in positions and not np.allclose(
                positions[target], other["xyz"], atol=1.0e-7, rtol=0.0
            ):
                raise ValueError("network, multiple ASUs, or cutoff too large for a finite molecule")
            if target not in positions:
                positions[target] = tuple(other["xyz"])
                todo.append(target)
            edges.add(tuple(sorted((crystal.labels[key], crystal.labels[target]))))
    if len(positions) != len(crystal.sites):
        raise ValueError("selected peaks do not form a connected molecular graph")
    if any(a.uij for a in crystal.sites):
        raise ValueError("use isotropic sites to reassign independent symmetry images")
    connected = replace(crystal, sites=tuple(replace(a, xyz=positions[a.label]) for a in crystal.sites))
    return connected, sorted(edges)


def coordinate_variables(c, *, bound=0.08, group_u=True, riding=None):
    """Coordinate shifts with an explicit polar-origin gauge and tied riding atoms."""
    riding = riding or {}
    variables = []
    rotations = c.operations[:, :, :3]
    fixed = np.all(np.abs(rotations - np.eye(3)) < 1.0e-12, axis=(0, 1))
    for i, s in enumerate(c.sites):
        if s.label in riding:
            continue
        for m, axis in enumerate("xyz"):
            if i == 0 and fixed[m]:
                continue
            ties = {label + "." + axis: 1.0 for label, root in riding.items() if root == s.label}
            variables.append(Variable(s.label + "." + axis, s.xyz[m] - bound, s.xyz[m] + bound, ties))
    if group_u:
        for e in c.composition:
            sites = [s for s in c.sites if s.element == e and s.label not in riding]
            if not sites:
                continue
            ties = {s.label + ".Uiso": 1.0 for s in sites[1:]}
            ties.update(
                {label + ".Uiso": 1.5 for label, root in riding.items() if root in {s.label for s in sites}}
            )
            variables.append(Variable(sites[0].label + ".Uiso", 0.0001, 0.12, ties))
    return variables


def _unit(v):
    l = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(l < 1.0e-9):
        raise ValueError("degenerate atom arrangement")
    return v / l


def sugar_hydrogens(c, edges, *, water=None):
    """Calculated C-H positions and contact-selected O-H rotamers on a saturated sugar.
    Water oxygen may be excluded by index. No hydrogen position is fitted independently.
    """
    if any(s.element not in ("O", "C") or s.uij for s in c.sites):
        raise ValueError("need isotropic C/O sites of one complete sugar molecule")
    neighbors_by_index = [[] for _ in c.sites]
    for i, j in edges:
        neighbors_by_index[i].append(j)
        neighbors_by_index[j].append(i)
    orth = np.array(c.unit.orth.mat)
    inv = np.array(c.unit.frac.mat)
    cart = c.atoms[:, :3] @ orth.T
    atoms = list(c.sites)
    riding = {}
    choices = []

    def add(i, point):
        atom = c.sites[i]
        label = f"H{len(riding) + 1}"
        atoms.append(Site(label, "H", tuple(inv @ point), uiso=1.5 * atom.uiso))
        riding[label] = atom.label

    for i, atom in enumerate(c.sites):
        if i == water:
            continue
        group = neighbors_by_index[i]
        v = _unit(cart[group] - cart[i])
        if atom.element == "C":
            if len(group) == 3:
                add(i, cart[i] - 0.98 * _unit(v.sum(0)))
            elif len(group) == 2:
                mid = -_unit(v.sum(0)) / np.sqrt(3.0)
                side = _unit(np.cross(*v)) * np.sqrt(2.0 / 3.0)
                for direction in (mid + side, mid - side):
                    add(i, cart[i] + 0.97 * direction)
            elif len(group) != 4:
                raise ValueError(f"{atom.label} does not have sugar carbon geometry")
        elif len(group) == 1:
            # Search the O-H cone. Use an oxygen acceptor at an admissible
            # distance and angle where possible, with heavy-atom clash penalties.
            other = neighbors(c, atom.xyz, 4.0)
            loc = np.asarray([z["xyz"] for z in other]) @ orth.T
            a = v[0]
            b = _unit(np.cross(a, np.eye(3)[np.argmin(abs(a))]))
            d = np.cross(a, b)
            theta = np.arange(72)[:, None] * (2 * np.pi / 72.0)
            unit = -a / 3.0 + np.sqrt(8.0 / 9.0) * (np.cos(theta) * b + np.sin(theta) * d)
            points = cart[i] + 0.84 * unit
            dist = np.linalg.norm(points[:, None] - loc, axis=-1)
            oxy = np.asarray([x["element"] == "O" for x in other])
            minsep = np.where(oxy, 1.55, 1.85)
            penalty = (np.maximum(0.0, minsep - dist) ** 2).sum(1) * 100.0
            if np.any(oxy):
                cos = np.einsum("nij,nj->ni", _unit(loc[oxy] - points[:, None]), unit)
                bonus = np.max(
                    np.exp(-(((dist[:, oxy] - 1.85) / 0.55) ** 2)) * np.maximum(cos, 0.0) ** 4, axis=1
                )
                penalty -= bonus
            choices.append((i, points, penalty))
        elif len(group) != 2:
            raise ValueError("oxygen must be a hydroxyl or ether, or marked as water")
    for i, points, penalty in sorted(choices, key=lambda a: a[-1].min()):
        partial = replace(c, sites=tuple(atoms))
        near = neighbors(partial, c.sites[i].xyz, 3.5)
        hp = np.array([v["xyz"] for v in near if v["element"] == "H"])
        if len(hp):
            sep = np.linalg.norm(points[:, None] - hp @ orth.T, axis=-1)
            penalty = penalty + np.sum(np.maximum(0.0, 1.75 - sep) ** 2, axis=1) * 100.0
        add(i, points[np.argmin(penalty)])
    return replace(c, sites=tuple(atoms)), riding


def molecular_restraints(c, edges, *, sigma=0.003, angle_sigma=0.008, sugar=False):
    """Distance and 1-3 restraints, with lengths taken from a template or idealized sp3 targets."""
    from itertools import combinations

    graph = [[] for _ in c.sites]
    orth = np.array(c.unit.orth.mat)
    pos = c.atoms[:, :3] @ orth.T
    bond_lengths = {}
    rows = []
    for i, j in edges:
        ai, aj = c.sites[i], c.sites[j]
        dist = float(np.linalg.norm(pos[i] - pos[j]))
        if sugar:
            dist = 1.525 if ai.element == aj.element == "C" else 1.43
        graph[i].append(j)
        graph[j].append(i)
        bond_lengths[i, j] = bond_lengths[j, i] = dist
        rows.append(Bond(ai.label, aj.label, dist, sigma, max_error=0.075))
    seen = set()
    for o, group in enumerate(graph):
        for i, j in combinations(group, 2):
            key = tuple(sorted((i, j)))
            if key in seen or key in bond_lengths:
                continue
            seen.add(key)
            d = float(np.linalg.norm(pos[i] - pos[j]))
            if sugar:
                x, y = bond_lengths[o, i], bond_lengths[o, j]
                angle = 112.0 if c.sites[o].element == "O" else 109.47
                d = float(np.sqrt(x * x + y * y - 2 * x * y * np.cos(np.deg2rad(angle))))
            rows.append(Bond(c.sites[i].label, c.sites[j].label, d, angle_sigma, max_error=0.20))
    return rows


def select_hand(crystal, edges, smiles, *, atoms=None):
    """Use a known molecular stereochemistry to select an inversion mate."""
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise RuntimeError("install powdercore[stereo] for the SMILES cross-check") from exc
    n = len(crystal.sites) if atoms is None else atoms
    target = Chem.MolFromSmiles(smiles)
    if target is None or target.GetNumAtoms() != n:
        raise ValueError("reference should describe one heavy-atom molecule")
    expected = Chem.MolToSmiles(target, isomericSmiles=True)
    mol = Chem.RWMol()
    for site in crystal.sites[:n]:
        mol.AddAtom(Chem.Atom(site.element))
    for i, j in edges:
        mol.AddBond(int(i), int(j), Chem.BondType.SINGLE)
    mol = mol.GetMol()
    Chem.SanitizeMol(mol)
    pos = crystal.atoms[:n, :3] @ np.array(crystal.unit.orth.mat).T
    for sign in (1, -1):
        conf = Chem.Conformer(n)
        for i, point in enumerate(sign * pos):
            conf.SetAtomPosition(i, point)
        conf.Set3D(True)
        mol.RemoveAllConformers()
        mol.AddConformer(conf)
        Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
        result = Chem.MolToSmiles(mol, isomericSmiles=True)
        if result == expected:
            if sign < 0:
                # An origin inversion must map the specified space group to itself.
                if any(
                    np.max(abs(2.0 * a[:, 3] - np.rint(2.0 * a[:, 3]))) > 1e-10 for a in crystal.operations
                ):
                    raise ValueError("inversion needs a transformed space group or origin")
                crystal = replace(
                    crystal, sites=tuple(replace(s, xyz=tuple(-np.asarray(s.xyz))) for s in crystal.sites)
                )
            return crystal, dict(inverted=sign < 0, canonical_isomeric_smiles=expected, match=True)
    raise ValueError("neither hand matches the supplied molecular stereochemistry")


def molecular_hydrogens(c, smiles, edges):
    """Riding hydrogen coordinates at the specified tautomer and connectivity.

    MMFF94 relaxes only H coordinates with all heavy atoms fixed. X-ray
    C-H and N-H bond lengths are then normalized to conventional values.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise RuntimeError("install powdercore[stereo] for geometric hydrogen placement") from exc
    m = Chem.MolFromSmiles(smiles)
    if not m or [a.GetSymbol() for a in m.GetAtoms()] != [s.element for s in c.sites]:
        raise ValueError("non-matching SMILES")
    if set(tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in m.GetBonds()) != set(edges):
        raise ValueError("wrong molecular topology")
    conf = Chem.Conformer(m.GetNumAtoms())
    for i, point in enumerate(c.atoms[:, :3] @ np.array(c.unit.orth.mat).T):
        conf.SetAtomPosition(i, point)
    conf.Set3D(True)
    m.AddConformer(conf)
    m = Chem.AddHs(m, addCoords=True)
    props = AllChem.MMFFGetMoleculeProperties(m)
    if props is None:
        raise ValueError("MMFF94 parameters unavailable")
    ff = AllChem.MMFFGetMoleculeForceField(m, props)
    for i in range(len(c.sites)):
        ff.AddFixedPoint(i)
    ff.Initialize()
    if ff.Minimize(maxIts=500):
        raise ValueError("hydrogen geometry optimization failed")
    pos = m.GetConformer().GetPositions()
    atoms = list(c.sites)
    riding = {}
    for i in range(len(c.sites), len(pos)):
        parent = m.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx()
        s = c.sites[parent]
        if s.element not in ("N", "C", "O"):
            raise ValueError("provide a riding model for this hydrogen parent")
        length = (
            0.82
            if s.element == "O"
            else 0.86
            if s.element == "N"
            else (0.93 if m.GetAtomWithIdx(parent).GetIsAromatic() else 0.97)
        )
        pt = pos[parent] + length * (pos[i] - pos[parent]) / np.linalg.norm(pos[i] - pos[parent])
        name = "H" + str(i + 1)
        riding[name] = s.label
        atoms.append(Site(name, "H", tuple(np.array(c.unit.frac.mat) @ pt), uiso=1.5 * s.uiso))
    return replace(c, sites=tuple(atoms)), riding
