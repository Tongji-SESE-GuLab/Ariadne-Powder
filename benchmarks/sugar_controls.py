"""External crystal controls for three measured sugars, after the searches have finished.

First compare fixed coordinates and common elemental displacements. Then register
only the intact sugar using its graph and measure where the lattice water falls.
All amplitudes and backgrounds are estimated separately on the same observations.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from powdercore import Crystal, FixedPlan, Instrument, Site
from powdercore.chemistry import neighbors, select_hand, unwrap_molecule
from powdercore.fit import weighted_rwp
from powdercore.jobs import columns, dump, observed
from artifacts import read_json as read
from coordinate_audit import EX, ROOT, REFERENCES, align, basis, reference


def molecule(c, smiles, hydrate):
    from rdkit import Chem

    heavy = replace(c, sites=tuple(s for s in c.sites if s.element != "H"))
    waters = [
        s
        for s in heavy.sites
        if s.element == "O" and not any(r["element"] == "C" for r in neighbors(heavy, s.xyz, 1.8))
    ]
    if len(waters) != int(hydrate):
        raise ValueError("unexpected number of water orbits")
    sugar = replace(heavy, sites=tuple(s for s in heavy.sites if s not in waters))
    sugar, edges = unwrap_molecule(sugar, {"C-O": 1.8, "C-C": 1.8})
    if len(edges) != 24 or len(sugar.sites) != 23:
        raise ValueError("incomplete disaccharide")
    _, stereo = select_hand(sugar, edges, smiles)
    if stereo["inverted"] or not stereo["match"]:
        raise ValueError("unexpected absolute configuration")
    # Find a unique atom correspondence from the graph alone, before consulting
    # the relative positions of two molecular crystals.
    raw = Chem.RWMol()
    for s in sugar.sites:
        raw.AddAtom(Chem.Atom(s.element))
    for i, j in edges:
        raw.AddBond(i, j, Chem.BondType.SINGLE)
    graph = raw.GetMol()
    Chem.SanitizeMol(graph)
    matches = graph.GetSubstructMatches(Chem.MolFromSmiles(smiles), uniquify=False)
    if len(matches) != 1:
        raise ValueError("ambiguous graph mapping")
    keys = [sugar.sites[i].label for i in matches[0]]
    meta = dict(heavy_bonds=len(edges), stereo=stereo, labels_in_smiles_order=keys)
    water = waters[0] if waters else None
    if water:
        contacts = [p for p in neighbors(heavy, water.xyz, 3.5) if p["element"] == "O"]
        if not contacts:
            raise ValueError("missing water contacts")
        meta["water"] = dict(label=water.label, nearest_O_A=contacts[0]["distance_A"], contacts=contacts)
    return sugar, water, meta


def convert(site, transform, us):
    x = np.asarray(transform["axis_matrix"]) @ site.xyz + transform["origin"]
    return Site(site.label, site.element, tuple(x), site.occ, us[site.element])


def prediction(pattern, model, inst, terms):
    plan = FixedPlan.build(pattern, model, inst, terms=terms, backend="cpu", compress=False)
    block = np.vstack([plan.profile(plan.start), plan.B]).T
    w = np.sqrt(pattern.weight)
    coef, _, rank, _ = np.linalg.lstsq(block * w[:, None], pattern.y * w, rcond=None)
    if coef[0] <= 0 or rank != 1 + terms:
        raise ArithmeticError("invalid linear profile fit")
    y = block @ coef
    score = weighted_rwp(pattern.y, y, pattern.weight)
    return y, dict(Rwp_percent=score, coefficients=coef.tolist())


def analyze(root, dest, key, records):
    from ase.geometry import find_mic

    short = key == "sucrose-8714"
    folder = root / "macos" / ("repeat/8714" if short else "structures/" + key)
    cfg = read(folder / "input.json")
    p = observed(cfg, EX / ("repeat" if short else "structure"))
    inst = Instrument(**read(folder / "pawley.json")["instrument"])
    final = folder / "final"
    own = Crystal.read(final / "refined.cif")
    t = np.loadtxt(final / "profile.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(t[:, [0, 1, 4]], np.c_[p.x, p.y, p.weight])
    us = {}
    for s in own.sites:
        if s.element != "H" and us.setdefault(s.element, s.uiso) != s.uiso:
            raise ValueError("expected common Uiso per non-H element")
    us["H"] = 1.5 * us["O"]
    ident = dict(axis_matrix=np.eye(3), origin=np.zeros(3))
    models = [("own", own, ident)]
    for role, source, transform in zip(("primary", "secondary"), REFERENCES[key], records, strict=True):
        crystal, info = reference(source)
        if info["identifier"] != transform["source"]["identifier"] or transform["determinant"] != 1:
            raise ValueError("wrong crystal reference")
        models.append((role, crystal, transform))
    curves = {}
    results = {}
    molecules = {}
    for role, c, rec in models:
        if c.composition != own.composition:
            raise ValueError("unmatched number of H atoms")
        sugar, water, meta = molecule(c, cfg["solution"]["sugar"]["smiles"], key == "lactose")
        molecules[role] = sugar, water
        entry = results[role] = dict(chemistry=meta)
        if role != "own":
            entry["source"] = rec["source"]
        for mode in ("non_H", "with_H"):
            sites = tuple(convert(s, rec, us) for s in c.sites if s.element != "H" or mode == "with_H")
            model = Crystal(own.cell, own.group, sites)
            curves[mode + "_" + role], entry[mode] = prediction(p, model, inst, cfg["terms"])
    molecule0, water0 = molecules["own"]
    own_labels = results["own"]["chemistry"]["labels_in_smiles_order"]
    if water0 is not None:
        curves["sugar_only"], results["own"]["sugar_only"] = prediction(p, molecule0, inst, cfg["terms"])
    for role in ("primary", "secondary"):
        entry = results[role]
        mol, water = molecules[role]
        graph_map = dict(zip(own_labels, entry["chemistry"]["labels_in_smiles_order"], strict=True))
        result = align(molecule0, mol, chiral=True, label_map=graph_map)
        entry["sugar_registration"] = {
            k: result[k] for k in ("rms_A", "max_A", "axis_matrix", "origin", "asymmetric_sites")
        }
        if water is None:
            continue
        # Estimate the origin on the graph-labelled sugar only. Look up the
        # nearest image of the reference water in this fixed frame, then swap
        # the oxygen without changing any non-water atom in the target.
        transported = convert(water, result, us)
        images = np.array([op.apply_to_xyz(list(transported.xyz)) for op in own.sg.operations()])
        d, dist = find_mic((images - water0.xyz) @ basis(own).T, cell=basis(own).T, pbc=True)
        j = int(np.argmin(dist))
        entry["water_displacement_A"] = float(dist[j])
        entry["water_vector_A"] = d[j].tolist()
        substitution = replace(water0, xyz=tuple(images[j]))
        swapped = replace(molecule0, sites=molecule0.sites + (substitution,))
        curves["swap_water_" + role], entry["swap_water"] = prediction(p, swapped, inst, cfg["terms"])
    if water0 is not None:
        ab = align(models[1][1], models[2][1], chiral=True)
        results["reference_pair"] = {k: ab[k] for k in ("rms_A", "max_A", "axis_matrix", "origin")}
    path = dest / (key + ".csv")
    columns(path, "two_theta_deg,observed,weight," + ",".join(curves), p.x, p.y, p.weight, *curves.values())
    # Recompute every residual on the actual written intensities and weights.
    x, y, w, *calc = np.loadtxt(path, skiprows=1, delimiter=",").T
    np.testing.assert_allclose(x, p.x, rtol=1e-13)
    for title, fitted in zip(curves, calc, strict=True):
        mode, role = ("sugar_only", "own") if title == "sugar_only" else title.rsplit("_", 1)
        np.testing.assert_allclose(weighted_rwp(y, fitted, w), results[role][mode]["Rwp_percent"], rtol=1e-12)
    return dict(
        points=len(p.x),
        fitted_full_Rwp_percent=read(final / "fit.json")["rwp_percent"],
        common_Uiso_A2=us,
        background_terms=cfg["terms"],
        curves=list(curves),
        **results,
    )


def write_controls(root, data):
    dest = root / "coordinate_controls"
    dest.mkdir(exist_ok=True)
    result = {k: analyze(root, dest, k, data["macos-cpu"][k]) for k in ("lactose", "sucrose", "sucrose-8714")}
    dump(dest / "summary.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "results")
    root = p.parse_args().root
    with threadpool_limits(limits=1, user_api="blas"):
        result = write_controls(root, read(root / "coordinate_detail.json"))
        for name, row in result.items():
            for r in ("own", "primary", "secondary"):
                u = row[r]
                print(
                    name,
                    r,
                    u["non_H"]["Rwp_percent"],
                    u["with_H"]["Rwp_percent"],
                    u.get("sugar_registration", {}).get("rms_A"),
                    u.get("water_displacement_A"),
                    u.get("swap_water", {}).get("Rwp_percent"),
                )
