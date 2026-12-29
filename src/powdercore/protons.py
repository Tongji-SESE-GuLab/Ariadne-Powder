"""Geometric hypotheses for O-bound H, with explicit crystallographic images."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np

from .chemistry import neighbors
from .crystal import Site
from .fit import FixedPlan


def _axis(vector):
    norm = np.linalg.norm(vector)
    if norm < 1.0e-8:
        raise ValueError("degenerate orientation axis")
    return vector / norm


def _vector(orth, center, contact):
    return _axis(orth @ (np.asarray(contact["xyz"]) - center))


def _orientation(c, center, oxygen, kind, angle):
    """Rigid H-O-H or M-O-H geometry projected toward distinct oxygen images."""
    orth = np.array(c.unit.orth.mat)
    acceptors = [x for x in oxygen if x["element"] == "O" and 2.52 <= x["distance_A"] <= 3.5]
    if kind == "water":
        for a, b in combinations(acceptors, 2):
            ea, eb = (_vector(orth, center, z) for z in (a, b))
            if abs(np.rad2deg(np.arccos(np.clip(ea @ eb, -1.0, 1.0))) - angle) > 45.0:
                continue
            bisector = _axis(ea + eb)
            tangent = _axis(ea - eb)
            t = np.deg2rad(0.5 * angle)
            yield (a, b), np.array([np.cos(t) * bisector + sg * np.sin(t) * tangent for sg in (1, -1)])
    else:
        parent = oxygen[0]
        axis = _vector(orth, center, parent)
        for a in acceptors:
            v = _vector(orth, center, a)
            if abs(np.rad2deg(np.arccos(np.clip(axis @ v, -1.0, 1.0))) - angle) > 30.0:
                continue
            t = np.deg2rad(angle)
            yield (a,), np.array([np.cos(t) * axis + np.sin(t) * _axis(v - axis * (axis @ v))])


def _donor(crystal, spec, water):
    kind = spec["kind"]
    if kind == "water":
        if water is None or crystal.sites[water].element != "O":
            raise ValueError("a water oxygen from a solvent search is required")
        return crystal.sites[water]
    if kind != "terminal":
        raise ValueError("use water or terminal hydroxyl geometry")
    candidates = []
    for site in crystal.sites:
        if site.element != "O":
            continue
        contacts = neighbors(crystal, site.xyz, spec["bond_cutoff_A"])
        if len(contacts) == 1 and contacts[0]["element"] in spec["parent_elements"]:
            candidates.append(site)
    if len(candidates) != 1:
        raise ValueError(f"expected one terminal O, found {len(candidates)}")
    return candidates[0]


def complete_hydrogen(data, crystal, inst, backend, terms, spec, *, water=None):
    """Use contact geometry for orientation. The observed profile only tests each candidate."""
    site = _donor(crystal, spec, water)
    if crystal.multiplicity[crystal.labels[site.label]] != len(crystal.operations) or site.occ != 1:
        raise ValueError("oriented protons require a fully occupied general site")
    xyz = np.array(site.xyz)
    near = neighbors(crystal, xyz, 4.0)
    orth = np.array(crystal.unit.orth.mat)
    frac = np.array(crystal.unit.frac.mat)
    length, angle = spec["length_A"], spec["angle_deg"]
    if not 0.7 <= length <= 1.1 or not 90.0 <= angle <= 125.0:
        raise ValueError("check O-H length and angle")
    points = (np.array([x["xyz"] for x in near]) - xyz) @ orth.T
    thresholds = np.array([{"H": 1.52, "O": 1.5, "C": 1.80}.get(s["element"], 1.68) for s in near])
    models = []
    trials = []
    for images, unit in _orientation(crystal, xyz, near, spec["kind"], angle):
        pos = length * unit
        sep = np.linalg.norm(pos[:, None] - points, axis=-1)
        margin = float((sep - thresholds).min())
        vectors = (np.array([s["xyz"] for s in images]) - xyz) @ orth.T - pos
        distance = np.linalg.norm(vectors, axis=1)
        ah = np.rad2deg(np.arccos(np.clip(-np.einsum("ij,ij->i", vectors, unit) / distance, -1.0, 1.0)))
        merit = float(np.sum(((distance - 1.95) / 0.45) ** 2 + ((180.0 - ah) / 35.0) ** 2))
        row = dict(
            acceptor_images=images,
            H_to_acceptor_A=distance.tolist(),
            O_H_O_deg=ah.tolist(),
            closest_margin_A=margin,
            geometry_cost=merit,
            admissible=bool(margin >= 0 and min(ah) >= 125.0),
        )
        trials.append(row)
        if not row["admissible"]:
            continue
        add = tuple(
            Site(f"HOx{i + 1}", "H", tuple(xyz + frac @ p), uiso=site.uiso * 1.5) for i, p in enumerate(pos)
        )
        trial = replace(crystal, sites=(*crystal.sites, *add))
        for h in add:
            # Include interactions with all images of the newly added H as well.
            for hit in neighbors(trial, h.xyz, 1.52):
                if hit["element"] != "H":
                    continue
                if (
                    hit["label"] in {x.label for x in add}
                    and hit["operation"] == "x,y,z"
                    and not any(hit["image"])
                ):
                    continue
                row["admissible"] = False
        if not row["admissible"]:
            continue
        model = FixedPlan.build(data, trial, inst, terms=terms, backend=backend)
        row["projected_rwp_percent"] = float(model.scores(model.start[None])[0])
        models.append((merit, len(trials) - 1, trial, add))
    if not models:
        raise ValueError("no admissible geometric proton orientation")
    _, selected, crystal, added = min(models, key=lambda m: m[0])
    history = dict(
        kind=spec["kind"],
        bond_cutoff_A=spec.get("bond_cutoff_A"),
        parent_elements=spec.get("parent_elements", []),
        donor=site.label,
        method="geometric riding H, selected by intermolecular contacts",
        angle_deg=angle,
        length_A=length,
        selected=selected,
        trials=trials,
    )
    return crystal, {s.label: site.label for s in added}, history


def check_hydrogen(crystal, history, parents):
    """Re-evaluate the contact map on the final coordinates, including new H images."""
    donor = crystal.sites[crystal.labels[history["donor"]]]
    orth = np.array(crystal.unit.orth.mat)
    directions = []
    contacts = []
    valid = True
    for name in parents:
        site = crystal.sites[crystal.labels[name]]
        delta = orth @ (np.array(site.xyz) - donor.xyz)
        length = float(np.linalg.norm(delta))
        directions.append(_axis(delta))
        near = neighbors(crystal, site.xyz, 3.3)
        nonbonded = [
            x
            for x in near
            if not (x["label"] == donor.label and x["operation"] == "x,y,z" and not any(x["image"]))
        ]
        if history.get("kind") == "water":
            nonbonded = [
                x
                for x in nonbonded
                if not (x["label"] in parents and x["operation"] == "x,y,z" and not any(x["image"]))
            ]
        valid &= abs(length - history["length_A"]) < 1e-7
        valid &= all(
            x["distance_A"] >= {"H": 1.52, "O": 1.5, "C": 1.80}.get(x["element"], 1.68) for x in nonbonded
        )
        contacts.append(dict(label=name, O_H_A=length, nonbonded=nonbonded))
    if len(directions) == 1:
        parent = neighbors(crystal, donor.xyz, history["bond_cutoff_A"])
        bound = [a for a in parent if a["element"] in history["parent_elements"]]
        if len(bound) != 1:
            return dict(accepted=False, contacts=contacts)
        directions.append(_vector(orth, np.array(donor.xyz), bound[0]))
    angle = float(np.rad2deg(np.arccos(np.clip(directions[0] @ directions[1], -1.0, 1.0))))
    valid &= abs(angle - history["angle_deg"]) < 5.0
    return dict(accepted=bool(valid), contacts=contacts, angle_deg=angle)
