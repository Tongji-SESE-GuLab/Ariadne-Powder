"""Search symmetry-constrained site families, with optional tetrahedra on mirrors."""

from dataclasses import replace

import numpy as np
from scipy.stats import qmc

from .crystal import Crystal, Site, Variable
from .fit import FixedPlan, Bond
from .chemistry import coordination


def _sample(width, count, seed):
    if not 1 <= width <= 96 or not 1 <= count <= 2**22:
        raise ValueError("invalid Sobol search dimensions")
    return qmc.Sobol(width, scramble=True, seed=seed).random_base2((count - 1).bit_length())[:count]


def _sites(rows, count, seed, u):
    """Null entries are independent, strings repeat a preceding coordinate."""
    dims = sum(value is None for label, element, xyz in rows for value in xyz)
    x = _sample(dims, count, seed) if dims else np.empty((1, 0))
    names = []
    sites = []
    for label, element, xyz in rows:
        if len(xyz) != 3:
            raise ValueError("site coordinates must be triples")
        a = []
        for key, value in zip("xyz", xyz):
            if value is None:
                a.append(x[0, len(names)])
                names.append(label + "." + key)
            elif isinstance(value, str):
                a.append(x[0, names.index(value)])
            else:
                a.append(value)
        sites.append(Site(label, element, tuple(a), uiso=u))
    return sites, names, x


def _mirror(cell, group, spec, count, seed, uiso):
    """Two vertices in the ab mirror and a symmetry-related pair on either side."""
    import gemmi

    z = spec["z"]
    op = gemmi.Op(spec["mirror"])
    rt = np.array(op.float_seitz())[:3]
    if (
        not np.allclose(cell[3:], 90)
        or not np.allclose(rt[:, :3], np.diag([1, 1, -1]))
        or not np.allclose(rt[:, 3], [0, 0, 2 * z])
        or op not in list(gemmi.SpaceGroup(group).operations())
    ):
        raise ValueError("orthogonal axes and the specified ab mirror are required")
    d = spec["distance_A"]
    if not 0 < d < min(cell[:3]) * 0.5:
        raise ValueError("invalid tetrahedral bond length")
    x = _sample(3, count, seed)
    center = x[:, :2]
    phi = x[:, 2] * 2 * np.pi
    e = np.column_stack((np.cos(phi), np.sin(phi))) * d / np.sqrt(3.0) / cell[:2]
    g = np.column_stack((np.sin(phi), -np.cos(phi))) * d * np.sqrt(2.0 / 3.0) / cell[:2]
    dz = d * np.sqrt(2.0 / 3.0) / cell[2]
    params = np.column_stack((center, center + e + g, center + e - g, center - e, np.full(count, z + dz)))
    label, atom = spec["central_site"]
    first, second, pair = spec["vertex_labels"]
    ligand = spec["ligand"]
    sites = [
        Site(label, atom, (*params[0, :2], z), uiso=uiso),
        Site(first, ligand, (*params[0, 2:4], z), uiso=uiso),
        Site(second, ligand, (*params[0, 4:6], z), uiso=uiso),
        Site(pair, ligand, tuple(params[0, 6:]), uiso=uiso),
    ]
    names = [s.label + "." + key for s in sites for key in ("xyz" if s.label == pair else "xy")]
    sigma = spec["bond_sigma_A"]
    bonds = [Bond(label, k, d, sigma, max_error=spec["bond_tolerance_A"]) for k in (first, second, pair)]
    for a, b in [(first, second), (first, pair), (second, pair), (pair, pair)]:
        bonds.append(
            Bond(
                a,
                b,
                d * np.sqrt(8.0 / 3.0),
                spec["edge_sigma_A"],
                op=spec["mirror"] if a == b else "x,y,z",
                max_error=spec["edge_tolerance_A"],
            )
        )
    return sites, names, params, bonds


def valid_coordination(c, spec):
    for test in spec.get("checks", []):
        pairs = coordination(c, {test["pair"]: test["cutoff_A"]})
        if not pairs:
            raise ValueError("coordination check needs an existing center")
        for row in pairs:
            if not test["min_count"] <= row["coordination_number"] <= test["max_count"]:
                return False
            if any(contact["distance_A"] < test["min_A"] for contact in row["contacts"]):
                return False
    return True


def solve_sites(data, inst, fit, spec, backend, out, terms):
    """Separate nearly equivalent heavy-atom hypotheses before introducing weak scatterers."""
    cell, group = tuple(fit["cell"]), fit["space_group"]
    short = data.select(data.x[0], spec["screen_to_deg"])
    u = spec.get("uiso", 0.01)

    def crystal(sites):
        return Crystal(cell, group, tuple(sites), spec.get("name", "phase"))

    ties = {}
    for label, _, coords in spec["heavy_sites"] + spec.get("light_sites", []):
        for key, value in zip("xyz", coords):
            if isinstance(value, str):
                ties.setdefault(value, {})[label + "." + key] = 1.0

    def variables(names):
        return [Variable(name, -1.0, 2.0, ties.get(name)) for name in names]

    def plan(p, c, names, bonds=()):
        return FixedPlan.build(p, c, inst, variables(names), terms=terms, backend=backend, bonds=bonds)

    a, names, candidates = _sites(spec["heavy_sites"], spec["heavy_count"], spec.get("heavy_seed", 228), u)
    base = plan(short, crystal(a), names)
    ids, scores = base.scores(candidates, top=min(128, len(candidates)))
    anchors = []
    for i in ids:
        v = candidates[i]
        if all(np.linalg.norm((v - old + 0.5) % 1.0 - 0.5) > 0.04 for old in anchors):
            anchors.append(v)
        if len(anchors) == spec["branches"]:
            break
    args = (spec["light_count"], spec.get("light_seed", 137), u)
    if "mirror_tetrahedron" in spec:
        b, fields, values, bonds = _mirror(cell, group, spec["mirror_tetrahedron"], *args)
    else:
        b, fields, values = _sites(spec["light_sites"], *args)
        bonds = []
    history = dict(
        method="site_search",
        heavy_sample_count=len(candidates),
        best_heavy_screen_rwp_percent=float(scores.min()),
        branches=[],
        light_sample_count_per_branch=len(values),
        free_parameters=names + fields,
    )
    starts = []
    for j, v in enumerate(anchors):
        result = base.fit(start=v)
        if not result.converged:
            history["branches"].append(dict(branch=j, converged=False))
            continue
        enriched = crystal((*result.crystal.sites, *b))
        model = plan(short, enriched, fields)
        ix, score = model.scores(values, top=spec["keep"])
        row = dict(
            branch=j,
            converged=True,
            heavy_fit_rwp_percent=result.rwp,
            heavy_parameters={key: result.params[key] for key in names},
            screen_rwp_percent=float(score.min()),
        )
        if model.score_gpu:
            row["screen_payload"] = model.score_gpu.last_payload
        history["branches"].append(row)
        starts.extend(
            (float(s), j, np.r_[[result.params[key] for key in names], values[t]]) for t, s in zip(ix, score)
        )
    if not starts:
        raise ValueError("all heavy-atom fits failed")
    model = plan(data, crystal(a + b), names + fields, bonds)
    if model.factors.crystal.composition != spec["unit_cell_composition"]:
        raise ValueError("site multiplicities do not reproduce the requested cell composition")
    solutions = []
    history["trials"] = []
    for score, branch, guess in sorted(starts, key=lambda r: r[0])[: spec["keep"]]:
        first = model.fit(start=guess, tol=1.0e-9)
        accepted = first.converged and valid_coordination(first.crystal, spec)
        history["trials"].append(
            dict(
                screen_rwp_percent=score,
                branch=branch,
                fit_rwp_percent=first.rwp,
                converged=first.converged,
                accepted=accepted,
                fit_message=first.message,
            )
        )
        if accepted:
            solutions.append((first.rwp, branch, first))
    if not solutions:
        raise ValueError("no site model passed the fit and coordination checks")
    _, branch, chosen = min(solutions, key=lambda t: t[0])
    c = chosen.crystal
    c.write(out / "positional_fit.cif")
    history.update(chosen_branch=branch, first_fit_rwp_percent=chosen.rwp)
    independent = variables(names + fields)
    for element in dict.fromkeys(s.element for s in c.sites):
        labels = [s.label + ".Uiso" for s in c.sites if s.element == element]
        independent.append(Variable(labels[0], 0.0001, 0.08, dict.fromkeys(labels[1:], 1.0)))
    final = FixedPlan.build(data, c, inst, independent, terms=terms, backend=backend, bonds=bonds)
    result = final.fit(tol=1.0e-9, iterations=250)
    history["coordination_pass"] = valid_coordination(result.crystal, spec)
    if not history["coordination_pass"]:
        result = replace(result, converged=False, message="coordination criterion failed")
    return result, history
