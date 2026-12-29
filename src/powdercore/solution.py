"""Search measured powder patterns and preserve intermediate hypotheses."""

from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import json
import time

import numpy as np

from .chemistry import (
    coordinate_variables,
    coordination,
    neighbors,
    unwrap_molecule,
    select_hand,
    sugar_hydrogens,
    molecular_restraints,
)
from .crystal import Crystal, Site, Variable
from .fit import FixedPlan
from .indexing import index_peaks, peak_list
from .pattern import Instrument
from .pawley import PawleyPlan
from .phasing import ChargeFlip, difference_map
from .structure import Fragment, PoseSearch


def _save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _extra(x, rows):
    if not rows:
        return None
    return np.array([np.exp(-0.5 * ((x - center) / sd) ** 2) for center, sd in rows])


def locate_cell(data, instrument, config, backend):
    if "index_range" in config:
        data = data.select(*config["index_range"])
    peaks = peak_list(data, **config.get("peaks", {}))
    args = dict(backend=backend, low_angle=max(0.0, data.x[0] - instrument.zero), **config.get("index", {}))
    if "systems" in config or "space_groups" in config:
        from .indexing import screen_space_groups

        if config["task"] != "index" or "space_group" in config:
            raise ValueError(
                "select task index with systems or space_groups, then choose a setting for structure solution"
            )
        result = screen_space_groups(
            peaks[:, 0] - instrument.zero,
            instrument.wavelength,
            systems=config.get("systems"),
            space_groups=config.get("space_groups"),
            **args,
        )
    else:
        result = index_peaks(
            peaks[:, 0] - instrument.zero, instrument.wavelength, config["space_group"], **args
        )
    result["peak_list_deg_prominence"] = peaks.tolist()
    return result


def fit_cell(data, instrument, config, backend, cell):
    args = config["pawley"]
    bound = args.get("relative_cell_range", 0.005)
    angles = args.get("angle_range", 0.5)
    variables = []
    for key in args["cell_variables"]:
        x = cell[("a", "b", "c", "alpha", "beta", "gamma").index(key)]
        delta = angles if len(key) > 1 else bound * x
        variables.append(Variable("cell." + key, x - delta, x + delta))
    for key, limits in args.get("instrument_variables", {}).items():
        variables.append(Variable("instrument." + key, *limits))
    return PawleyPlan(
        data,
        cell,
        config["space_group"],
        instrument,
        variables,
        backend=backend,
        terms=config.get("terms", 6),
        extra=_extra(data.x, config.get("broad_background")),
    )


def _density(data, inst, fit, spec, backend, out, terms):
    plan = ChargeFlip.from_pawley(
        fit, backend=backend, normalize=spec.get("normalize"), spacing=spec.get("spacing", 0.35)
    )
    trials = []
    for number, seed in enumerate(spec.get("seeds", [43, 116, 27]), 1):
        r, volume = plan.solve(seed=seed, **spec["flipping"])
        trial = dict(
            seed=seed,
            symmetry=r["symmetry_correlation"],
            flip_residual=r["flip_residual"],
            selected_start=r["selected_start"],
            peak_count=len(r["peaks"]),
            accepted=False,
        )
        trials.append(trial)
        if r["symmetry_correlation"] < spec.get("min_symmetry", 0.65):
            trial["rejected"] = "insufficient symmetry agreement"
        elif len(r["peaks"]) < len(spec["species"]):
            trial["rejected"] = "insufficient independent maxima"
        else:
            attempt = out / f"phase_trial_{number}"
            attempt.mkdir()
            try:
                result, history = _refine_density(
                    data, inst, fit, spec, backend, attempt, terms, r, volume, trial
                )
            except _PhaseRejected as exc:
                trial["rejected"] = str(exc)
                trial["artifacts"] = attempt.name
            else:
                for path in attempt.iterdir():
                    path.rename(out / path.name)
                attempt.rmdir()
                trial["accepted"] = True
                history.update(trials=trials, accepted_seed=seed)
                _save(out / "phasing_attempts.json", trials)
                return result, history
        _save(out / "phasing_attempts.json", trials)
    raise ValueError("no phase set passed all checks, inspect phasing_attempts.json")


class _PhaseRejected(ValueError):
    """A failed chemical hypothesis is local to its phase set."""


def _refine_density(data, inst, fit, spec, backend, out, terms, r, volume, trial):
    _save(out / "density_peaks.json", r)
    np.save(out / "density_sigma.npy", volume)
    rows = sorted(r["peaks"], key=lambda p: -p["sigma"])
    c = Crystal(
        tuple(fit["cell"]),
        fit["space_group"],
        tuple(
            Site(e + str(k + 1), e, tuple(p["xyz"]), uiso=spec.get("uiso", 0.01))
            for k, (e, p) in enumerate(zip(spec["species"], rows))
        ),
        spec.get("name", "phase"),
    )
    c.write(out / "ranked_peaks.cif")
    m = FixedPlan.build(data, c, inst, coordinate_variables(c), terms=terms, backend=backend)
    initial = float(m.scores(m.start[None])[0])
    result = m.fit()
    trial.update(initial_rwp_percent=initial, first_fit_rwp_percent=result.rwp)
    if not result.converged:
        raise _PhaseRejected("ranked-peak refinement failed")
    result.crystal.write(out / "first_fit.cif")
    history = dict(
        method="charge_flipping",
        space_group_correlation=r["symmetry_correlation"],
        peak_species_prior=spec["species"],
        initial_rwp_percent=initial,
        first_fit_rwp_percent=result.rwp,
    )
    if spec.get("missing"):
        c = result.crystal
        m = FixedPlan.build(data, c, inst, terms=terms, backend=backend)
        peaks, volume = difference_map(m, m.fit(), inst)
        np.save(out / "difference_sigma.npy", volume)
        missing = spec["missing"]
        history["difference_peaks"] = peaks
        _save(out / "difference_peaks.json", peaks)
        trial["max_difference_sigma"] = max((p["sigma"] for p in peaks), default=None)
        selected = None
        for peak in peaks:
            close = neighbors(c, peak["xyz"], missing["radius"])
            if (
                peak["sigma"] >= missing["min_sigma"]
                and len(close) == missing["count"]
                and all(
                    v["distance_A"] >= missing["min_distance"] and v["element"] == missing["neighbor"]
                    for v in close
                )
            ):
                selected = peak
                break
        if selected is None:
            raise _PhaseRejected("no residual peak meets missing-site geometry")
        el = missing["element"]
        history["missing_site"] = dict(element=el, **selected)
        c = replace(
            c, sites=(*c.sites, Site(el + str(len(c.sites) + 1), el, tuple(selected["xyz"]), uiso=0.01))
        )
        result = FixedPlan.build(data, c, inst, coordinate_variables(c), terms=terms, backend=backend).fit()
        trial["with_site_rwp_percent"] = result.rwp
        result.crystal.write(out / "with_site.cif")
        if not result.converged or result.rwp >= history["first_fit_rwp_percent"]:
            raise _PhaseRejected("missing site did not improve the converged profile")
        close = neighbors(result.crystal, result.crystal.sites[-1].xyz, missing["radius"])
        if len(close) != missing["count"] or any(
            v["distance_A"] < missing["min_distance"] or v["element"] != missing["neighbor"] for v in close
        ):
            raise _PhaseRejected("refined missing site fails coordination check")
    if spec.get("checks"):
        from .wyckoff import valid_coordination

        if not valid_coordination(result.crystal, spec):
            raise _PhaseRejected("refined structure fails coordination checks")
        history["coordination_pass"] = True
    if spec.get("sugar"):
        try:
            molecule, edges = unwrap_molecule(result.crystal, {"C-O": 1.72, "C-C": 1.78})
            if "smiles" in spec["sugar"]:
                select_hand(molecule, edges, spec["sugar"]["smiles"])
        except ValueError as exc:
            raise _PhaseRejected(str(exc)) from exc
    return result, history


def _fragments(data, inst, fit, spec, backend, out, terms, extra, path):
    settings = dict(torsions=spec.get("torsions", ()), bonds=spec.get("bonds", ()))
    fragment = Fragment.read(path, **settings)
    cell = fit["cell"]
    group = fit["space_group"]

    def build(f, limit):
        p = data.select(data.x[0], limit)
        return PoseSearch(
            p,
            cell,
            group,
            f,
            inst,
            backend=backend,
            terms=terms,
            extra=_extra(p.x, extra),
            uiso=spec.get("uiso", 0.04),
        )

    first = build(fragment, spec["stages"][0])
    if "density_anchor" in spec:
        from .docking import density_beam

        opts = spec["density_anchor"]
        phasing = ChargeFlip.from_pawley(fit, spacing=opts.get("spacing", 0.4), backend=backend)
        peaks, volume = phasing.solve(**opts["flipping"])
        _save(out / "density_peaks.json", peaks)
        np.save(out / "density_sigma.npy", volume)
        if peaks["symmetry_correlation"] < opts.get("min_symmetry", 0.5):
            raise ValueError("density failed the requested symmetry check")
        candidates, guide = density_beam(fragment, peaks, volume, backend=backend, **opts["scan"])
        keep = spec["search"]["keep"]
        ids, initial = first.scores(candidates, top=keep)
        p, s = first.optimize(candidates[ids], iterations=spec["search"].get("iterations", 50))
        guide["symmetry_correlation"] = peaks["symmetry_correlation"]
    else:
        p, s, initial = first.search(**spec["search"])
    history = dict(
        method="molecular_search",
        input_xyz=Path(path).name,
        stages=spec["stages"],
        search=spec["search"],
        torsions=spec.get("torsions", []),
        initial_rwp_percent=float(initial.min()),
        first_stage_rwp_percent=float(s.min()),
    )
    if first.device:
        history["screen_payload"] = first.device.last_payload
    if "density_anchor" in spec:
        history["density_screen"] = guide
    second = build(fragment, spec["stages"][1])
    p, s = second.optimize(p[np.argsort(s)[: spec.get("second_keep", len(p))]], iterations=45)
    j = np.argsort(s)
    p = p[j]
    s = s[j]
    history["second_stage_rwp_percent"] = float(s[0])
    if spec.get("solvent"):
        unique = np.unique(np.round(s, 3), return_index=True)[1][:20]
        fragment = Fragment.read(path, solvent=spec["solvent"], **settings)
        plan = build(fragment, spec["stages"][1])
        batch = 1024
        inputs = fragment.sample(len(unique) * batch, seed=1021)
        inputs[:, : p.shape[1]] = np.repeat(p[unique], batch, axis=0)
        scores = plan.scores(inputs)
        best = np.argsort(scores.reshape(-1, batch), axis=1)[:, :4] + np.arange(len(unique))[:, None] * batch
        p, s = plan.optimize(inputs[best.ravel()], iterations=55)
        history.update(solvent=spec["solvent"], solvent_candidates=len(inputs))
    final = build(fragment, data.x[-1])
    p, s = final.optimize(p[np.argsort(s)[: spec.get("final_keep", 16)]], iterations=55)
    order = np.argsort(s)
    np.savetxt(
        out / "poses.csv",
        np.column_stack((s[order], p[order])),
        delimiter=",",
        fmt="%.15g",
        header="rwp_percent,tx,ty,tz,alpha,beta,gamma"
        + "".join(f",torsion{i + 1}" for i in range(len(fragment.torsions)))
        + "".join(f",solvent{i + 1}_{a}" for i in range(fragment.solvent) for a in "xyz"),
        comments="",
    )
    for j in order:
        c = fragment.crystal(cell, group, p[j], uiso=final.uiso)
        contacts = fragment.contacts(c)
        if not contacts or contacts[0]["distance_A"] >= spec.get("min_contact", 2.2):
            break
    else:
        raise ValueError("molecular poses failed the contact criterion")
    history.update(full_profile_pose_rwp_percent=float(s[j]), pose=p[j].tolist(), contacts=contacts)
    c.write(out / "molecular_pose.cif")
    return c, fragment, history


def _molecule(data, c, inst, edges, config, backend, terms, out, *, water=None, sugar=True):
    # The first fit uses the heavy-atom graph. Add riding H only after verifying
    # that the reconstructed molecule has the specified connectivity and hand.
    history = dict(edges=[[c.sites[a].label, c.sites[b].label] for a, b in edges], cycles=[])
    if sugar and "smiles" in config:
        c, history["stereochemistry"] = select_hand(c, edges, config["smiles"], atoms=water)
    bonds = molecular_restraints(
        c,
        edges,
        sigma=config.get("bond_sigma", 0.002),
        angle_sigma=config.get("distance_13_sigma", 0.006),
        sugar=sugar,
    )
    n = len(c.sites)
    for iteration in range(config.get("riding_cycles", 1) + 1):
        if not iteration:
            s, riding = c, {}
        elif sugar:
            s, riding = sugar_hydrogens(c, edges, water=water)
        else:
            from .chemistry import molecular_hydrogens

            s, riding = molecular_hydrogens(c, config["smiles"], edges)
        variables = coordinate_variables(s, riding=riding)
        model = FixedPlan.build(data, s, inst, variables, terms=terms, backend=backend, bonds=bonds)
        result = model.fit(iterations=100, tol=2e-9)
        c = replace(result.crystal, sites=result.crystal.sites[:n])
        history["cycles"].append(
            dict(
                riding=bool(riding),
                rwp_percent=result.rwp,
                converged=result.converged,
                at_bound=result.at_bound,
            )
        )
        if not iteration:
            c.write(out / "connected_heavy_atoms.cif")
    if sugar and "smiles" in config:
        _, check = select_hand(c, edges, config["smiles"], atoms=water)
        if check["inverted"]:
            raise ValueError("hand changed during refinement")
        history["final_stereo_match"] = True
    history["riding_parents"] = riding
    return result, history, bonds


def solve_powder(pattern, instrument, config, *, backend="cpu", directory, base_dir="."):
    """Index, fit the metric and intensities, search, then test the atomic model."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=False)
    t = time.perf_counter()
    steps = {}
    index = locate_cell(pattern, instrument, config, backend)
    _save(out / "index.json", index)
    if not index["solutions"]:
        raise ValueError("no cell solution")
    cell = index["solutions"][config.get("cell_rank", 0)]["cell"]
    t1 = time.perf_counter()
    steps["index"] = t1 - t
    p = pattern.select(*config["range"])
    plan = fit_cell(p, instrument, config, backend, cell)
    fit, curve, bg = plan.fit(**config["pawley"].get("optimizer", {}))
    _save(out / "pawley.json", fit)
    np.savetxt(
        out / "pawley.csv",
        np.column_stack((p.x, p.y, curve, bg, p.y - curve)),
        delimiter=",",
        fmt="%.16g",
        header="two_theta_deg,y_observed,y_calculated,y_background,difference",
        comments="",
    )
    inst = Instrument(**fit["instrument"])
    t2 = time.perf_counter()
    steps["pawley"] = t2 - t1
    terms = config.get("terms", 6)
    spec = config["solution"]
    water = None
    if spec["method"] == "density":
        result, history = _density(p, inst, fit, spec, backend, out, terms)
        c = result.crystal
        if spec.get("sugar"):
            c, edges = unwrap_molecule(c, {"C-O": 1.72, "C-C": 1.78})
    elif spec["method"] == "sites":
        from .wyckoff import solve_sites

        result, history = solve_sites(p, inst, fit, spec, backend, out, terms)
    elif spec["method"] == "fragment":
        extra = config.get("broad_background")
        c, fragment, history = _fragments(
            p, inst, fit, spec, backend, out, terms, extra, Path(base_dir) / spec["xyz"]
        )
        edges = [tuple(map(int, ij)) for ij in zip(*np.where(np.triu(fragment.connect, 1)))]
        if fragment.solvent:
            if fragment.solvent > 1 or c.sites[-1].element != "O":
                raise ValueError("the sugar example expects one water oxygen")
            water = fragment.n
        if not spec.get("sugar") and not spec.get("molecule"):
            # Refine one common displacement with the same multiplicative H factor.
            primary = c.sites[0]
            ties = {s.label + ".Uiso": s.uiso / primary.uiso for s in c.sites[1:]}
            variable = Variable(primary.label + ".Uiso", 0.0001, 0.15, ties)
            core = FixedPlan.build(p, c, inst, [variable], terms=terms, backend=backend)
            if extra:
                core = FixedPlan(
                    p, core.factors, core.bank, core.multiplier, np.vstack((core.B, _extra(p.x, extra)))
                )
            result = core.fit()
    else:
        raise ValueError("choose sites, fragment or density search")
    t3 = time.perf_counter()
    steps["search_and_first_fit"] = t3 - t2
    bonds = ()
    if spec.get("sugar") or spec.get("molecule"):
        organic = spec.get("sugar") or spec["molecule"]
        result, history["molecular_fit"], bonds = _molecule(
            p, c, inst, edges, organic, backend, terms, out, water=water, sugar=bool(spec.get("sugar"))
        )
    if spec.get("protons"):
        from .protons import complete_hydrogen, check_hydrogen

        result.write(out / "before_protons")
        s, parents, protons = complete_hydrogen(
            p, result.crystal, inst, backend, terms, spec["protons"], water=water
        )
        riding = dict(history.get("molecular_fit", {}).get("riding_parents", {}))
        riding.update(parents)
        protons.update(before_rwp_percent=result.rwp, riding_parents=parents)
        model = FixedPlan.build(
            p, s, inst, coordinate_variables(s, riding=riding), terms=terms, backend=backend, bonds=bonds
        )
        result = model.fit(iterations=100, tol=2.0e-9)
        protons.update(
            refined_rwp_percent=result.rwp, final_check=check_hydrogen(result.crystal, protons, parents)
        )
        history["geometric_hydrogens"] = protons
        if not protons["final_check"]["accepted"]:
            result = replace(result, converged=False, message="refined proton geometry failed")
        if spec.get("sugar") and "smiles" in organic:
            _, check = select_hand(result.crystal, edges, organic["smiles"], atoms=water or len(c.sites))
            history["molecular_fit"]["final_stereo_match"] = not check["inverted"]
        if spec.get("checks"):
            from .wyckoff import valid_coordination

            history["coordination_pass"] = valid_coordination(result.crystal, spec)
            if not history["coordination_pass"]:
                result = replace(result, converged=False, message="coordination criterion failed")
    if spec.get("coordination"):
        history["coordination"] = coordination(result.crystal, spec["coordination"])
    if spec["method"] == "fragment":
        heavy = replace(result.crystal, sites=result.crystal.sites[: len(fragment.elements)])
        history["final_contacts"] = fragment.contacts(heavy)
        if history["final_contacts"] and history["final_contacts"][0]["distance_A"] < spec.get(
            "min_contact", 2.2
        ):
            result.converged = False
            result.message = "refined intermolecular contact below criterion"
    steps["atomic_refinement_and_checks"] = time.perf_counter() - t3
    history.update(
        timings_seconds=steps,
        backend=backend,
        indexed_peaks=index["solutions"][config.get("cell_rank", 0)]["matched"],
        pawley_rwp_percent=fit["rwp_percent"],
        pawley_converged=fit["converged"],
        final_rwp_percent=result.rwp,
        final_converged=result.converged,
    )
    result.write(out / "final")
    _save(out / "solution.json", history)
    return result, history
