"""Reopen the actual delivered tables and structures. No structure search or nonlinear refinement.

Run this from the distribution root after producing all three result trees.
The numerical criteria below test the recorded public examples. A successful
check does not assign a probability that a structure is uniquely determined.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import csv
import re

import numpy as np
from threadpoolctl import threadpool_limits
from powdercore import Crystal, set_threads
from powdercore.fit import weighted_rwp
from powdercore.jobs import dump, columns
from repeat import check_measurements
from artifacts import read_json as read, cif_check, audit_structure
from challenges import verify, CASES, EX
from coordinates import reference_match, full_cell_match
from coordinate_audit import write_all as write_coordinates
from sugar_controls import write_controls
from coupled import replay_all as replay_coupled
from symmetry import score
from total_scattering import compare
from timing import compare as error

VARIANTS = ("macos-cpu", "workstation-cpu", "workstation-cuda")
SUITES = (
    "structures",
    "symmetry",
    "series",
    "reduction",
    "tof",
    "molecular",
    "cpd",
    "saxs",
    "windows",
    "repeat",
    "coupled",
)


def require(condition, context):
    if not condition:
        raise ValueError(str(context))


def equal(a, b, context="mismatch", *, atol=1.0e-8, rtol=1.0e-10):
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol, err_msg=str(context))


def numeric(path):
    t = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    require(len(t) and np.isfinite(t).all(), path)
    return t


def rel(a, b):
    return error(a, b)["relative_l2"]


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def directory(root, variant, suite):
    host, be = variant.split("-")
    if host == "macos" or suite not in SUITES:
        return root / host / suite
    return root / host / (suite + "-" + be)


def coordinate_match(rows):
    compact = [
        {k: r[k] for k in ("source", "sites", "rms_A", "max_A", "element_rms_A", "determinant")} for r in rows
    ]
    require(rows[0]["primary"] and not any(r["primary"] for r in rows[1:]), rows[0]["source"])
    return dict(**compact[0], selection="full non-H cell, solved metric", secondary=compact[1:])


def powder(root, variant, coordinates):
    target = directory(root, variant, "structures")
    sroot = directory(root, variant, "symmetry")
    summary = read(target / "summary.json")["cases"]
    rank = read(sroot / "summary.json")["cases"]
    profiles = []
    records = {}
    for key in CASES:
        folder = target / key
        d = verify(key, folder, save=False)
        require(d["passed"] and d["backend"] == variant.split("-")[1], folder)
        equal(d["rwp_percent"], summary[key]["rwp_percent"], key)
        a, t = audit_structure(folder, EX / "structure")
        paw = numeric(folder / "pawley.csv")
        equal(paw[:, :2], t[:, :2], key)
        # Legacy Pawley tables use 12 significant figures. Test the absolute
        # error budget of the three operands before subtracting close values.
        budget = 5.1e-12 * np.maximum(1.0, np.abs(paw[:, [1, 2, 4]]).sum(axis=1))
        require(np.all(np.abs(paw[:, 1] - paw[:, 2] - paw[:, 4]) <= budget), key)
        equal(weighted_rwp(paw[:, 1], paw[:, 2], t[:, 4]), d["pawley_percent"], key)
        structure = Crystal.read(folder / "final/refined.cif")
        if key in ("rod", "cimetidine"):
            assignment = reference_match(structure, EX / "validation" / (key + ".csv"))
            equal(assignment["rms_A"], read(folder / "coordinate_validation.json")["rms_A"])
            a["original_check"] = dict(assignment, selection="non-H asymmetric unit")
        if key in ("pbso4", "rutile"):
            other = Crystal.read(EX / ("cpd/PbSO4-Wyckoff.cif" if key == "pbso4" else "rutile.cif"))
            assignment = full_cell_match(structure, other)
            require(assignment["rms_A"] < (0.08 if key == "pbso4" else 0.01), key)
            a["original_check"] = dict(assignment, selection="full cell, reference metric")
        match = a["reference"] = coordinate_match(coordinates[key])
        if key in ("rod", "cimetidine"):
            equal(match["rms_A"], a["original_check"]["rms_A"], key)
        require(match["sites"] == round(sum(n for e, n in structure.composition.items() if e != "H")), key)
        sym = score(read(folder / "input.json"), sroot / key, folder)
        require(sym["group_rank_selected"] == 1 and sym["leading_groups"] == rank[key]["leading_groups"], key)
        hold = sym["matching"]["held_out"] or dict(matched=0, predicted=0)
        require(hold["matched"] == sym["held_out"], key)
        a["rank"] = sym
        a["checks"] = d["checks"]
        a["total_seconds"] = summary[key]["total_seconds"]
        records[key] = a
        profiles.append(
            dict(
                variant=variant,
                sample=key,
                space_group=d["space_group"],
                points=len(t),
                indexed=d["indexed"],
                used=d["observed"],
                Pawley_Rwp_percent=d["pawley_percent"],
                Rwp_percent=d["rwp_percent"],
                elapsed_s=a["total_seconds"],
                profile_reload_relative_L2=a["reconstructed_profile_relative_l2"],
                ASE_vs_Gemmi_max_A=a["max_ASE_Gemmi_distance_A"],
                reference_RMSD_A=match["rms_A"],
                reference_selection=match["selection"],
                reference_name=match["source"]["identifier"],
                reference_max_A=match["max_A"],
                rank_F1=sym["group_rank_f1"],
                rank_Fbeta=sym["group_rank_recall"],
                rank_selected=sym["group_rank_selected"],
                leading_groups="|".join(sym["leading_groups"]),
                withheld_peaks=sym["held_out"],
                withheld_matched=hold["matched"],
                withheld_predicted=hold["predicted"],
                Pawley_bounds="|".join(d["pawley_active_bounds"]),
                final_bounds="|".join(d["active_bounds"]),
            )
        )
    return records, profiles


def check_profile(path, variant, name, powder_records):
    t = numeric(path)
    x, y, f = t.T[:3]
    require(np.all(x[1:] > x[:-1]), path)
    equal(y - f, t[:, -1], path, atol=1.0e-7)
    full = len(t)
    bounds = []
    if t.shape[1] == 4:
        # Published RMCProfile transformed G as the comparison signal.
        meta = read(path.with_name("analysis.json"))
        lo, hi = meta["compare_range_A"]
        mask = (x >= lo) & (x <= hi)
        require(mask.sum() == meta["compare_points"], path)
        p = rel(y[mask], f[mask])
        equal(p, meta["relative_l2"], path)
        if "relative_l2_from_3p2_A" in meta:
            k = mask & (x >= 3.2)
            equal(rel(y[k], f[k]), meta["relative_l2_from_3p2_A"], path)
        value = 100 * p
        full = int(mask.sum())
        metric = "relative_L2_percent"
    else:
        w = t[:, -2]
        require((w >= 0).all() and w.sum() > 0, path)
        fit = path.with_name("fit.json")
        if fit.exists():
            meta = read(fit)
            if "/prediction/" in name and name.startswith("saxs/"):
                require(meta["evaluation"] == "held-out Q, no refit", path)
            else:
                require(meta.get("converged", False), path)
            bounds = meta["at_bound"]
        else:
            job = read(path.parents[1] / "fit.json")
            require(job["converged"], path)
            meta = job["datasets"][path.parent.name]
        if name.startswith("molecular/"):
            full = int(np.count_nonzero(w))
            equal(x[w > 0][[0, -1]], meta["Q_range_A_inverse"])
        require(full == meta["points"], path)
        metric = "rwp_percent" if "rwp_percent" in meta else "Rw_percent"
        value = weighted_rwp(y, f, w)
        equal(value, meta[metric], path)
        if "weighted_sse" in meta:
            equal(np.dot(w, (y - f) ** 2), meta["weighted_sse"], path, rtol=1.0e-8)
    phases = path.with_name("phases.csv")
    if phases.exists():
        a = numeric(phases)
        equal(a[:, 0], x, path)
        equal(a[:, 1:].sum(axis=1), f, path)
    records = {}
    for cif in path.parent.glob("*.cif"):
        if name.startswith("structures/") and "/final/" in name:
            info = powder_records[name.split("/")[1]]
        else:
            _, info = cif_check(cif)
        records[cif.name] = info["max_ASE_Gemmi_distance_A"]
    row = dict(
        variant=variant,
        profile=name,
        metric=metric,
        value=value,
        points=full,
        bounds="|".join(bounds),
        cif_count=len(records),
        max_cif_delta_A=max(records.values(), default=None),
    )
    return row, t


def profiles(root, variant, records):
    paths = {}
    for s in SUITES:
        d = directory(root, variant, s)
        for path in sorted(d.rglob("profile.csv")):
            paths[s + "/" + path.relative_to(d).as_posix()] = path
    for mode in ("fixed", "moving"):
        paths[f"gsas/{mode}/profile.csv"] = (
            directory(root, variant, "gsas") / mode / variant.split("-")[1] / "profile.csv"
        )
    stats = []
    curves = {}
    for name, path in paths.items():
        info, t = check_profile(path, variant, name, records)
        stats.append(info)
        curves[name] = (t, info["value"])
    require(len(paths) >= 146, variant)
    return curves, stats


def cross(curves):
    rows = []
    for l, r in [(VARIANTS[0], VARIANTS[1]), (VARIANTS[1], VARIANTS[2]), (VARIANTS[0], VARIANTS[2])]:
        require(curves[l].keys() == curves[r].keys(), (l, r))
        for key, (a, av) in curves[l].items():
            b, bv = curves[r][key]
            equal(a[:, :2], b[:, :2], key, atol=1.0e-7)
            if a.shape[1] >= 5:
                equal(a[:, -2], b[:, -2], key)
            delta = rel(a[:, 2], b[:, 2])
            # The fixed operator uses the host's linked GSAS-II Fortran tables.
            external = key == "gsas/fixed/profile.csv" and l.startswith("macos")
            require(
                delta < (1.0e-4 if external else 1.0e-5) and abs(av - bv) < (0.005 if external else 0.001),
                (key, delta, av - bv),
            )
            rows.append(
                dict(
                    reference=l,
                    compared=r,
                    profile=key,
                    external_host_operator=external,
                    relative_L2=delta,
                    absolute_difference_pp=abs(av - bv),
                )
            )
    return rows


def window_check(root, variant):
    from windows import replay, SAMPLES

    base = directory(root, variant, "windows")
    records = read(base / "summary.json")["results"]
    result = {}
    for key in SAMPLES:
        f = base / key
        err = replay(f)
        require(err < 1e-10, f)
        info = read(f / "analysis.json")
        require(info["window"] == "lorch" and info["transform"] == "chirp", f)
        q, s = numeric(f / "sq.csv").T
        qf, fq = numeric(f / "fq.csv").T
        equal(q, qf, f)
        equal(q * (s - 1.0), fq, f)
        equal(numeric(f / "fq.csv"), numeric(directory(root, variant, "reduction") / key / "fq.csv"), f)
        a = numeric(f / "structure/profile.csv")
        b = numeric(f / "rectangular-control/profile.csv")
        equal(a[:, [0, 1, 3]], b[:, [0, 1, 3]], f)
        gr = numeric(f / "gr.csv")
        equal(gr[(gr[:, 0] >= a[0, 0]) & (gr[:, 0] <= a[-1, 0])], a[:, :2], f)
        fitted = read(f / "structure/fit.json")
        control = read(f / "rectangular-control/fit.json")
        for fit, window in [(fitted, "lorch"), (control, "none")]:
            phases = fit["datasets"]["reduced"]["phases"].values() if "datasets" in fit else [fit]
            for part in phases:
                require(part["window"] == window, f)
                equal(part["Q_range_A_inverse"], info["Q_range_A_inverse"], f)
        sites = [r for r in records if r["sample"] == key]
        require(len(sites) > 0, f)
        for row in sites:
            for label, model in [("matched", fitted), ("mismatch", control)]:
                equal(row[label + "_Uiso_A2"], model["parameters"][row["site"]], f)
                equal(row[label + "_Rw_percent"], model["Rw_percent"], f)
        result[key] = dict(
            direct_transform_L2=err,
            matched_Rw_percent=fitted["Rw_percent"],
            mismatch_Rw_percent=control["Rw_percent"],
            sites=len(sites),
        )
    return result


def series(root, variant):
    d = directory(root, variant, "series")
    report = read(d / "summary.json")
    a = {(r["T_K"], r["model"]): r for r in report["temperature"]}
    b = {(r["T_K"], r["model"]): r for r in report["reversed_initialization"]}
    require(len(a) == 22 and len(b) == 20 and b.keys() < a.keys(), d)
    for (k, model), row in a.items():
        fit = read(d / f"lmo-{model}-{k}K/fit.json")
        equal(fit["Rw_percent"], row["Rw_percent"], d)
        require(row["converged"] and fit["coordination"][0]["coordination_number"] == 6, d)
        bonds = sorted(c["distance_A"] for c in fit["coordination"][0]["contacts"])
        equal(bonds, [row[f"Mn_O_{i}_A"] for i in range(1, 7)], d)
    require(all(v["converged"] for v in b.values()), d)
    max_delta = max(abs(a[k]["Rw_percent"] - b[k]["Rw_percent"]) for k in b)
    windows = report["cdse_windows"]
    damp = read(d / "cdse-bulk/fit.json")["parameters"]["pdf.qdamp"]
    for w in windows:
        r = w["rmax_A"]
        folder = d / ("cdse-3nm" if r == 40 else f"cdse-3nm-r{r:g}")
        cfg = read(folder / "input.json")
        fit = read(folder / "fit.json")
        equal(cfg["pdf"]["qdamp"], damp)
        equal(fit["parameters"]["pdf.diameter"], 10 * w["diameter_nm"])
        equal(fit["Rw_percent"], w["Rw_percent"])
    long = [r["diameter_nm"] for r in windows if r["rmax_A"] >= 30]
    require(len(long) == 3 and max(long) - min(long) < 0.01, d)
    require(
        [r["coordination_number"] for r in read(d / "gapo4/structure/fit.json")["coordination"]] == [4, 4], d
    )
    joint = read(d / "ni-joint/fit.json")
    sums = np.zeros(2)
    for name, item in joint["datasets"].items():
        x, y, f, w, _ = numeric(d / "ni-joint" / name / "profile.csv").T
        sums += item["weight"] * np.array([(w @ (y - f) ** 2) / (w @ (y * y)), 1.0])
        equal(item["phases"]["Ni"]["parameters"]["pdf.delta2"], joint["parameters"]["@Ni.delta2"])
    equal(100 * np.sqrt(sums[0] / sums[1]), joint["Rw_percent"])
    return dict(
        forward_models=len(a),
        reverse_models=len(b),
        max_reverse_Rw_delta_pp=max_delta,
        cdse_long_window_diameter_nm=[min(long), max(long)],
        joint_ni_Rw_percent=joint["Rw_percent"],
        RMC={k: report["cases"][k]["relative_l2"] for k in ("sf6", "srtio3", "gapo4")},
    )


def controls(root, variant):
    from powdercore import debye

    d = directory(root, variant, "reduction")
    result = read(d / "summary.json")["samples"]
    require(len(result) == 8, d)
    for key, row in result.items():
        for kind in ("gr", "fq"):
            if kind in row:
                calculated = compare(d / key, key, kind)
                equal(calculated["relative_l2"], row[kind]["relative_l2"], key, atol=1.0e-13)
        q, s = numeric(d / key / "sq.csv").T
        qf, f = numeric(d / key / "fq.csv").T
        equal(q, qf, key)
        equal(q * (s - 1.0), f, key)
        for name, entry in row.get("controls", {}).items():
            folder = d / key / (name + "-fit15")
            train = numeric(folder / "profile.csv")
            x, y, p, diff = numeric(folder / "holdout.csv").T
            require(x.min() > train[:, 0].max(), folder)
            equal(y - p, diff, folder)
            equal(100 * rel(y, p), entry["test_Rw_percent"], folder)
            equal(read(folder / "fit.json")["Rw_percent"], entry["train_Rw_percent"])
            equal(read(d / key / (name + "-fit25") / "fit.json")["Rw_percent"], entry["full_Rw_percent"])
        if "controls" in row:
            first, second = row["controls"].values()
            require(first["test_Rw_percent"] > second["test_Rw_percent"], key)
    d = directory(root, variant, "tof")
    stages = read(d / "analysis.json")["stages"]
    for key, s in stages.items():
        f = numeric(d / key / "profile.csv")
        require(s["converged"] and len(f) == s["points"] == 18327, key)
        equal(weighted_rwp(f[:, 1], f[:, 2], f[:, 4]), s["rwp_percent"], key)
        if key not in ("instrument_only", "calibration"):
            equal(f[:, [0, 1, 4]], numeric(d / "instrument_only/profile.csv")[:, [0, 1, 4]], key)
    require(
        stages["size_strain"]["rwp_percent"]
        < stages["size"]["rwp_percent"]
        < stages["instrument_only"]["rwp_percent"],
        d,
    )
    d = directory(root, variant, "cpd")
    cpd = read(d / "summary.json")
    joint = read(d / "joint/fit.json")
    require(len(joint["shared"]) == 14 and joint["points"] == 6319 and joint["converged"], d)
    atoms = []
    sums = np.zeros(2)
    for key, w in joint["weights"].items():
        part = d / "joint" / key
        atoms.append(Crystal.read(part / "refined.cif").atoms)
        x, y, f, b, weight, _ = numeric(part / "profile.csv").T
        sums += w * np.array([weight @ (y - f) ** 2, weight @ (y * y)])
        equal(weighted_rwp(y, f, weight), joint["profiles"][key])
    equal(atoms[0], atoms[1], d)
    equal(100 * np.sqrt(sums[0] / sums[1]), joint["rwp_percent"], d)
    require(cpd["xray_duplicates"]["identical_counts"] == 5999 and cpd["neutron_points"] == 2919, d)
    d = directory(root, variant, "molecular")
    rows = read(d / "summary.json")["fits"]
    require(len(rows) == 10, d)
    for row in rows:
        target = d / f"{row['model']}-{int(row['qmin_A_inverse'])}"
        meta = read(target / "fit.json")
        g = numeric(target / "gr.csv")
        equal(g[:, 1] - g[:, 2], g[:, 3], target)
        equal(
            [p["distance_A"] for p in meta["pairs"]], [row[k] for k in ("S_F_A", "F_F_cis_A", "F_F_trans_A")]
        )
        equal(meta["Rw_percent"], row["Rw_F_percent"])
        require(row["converged"] and 1.54 < row["S_F_A"] < 1.57, target)
    d = directory(root, variant, "series") / "debye"
    q, y = numeric(d / "intensity.csv").T
    mol = EX / read(d / "input.json")["xyz"]
    xyz = [s.split() for s in mol.read_text().splitlines()[2:] if s.strip()]
    direct = debye([r[1:4] for r in xyz], [r[0] for r in xyz], q, method="direct")
    err = rel(direct, y)
    require(err < 1.0e-10, d)
    return dict(
        G_reference_L2={key: row["gr"]["relative_l2"] for key, row in result.items()},
        holdouts={k: v["controls"] for k, v in result.items() if "controls" in v},
        cpd_joint_Rwp_percent=joint["rwp_percent"],
        molecular_fits=len(rows),
        TOF_unique_points=stages["calibration"]["points"] + stages["instrument_only"]["points"],
        TOF_domain_nm={
            k: v["apparent_domain"]["median_nm"] for k, v in stages.items() if "apparent_domain" in v
        },
        Debye_vs_direct_L2=err,
    )


def saxs(root, variant):
    from saxs_series import forward
    from powdercore.jobs import observed
    from powdercore import Pattern

    d = directory(root, variant, "saxs")
    meta = read(d / "summary.json")
    cfg = meta["config"]
    radii = np.geomspace(*cfg["radius_grid"])
    summary = {}
    for key in ("power", "interaction"):
        fit = meta[key]
        train = meta[key + "-train"]
        for attempt in [fit, train]:
            require(all(x["converged"] for x in attempt["attempts"]), key)
        sums = np.zeros(2)
        out = np.zeros(2)
        n = 0
        for row in cfg["datasets"]:
            name = row["name"]
            p = observed(row, EX / "saxs")
            full = numeric(d / key / name / "profile.csv")
            equal(full[:, [0, 1, 3]], np.c_[p.x, p.y, p.weight], name)
            sums += np.array([p.weight @ full[:, -1] ** 2, p.weight @ p.y**2])
            z = fit["datasets"][name]["parameters"]
            for field in fit["shared"]:
                equal(z[field], fit["parameters"][field])
            equal(forward(p, radii, z, p.x[0]), full[:, 2], name, atol=1.0e-7)
            folder = d / (key + "-train") / name
            test = numeric(folder / "prediction/profile.csv")
            sub = numeric(folder / "profile.csv")
            require(not np.intersect1d(sub[:, 0], test[:, 0]).size, folder)
            combined = np.vstack((sub, test))
            table = combined[np.argsort(combined[:, 0])]
            equal(table[:, [0, 1, 3]], full[:, [0, 1, 3]], folder)
            seen = Pattern(test[:, 0], test[:, 1], 1.0 / np.sqrt(test[:, 3]))
            v = train["datasets"][name]
            calc = forward(seen, radii, v["parameters"], v["reference_q_A_inverse"])
            equal(calc, test[:, 2], name, atol=1.0e-7)
            out += np.array([test[:, 3] @ test[:, 4] ** 2, test[:, 3] @ test[:, 1] ** 2])
            n += len(test)
        equal(100 * np.sqrt(sums[0] / sums[1]), fit["rwp_percent"])
        equal(100 * np.sqrt(out[0] / out[1]), train["held_out_Rwp_percent"])
        summary[key] = dict(
            median_nm=fit["parameters"]["median_radius_A"] / 10,
            rwp_percent=fit["rwp_percent"],
            held_out_percent=train["held_out_Rwp_percent"],
            held_out_points=n,
        )
    require(summary["interaction"]["held_out_percent"] < summary["power"]["held_out_percent"], d)
    return summary


def independent(root, variant):
    be = variant.split("-")[1]
    d = directory(root, variant, "gsas")
    gs = read(d / "summary.json")
    rows = []
    for key in ("fixed", "moving"):
        a = gs[key]
        ref = a["reference"]
        row = a["variants"][be]
        x, y, f, rec, w = numeric(d / key / "gsas.csv").T
        t = numeric(d / key / be / "profile.csv")
        r = numeric(d / key / f"gsas_at_{be}.csv")
        equal(t[:, [0, 1, 4]], r[:, [0, 1, 3]], key)
        equal(r[:, [0, 1, 3]], np.c_[x, y, w], key)
        equal(weighted_rwp(y, f, w), ref["recomputed_rwp_percent"])
        equal(weighted_rwp(y, rec, w), ref["rescored_rwp_percent"])
        equal(weighted_rwp(y, t[:, 2], w), row["rwp_percent"])
        equal(weighted_rwp(y, r[:, 2], w), row["gsas_rwp_at_candidate_percent"])
        delta = rel(r[:, 2], t[:, 2])
        equal(delta, row["gsas_vs_native_at_candidate"]["relative_l2"], atol=1.0e-12)
        require(len(x) == 47001 and row["converged"] and row["initial_f2_error"] < 1.0e-8, key)
        if key == "fixed":
            require(ref["converged"] and delta < 1.0e-7 and rel(f, t[:, 2]) < 1.0e-6, key)
        else:
            require(
                delta < 0.002 and abs(row["gsas_rwp_at_candidate_percent"] - row["rwp_percent"]) < 0.01, key
            )
        for stat in (ref, row):
            equal(stat["median_ms"], np.median(stat["samples_ms"]))
        read_ms = a["prepare"]["median_ms"]
        ref_ms = ref["median_ms"]
        our_ms = row["median_ms"]
        plan = row["plan"]["median_ms"]
        equal(ref_ms / our_ms, row["warm_refinement_ratio"])
        equal((read_ms + ref_ms) / (read_ms + plan + our_ms), row["from_gpx_ratio"])
        rows.append(
            dict(
                variant=variant,
                reference="GSAS-II " + gs["gsas_version"],
                case=key,
                reference_converged=ref["converged"],
                reference_R_percent=ref["recomputed_rwp_percent"],
                result_R_percent=row["rwp_percent"],
                reverse_R_percent=row["gsas_rwp_at_candidate_percent"],
                reverse_L2=delta,
                reference_ms=ref_ms,
                fit_ms=our_ms,
                read_ms=read_ms,
                reference_setup_ms=0.0,
                plan_ms=plan,
                warm_ratio=row["warm_refinement_ratio"] if ref["converged"] else None,
                including_setup_ratio=row["from_gpx_ratio"] if ref["converged"] else None,
            )
        )
    d = directory(root, variant, "pdffit")
    pdf = read(d / "summary.json")
    worst = max(v[be]["errors"]["relative_l2"] for v in pdf["forward"])
    require(len(pdf["forward"]) == 6 and worst < 1.0e-10, d)
    for key, a in pdf["fits"].items():
        ref = a["reference"]
        row = a["variants"][be]
        x, y, calc = numeric(d / key / "pdffit2.csv").T
        t = numeric(d / key / f"{be}.csv")
        rev = numeric(d / key / f"reverse-{be}.csv")
        equal(t[:, [0, 1, 3]], np.c_[x, y, calc])
        equal(rev[:, :3], t[:, :3])
        equal(100 * rel(y, calc), ref["Rw_percent"])
        equal(100 * rel(y, t[:, 2]), row["fit"]["Rw_percent"])
        equal(100 * rel(y, rev[:, 3]), row["pdffit2_recalculated_Rw_percent"])
        delta = rel(rev[:, 3], rev[:, 2])
        require(row["fit"]["converged"] and delta < 1.0e-9 and abs(row["delta_Rw_pp"]) < 0.05, key)
        ref_ms = ref["median_ms"]
        setup = ref["setup"]["median_ms"]
        our_ms = row["median_ms"]
        plan = row["setup_ms"]
        equal(ref_ms / our_ms, row["warm_speedup"])
        equal((setup + ref_ms) / (plan + our_ms), row["including_plan_speedup"])
        rows.append(
            dict(
                variant=variant,
                reference="PDFfit2 " + pdf["pdffit2_version"],
                case=key,
                reference_converged=None,
                reference_R_percent=ref["Rw_percent"],
                result_R_percent=row["fit"]["Rw_percent"],
                reverse_R_percent=row["pdffit2_recalculated_Rw_percent"],
                reverse_L2=delta,
                reference_ms=ref_ms,
                fit_ms=our_ms,
                read_ms=0.0,
                reference_setup_ms=setup,
                plan_ms=plan,
                warm_ratio=row["warm_speedup"],
                including_setup_ratio=row["including_plan_speedup"],
            )
        )
    tab = numeric(d / f"scan-{be}.csv")
    base = numeric(d / "scan-pdffit2.csv")
    require(len(base) == 256, d)
    equal(tab, base, d)
    return dict(
        max_forward_L2=worst,
        scan_max_Rw_difference_pp=np.max(abs(tab[:, 2] - base[:, 2])),
        scan_speedup=pdf["scan"]["variants"][be]["scores_speedup"],
    ), rows


def main(root):
    out = dict(variants={}, tests={})
    curves = {}
    repeat_rows = []
    powder_rows = []
    combined_rows = []
    all_rows = []
    timings = []
    coordinates, coordinate_rows = write_coordinates(root)
    primary = [r["rms_A"] for r in coordinate_rows if r["primary"]]
    secondary = [r["rms_A"] for r in coordinate_rows if not r["primary"]]
    controls_sugar = write_controls(root, coordinates)
    for host in ("macos", "workstation"):
        log = (root / host / "tests/pytest.log").read_text()
        count = re.search(r"(\d+) passed in ([.\d]+)s", log)
        require(count and not re.search(r"(failed|errors?|skipped)\b", log, re.I), host)
        out["tests"][host] = int(count[1])
    for v in VARIANTS:
        records, rows = powder(root, v, coordinates[v])
        curves[v], stats = profiles(root, v, records)
        pdf, timing = independent(root, v)
        extra = controls(root, v)
        combined_rows.extend(replay_coupled(directory(root, v, "coupled"), v))
        short = directory(root, v, "repeat") / "8714"
        long = directory(root, v, "structures") / "sucrose"
        duplicate, curves_repeat = check_measurements(short, long)
        duplicate["external_reference"] = coordinate_match(coordinates[v]["sucrose-8714"])
        for direction in duplicate["cross_prediction"]:
            number = direction["target"]
            x, y, f = numeric((short if number == 8714 else long) / "final/profile.csv").T[:3]
            pred = curves_repeat[number]
            columns(
                short.parent / f"transfer-{number}.csv",
                "two_theta_deg,observed,own,transferred,residual_transfer",
                x,
                y,
                f,
                pred,
                y - pred,
            )
            repeat_rows.append(
                dict(
                    variant=v,
                    source=direction["source"],
                    target=number,
                    exposure_s_per_point=0.05 if number == 8714 else 0.2,
                    points=direction["points"],
                    direct_Rwp_percent=direction["direct_Rwp_percent"],
                    transferred_Rwp_percent=direction["transferred_Rwp_percent"],
                    matched_sites=duplicate["assignment"]["sites"],
                    heavy_rms_A=duplicate["assignment"]["rms_A"],
                    heavy_max_A=duplicate["assignment"]["max_A"],
                    matched_bonds=duplicate["bonds"],
                    target_external_RMSD_A=coordinates[v]["sucrose-8714" if number == 8714 else "sucrose"][0][
                        "rms_A"
                    ],
                )
            )
        out["variants"][v] = dict(
            repeated_sucrose=duplicate,
            powder=records,
            series=series(root, v),
            pdffit2=pdf,
            saxs=saxs(root, v),
            windows=window_check(root, v),
            **extra,
        )
        powder_rows.extend(rows)
        all_rows.extend(stats)
        timings.extend(timing)
        print(v, len(rows) + 1, "structures,", len(stats), "profiles; independent checks passed", flush=True)
    pairs = cross(curves)
    native = [r for r in pairs if not r["external_host_operator"]]
    workstation = [r for r in native if r["reference"] == VARIANTS[1]]
    require(len(primary) == len(powder_rows) + len(VARIANTS), "missing coordinate comparison")
    require(len(secondary) == len(VARIANTS) * 3, "missing second crystal reference")
    out["totals"] = dict(
        structures=len(powder_rows) + len(VARIANTS),
        unique_powder_materials=len(CASES),
        powder_measurements_per_variant=len(CASES) + 1,
        coordinate_main_count=len(primary),
        coordinate_main_min_RMSD_A=min(primary),
        coordinate_main_max_RMSD_A=max(primary),
        coordinate_secondary_count=len(secondary),
        coordinate_secondary_max_RMSD_A=max(secondary),
        sugar_fixed_coordinate_curves=sum(len(r["curves"]) for r in controls_sugar.values()),
        bragg_pdf_fits=len(combined_rows),
        bragg_pdf_max_reload_L2=max(
            max(row["bragg_reload_L2"], row["gr_reload_L2"]) for row in combined_rows
        ),
        profile_tables=len(all_rows),
        expanded_cifs=sum(row["cif_count"] for row in all_rows),
        max_ASE_Gemmi_distance_A=max(row["max_cif_delta_A"] or 0 for row in all_rows),
        max_structure_reload_L2=max(
            [row["profile_reload_relative_L2"] for row in powder_rows]
            + [w["repeated_sucrose"]["reconstructed_profile_relative_l2"] for w in out["variants"].values()]
        ),
        native_max_L2=max(v["relative_L2"] for v in native),
        native_max_delta_pp=max(v["absolute_difference_pp"] for v in native),
        cuda_vs_workstation_cpu_max_L2=max(v["relative_L2"] for v in workstation),
        cuda_vs_workstation_cpu_max_delta_pp=max(v["absolute_difference_pp"] for v in workstation),
    )
    write(root / "sucrose.csv", repeat_rows)
    write(root / "coupled.csv", combined_rows)
    write(root / "powder.csv", powder_rows)
    write(root / "profiles.csv", all_rows)
    write(
        root / "scattering.csv",
        [
            r
            for r in all_rows
            if r["profile"].startswith(("series/", "reduction/", "molecular/", "saxs/", "windows/"))
            or (r["profile"].startswith("coupled/") and r["profile"].endswith("/gr/profile.csv"))
        ],
    )
    write(root / "cross_backend.csv", pairs)
    write(root / "references.csv", timings)
    dump(root / "audit.json", out)
    print(out["totals"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=EX.parent / "results", type=Path)
    args = p.parse_args()
    set_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        main(args.root)
