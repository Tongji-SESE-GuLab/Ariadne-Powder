"""Joint Ludox concentration series, matched backgrounds and held-out Q blocks."""

import argparse
from pathlib import Path
import csv
import numpy as np
from threadpoolctl import threadpool_limits
from powdercore import JointSAXS, Pattern, set_threads
from powdercore.cli import hardware
from powdercore.jobs import dump, load_config, observed, fitted
from powdercore.fit import weighted_rwp
from powdercore.saxs import SpherePlan, hard_sphere_sf

EX = Path(__file__).resolve().parents[1] / "examples/saxs"


def forward(pattern, radii, v, q0):
    """Independent array implementation. Use the training reference Q and fitted scales."""
    plan = SpherePlan(pattern, radii, backend="cpu")
    baseline = plan.model(v["median_radius_A"], v["log_sigma"], v["unmodulated_I0"], 0.0)
    if "effective_volume_fraction" in v:
        baseline *= hard_sphere_sf(
            pattern.x, v["effective_hard_sphere_radius_A"], v["effective_volume_fraction"]
        )
    return baseline + v["background"] + v["low_q_amplitude"] * (q0 / pattern.x) ** v["power_exponent"]


def subset(pattern, test):
    return Pattern(pattern.x[test], pattern.y[test], pattern.sigma[test])


def experiment(path, patterns, config, be, correlations, holdout=False):
    # Periodic contiguous groups of five data points, separated by 20 training points.
    masks = {k: (np.arange(len(p.x)) // 5) % 5 == 2 for k, p in patterns.items()}
    data = {k: subset(p, ~masks[k]) for k, p in patterns.items()} if holdout else patterns
    radii = np.geomspace(*config["radius_grid"])
    m = JointSAXS(data, radii, backend=be, interactions=correlations, **config["initial"])
    attempts = []
    best = None
    for median, sigma, power in [(140.0, 0.1, 4.0), (100.0, 0.17, 2.0), (180.0, 0.08, 5.0)]:
        start = m.start.copy()
        start[:2] = median, sigma
        for idx in m.maps:
            start[idx[-4]] = power
        fit, curves = m.fit(start=start)
        attempts.append(
            dict(
                median=median,
                sigma=sigma,
                power=power,
                converged=fit["converged"],
                rwp_percent=fit["rwp_percent"],
                evaluations=fit["evaluations"],
                at_bound=fit["at_bound"],
            )
        )
        if fit["converged"] and (best is None or fit["weighted_sse"] < best[0]["weighted_sse"]):
            best = fit, curves
    if best is None:
        raise ValueError(f"no converged model {path}: {attempts}")
    rec, pred = best
    rec["attempts"] = attempts
    path.mkdir(parents=True)
    norms = []
    for name, p in data.items():
        directory = path / name
        directory.mkdir()
        info = rec["datasets"][name]
        v = info["parameters"]
        np.testing.assert_allclose(pred[name], forward(p, radii, v, p.x[0]), atol=5e-8, rtol=2e-10)
        fitted(directory, info, p, pred[name], "Q_A_inverse")
        if holdout:
            raw = patterns[name]
            test = subset(raw, masks[name])
            f = forward(test, radii, v, p.x[0])
            err = weighted_rwp(test.y, f, test.weight)
            info["held_out_Rwp_percent"] = err
            norms.append((test.weight @ (f - test.y) ** 2, test.weight @ test.y**2))
            target = directory / "prediction"
            target.mkdir()
            fitted(
                target,
                dict(
                    rwp_percent=err,
                    points=len(f),
                    at_bound=[],
                    evaluation="held-out Q, no refit",
                    backend="cpu",
                ),
                test,
                f,
                "Q_A_inverse",
            )
    if norms:
        e, n = np.sum(norms, axis=0)
        rec["held_out_Rwp_percent"] = float(100 * np.sqrt(e / n))
    dump(path / "fit.json", rec)
    return rec


def run(out, be):
    cfg, base = load_config(EX / "joint.json")
    patterns = {v["name"]: observed(v, base) for v in cfg["datasets"]}
    out.mkdir(parents=True, exist_ok=False)
    results = dict(hardware=hardware(be), config=cfg)
    for label, use in [("power", False), ("interaction", True)]:
        for predict in (False, True):
            name = label + ("-train" if predict else "")
            info = experiment(out / name, patterns, cfg, be, use, predict)
            results[name] = info
            print(name, info["rwp_percent"], info.get("held_out_Rwp_percent"), flush=True)
    records = []
    for key, p in patterns.items():
        row = dict(sample=key, nominal_percent=int(key[1:]), points=len(p.x))
        for label, use in [("power", False), ("interaction", True)]:
            single = experiment(out / "independent" / label / key, {key: p}, cfg, be, use)
            row[label + "_Rwp_percent"] = single["rwp_percent"]
            row[label + "_radius_nm"] = single["parameters"]["median_radius_A"] / 10.0
            row["joint_" + label + "_Rwp_percent"] = results[label]["datasets"][key]["rwp_percent"]
            row["predicted_" + label + "_Rwp_percent"] = results[label + "-train"]["datasets"][key][
                "held_out_Rwp_percent"
            ]
        shared = results["interaction"]["datasets"][key]["parameters"]
        row.update(
            effective_volume_fraction=shared["effective_volume_fraction"],
            effective_radius_nm=shared["effective_hard_sphere_radius_A"] / 10.0,
        )
        records.append(row)
    results["samples"] = records
    for metric in ("rwp_percent", "held_out_Rwp_percent"):
        suf = "" if metric == "rwp_percent" else "-train"
        if results["power" + suf][metric] <= results["interaction" + suf][metric]:
            raise ArithmeticError("check matched-background controls")
    with (out / "concentration.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    dump(out / "summary.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    set_threads(a.threads)
    with threadpool_limits(1, user_api="blas"):
        run(a.output, a.backend)
