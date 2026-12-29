"""Bragg and PDF parameter sharing on independent 300 K nickel experiments."""

from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits
from powdercore import Crystal, PairModel, Instrument, StructurePlan, set_threads
from powdercore.fit import weighted_rwp
from powdercore.jobs import bragg_pdf_job, dump, load_config, observed
from powdercore.pattern import background, profiles
from artifacts import read_json as read
from timing import environment

SOURCE = Path(__file__).resolve().parents[1] / "examples/pdf/ni-bragg-pdf.json"
CHOICES = {
    "separate": (),
    "cell": ("cell.a",),
    "displacement": ("Ni1.Uiso",),
    "shared": ("cell.a", "Ni1.Uiso"),
}
ENDS = (8, 10, 12, 15, 17)


def experiments():
    raw, base = load_config(SOURCE)
    for sigma in (False, True):
        for limit in ENDS:
            for method, keys in CHOICES.items():
                cfg = copy.deepcopy(raw)
                for key in list(cfg["variables"]):
                    if key not in keys:
                        bounds = cfg["variables"].pop(key)
                        for name in ("bragg", "gr"):
                            cfg[name]["variables"][key] = bounds
                g = cfg["gr"]
                g.update(
                    fit_range=[g["range"][0], float(limit)],
                    holdout=[limit + 0.5, g["range"][1]],
                    use_sigma=sigma,
                )
                if limit == 12 and not sigma and method == "shared" and cfg != raw:
                    raise ValueError("unexpected example options")
                yield ("sigma" if sigma else "unit") + f"-{limit}/" + method, cfg, base


def forward_bragg(cfg, base, crystal, info, p):
    """Rebuild the saved angular profile with the separate fixed-factor API."""
    c0 = Crystal.read(base / cfg["cif"])
    spec = cfg["bragg"]
    inst = Instrument(**info["instrument"])
    h, m = Instrument(**spec["instrument"]).reflections(c0, p.x, spec["margin"])
    f = StructurePlan(crystal, h, radiation=inst.radiation, wavelength=inst.wavelength).evaluate()
    x, s, g, mult = inst.peaks(crystal, h, m)
    peaks = profiles(p.x, x, s, g, inst.shl, full=inst.full_tails).apply((mult * f)[None])[0]
    pars = info["parameters"]
    b = np.array([pars[f"bg{i}"] for i in range(spec["terms"])]) @ background(p.x, spec["terms"])
    return pars["scale"] * peaks + b


def forward_gr(cfg, crystal, entry, p):
    settings = dict(cfg["gr"]["pdf"])
    settings.update(entry["resolution"])
    model = PairModel(crystal, p.x, [], **settings)
    return entry["scale"] * model.calculate()


def read_curve(folder):
    return np.loadtxt(folder / "profile.csv", delimiter=",", skiprows=1)


def verify(folder, cfg, base, *, replay=False):
    def equal(a, b):
        np.testing.assert_allclose(a, b, atol=1.0e-9, rtol=1.0e-10, err_msg=str(folder))

    record = read(folder / "fit.json")
    if (
        read(folder / "input.json") != cfg
        or not record["converged"]
        or record["shared"] != list(cfg["variables"])
    ):
        raise ValueError(folder)
    b, p = (observed(cfg[key], base) for key in ("bragg", "gr"))
    bt, gt = (read_curve(folder / key) for key in ("bragg", "gr"))
    cb, cg = (Crystal.read(folder / key / "refined.cif") for key in ("bragg", "gr"))
    for key in ("bragg", "gr"):
        if record[key]["coordination"][0]["coordination_number"] != 12:
            raise ValueError("lost fcc coordination")
    for key in record["shared"]:
        equal(record["bragg"]["parameters"][key], record["gr"]["parameters"][key])
        equal(record["parameters"][key], record["gr"]["parameters"][key])
    for key, c in (("bragg", cb), ("gr", cg)):
        equal(c.cell[:3], record[key]["parameters"]["cell.a"])
        equal(c.sites[0].uiso, record[key]["parameters"]["Ni1.Uiso"])
    equal(bt[:, [0, 1, 4]], np.c_[b.x, b.y, b.weight])
    g = cfg["gr"]
    training = p.select(*g["fit_range"])
    test = p.select(*g["holdout"])
    w = p.weight if g["use_sigma"] else np.ones_like(p.x)
    fit = (p.x >= training.x[0]) & (p.x <= training.x[-1])
    held = (p.x >= test.x[0]) & (p.x <= test.x[-1])
    if (fit & held).any() or test.x[0] - training.x[-1] < 0.499999:
        raise ValueError("overlapping training/test data")
    equal(gt[:, [0, 1, 3]], np.c_[p.x, p.y, w * fit])
    pred = np.loadtxt(folder / "gr/holdout.csv", delimiter=",", skiprows=1)
    equal(pred, np.c_[gt[held, :3], w[held], gt[held, -1]])
    r_b = weighted_rwp(b.y, bt[:, 2], b.weight)
    r_g = weighted_rwp(p.y, gt[:, 2], w * fit)
    r_h = weighted_rwp(test.y, pred[:, 2], w[held])
    combined = float(np.sqrt((r_b**2 + r_g**2) / 2))
    equal(
        [r_b, r_g, r_h, combined],
        [
            record["bragg"]["rwp_percent"],
            record["gr"]["Rw_percent"],
            record["gr"]["holdout"]["Rw_percent"],
            record["Rw_percent"],
        ],
    )
    row = dict(
        bragg_Rwp_percent=r_b,
        train_pdf_Rw_percent=r_g,
        test_pdf_Rw_percent=r_h,
        combined_Rw_percent=combined,
        bragg_a_A=cb.cell[0],
        gr_a_A=cg.cell[0],
        bragg_Uiso_A2=cb.sites[0].uiso,
        gr_Uiso_A2=cg.sites[0].uiso,
        test_points=len(test.x),
        at_bound="|".join(record["at_bound"]),
        evaluations=record["evaluations"],
    )
    if replay:
        for label, curve, target in [
            ("bragg", forward_bragg(cfg, base, cb, record["bragg"], b), bt[:, 2]),
            ("gr", forward_gr(cfg, cg, record["gr"], p), gt[:, 2]),
        ]:
            err = float(np.linalg.norm(target - curve) / np.linalg.norm(target))
            if not err < 1e-8:
                raise ValueError((label, folder, err))
            row[label + "_reload_L2"] = err
    return row


def run(out, backend, threads):
    out.mkdir(exist_ok=False, parents=True)
    set_threads(threads)
    results = []
    for case, cfg, base in experiments():
        dest = out / case
        dest.mkdir(parents=True)
        dump(dest / "input.json", cfg)
        t = time.perf_counter()
        info = bragg_pdf_job(cfg, base, dest, backend)
        dt = time.perf_counter() - t
        dump(
            dest / "run.json",
            dict(task=cfg["task"], backend=backend, wall_seconds=dt, converged=info["converged"]),
        )
        row = verify(dest, cfg, base)
        results.append(dict(case=case, **row))
        if case.endswith("/shared"):
            print(case, row["bragg_Rwp_percent"], row["test_pdf_Rw_percent"], flush=True)
    dump(out / "summary.json", dict(environment=environment([backend]), results=results))
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def replay_all(out, variant):
    previous = read(out / "summary.json")["results"]
    rows = []
    for (case, cfg, base), record in zip(experiments(), previous, strict=True):
        row = verify(out / case, cfg, base, replay=True)
        for name, v in row.items():
            if name.endswith("_reload_L2"):
                continue
            if isinstance(v, str):
                if v != record[name]:
                    raise ValueError("parameter status mismatch")
            else:
                np.testing.assert_allclose(v, record[name], rtol=1.0e-9, atol=1.0e-10)
        if case != record["case"] or read(out / case / "fit.json")["backend"] != variant.split("-")[1]:
            raise ValueError("incorrect index or backend")
        rows.append(dict(variant=variant, case=case, **row))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.o, args.backend, args.threads)
