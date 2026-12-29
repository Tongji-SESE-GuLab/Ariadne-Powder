"""Compare measured intensities to supplied F and G files after reduction.

For two samples also test alternative structural hypotheses at identical r,
then predict an excluded long-distance interval without rescaling.
"""

from pathlib import Path
import argparse
import json
import numpy as np
from threadpoolctl import threadpool_limits
from powdercore import Pattern, set_threads
from powdercore.jobs import run_job, dump, load_config, columns, joint_pdf_job, pdf_model
from powdercore.cli import hardware
from powdercore.fit import weighted_rwp

ROOT = Path(__file__).resolve().parents[1] / "examples" / "total"


def difference(ref, calc):
    scale = float((ref @ calc) / (calc @ calc))
    return dict(
        relative_l2=float(np.linalg.norm(ref - calc) / np.linalg.norm(ref)),
        max_abs=float(abs(ref - calc).max()),
        correlation=float(np.corrcoef(ref, calc)[0, 1]),
        projected_relative_l2=float(np.linalg.norm(ref - scale * calc) / np.linalg.norm(ref)),
        least_squares_amplitude=scale,
    )


def compare(folder, name, kind):
    ref = Pattern.read(ROOT / "reference" / f"{name}.{kind}")
    p = Pattern.read(folder / f"{kind}.csv")
    # Published .fq files have only six significant digits on the Q axis.
    np.testing.assert_allclose(ref.x, p.x, rtol=5.1e-6 if kind == "fq" else 1e-10, atol=1e-10)
    report = difference(ref.y, p.y)
    if report["relative_l2"] >= 1e-4:
        raise ArithmeticError(f"{name}.{kind} unscaled error exceeds the reference tolerance")
    return report


def controls(folder, key, backend, primary):
    fit = load_config(ROOT / (key + ".json"))[0]["fit"]
    data = Pattern.read(folder / "gr.csv").select(*fit["range"])
    if key == "si-ni":
        trials = {"si": fit["phases"][:1], "si-ni": fit["phases"]}
    else:
        cubic = load_config(ROOT.parent / "pdf/batio3-cubic.json")[0]
        trials = {
            "cubic": [dict(cubic, name="BaTiO3", cif="batio3-cubic.cif")],
            "tetragonal": [dict(fit, name="BaTiO3")],
        }
    report = {}
    for name, phases in trials.items():
        prediction = {}
        for high in (25.0, 15.0):
            # Rebuild at the end of the training interval. No data from the
            # holdout enter the scale fit or the instrumental parameters.
            train = data.select(1.55, high)
            spec = dict(name="measured", phases=phases)
            dest = folder / f"{name}-fit{int(high)}"
            dest.mkdir()
            result = joint_pdf_job([(spec, train)], {}, ROOT, dest, backend, flat=True)
            if not result["converged"]:
                raise ArithmeticError(f"{dest} failed to converge")
            if high == 25:
                prediction["full_Rw_percent"] = result["Rw_percent"]
                prediction["full_bounds"] = result["at_bound"]
                continue
            prediction.update(
                train_range_A=[1.55, 15],
                test_range_A=[15.5, 25],
                train_Rw_percent=result["Rw_percent"],
                train_bounds=result["at_bound"],
            )
            predicted = []
            for a in phases:
                record = result["datasets"]["measured"]["phases"][a["name"]]
                full = pdf_model(a, ROOT, data, backend)
                v = [record["parameters"][p.name] for p in full.variables]
                predicted.append(record["amplitude"] * full.calculate(v))
            y = sum(predicted)
            keep = data.x >= 15.5
            columns(
                dest / "holdout.csv",
                "r_A,observed,predicted,difference",
                data.x[keep],
                data.y[keep],
                y[keep],
                (data.y - y)[keep],
            )
            prediction["test_Rw_percent"] = weighted_rwp(data.y[keep], y[keep], np.ones(keep.sum()))
        report[name] = prediction
    simple, full = report.values()
    if abs(full["full_Rw_percent"] - primary) > 1.0e-5:
        raise ArithmeticError("joint and primary solvers disagree")
    if not full["test_Rw_percent"] < simple["test_Rw_percent"]:
        raise ArithmeticError("expected long-distance prediction improvement")
    return report


def main(out, backend, threads):
    out.mkdir(exist_ok=False, parents=True)
    set_threads(threads)
    result = dict(hardware=hardware(backend), samples={})
    for config in sorted(ROOT.glob("*.json")):
        key = config.stem
        folder = out / key
        job = run_job(config, folder, backend=backend)
        row = dict(job=job, gr=compare(folder, key, "gr"))
        if (ROOT / "reference" / f"{key}.fq").exists():
            row["fq"] = compare(folder, key, "fq")
        if (folder / "structure").exists():
            fit = json.loads((folder / "structure" / "fit.json").read_text())
            row["fit"] = {
                x: fit[x]
                for x in ["Rw_percent", "parameters", "at_bound", "converged", "cell_A_deg", "datasets"]
                if x in fit
            }
            if not fit["converged"]:
                raise ArithmeticError(f"{key} failed to converge")
            if key in ("batio3", "si-ni"):
                row["controls"] = controls(folder, key, backend, fit["Rw_percent"])
        result["samples"][key] = row
        print(key, row["gr"]["relative_l2"], job.get("Rw_percent"), flush=True)
        dump(out / "summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-o", type=Path, required=True)
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    with threadpool_limits(1, user_api="blas"):
        main(a.o, a.backend, a.threads)
