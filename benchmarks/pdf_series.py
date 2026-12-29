"""Measure multiple experimental PDFs, calibrating bulk CdSe before its nanoparticle."""

from pathlib import Path
import argparse
import csv
import time

import numpy as np
from threadpoolctl import threadpool_limits

from powdercore import set_threads
from powdercore.cli import hardware
from powdercore.jobs import dump, load_config, observed, pdf_model, fit_pdf_job, run_job

EX = Path(__file__).resolve().parents[1] / "examples"
TEMPERATURES = (300, 550, 650, 700, 720, 730, 740, 750, 800, 880, 980)


def record(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out, backend):
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    summary = {"environment": hardware(backend), "cases": {}}
    cases = summary["cases"]
    for case in ("ni-neutron", "ni-xray", "ni-joint", "cdse-bulk", "srtio3", "gapo4", "sf6"):
        cases[case] = run_job(EX / f"pdf/{case}.json", out / case, backend=backend)
        print(case, cases[case], flush=True)
    # Use the just-fitted calibration, including any backend rounding.
    import json

    damp = json.loads((out / "cdse-bulk" / "fit.json").read_text())["parameters"]["pdf.qdamp"]
    summary["calibrated_Qdamp_A_inverse"] = damp
    series = []
    for rmax in (15.0, 20.0, 30.0, 40.0, 44.98):
        cfg, base = load_config(EX / "pdf/cdse-3nm.json")
        cfg["pdf"]["qdamp"] = damp
        cfg["range"][-1] = rmax
        label = "cdse-3nm" if rmax == 40.0 else f"cdse-3nm-r{rmax:g}"
        folder = out / label
        folder.mkdir()
        dump(folder / "input.json", cfg)
        p = observed(cfg, base)
        begin = time.perf_counter()
        plan = pdf_model(cfg, base, p, backend)
        built = time.perf_counter()
        result = fit_pdf_job(plan, p, cfg, folder)
        series.append(
            dict(
                rmax_A=rmax,
                diameter_nm=result["parameters"]["pdf.diameter"] / 10,
                Rw_percent=result["Rw_percent"],
                converged=result["converged"],
                at_bound="|".join(result["at_bound"]),
                setup_seconds=built - begin,
                fit_and_save_seconds=time.perf_counter() - built,
            )
        )
    record(out / "cdse.csv", series)
    summary["cdse_windows"] = series
    print("CdSe", series, flush=True)
    rows = []
    extra = []
    for group in ("Pbnm", "Pm3m"):
        cfg, base = load_config(EX / f"pdf/lmo-{group}.json")
        p = observed(cfg, base)
        begin = time.perf_counter()
        plan = pdf_model(cfg, base, p, backend)
        summary[group + "_setup_seconds"] = time.perf_counter() - begin
        start = None
        for direction, temps in (("up", TEMPERATURES), ("down", TEMPERATURES[-2::-1])):
            for t in temps:
                cfg["data"] = f"{t}K.gr"
                p = observed(cfg, base)
                folder = out / f"lmo-{group}-{t}K"
                begin = time.perf_counter()
                if direction == "up":
                    folder.mkdir()
                    args = dict(cfg)
                    if start is not None:
                        args["optimizer"] = dict(cfg["optimizer"], start=start)
                    dump(folder / "input.json", args)
                    info = fit_pdf_job(plan, p, cfg, folder, start=start)
                else:
                    info, _, crystal = plan.fit(p, start=start, **cfg["optimizer"])
                    from powdercore.chemistry import coordination

                    info["coordination"] = coordination(crystal, cfg["coordination"])
                seconds = time.perf_counter() - begin
                start = [info["parameters"][s.name] for s in plan.variables]
                mn = info["coordination"][0]["contacts"]
                distances = [row["distance_A"] for row in mn]
                if len(distances) != 6:
                    raise RuntimeError(f"expected six Mn-O neighbors, got {len(distances)}")
                d = np.array(distances)
                a, b, c = info["cell_A_deg"][:3]
                row = dict(
                    T_K=t,
                    model=group,
                    parameters=len(info["parameters"]),
                    Rw_percent=info["Rw_percent"],
                    a_A=a,
                    b_A=b,
                    c_A=c,
                    orthorhombic_strain=float(2 * (b - a) / (b + a)),
                    **{f"Mn_O_{i + 1}_A": d[i] for i in range(6)},
                    Mn_O_spread_A=np.ptp(d),
                    octahedral_distortion=float(np.mean((d / d.mean() - 1) ** 2)),
                    Qdamp_A_inverse=info["parameters"]["pdf.qdamp"],
                    converged=info["converged"],
                    at_bound="|".join(info["at_bound"]),
                    evaluations=info["evaluations"],
                    seconds=seconds,
                )
                (rows if direction == "up" else extra).append(row)
                if direction == "up":
                    print(
                        t,
                        group,
                        round(row["Rw_percent"], 5),
                        round(row["Mn_O_spread_A"], 5),
                        "A",
                        row["converged"],
                        row["at_bound"],
                        flush=True,
                    )
    record(out / "temperature.csv", rows)
    record(out / "reverse.csv", extra)
    summary["temperature"] = rows
    summary["reversed_initialization"] = extra
    for key in ("ludox-dilute", "ludox-hard-sphere", "debye"):
        cases[key] = run_job(EX / f"{key}.json", out / key, backend=backend)
    dump(out / "summary.json", summary)
    if not all(r.get("converged", True) for r in [*rows, *extra, *series, *cases.values()]):
        raise RuntimeError("one or more fits did not converge, inspect summary.json")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("-o", "--output", required=True)
    a = p.parse_args()
    set_threads(a.threads)
    with threadpool_limits(limits=1, user_api="blas"):
        run(a.output, a.backend)
