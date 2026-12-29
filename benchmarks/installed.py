"""Compare the installed package to archived profiles from an external working directory."""

from pathlib import Path
import argparse
import sys
import re
from urllib.parse import unquote
import json
import numpy as np
import powdercore
from powdercore.jobs import run_job, dump, load_config
from powdercore.view import report
from powdercore.cli import hardware
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"


def replay_saxs_starts(backend, host):
    """Test all archived starting points without changing bounds, unlike reinitializing the model."""
    from powdercore.jobs import observed

    cfg, base = load_config(EX / "saxs/joint.json")
    pats = {e["name"]: observed(e, base) for e in cfg["datasets"]}
    fit_dir = ROOT / "results" / host / ("saxs" if host == "macos" else "saxs-" + backend) / "interaction"
    ref = json.loads((fit_dir / "fit.json").read_text())
    plan = powdercore.JointSAXS(pats, np.geomspace(*cfg["radius_grid"]), backend=backend, **cfg["initial"])
    best = None
    runs = []
    for a in ref["attempts"]:
        start = plan.start.copy()
        start[:2] = a["median"], a["sigma"]
        for ix in plan.maps:
            start[ix[-4]] = a["power"]
        r, curves = plan.fit(start=start)
        if not r["converged"]:
            raise ArithmeticError("joint SAXS fit did not converge")
        np.testing.assert_allclose(r["rwp_percent"], a["rwp_percent"], rtol=0, atol=1e-8)
        err = {}
        for k, f in curves.items():
            saved = np.loadtxt(fit_dir / k / "profile.csv", delimiter=",", skiprows=1)[:, 2]
            err[k] = float(np.linalg.norm(f - saved) / np.linalg.norm(saved))
        runs.append(
            dict(
                start=[a["median"], a["sigma"], a["power"]],
                Rwp_percent=r["rwp_percent"],
                max_profile_relative_L2=max(err.values()),
                median_radius_A=r["parameters"]["median_radius_A"],
            )
        )
        if not best or r["weighted_sse"] < best[0]:
            best = r["weighted_sse"], len(runs) - 1
    j = best[1]
    if runs[j]["max_profile_relative_L2"] > 1e-8:
        raise ArithmeticError("check matched SAXS starts")
    return dict(selected_index=j, trials=runs)


def check(directory, backend, host, threads):
    directory.mkdir(parents=True, exist_ok=False)
    prefix = Path(sys.prefix).resolve()
    lib = Path(powdercore.__file__).resolve().parent
    if not lib.is_relative_to(prefix) or lib.is_relative_to(ROOT / "src"):
        raise RuntimeError("install the wheel in its own virtual environment")
    for resource in ("ui/report.js", "ui/report.css", "ui/report.html", "kernels.cu"):
        if not (lib / resource).is_file():
            raise RuntimeError("missing " + resource)
    for component in re.findall('^#include "([^"]+)"', (lib / "kernels.cu").read_text(), re.M):
        if not (lib / component).is_file():
            raise RuntimeError("missing " + component)
    powdercore.set_threads(threads)
    suffix = "" if host == "macos" else "-" + backend
    info = dict(environment=hardware(backend), imported_from=lib.relative_to(prefix).as_posix(), jobs={})
    table_specs = [
        ("structure/jadarite", "structures", "jadarite/final", "final"),
        ("total/si-ni", "reduction", "si-ni/structure", "structure"),
        ("saxs/joint", "saxs", "interaction", ""),
        ("total/ni", "windows", "ni/structure", "structure"),
        ("pdf/ni-bragg-pdf", "coupled", "unit-12/shared", ""),
    ]
    for name, suite, reference, part in table_specs:
        config = EX / (name + ".json")
        if suite == "windows":
            cfg, base = load_config(config)
            cfg["reduction"].update(window="lorch", transform="chirp")
            for v in [cfg, *cfg["backgrounds"]]:
                v["data"] = str(base / v["data"])
            cfg["fit"]["cif"] = str(base / cfg["fit"]["cif"])
            config = directory / "lorch.json"
            dump(config, cfg)
        dest = directory / suite
        meta = run_job(config, dest, backend=backend)
        if not meta["converged"] or meta["backend"] != backend:
            raise ValueError(name)
        row = dict(outputs={})
        names = {"saxs": ["L01", "L05", "L10", "L20", "L30", "L40"], "coupled": ["bragg", "gr"]}
        for sample in names.get(suite, [""]):
            path = dest / part / sample / "profile.csv"
            ref = ROOT / "results" / host / (suite + suffix) / reference / sample / "profile.csv"
            y, z = [np.loadtxt(p, delimiter=",", skiprows=1) for p in (path, ref)]
            np.testing.assert_allclose(y[:, [0, 1, -2]], z[:, [0, 1, -2]], rtol=1e-11, atol=1e-9)
            rel = float(np.linalg.norm(y[:, 2] - z[:, 2]) / np.linalg.norm(z[:, 2]))
            if rel > 1e-5:
                raise ArithmeticError((name, sample, rel))
            row["outputs"][sample or name] = dict(rows=len(y), relative_L2=rel)
        view = directory / (suite + ".html")
        result = report(dest, view)
        doc = view.read_text(encoding="utf8")
        data = json.loads(re.search('id="dataset">(.+?)</script>', doc).group(1))
        items = [v for g in data["groups"] for v in g["items"]]
        if not items or len(items) != result["tables"]:
            raise ArithmeticError("invalid report")
        for item in items:
            for label, url in item["files"]:
                if not (view.parent / unquote(url)).is_file():
                    raise FileNotFoundError(label)
        row["report_views"] = len(items)
        info["jobs"][suite] = row
        print(backend, name, row, flush=True)
    info["saxs_starts"] = replay_saxs_starts(backend, host)
    dump(directory / "verification.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--host", required=True, choices=["macos", "workstation"])
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("-o", type=Path, required=True)
    a = parser.parse_args()
    with threadpool_limits(1, user_api="blas"):
        check(a.o, a.backend, a.host, a.threads)
