"""Real GSAS-II RefineCore comparison on 47,001 measured LaB6 channels."""

from __future__ import annotations
import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from threadpoolctl import threadpool_limits

from gsas_driver import make_lab6, EX
from powdercore import Crystal, set_threads
from powdercore import gsas
from powdercore.fit import weighted_rwp
from powdercore.jobs import dump, load_config, variables, columns
from timing import compare, environment, measure, speed, statistics, timed


def unpack(g, initial_x, moving):
    p = g.params
    out = {
        "La1.Uiso": p["0::AUiso:0"],
        "B1.x": initial_x + p["0::dAx:1"],
        "B1.Uiso": p["0::AUiso:1"],
        "scale": p[":0:Scale"],
        **{f"bg{i}": p[f":0:Back;{i}"] for i in range(6)},
    }
    if moving:
        out.update({"cell.a": p["0::A0"] ** (-0.5), "instrument.zero": p[":0:Zero"]})
        out.update({"instrument." + key: p[":0:" + key] for key in "UVWXY"})
    return out


def rescore(project, values, x0):
    """Recalculate the candidate with the original GSAS-II profile code."""
    p = project.clone()
    v = p.params
    v.update(
        {
            "0::AUiso:0": values["La1.Uiso"],
            "0::AUiso:1": values["B1.Uiso"],
            "0::dAx:1": values["B1.x"] - x0,
            ":0:Scale": values["scale"],
            **{f":0:Back;{i}": values[f"bg{i}"] for i in range(6)},
        }
    )
    if "cell.a" in values:
        v["0::A0"] = values["cell.a"] ** -2
        v[":0:Zero"] = values["instrument.zero"]
        for key in "UVWXY":
            v[":0:" + key] = values["instrument." + key]
    p.g.constraints.Dict2Map(v)
    yc, yb = p.profile()
    return np.asarray(yc + yb)


def one_case(work, out, backends, repeat, moving):
    start_x = 0.28 if moving else 0.22
    label = "moving" if moving else "fixed"
    folder = out / label
    folder.mkdir()
    with redirect_stdout(io.StringIO()):
        project, creation = timed(lambda: make_lab6(work, start_x=start_x, moving=moving))
        _, read_time = measure(lambda: gsas.prepare(Path(work) / "lab6.gpx", project.g), repeat=3)
    cfg, _ = load_config(EX / f"lab6-{label}.json")
    vary = variables(cfg)
    c = Crystal.read(Path(work) / "start.cif")
    job = dict(task="gsas", project="lab6.gpx", cif="start.cif", variables=cfg["variables"])
    dump(folder / "job.json", job)
    # Save only the public model and script, never distribute pickle inputs.
    c.write(folder / "start.cif")
    h = next(v for name, v in project.hist.items() if name.startswith("PWDR"))
    x, y, w = (np.asarray(t) for t in h["Data"][:3])
    if len(x) != 47001 or np.any(w <= 0):
        raise ValueError("expected the measured LaB6 reference grid")
    first = project.clone()
    _, first_t = timed(first.refine)
    samples = []
    rvalues = []
    for i in range(repeat):
        g = project.clone()
        (r, cov), t = timed(g.refine)
        samples.append(t)
        rvalues.append(float(r["Rwp"]))
    original = statistics(samples)
    params = unpack(g, start_x, moving)
    calculated = np.asarray(next(v for k, v in g.hist.items() if k.startswith("PWDR"))["Data"][3])
    check = rescore(project, params, start_x)
    rwp = weighted_rwp(y, calculated, w)
    original.update(
        first_refine_ms=first_t,
        reported_rwp_percent=r["Rwp"],
        recomputed_rwp_percent=rwp,
        rescored_rwp_percent=weighted_rwp(y, check, w),
        recalc_difference=compare(calculated, check),
        rwp_samples_percent=rvalues,
        converged=bool(r.get("converged")),
        parameters=params,
        variables=list(g.vary),
        Nvars=int(r["Nvars"]),
        points=len(y),
        chisq=float(r["chisq"]),
        max_cycles=40,
        min_dM_M=1e-10,
    )
    result = dict(project_creation_ms=creation, prepare=read_time, reference=original, variants={})
    columns(
        folder / "gsas.csv", "two_theta_deg,observed,calculated,recall,weight", x, y, calculated, check, w
    )
    print(label, "GSAS-II", original["median_ms"], rwp, original["converged"], flush=True)
    reference_compiled = None
    for backend in backends:
        build = gsas.moving_from_project if moving else gsas.from_project

        def compile_plan():
            return build(project.clone(), c, vary, backend=backend)

        model, first_setup = timed(compile_plan, backend)
        _, first_fit = timed(model.fit, backend)
        _, setup = measure(compile_plan, backend, repeat=3, warm=0)
        z, bench = measure(model.fit, backend, repeat=max(repeat, 9), loops=3)
        z.write(folder / backend)
        if z.at_bound or not z.converged or len(z.params) != original["Nvars"]:
            raise RuntimeError("invalid refinement or active bound")
        recall = rescore(project, z.params, start_x)
        columns(
            folder / f"gsas_at_{backend}.csv", "two_theta_deg,observed,calculated,weight", x, y, recall, w
        )
        bench.update(
            first_plan_ms=first_setup,
            first_fit_ms=first_fit,
            plan=setup,
            warm_refinement_ratio=speed(original, bench),
            warm_plan_and_refinement_ratio=original["median_ms"] / (setup["median_ms"] + bench["median_ms"]),
            from_gpx_ratio=(read_time["median_ms"] + original["median_ms"])
            / (read_time["median_ms"] + setup["median_ms"] + bench["median_ms"]),
            initial_f2_error=model.initial_f2_error,
            initial_profile_error=model.initial_profile_error,
            rwp_percent=z.rwp,
            converged=z.converged,
            evaluations=z.evaluations,
            rwp_absolute_difference_pp=abs(z.rwp - rwp),
            profile_difference=compare(calculated, z.calculated),
            gsas_rwp_at_candidate_percent=weighted_rwp(y, recall, w),
            gsas_vs_native_at_candidate=compare(recall, z.calculated),
            parameter_difference={k: float(val - params[k]) for k, val in z.params.items()},
        )
        if reference_compiled is not None:
            bench["vs_cpu_profile"] = compare(reference_compiled, z.calculated)
        else:
            reference_compiled = z.calculated
        if not moving:
            if bench["profile_difference"]["relative_l2"] > 5.0e-6 or abs(z.rwp - rwp) > 1.0e-6:
                raise ArithmeticError("fixed-profile reference drift")
            rng = np.random.default_rng(7)
            candidates = rng.uniform([0.16, 0, 0], [0.26, 0.02, 0.02], size=(131072, 3))
            (idx, score), sel = measure(lambda: model.scores(candidates, top=10), backend, repeat=5)
            if backend == "cuda":
                sel["transfer"] = dict(model.score_gpu.last_payload)
            fresh = model.scores(candidates[idx])
            np.testing.assert_allclose(fresh, score, atol=2.0e-9, rtol=1.0e-10)
            sel.update(indices=idx, rwp_percent=score, candidates=len(candidates))
            bench["screen"] = sel
        elif backend == "cuda":
            bench["transfer"] = model.graph.last_payload
        result["variants"][backend] = bench
        print(
            label,
            backend,
            bench["median_ms"],
            bench["warm_refinement_ratio"],
            z.rwp,
            "G2 at candidate",
            bench["gsas_rwp_at_candidate_percent"],
            flush=True,
        )
    return result


def run(out, backends, threads, repeat):
    out.mkdir(parents=True, exist_ok=False)
    set_threads(threads)
    result = dict(
        hardware=environment(backends),
        protocol="In-memory RefineCore and compiled fit, fresh default starts, outputs include final full curve and covariance",
    )
    with tempfile.TemporaryDirectory() as folder:
        for key in ["fixed", "moving"]:
            result[key] = one_case(Path(folder) / key, out, backends, repeat, key == "moving")
            dump(out / "summary.json", result)
    from GSASII import GSASIIpath

    result["gsas_version"] = str(GSASIIpath.GetVersionNumber())
    try:
        result["gsas_revision"] = subprocess.check_output(
            ["git", "-C", str(Path(GSASIIpath.__file__).parent), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    dump(out / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.o, ["cpu", "cuda"] if args.cuda else ["cpu"], args.threads, args.repeat)
