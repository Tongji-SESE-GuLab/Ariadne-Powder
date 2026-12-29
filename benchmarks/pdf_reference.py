"""Independent forward, nonlinear fit and size-scan comparisons with PDFfit2."""

from __future__ import annotations
import argparse
import io
from importlib import metadata
from pathlib import Path

from diffpy.pdffit2 import PdfFit, output
from threadpoolctl import threadpool_limits
import numpy as np

from powdercore import Crystal, EnvelopePlan, PairModel, isotropic, set_threads
from powdercore.scattering import amplitude_table
from powdercore.jobs import axis_grid, dump, load_config, observed, pdf_model, columns
from timing import compare, measure, timed, speed, statistics, environment

EX = Path(__file__).resolve().parents[1] / "examples"


def pf_structure(c):
    a, idx = c.expanded()
    header = [
        "title",
        "format pdffit",
        "scale 1",
        "sharp 0, 0, 1, 0",
        "spcgr P1",
        "cell " + ", ".join(f"{v:.16g}" for v in c.cell),
        "dcell 0, 0, 0, 0, 0, 0",
        f"ncell 1,1,1,{len(a)}",
        "atoms",
    ]
    for row, i in zip(a, idx):
        s = c.sites[i]
        u = s.uiso
        g = c.metric
        adp = g / np.sqrt(np.outer(g.diagonal(), g.diagonal())) * u
        off = " ".join(f"{adp[i, j]:.17g}" for i, j in [(0, 1), (0, 2), (1, 2)])
        header.extend(
            [
                s.element.upper() + " " + " ".join(f"{q:.16g}" for q in [*row, s.occ]),
                "0 0 0 0",
                f"{u:.16g} {u:.16g} {u:.16g}",
                "0 0 0",
                off,
                "0 0 0",
            ]
        )
    return "\n".join(header) + "\n"


def make_reference(c, r, radiation, qmax, qdamp, delta2, qbroad, diameter=0.0, data=None):
    p = PdfFit(create_intro=False)
    p.read_struct_string(pf_structure(c))
    typ = radiation[0].upper()
    if data is None:
        p.alloc(typ, qmax, qdamp, r[0], r[-1], len(r))
    else:
        p.read_data_lists(typ, qmax, qdamp, r.tolist(), data.tolist(), [1.0] * len(r))
    # Match the scattering table explicitly, leaving all distances, widths,
    # PDF evaluation, Fourier convolution and refinement to the reference.
    for s in c.sites:
        p.set_scat(typ, s.element, float(amplitude_table([s.element], [0], radiation)[0, 0]))
    p.setvar(p.delta2, delta2)
    p.setvar(p.qbroad, qbroad)
    if diameter:
        p.setvar(p.spdiameter, diameter)
    return p


def calculate(p):
    p.calc()
    return np.array(p.getpdf_fit())


def check_forward(backends, repeat):
    rows = []
    for name, typ, max_q, high, size in [
        ("ni", "neutron", 27, 19.5, 0),
        ("pdf/cdse", "xray", 14, 40.0, 30.0),
        ("pdf/LaMnO3-Pbnm", "neutron", 32, 19.5, 0),
    ]:
        c = isotropic(Crystal.read(EX / (name + ".cif")))
        r = np.arange(150, int(high * 100) + 1) * 0.01
        for qmax in (0.0, max_q):
            settings = dict(radiation=typ, qmax=qmax, qdamp=0.03, delta2=1.2, qbroad=0.003, diameter=size)
            p, ref_setup = timed(lambda: make_reference(c, r, **settings))
            ref, ref_time = measure(lambda: calculate(p), repeat=repeat)
            rec = dict(
                crystal=name, settings=settings, points=len(r), pdffit_setup_ms=ref_setup, pdffit2=ref_time
            )
            for backend in backends:
                plan, setup = timed(
                    lambda: PairModel(c, r, [], backend=backend, termination="pdffit", **settings), backend
                )
                y, bench = measure(plan.calculate, backend, repeat=repeat, loops=3)
                err = compare(ref, y)
                bench.update(
                    plan_ms=setup,
                    pair_rows=len(plan.records),
                    errors=err,
                    warm_speedup=speed(ref_time, bench),
                )
                rec[backend] = bench
                if err["relative_l2"] > 1.0e-10:
                    raise ArithmeticError(f"PDFfit2 profile disagreement for {name} {settings} {err}")
            rows.append(rec)
            print(name, qmax, [round(rec[b]["warm_speedup"], 2) for b in backends], flush=True)
    return rows


def reference_fit(model, obs, initial_scale):
    c = model.crystal
    p = make_reference(c, obs.x, model.radiation, model.qmax, **model.global_values, data=obs.y)
    p.constrain(p.dscale, 1)
    p.setpar(1, initial_scale)
    for j, v in enumerate(model.start):
        p.setpar(j + 2, float(v))
    for j, axes in model.groups.items():
        for axis in axes:
            p.constrain(p.lat(axis + 1), j + 2)
    for j, key in model.globals.items():
        p.constrain(getattr(p, "spdiameter" if key == "diameter" else key), j + 2)

    def setconstraint(variable, constant, coeffs):
        active = np.flatnonzero(coeffs)
        if not len(active):
            return
        intercept = float(constant - coeffs @ model.start)
        if len(active) == 1 and coeffs[active[0]] == 1.0 and abs(intercept) < 1.0e-14:
            p.constrain(variable, int(active[0]) + 2)
            return
        expr = f"{intercept:.16f}" + "".join(f"{coeffs[j]:+.16f}*@{j + 2}" for j in active)
        p.constrain(variable, expr)

    xyz, sites = c.expanded()
    B = c.metric
    adp = B / np.sqrt(np.outer(B.diagonal(), B.diagonal()))
    for idx, s in enumerate(sites):
        d = c.orbit[idx, 1:10].reshape(3, 3) @ model.dirs[s, :3]
        for a, method in enumerate((p.x, p.y, p.z)):
            setconstraint(method(idx + 1), xyz[idx, a], d[a])
        for a, b, f in (
            (0, 0, p.u11),
            (1, 1, p.u22),
            (2, 2, p.u33),
            (0, 1, p.u12),
            (0, 2, p.u13),
            (1, 2, p.u23),
        ):
            value = adp[a, b]
            if abs(value) > 1.0e-13:
                setconstraint(f(idx + 1), value * c.sites[s].uiso, value * model.dirs[s, 4])
    return p


def refine_reference(p, k, tol):
    for step in range(1, 101):
        if p.refine_step(tol):
            break
    else:
        raise RuntimeError("PDFfit2 iteration limit reached")
    return step, np.array(p.getpdf_fit()), np.array([p.getpar(i) for i in range(1, k + 2)]), 100 * p.getrw()


def fit_compare(out, key, backends, repeat):
    cfg, base = load_config(EX / "pdf" / (key + ".json"))
    cfg["pdf"].update(termination="pdffit", qmin=0.0)
    cfg["optimizer"] = dict(tol=1.0e-9, iterations=100)
    data = observed(cfg, base)

    def make_model(be):
        return pdf_model(cfg, base, data, be)

    cpu = make_model("cpu")
    names = ["amplitude"] + [v.name for v in cpu.variables]
    tol = cfg["optimizer"]["tol"]
    ref_t = []
    setup = []
    # Project only the linear scale at the initial structure for both starts.
    g = cpu.calculate()
    scale = float(g @ data.y / (g @ g))
    for _ in range(repeat + 1):
        p, t = timed(lambda: reference_fit(cpu, data, scale))
        setup.append(t)
        (steps, curve, params, rw), t = timed(lambda: refine_reference(p, cpu.k, tol))
        ref_t.append(t)
    ycheck = 100 * np.linalg.norm(curve - data.y) / np.linalg.norm(data.y)
    np.testing.assert_allclose(ycheck, rw, rtol=1.0e-10)
    folder = out / key
    folder.mkdir()
    dump(folder / "input.json", cfg)
    columns(folder / "pdffit2.csv", "r_A,G_observed,G_reference", data.x, data.y, curve)
    reference = statistics(ref_t[1:])
    reference.update(
        setup=statistics(setup[1:]),
        Rw_percent=rw,
        initial_scale=scale,
        parameters=dict(zip(names, params)),
        steps=steps,
        first_ms=ref_t[0],
    )
    result = dict(data_points=len(data.x), tol=tol, reference=reference, variants={})
    print("fit", key, "PDFfit2", rw, reference["median_ms"], flush=True)
    for be in backends:
        model, setup_ms = timed(lambda: make_model(be), be)
        fit = lambda: model.fit(data, **cfg["optimizer"])
        _, first_ms = timed(fit, be)
        (info, calc, c), bench = measure(fit, be, warm=0, repeat=max(7, repeat))
        columns(folder / f"{be}.csv", "r_A,observed,calculated,reference", data.x, data.y, calc, curve)
        v = np.array([info["parameters"][n] for n in names])
        # Qbroad and Qdamp enter the model only as their squares.
        for j, n in enumerate(names):
            if n in ("pdf.qbroad", "pdf.qdamp"):
                params[j] = abs(params[j])
        same = (
            compare(curve, model.calculate(params[1:]) * params[0])
            if np.all((params[1:] >= cpu.lower) & (params[1:] <= cpu.upper))
            else None
        )
        # Independent reverse check. Rebuild PDFfit2 from the final cell and all
        # expanded sites to separate minimizer behaviour from model differences.
        fitted = {key.split(".")[1]: val for key, val in info["parameters"].items() if key.startswith("pdf.")}
        back = make_reference(
            isotropic(c), data.x, model.radiation, model.qmax, **{**model.global_values, **fitted}
        )
        reverse = calculate(back) * v[0]
        reverse_error = compare(reverse, calc)
        reverse_rw = 100 * np.linalg.norm(reverse - data.y) / np.linalg.norm(data.y)
        columns(
            folder / f"reverse-{be}.csv",
            "r_A,observed,calculated,pdffit2_at_new_parameters",
            data.x,
            data.y,
            calc,
            reverse,
        )
        bench.update(
            fit=info,
            first_fit_ms=first_ms,
            setup_ms=setup_ms,
            pdffit2_at_fitted_parameters=reverse_error,
            pdffit2_recalculated_Rw_percent=reverse_rw,
            profile_at_reference=same,
            final_profile_delta=compare(curve, calc),
            delta_Rw_pp=info["Rw_percent"] - rw,
            delta_parameters=dict(zip(names, v - params)),
            warm_speedup=speed(reference, bench),
            including_plan_speedup=(reference["setup"]["median_ms"] + reference["median_ms"])
            / (setup_ms + bench["median_ms"]),
        )
        result["variants"][be] = bench
        print(
            "fit",
            key,
            be,
            info["Rw_percent"],
            bench["median_ms"],
            bench["warm_speedup"],
            bench["final_profile_delta"]["relative_l2"],
            info["at_bound"],
            flush=True,
        )
        if (
            not info["converged"]
            or same is None
            or same["relative_l2"] > 1.0e-9
            or reverse_error["relative_l2"] > 1.0e-9
        ):
            raise ArithmeticError("failed same-model validation")
    return result


def amplitudes(values, y):
    dot = np.maximum(values @ y, 0.0)
    power = np.einsum("ij,ij->i", values, values)
    amp = dot / power
    return 100 * np.linalg.norm(y - values * amp[:, None], axis=1) / np.linalg.norm(y), amp


def scan(out, backends, repeat):
    cfg, base = load_config(EX / "pdf/cdse-scan.json")
    obs = observed(cfg, base)
    args = np.stack(
        np.meshgrid(axis_grid(cfg["qdamp_grid"]), axis_grid(cfg["diameter_grid"]), indexing="ij"), axis=-1
    ).reshape(-1, 2)
    c = Crystal.read(base / cfg["cif"])
    p, setup = timed(lambda: make_reference(c, obs.x, "xray", 14.0, 0.03, 1.2, 0.003))

    def grid():
        curves = []
        for q, d in args:
            p.setvar(p.qdamp, float(q))
            p.setvar(p.spdiameter, float(d))
            p.calc()
            curves.append(p.getpdf_fit())
        return np.array(curves)

    calculate(p)
    times = []
    scoring = []
    for _ in range(repeat):
        ref, t = timed(grid)
        (rw, amp), s = timed(lambda: amplitudes(ref, obs.y))
        times.append(t)
        scoring.append(t + s)
    reference = statistics(times)
    reference_scores = statistics(scoring)
    columns(out / "scan-pdffit2.csv", "Qdamp_A_inverse,diameter_A,Rw_percent,amplitude", args, rw, amp)
    result = dict(
        candidates=len(args),
        points_per_curve=len(obs.x),
        setup_reference_ms=setup,
        reference=reference,
        reference_scores=reference_scores,
        variants={},
    )
    print("scan reference", reference["median_ms"], flush=True)
    for be in backends:

        def plan():
            return EnvelopePlan(pdf_model(cfg, base, obs, be))

        m, setup = timed(plan, be)
        y, bench = measure(lambda: m.calculate(args), be, repeat=7)
        (scores, amplitudes0), score = measure(lambda: m.scores(args, obs), be, repeat=7)
        err = compare(ref, y)
        bench.update(
            plan_ms=setup,
            scores=score,
            curve_error=err,
            score_error=compare(rw, scores),
            maximum_amplitude_error=float(np.max(abs(amp - amplitudes0))),
            transfer_scoring=m.last_payload,
            calculation_speedup=speed(reference, bench),
            scores_speedup=speed(reference_scores, score),
            scores_including_plan_speedup=(result["setup_reference_ms"] + reference_scores["median_ms"])
            / (setup + score["median_ms"]),
        )
        result["variants"][be] = bench
        columns(
            out / f"scan-{be}.csv",
            "Qdamp_A_inverse,diameter_A,Rw_percent,amplitude",
            args,
            scores,
            amplitudes0,
        )
        print("scan", be, bench["scores_speedup"], bench["calculation_speedup"], err, flush=True)
        if err["relative_l2"] > 1e-10 or bench["score_error"]["max_absolute"] > 1e-8:
            raise ArithmeticError("disagreement in the PDF scan")
    return result


def main(out, backends, threads, repeat, scans):
    out.mkdir(exist_ok=False, parents=True)
    set_threads(threads)
    output.redirect_stdout(io.StringIO())
    report = dict(environment=environment(backends), pdffit2_version=metadata.version("diffpy.pdffit2"))
    report["forward"] = check_forward(backends, repeat)
    dump(out / "summary.json", report)
    report["fits"] = {}
    for key in ["ni-pdffit", "cdse-bulk", "lmo-Pbnm"]:
        report["fits"][key] = fit_compare(out, key, backends, repeat)
        dump(out / "summary.json", report)
    report["scan"] = scan(out, backends, scans)
    dump(out / "summary.json", report)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("-o", type=Path, required=True)
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--repeat", type=int, default=5)
    a.add_argument("--scans", type=int, default=3)
    a.add_argument("--cuda", action="store_true")
    opts = a.parse_args()
    with threadpool_limits(1, user_api="blas"):
        main(opts.o, ["cpu", "cuda"] if opts.cuda else ["cpu"], opts.threads, opts.repeat, opts.scans)
