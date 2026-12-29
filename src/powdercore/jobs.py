"""JSON jobs. File references are relative to the configuration file."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np

from . import (
    __version__,
    num_threads,
    Crystal,
    Pattern,
    Instrument,
    Variable,
    Bond,
    refine,
    PairModel,
    PeriodicPDF,
    isotropic,
    debye,
    pdf_transform,
    normalized_sq,
)
from .scattering import array_module


def _scalar(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(f"unsupported output type {type(v).__name__}")


def dump(path, data):
    Path(path).write_text(
        json.dumps(data, default=_scalar, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def columns(path, header, *arrays):
    matrix = np.column_stack(arrays)
    if not np.isfinite(matrix).all():
        raise ValueError(f"non-finite numeric output for {path}")
    np.savetxt(path, matrix, fmt="%.16g", delimiter=",", header=header, comments="")


def fitted(out, info, p, calculated, axis="two_theta_deg", background=None, weight=None, crystal=None):
    w = p.weight if weight is None else weight
    rest = {} if background is None else {"background": background}
    header = [axis, "observed", "calculated", *rest, "weight", "difference"]
    columns(out / "profile.csv", ",".join(header), p.x, p.y, calculated, *rest.values(), w, p.y - calculated)
    if crystal is not None:
        crystal.write(out / "refined.cif")
    dump(out / "fit.json", info)
    return info


def load_config(path):
    path = Path(path).expanduser().resolve()
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict) or not isinstance(cfg.get("task"), str):
        raise ValueError("expected a JSON object with a task")
    return cfg, path.parent


def variables(cfg):
    table = cfg.get("variables", {})
    if not isinstance(table, dict):
        raise ValueError('expected variables as {"site.x":[lower,upper],...}')
    return [
        Variable(name, **bounds) if isinstance(bounds, dict) else Variable(name, *bounds)
        for name, bounds in table.items()
    ]


def instrument(cfg, base):
    desc = cfg["instrument"]
    inst = Instrument.read(base / desc) if isinstance(desc, str) else Instrument(**desc)
    return replace(inst, **cfg.get("instrument_override", {}))


def observed(cfg, base, select=True):
    p = Pattern.read(base / cfg["data"], unit=cfg.get("unit"), bank=cfg.get("bank"))
    return p.select(*cfg["range"]) if "range" in cfg and select else p


def axis_grid(spec):
    """Inclusive grid [start, stop, count]. Use count rather than accumulating a float step."""
    a, b, n = spec
    if not isinstance(n, int) or not (2 <= n <= 10000000 and np.isfinite([a, b]).all() and a < b):
        raise ValueError("provide [low,high,integer count] for the grid")
    return np.linspace(a, b, n)


def pdf_model(cfg, base, p, backend):
    crystal = Crystal.read(base / cfg["cif"])
    settings = cfg["pdf"]
    kind = cfg.get("model", "pairs")
    if kind == "shells":
        if cfg.get("variables"):
            raise ValueError("shells fits five fixed variables, use pairs for individual variables")
        return PeriodicPDF(crystal, p.x, backend=backend, **settings)
    if kind != "pairs":
        raise ValueError("PDF model must be pairs or shells")
    if cfg.get("isotropic"):
        crystal = isotropic(crystal)
    return PairModel(crystal, p.x, variables(cfg), backend=backend, **settings)


def fit_pdf_job(plan, p, cfg, out, *, start=None):
    from .chemistry import coordination

    args = dict(cfg.get("optimizer", {}))
    if start is not None:
        args["start"] = start
    if isinstance(plan, PeriodicPDF):
        info, calc = plan.fit(p, **args)
        crystal = replace(
            plan.crystal,
            cell=tuple(info["cell_A_deg"]),
            sites=tuple(replace(s, uiso=info["parameters"]["Uiso_A2"], uij=None) for s in plan.crystal.sites),
        )
        info["model"] = "shared_Uiso_and_cell_dilation"
    else:
        info, calc, crystal = plan.fit(p, **args)
        info["model"] = "symmetry_pair_sum"
    if cfg.get("coordination"):
        info["coordination"] = coordination(crystal, cfg["coordination"])
    w = p.weight if args.get("use_sigma") else np.ones_like(p.y)
    return fitted(out, info, p, calc, "r_A", weight=w, crystal=crystal)


def tof_job(cfg, base, out, be):
    """One Pawley fit or an instrumental calibration plus specimen fits."""
    from .tof import TOFInstrument, TOFPawley, read_tof

    c = Crystal.read(base / cfg["cif"])
    if "cell" in cfg:
        c = replace(c, cell=tuple(cfg["cell"]))

    def stage(spec, inst, target):
        p = read_tof(
            base / spec["data"],
            spec.get("range", cfg.get("range")),
            packed=spec.get("packed", cfg.get("packed", False)),
        )
        m = TOFPawley(
            p,
            c,
            inst,
            variables(spec),
            backend=be,
            d_range=cfg["d_range"],
            sample=spec.get("sample"),
            terms=spec.get("terms", cfg.get("terms", 6)),
            order=cfg.get("order", 256),
            estimate_t1=spec.get("estimate_t1", False),
        )
        info, y, bg = m.fit(**spec.get("optimizer", {}))
        info.update(time_unit=cfg.get("time_unit", "input_clock"), data=spec["data"])
        return fitted(target, info, p, y, "tof", background=bg)

    inst = TOFInstrument(**cfg["instrument"])
    if "calibration" not in cfg:
        return stage(cfg, inst, out)
    folder = out / "calibration"
    folder.mkdir()
    sharp = stage(cfg["calibration"], inst, folder)
    if not sharp["converged"]:
        raise ValueError("TOF calibration failed, inspect calibration/fit.json")
    fixed = TOFInstrument(**sharp["instrument"])
    results = {"calibration": sharp}
    for label, spec in cfg["specimens"].items():
        if not label.isidentifier() or label in results:
            raise ValueError("use unique specimen identifiers")
        if set(spec.get("variables", {})) & set(sharp["instrument"]):
            raise ValueError("keep instrument parameters fixed in the specimen fits")
        (out / label).mkdir()
        results[label] = stage(spec, fixed, out / label)
    summary = dict(
        backend=be,
        converged=all(f["converged"] for f in results.values()),
        points=sum(f["points"] for f in results.values()),
        stages={
            key: {k: v for k, v in f.items() if k not in ("lines", "background_coefficients")}
            for key, f in results.items()
        },
    )
    dump(out / "analysis.json", summary)
    return summary


def multipattern_model(cfg, base, be):
    from .multipattern import JointRietveld
    from .refine import MovingModel

    base_crystal = Crystal.read(base / cfg["cif"])
    shared = variables(cfg)
    bank = {}
    weights = {}
    for row in cfg["datasets"]:
        key = row["name"]
        if key in bank or not key.isidentifier():
            raise ValueError("each histogram needs a distinct identifier")
        crystal = replace(base_crystal, cell=tuple(row["cell"])) if "cell" in row else base_crystal
        bank[key] = MovingModel(
            observed(row, base),
            crystal,
            instrument(row, base),
            shared + variables(row),
            terms=row.get("terms", 6),
            backend=be,
            margin=row.get("margin", 0.35),
        )
        weights[key] = row.get("weight", 1.0)
    return JointRietveld(bank, [v.name for v in shared], weights)


def multipattern_job(cfg, base, out, be):
    plan = multipattern_model(cfg, base, be)
    info, results, cov = plan.fit(**cfg.get("optimizer", {}))
    for key, r in results.items():
        r.write(out / key)
    if cov is not None:
        np.savetxt(
            out / "covariance.csv", cov, delimiter=",", header=",".join(info["parameters"]), comments=""
        )
    dump(out / "fit.json", info)
    return info


def bragg_pdf_model(cfg, base, be):
    from .bragg_pdf import BraggPDF
    from .refine import MovingModel

    common = variables(cfg)
    c = Crystal.read(base / cfg["cif"])
    if cfg.get("isotropic"):
        c = isotropic(c)
    b, g = cfg["bragg"], cfg["gr"]
    bragg = MovingModel(
        observed(b, base),
        c,
        instrument(b, base),
        common + variables(b),
        terms=b.get("terms", 6),
        backend=be,
        margin=b.get("margin", 0.35),
    )
    pattern = observed(g, base)
    pair = PairModel(c, pattern.x, common + variables(g), backend=be, **g["pdf"])
    return BraggPDF(
        bragg,
        pair,
        pattern,
        [v.name for v in common],
        weights=(b.get("weight", 1.0), g.get("weight", 1.0)),
        fit_range=g.get("fit_range"),
        use_sigma=g.get("use_sigma", False),
    )


def bragg_pdf_job(cfg, base, out, be):
    from .chemistry import coordination
    from .fit import weighted_rwp

    plan = bragg_pdf_model(cfg, base, be)
    p = plan.pattern
    window = None
    if "holdout" in cfg["gr"]:
        window = p.select(*cfg["gr"]["holdout"])
        idx = (p.x >= window.x[0]) & (p.x <= window.x[-1])
        if (idx & plan.selection).any():
            raise ValueError("holdout must be outside the PDF fit range")
        w = window.weight if plan.use_sigma else np.ones_like(window.x)
        if not w @ (window.y**2) > 0:
            raise ValueError("zero PDF signal in holdout")
    info, bragg, calc, crystal = plan.fit(**cfg.get("optimizer", {}))
    bragg.write(out / "bragg")
    folder = out / "gr"
    folder.mkdir()
    entry = info["gr"]
    entry.update(
        backend=be,
        converged=info["converged"],
        evaluations=info["evaluations"],
        message=info["message"],
        space_group=crystal.group,
    )
    if cfg.get("coordination"):
        entry["coordination"] = coordination(crystal, cfg["coordination"])
        info["bragg"]["coordination"] = coordination(bragg.crystal, cfg["coordination"])
    if window is not None:
        score = weighted_rwp(window.y, calc[idx], w)
        entry["holdout"] = dict(points=len(window.x), range_A=window.x[[0, -1]], Rw_percent=score)
        columns(
            folder / "holdout.csv",
            "r_A,observed,predicted,weight,difference",
            window.x,
            window.y,
            calc[idx],
            w,
            window.y - calc[idx],
        )
    fitted(folder, entry, p, calc, "r_A", weight=plan.pdf_weights, crystal=crystal)
    dump(out / "fit.json", info)
    return info


def powder_job(task, cfg, base, out, be):
    if task == "bragg-pdf":
        return bragg_pdf_job(cfg, base, out, be)
    if task == "refine-joint":
        return multipattern_job(cfg, base, out, be)
    if task == "tof-pawley":
        return tof_job(cfg, base, out, be)
    from .decompose import decompose, mixture

    inst = instrument(cfg, base)
    terms = cfg.get("terms", 6)
    opt = cfg.get("optimizer", {})
    if task == "simulate":
        from .simulate import simulate

        c = Crystal.read(base / cfg["cif"])
        x = axis_grid(cfg["grid"])
        y, lines = simulate(
            c, inst, x, scale=cfg.get("scale", 1.0), background=cfg.get("background", ()), backend=be
        )
        columns(out / "calculated.csv", "two_theta_deg,calculated", x, y)
        info = dict(
            backend=be,
            instrument=asdict(inst),
            cell=list(c.cell),
            space_group=c.group,
            points=len(y),
            lines=lines,
        )
        dump(out / "reflection_list.json", info)
        return info
    p = observed(cfg, base)
    if task in ("index", "pawley"):
        from .solution import locate_cell, fit_cell
    if task == "index":
        info = locate_cell(p, inst, cfg, be)
        dump(out / "index.json", info)
        return info
    if task == "pawley":
        if "cell" in cfg:
            cell = cfg["cell"]
        else:
            index = locate_cell(observed(cfg, base, False), inst, cfg, be)
            dump(out / "index.json", index)
            if not index["solutions"]:
                raise ValueError("no cell solution")
            cell = index["solutions"][cfg.get("cell_rank", 0)]["cell"]
        model = fit_cell(p, inst, cfg, be, cell)
        info, y, bg = model.fit(**cfg["pawley"].get("optimizer", opt))
        return fitted(out, info, p, y, background=bg)
    if task == "mixture":
        phases = [Crystal.read(base / path) for path in cfg["phases"]]
        info, y = mixture(p, phases, inst, terms=terms, backend=be)
        info["backend"] = be
        return fitted(out, info, p, y)
    c = Crystal.read(base / cfg["cif"])
    if task == "decompose":
        method = cfg.get("method", "pawley")
        d = decompose(p, c, inst, method=method, terms=terms, backend=be, **opt)
        info = dict(
            backend=be,
            method=method,
            rwp_percent=d.rwp,
            iterations=d.iterations,
            converged=d.converged,
            lines=[dict(area=float(a), **g) for g, a in zip(d.groups, d.intensities)],
        )
        return fitted(out, info, p, d.calculated, background=d.background)
    if task == "refine":
        bonds = [Bond(**row) for row in cfg.get("bonds", [])]
        r = refine(
            p,
            c,
            inst,
            variables(cfg),
            backend=be,
            terms=terms,
            bonds=bonds,
            margin=cfg.get("margin", 0.35),
            **opt,
        )
        r.write(out)
        return r.summary()
    raise ValueError(f"unknown powder job {task}")


def reciprocal_job(task, cfg, base, out, be):
    if task == "rmc-transform":
        from .rmc import rmc_transform

        reference = base / cfg["reference"] if cfg.get("reference") else None
        r = axis_grid(cfg["r_grid"]) if "r_grid" in cfg else None
        info, q, F, r, ref, calc = rmc_transform(
            base / cfg["data"], reference, backend=be, r=r, **cfg["transform"]
        )
        columns(out / "fq.csv", "Q_A_inverse,F_A_inverse", q, F)
        columns(out / "gr.csv", "r_A,G_A_minus2", r, calc)
        if ref is not None:
            columns(out / "profile.csv", "r_A,observed,calculated,difference", r, ref, calc, ref - calc)
        if "fit" in cfg:
            _reduced_fit(cfg["fit"], base, out, be, r, calc, info)
    elif task == "debye":
        path = base / cfg["xyz"]
        rows = [line.split() for line in path.read_text().splitlines()[2:] if line.strip()]
        if len(rows) != int(path.read_text().splitlines()[0]) or any(len(a) < 4 for a in rows):
            raise ValueError("XYZ must have a count, a comment line and atom coordinates")
        q = axis_grid(cfg["q_grid"])
        y, info = debye(
            [a[1:4] for a in rows],
            [a[0] for a in rows],
            q,
            backend=be,
            return_info=True,
            **cfg.get("options", {}),
        )
        columns(out / "intensity.csv", "Q_A_inverse,I_coherent", q, y)
        info["backend"] = be
    else:
        p = observed(cfg, base)
        q, y = p.x, p.y
        kind = cfg.get("kind", "sq")
        if kind == "coherent":
            y = normalized_sq(q, y, cfg["composition"], cfg.get("radiation", "xray"))
            kind = "sq"
        r = axis_grid(cfg["r_grid"])
        G = pdf_transform(q, y, r, kind=kind, backend=be, **cfg.get("transform", {}))
        columns(out / "gr.csv", "r_A,G_A_minus2", r, G)
        columns(out / "fq.csv", "Q_A_inverse,F_A_inverse", q, (y - 1.0) * q if kind == "sq" else y)
        info = dict(
            backend=be,
            q_points=len(q),
            r_points=len(r),
            Q_range_A_inverse=q[[0, -1]].tolist(),
            r_range_A=r[[0, -1]].tolist(),
            kind=kind,
            Qstep_A_inverse=float(np.min(np.diff(q))),
            mode=cfg.get("radiation", "xray"),
            window=cfg.get("transform", {}).get("window", "none"),
        )
        if "fit" in cfg:
            _reduced_fit(cfg["fit"], base, out, be, r, G, info)
    dump(out / "analysis.json", info)
    return info


def molecular_job(cfg, base, out, be):
    from .molecular import MolecularPDF

    if cfg.get("format") == "rmc":
        from .rmc import read_rmc

        q, signal, _ = read_rmc(base / cfg["data"])
        b = cfg["bbar2_barn"]
        if not 0 < b < np.inf or cfg["molecule"].get("radiation", "neutron") != "neutron":
            raise ValueError("RMC requires a neutron model and positive squared mean length")
        p = Pattern(q, q * signal / b)
    elif cfg.get("format", "fq") == "fq":
        p = observed(cfg, base)
    else:
        raise ValueError("molecular data must be fq or rmc")
    model = MolecularPDF(p.x, backend=be, **cfg["molecule"])
    result, y, w = model.fit(p, q_range=cfg["q_range"], **cfg.get("optimizer", {}))
    # Save every measured point with an explicit zero weight outside the fit.
    fitted(out, result, p, y, "Q_A_inverse", weight=w)
    if "r_grid" in cfg:
        r = axis_grid(cfg["r_grid"])
        g = pdf_transform(p.x, p.y, r, kind="fq", backend=be)
        gi = pdf_transform(p.x, y, r, kind="fq", backend=be)
        columns(out / "gr.csv", "r_A,G_measured_band,G_intramolecular,G_residual", r, g, gi, g - gi)
    return result


def joint_pdf_job(datasets, options, base, out, be, *, flat=False):
    from .joint import JointPDF, PDFDataset, PDFPhase
    from .chemistry import coordination

    entries = []
    for spec, p in datasets:
        phases = tuple(
            PDFPhase(item["name"], pdf_model(item, base, p, be), item.get("share", {}))
            for item in spec["phases"]
        )
        entries.append(
            PDFDataset(spec["name"], p, phases, spec.get("weight", 1.0), spec.get("use_sigma", False))
        )
    plan = JointPDF(entries)
    info, profiles, crystals = plan.fit(**options.get("optimizer", {}))
    for (spec, _), entry in zip(datasets, entries):
        folder = out if flat else out / entry.name
        if not flat:
            folder.mkdir()
        target = info["datasets"][entry.name]
        p = entry.pattern
        curves = profiles[entry.name]
        y = curves.sum(0)
        columns(
            folder / "profile.csv",
            "r_A,observed,calculated,weight,difference",
            p.x,
            p.y,
            y,
            entry.weights,
            p.y - y,
        )
        columns(folder / "phases.csv", "r_A," + ",".join(a.name for a in entry.phases), p.x, curves.T)
        for item in spec["phases"]:
            key = item["name"]
            c = crystals[entry.name][key]
            c.write(folder / f"{key}.cif")
            if item.get("coordination"):
                target["phases"][key]["coordination"] = coordination(c, item["coordination"])
    dump(out / "fit.json", info)
    return info


def _reduced_fit(options, base, out, be, r, gr, info):
    # A measured and a calculated PDF must carry the same termination function.
    # The final sampled Q (not a rounded instrumental setpoint) defines Lorch's first zero.
    lo, hi = info["Q_range_A_inverse"]
    if info.get("low_q") == "constant":
        lo = 0.0
    window = info["window"]

    def matched(item):
        settings = dict(item.get("pdf", {}))
        if settings.setdefault("window", window) != window:
            raise ValueError("the reduction and structural fit must use the same Fourier window")
        settings.setdefault("qmin", lo)
        settings.setdefault("qmax", hi)
        if window == "lorch":
            for field, edge in [("qmin", lo), ("qmax", hi)]:
                if abs(settings[field] - edge) > info.get("Qstep_A_inverse", 0.0) + 1.0e-9:
                    raise ValueError("use the measured Q range for the Lorch window")
                settings[field] = edge
        radiation = info.get("mode", "neutron")
        if radiation in ("xray", "neutron"):
            settings.setdefault("radiation", radiation)
        return dict(item, pdf=settings)

    if "phases" in options:
        options = dict(options, phases=[matched(row) for row in options["phases"]])
    else:
        options = matched(options)
    p = Pattern(r, gr).select(*options["range"])
    target = out / "structure"
    target.mkdir()
    if "phases" in options:
        spec = dict(options, name="reduced")
        result = joint_pdf_job([(spec, p)], options, base, target, be, flat=True)
        info.update(
            Rw_percent=result["Rw_percent"],
            converged=result["converged"],
            phases=result["datasets"]["reduced"]["phases"],
        )
        return
    model = pdf_model(options, base, p, be)
    result = fit_pdf_job(model, p, options, target)
    info.update(
        Rw_percent=result["Rw_percent"], converged=result["converged"], cell_A_deg=result["cell_A_deg"]
    )


def reduction_job(cfg, base, out, be):
    from .reduction import ReductionPlan

    data = observed(cfg, base)
    r = axis_grid(cfg["r_grid"])
    blanks = [(Pattern.read(base / b["data"]), b.get("scale", 1.0)) for b in cfg.get("backgrounds", ())]
    form = Pattern.read(base / cfg["form_factor"]) if "form_factor" in cfg else None
    plan = ReductionPlan(data.x, r, backgrounds=blanks, form_factor=form, backend=be, **cfg["reduction"])
    scale, sq, fq, gr = plan.calculate(data.y)
    columns(out / "sq.csv", "Q_A_inverse,S", plan.q, sq)
    columns(out / "fq.csv", "Q_A_inverse,F_A_inverse", plan.q, fq)
    columns(out / "gr.csv", "r_A,G_A_minus2", r, gr)
    info = dict(**plan.metadata, scale=scale, transfer=plan.last_payload)
    if "fit" in cfg:
        _reduced_fit(cfg["fit"], base, out, be, r, gr, info)
    dump(out / "analysis.json", info)
    return info


def joint_saxs_job(cfg, base, out, be):
    from .saxs_joint import JointSAXS

    patterns = {}
    for row in cfg["datasets"]:
        k = row["name"]
        if k in patterns or not k.isidentifier():
            raise ValueError("use unique SAS pattern names")
        patterns[k] = observed(row, base)
    if len(patterns) < 2:
        raise ValueError("saxs-joint needs two or more curves")
    solver = JointSAXS(
        patterns,
        np.geomspace(*cfg["radius_grid"]),
        backend=be,
        interactions=cfg.get("interactions", True),
        **cfg.get("initial", {}),
    )
    info, curves = solver.fit(**cfg.get("optimizer", {}))
    for key, p in patterns.items():
        bank = out / key
        bank.mkdir()
        fitted(bank, info["datasets"][key], p, curves[key], "Q_A_inverse")
    dump(out / "fit.json", info)
    return info


def scattering_job(task, cfg, base, out, be):
    if task == "saxs-joint":
        return joint_saxs_job(cfg, base, out, be)
    if task == "molecular-fit":
        return molecular_job(cfg, base, out, be)
    if task == "pdf-joint":
        return joint_pdf_job([(row, observed(row, base)) for row in cfg["datasets"]], cfg, base, out, be)
    if task == "pdf-reduce":
        return reduction_job(cfg, base, out, be)
    if task in ("pdf-transform", "debye", "rmc-transform"):
        return reciprocal_job(task, cfg, base, out, be)
    p = observed(cfg, base)
    if task == "pdf-scan":
        from .pair import EnvelopePlan

        model = pdf_model(cfg, base, p, be)
        if not isinstance(model, PairModel):
            raise ValueError("pdf-scan needs a pair model")
        plan = EnvelopePlan(model)
        candidates = np.stack(
            np.meshgrid(axis_grid(cfg["qdamp_grid"]), axis_grid(cfg["diameter_grid"]), indexing="ij"), axis=-1
        ).reshape(-1, 2)
        rw, amp = plan.scores(candidates, p, use_sigma=cfg.get("use_sigma", False))
        columns(out / "scan.csv", "Qdamp_A_inverse,diameter_A,Rw_percent,amplitude", candidates, rw, amp)
        j = int(np.argmin(rw))
        if not amp[j] > 0:
            raise ValueError("no positive PDF amplitude")
        calc = plan.calculate(candidates[j : j + 1])[0] * amp[j]
        info = dict(
            backend=be,
            Rw_percent=float(rw[j]),
            candidates=len(candidates),
            parameters=dict(
                qdamp=float(candidates[j, 0]), diameter=float(candidates[j, 1]), amplitude=float(amp[j])
            ),
        )
        w = p.weight if cfg.get("use_sigma") else np.ones_like(p.x)
        return fitted(out, info, p, calc, "r_A", weight=w)
    if task == "pdf-fit":
        if "phases" in cfg:
            return joint_pdf_job([(dict(cfg, name="measured"), p)], cfg, base, out, be, flat=True)
        return fit_pdf_job(pdf_model(cfg, base, p, be), p, cfg, out)
    from .saxs import SpherePlan, fit_interacting
    from .fit import weighted_rwp

    plan = SpherePlan(p, np.geomspace(*cfg["radius_grid"]), backend=be)
    args = cfg.get("optimizer", {})
    kind = cfg.get("model", "dilute")
    if kind == "hard-sphere":
        info, y = fit_interacting(plan, **args)
    elif kind == "dilute":
        info, y = plan.fit(**args)
    elif kind == "distribution":
        weights, bg, y = plan.distribution(**args)
        info = dict(backend=be, model=kind, background=bg, rwp_percent=weighted_rwp(p.y, y, p.weight))
        columns(out / "distribution.csv", "radius_A,I0_bin", plan.r, weights)
    else:
        raise ValueError("SAXS models are dilute, hard-sphere and distribution")
    return fitted(out, info, p, y, "Q_A_inverse")


def run_job(path, directory, *, backend="cpu", trusted_gpx=False):
    """Execute one fit into a new directory. A GPX file is trusted executable input."""
    t = time.perf_counter()
    cfg, base = load_config(path)
    out = Path(directory)
    if out.exists():
        raise FileExistsError(f"select a new output directory, {out} already exists")
    task = cfg["task"]
    array_module(backend)
    if task == "solve":
        from .solution import solve_powder

        r, history = solve_powder(
            observed(cfg, base, False),
            instrument(cfg, base),
            cfg,
            backend=backend,
            directory=out,
            base_dir=base,
        )
        info = r.summary()
        info.update(indexed_peaks=history["indexed_peaks"], pawley_rwp_percent=history["pawley_rwp_percent"])
    elif task == "gsas":
        if not trusted_gpx:
            raise ValueError("GPX uses Python pickle. Pass --trusted-gpx only for a trusted project")
        import contextlib
        import io
        from .gsas import prepare, from_project, moving_from_project, recalculate

        vary = variables(cfg)
        compile_model = (
            moving_from_project
            if any(v.name.startswith(("cell.", "instrument.")) for v in vary)
            else from_project
        )
        start = Crystal.read(base / cfg["cif"])
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            project = prepare(base / cfg["project"])
            m = compile_model(project, start, vary, backend=backend)
            r = m.fit(**cfg.get("optimizer", {}))
            check, ref = recalculate(project, start, r)
        r.write(out)
        if log.getvalue():
            (out / "gsas.log").write_text(log.getvalue(), encoding="utf-8")
        dump(out / "gsas_check.json", check)
        columns(
            out / "gsas_check.csv",
            "two_theta_deg,observed,powdercore,gsas_at_final,weight,gsas_minus_powdercore",
            r.pattern.x,
            r.pattern.y,
            r.calculated,
            ref,
            r.pattern.weight,
            ref - r.calculated,
        )
        info = r.summary()
        info.update(
            initial_f2_error=m.initial_f2_error,
            initial_profile_error=m.initial_profile_error,
            gsas_rwp_percent=check["gsas_rwp_percent"],
            relative_l2=check["relative_l2"],
        )
    else:
        if task != "refine":
            out.mkdir(parents=True, exist_ok=False)
        if task in (
            "refine-joint",
            "bragg-pdf",
            "tof-pawley",
            "refine",
            "index",
            "simulate",
            "mixture",
            "decompose",
            "pawley",
        ):
            info = powder_job(task, cfg, base, out, backend)
        elif task in (
            "saxs",
            "saxs-joint",
            "molecular-fit",
            "pdf-fit",
            "pdf-joint",
            "pdf-scan",
            "pdf-reduce",
            "pdf-transform",
            "debye",
            "rmc-transform",
        ):
            info = scattering_job(task, cfg, base, out, backend)
        else:
            raise ValueError(f"unknown job {task!r}")
    meta = {
        k: v
        for k, v in info.items()
        if k
        in (
            "points",
            "rwp_percent",
            "Rw_percent",
            "converged",
            "evaluations",
            "at_bound",
            "initial_f2_error",
            "initial_profile_error",
            "pawley_rwp_percent",
            "indexed_peaks",
            "gsas_rwp_percent",
            "correlation",
            "relative_l2",
            "q_points",
            "r_points",
            "atoms",
            "pair_rows",
        )
    }
    if task == "bragg-pdf":
        meta.update(
            bragg_Rwp_percent=info["bragg"]["rwp_percent"], pdf_train_Rw_percent=info["gr"]["Rw_percent"]
        )
        if "holdout" in info["gr"]:
            meta["pdf_test_Rw_percent"] = info["gr"]["holdout"]["Rw_percent"]
    if "solutions" in info:
        meta["candidate_count"] = info.get("admissible_solutions", len(info["solutions"]))
        if meta["candidate_count"]:
            if "selected_groups" in info["solutions"][0]:
                meta["first_groups"] = info["solutions"][0]["selected_groups"]
            meta["first_cell"] = info["solutions"][0]["cell"]
    meta.update(
        task=task,
        version=__version__,
        backend=backend,
        cpu_threads=num_threads(),
        wall_seconds=time.perf_counter() - t,
        config_file=Path(path).name,
    )
    dump(out / "input.json", cfg)
    dump(out / "run.json", meta)
    return meta
