"""Independent 100 K sucrose measurements. Only read the other solution after both searches."""

from pathlib import Path
from dataclasses import replace
import numpy as np

from powdercore import Crystal, FixedPlan, Instrument
from powdercore.fit import weighted_rwp
from powdercore.jobs import observed
from artifacts import audit_structure, read_json as read
from coordinates import match_rows

EX = Path(__file__).resolve().parents[1] / "examples"


def check_measurements(short, long):
    a, b = read(short / "input.json"), read(long / "input.json")
    assert a == read(EX / "repeat/sucrose.json") and b == read(EX / "structure/sucrose.json")
    if a != dict(b, data="11bmb_8714.fxye", instrument="11bmb_8714.prm") or "cif" in a or "cell" in a:
        raise ValueError("unmatched search protocol")
    certificate, _ = audit_structure(short, EX / "repeat", config_name="sucrose")
    x, y = (Crystal.read(k / "final/refined.cif") for k in (short, long))
    first, second = (read(k / "solution.json") for k in (short, long))
    if x.composition != y.composition or x.sg.number != 4 or y.sg.number != 4:
        raise ValueError("sucrose composition or space group")
    match = match_rows(
        x,
        [
            dict(label=r.label, element=r.element, x=r.xyz[0], y=r.xyz[1], z=r.xyz[2])
            for r in y.sites
            if r.element != "H"
        ],
    )
    idmap = {r["label"]: r["reference"] for r in match["assignments"]}
    mapped = {frozenset(idmap[i] for i in e) for e in first["molecular_fit"]["edges"]}
    expected = {frozenset(e) for e in second["molecular_fit"]["edges"]}
    if (
        len(idmap) != 23
        or mapped != expected
        or len(mapped) != 24
        or not all(
            u["molecular_fit"]["final_stereo_match"] and u["pawley_converged"] and u["final_converged"]
            for u in [first, second]
        )
    ):
        raise ValueError("sucrose chemistry not recovered")
    if match["rms_A"] > 0.10 or match["max_A"] > 0.2:
        raise ValueError("inspect solutions separately")
    # Only scale and polynomial terms are linear fits to the other exposure.
    rows = []
    curves = {}
    for num, src, base, folder, source, target, cfg in [
        (8714, 8716, "repeat", short, y, x, a),
        (8716, 8714, "structure", long, x, y, b),
    ]:
        data = observed(cfg, EX / base)
        paw = read(folder / "pawley.json")
        model = FixedPlan.build(
            data,
            replace(source, cell=target.cell),
            Instrument(**paw["instrument"]),
            terms=cfg["terms"],
            compress=False,
        )
        peaks = model.profile(model.start)
        block = np.vstack((peaks, model.B)).T
        w = np.sqrt(data.weight)
        pars, _, rank, _ = np.linalg.lstsq(block * w[:, None], data.y * w, rcond=None)
        pred = block @ pars
        delta = weighted_rwp(data.y, pred, data.weight)
        own = read(folder / "final/fit.json")["rwp_percent"]
        if not (pars[0] > 0 and rank == 1 + cfg["terms"] and delta < own + 3.0):
            raise ValueError(f"check atomic transfer {num} {delta}")
        rows.append(
            dict(
                source=src,
                target=num,
                points=len(pred),
                transferred_Rwp_percent=delta,
                direct_Rwp_percent=own,
                linear_coefficients=pars.tolist(),
            )
        )
        curves[num] = pred
    summary = dict(
        assignment=match,
        bonds=len(mapped),
        indexed=first["indexed_peaks"],
        Rwp_percent=first["final_rwp_percent"],
        seconds=read(short / "run.json")["wall_seconds"],
        Pawley_Rwp_percent=first["pawley_rwp_percent"],
        cell_A_deg=x.cell,
        cell_relative_change=np.array(x.cell[:3]) / y.cell[:3] - 1,
        cross_prediction=rows,
        **certificate,
    )
    return summary, curves
