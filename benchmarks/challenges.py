"""End-to-end known-symmetry structure searches on measured raw profiles.

No final cell, Bragg list, fitted profile or reference atomic coordinates
are given to the search. Acceptance tests below run after the files close.
"""

from pathlib import Path
import argparse
import json
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from powdercore import Crystal, set_threads
from powdercore.jobs import run_job, dump
from powdercore.chemistry import coordination
from powdercore.fit import weighted_rwp
from timing import environment
from coordinates import reference_match

EX = Path(__file__).resolve().parents[1] / "examples"
# Regression thresholds established on the examples. They are not estimates of
# uncertainty, and do not constitute an independent structure-determination test.
CASES = {
    "aminoquinoline": (28, 8.0, dict(C=36, N=8, H=32)),
    "lactose": (28, 10.2, dict(C=24, O=24, H=48)),
    "jadarite": (28, 10.8, dict(Si=4, Na=4, Li=4, B=12, O=32, H=4)),
    "sucrose": (28, 10.5, dict(C=24, O=22, H=44)),
    "pbso4": (28, 8.3, dict(Pb=4, S=4, O=16)),
    "y2o3": (25, 4.3, dict(Y=32, O=48)),
    "rutile": (15, 14.3, dict(Ti=2, O=4)),
    "rod": (18, 6.1, dict(C=72, O=8, N=4, H=68)),
    "cimetidine": (28, 8.6, dict(C=40, N=24, S=4, H=64)),
}


def read(path):
    return json.loads(path.read_text())


def verify(key, folder, *, save=True):
    history = read(folder / "solution.json")
    idx = read(folder / "index.json")
    paw = read(folder / "pawley.json")
    fit = read(folder / "final/fit.json")
    table = np.loadtxt(folder / "final/profile.csv", delimiter=",", skiprows=1)
    rwp = weighted_rwp(table[:, 1], table[:, 2], table[:, 4])
    c = Crystal.read(folder / "final/refined.cif")
    npeaks, limit, composition = CASES[key]
    spec = read(folder / "input.json")["solution"]
    valid = dict(
        fit=bool(fit["converged"] and fit["rwp_percent"] < limit),
        pawley=bool(paw["converged"]),
        indexing=bool(history["indexed_peaks"] >= npeaks),
        composition=(composition == c.composition),
        saved_profile=abs(rwp - fit["rwp_percent"]) < 1e-9,
    )
    if fit["chemistry"] or key in ("lactose", "sucrose", "cimetidine", "rod", "pbso4"):
        valid["restraints"] = bool(fit["chemistry"]) and all(row["accepted"] for row in fit["chemistry"])
    if spec.get("checks"):
        valid["coordination"] = history["coordination_pass"]
    if spec["method"] == "fragment":
        contacts = history["final_contacts"]
        valid["heavy_contacts"] = bool(contacts) and contacts[0]["distance_A"] >= spec.get("min_contact", 2.2)
    row = dict(
        backend=history["backend"],
        points=fit["points"],
        cell=fit["cell"],
        composition=c.composition,
        space_group=fit["space_group"],
        hypotheses=idx["hypotheses"],
        indexed=history["indexed_peaks"],
        observed=len(idx["observed_deg"]),
        pawley_percent=paw["rwp_percent"],
        rwp_percent=fit["rwp_percent"],
        active_bounds=fit["at_bound"],
        pawley_active_bounds=paw["at_bound"],
        timings_seconds=history["timings_seconds"],
        checks=valid,
    )
    if key in ("cimetidine", "rod"):
        match = reference_match(c, EX / "validation" / (key + ".csv"))
        if save:
            dump(folder / "coordinate_validation.json", match)
        valid["reference_rms"] = match["rms_A"] < 0.15 and match["max_A"] < 0.28
        row.update(heavy_atom_rms_A=match["rms_A"], heavy_atom_max_A=match["max_A"])
    if key in ("lactose", "sucrose"):
        valid["stereo"] = history["molecular_fit"]["final_stereo_match"]
    if key in ("lactose", "jadarite"):
        hh = history["geometric_hydrogens"]
        valid["protons"] = hh["final_check"]["accepted"]
        row["before_geometric_h_rwp_percent"] = hh["before_rwp_percent"]
    if key == "jadarite":
        n = coordination(c, {"Li-O": 2.28})[0]
        row["Li_O_A"] = [p["distance_A"] for p in n["contacts"]]
        row["difference_peak_sigma"] = history["missing_site"]["sigma"]
        valid["Li"] = n["coordination_number"] == 4 and row["difference_peak_sigma"] >= 5.0
    if "final_contacts" in history and history["final_contacts"]:
        row["closest_heavy_contact_A"] = history["final_contacts"][0]["distance_A"]
    if "coordination" in history:
        row["coordination"] = {
            k["site"]: [v["distance_A"] for v in k["contacts"]] for k in history["coordination"]
        }
    row["passed"] = all(valid.values())
    return row


def run(key, folder, backend):
    config = EX / "structure" / (key + ".json")
    if "cell" in read(config) or "cif" in read(config):
        raise ValueError("the structure search must start from the raw pattern")
    job = run_job(config, folder, backend=backend)
    record = verify(key, folder)
    record["total_seconds"] = job["wall_seconds"]
    return record


def main(out, backend, threads, cases):
    set_threads(threads)
    out.mkdir(exist_ok=False, parents=True)
    result = dict(environment=environment([backend]), cases={})
    for key in cases:
        try:
            row = run(key, out / key, backend)
            print(
                key,
                row["passed"],
                row["indexed"],
                row["rwp_percent"],
                round(row["total_seconds"], 3),
                flush=True,
            )
        except Exception:
            row = dict(passed=False, error=traceback.format_exc())
            print(key, row["error"], flush=True)
        result["cases"][key] = row
        dump(out / "summary.json", result)
    if not all(r["passed"] for r in result["cases"].values()):
        raise RuntimeError("review failed cases in summary.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-o", type=Path, required=True)
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cases", nargs="+", choices=list(CASES))
    a = p.parse_args()
    with threadpool_limits(1, user_api="blas"):
        main(a.o, a.backend, a.threads, a.cases or list(CASES))
