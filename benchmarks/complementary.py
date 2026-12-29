"""Transfer a structure solved from X-rays to independent CPD neutron counts."""

from pathlib import Path
import argparse
import numpy as np
from threadpoolctl import threadpool_limits

from coordinates import full_cell_match
from powdercore import Crystal, Pattern, set_threads
from powdercore.chemistry import coordination
from powdercore.jobs import dump, run_job
from powdercore.cli import hardware
from artifacts import read_json

EX = Path(__file__).resolve().parents[1] / "examples"


def run(out, backend):
    data = EX / "cpd"
    out.mkdir(parents=True, exist_ok=False)
    report = {"hardware": hardware(backend)}
    x = Pattern.read(data / "PBSO4.XRA", unit="cdeg")
    raw = Pattern.read(EX / "structure/Pbso4.raw")
    different = np.flatnonzero(x.y != raw.y)
    report["xray_duplicates"] = dict(
        points=len(x.x),
        identical_counts=len(x.y) - len(different),
        max_axis_difference_deg=float(abs(raw.x - x.x).max()),
        changed=[[float(x.x[i]), float(x.y[i]), float(raw.y[i])] for i in different],
    )
    neutron = Pattern.read(data / "PBSO4.CWN", unit="cdeg")
    report["neutron_points"] = len(neutron.x)
    if len(neutron.x) != 2919 or len(different) != 2 or np.any(x.x[different] < 100):
        raise ValueError("check CPD file versions")
    inp = Crystal.read(data / "from-xray.cif")
    report["controls"] = {}
    for key in ("neutron-fixed", "neutron-uiso", "neutron-free", "joint"):
        folder = out / key
        meta = run_job(data / f"{key}.json", folder, backend=backend)
        fit = read_json(folder / "fit.json")
        if not meta["converged"]:
            raise ArithmeticError(f"{key} fit failed to converge")
        target = folder / "neutron" if key == "joint" else folder
        c = Crystal.read(target / "refined.cif")
        oxygen = [i for i, s in enumerate(c.sites) if s.element == "O"]
        d = (c.atoms[oxygen, :3] - inp.atoms[oxygen, :3]) @ np.array(c.unit.orth.mat).T
        bonds = coordination(c, {"S-O": 2.0})[0]["contacts"]
        row = dict(
            rwp_percent=fit["rwp_percent"],
            points=fit["points"],
            at_bound=fit["at_bound"],
            S_O_A=[v["distance_A"] for v in bonds],
            shift_O_rms_A=float(np.sqrt(np.mean(np.sum(d**2, axis=1)))),
        )
        if len(bonds) != 4 or any(not 1.40 < h["distance_A"] < 1.55 for h in bonds):
            raise ArithmeticError(f"{key} sulfate geometry")
        if key == "joint":
            row["profiles"] = fit["profiles"]
            other = Crystal.read(folder / "xray/refined.cif")
            np.testing.assert_allclose(other.atoms, c.atoms, rtol=0, atol=1e-12)
            if len(fit["shared"]) != 14:
                raise AssertionError("unexpected sharing")
        report["controls"][key] = row
        print(key, row["rwp_percent"], row["shift_O_rms_A"], flush=True)
    ref = Crystal.read(data / "PbSO4-Wyckoff.cif")
    report["xray_match"] = full_cell_match(inp, ref)
    report["joint_match"] = full_cell_match(other, ref)
    dump(out / "summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-o", type=Path, required=True)
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    set_threads(a.threads)
    with threadpool_limits(1, user_api="blas"):
        run(a.o, a.backend)
