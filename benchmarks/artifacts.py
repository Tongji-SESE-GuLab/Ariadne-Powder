"""Re-open saved structures, independently expand sites and reconstruct curves."""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

from powdercore import Crystal, FixedPlan, Instrument
from powdercore.fit import weighted_rwp
from powdercore.jobs import observed
from powdercore.solution import _extra
from powdercore.wyckoff import valid_coordination


def read(path):
    return Path(path).read_text(encoding="utf-8")


def read_json(path):
    return json.loads(read(path))


def cif_check(path):
    from ase.io import read as ase_read

    crystal = Crystal.read(path)
    ase = ase_read(str(path), format="cif", store_tags=False)
    xyz, idx = crystal.expanded()
    chemical = np.array([crystal.sites[i].element for i in idx])
    expected = ase.get_scaled_positions()
    if sorted(chemical) != sorted(ase.get_chemical_symbols()):
        raise ValueError(f"expanded chemical formula mismatch for {path}")
    np.testing.assert_allclose(ase.cell.cellpar(), crystal.cell, atol=1.0e-9, rtol=1.0e-10)
    # Consistency test at zero separation modulo one lattice vector. No
    # minimum-image approximation is used for coordination or chemistry.
    sep = xyz[:, None] - expected
    distances = np.linalg.norm((sep - np.rint(sep)) @ np.array(crystal.unit.orth.mat).T, axis=2)
    distances[chemical[:, None] != np.array(ase.get_chemical_symbols())] = np.inf
    i, j = linear_sum_assignment(distances)
    error = float(distances[i, j].max())
    if error > 1.0e-7:
        raise ValueError(f"expanded positions mismatch for {path}: {error}")
    return crystal, dict(expanded_sites=len(idx), max_ASE_Gemmi_distance_A=error)


def audit_structure(folder, base, *, config_name=None):
    cfg = read_json(folder / "input.json")
    if cfg != read_json(base / ((config_name or folder.name) + ".json")):
        raise ValueError("changed structure case config")
    model = read_json(folder / "final/fit.json")
    c, record = cif_check(folder / "final/refined.cif")
    inst = Instrument(**read_json(folder / "pawley.json")["instrument"])
    p = observed(cfg, base)
    table = np.loadtxt(folder / "final/profile.csv", delimiter=",", skiprows=1)
    for col, target in zip([0, 1, 4, 5], [p.x, p.y, p.weight, table[:, 1] - table[:, 2]]):
        np.testing.assert_allclose(table[:, col], target, rtol=1.0e-11, atol=1.0e-8)
    q = model["parameters"]
    terms = cfg.get("terms", 6)
    plan = FixedPlan.build(p, c, inst, terms=terms, backend="cpu", compress=False)
    B = plan.B
    if cfg.get("broad_background"):
        B = np.vstack([B, _extra(p.x, cfg["broad_background"])])
    bg = np.array([q[f"bg{i}"] for i in range(len(B))]) @ B
    y = plan.profile(plan.start, q["scale"]) + bg
    rel = float(np.linalg.norm(y - table[:, 2]) / np.linalg.norm(table[:, 2]))
    fit = weighted_rwp(p.y, y, p.weight)
    np.testing.assert_allclose(bg, table[:, 3], rtol=1e-11, atol=1.0e-9)
    if rel > 1.0e-7 or abs(fit - model["rwp_percent"]) > 1e-6:
        raise ValueError(f"saved profile differs from reloaded CIF: {folder} {rel} Rwp {fit}")
    if not model["converged"] or not valid_coordination(c, cfg["solution"]):
        raise ValueError(f"final structure failed {folder}")
    record.update(
        reconstructed_profile_relative_l2=rel,
        reconstructed_Rwp_percent=fit,
        absolute_Rwp_difference_pp=abs(fit - model["rwp_percent"]),
    )
    return record, table


if __name__ == "__main__":
    import argparse
    from threadpoolctl import threadpool_limits
    from powdercore import set_threads

    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    parser = p.parse_args()
    base = Path(__file__).resolve().parents[1] / "examples" / "structure"
    set_threads(4)
    with threadpool_limits(1, user_api="blas"):
        for key in read_json(parser.directory / "summary.json")["cases"]:
            print(key, audit_structure(parser.directory / key, base)[0], flush=True)
