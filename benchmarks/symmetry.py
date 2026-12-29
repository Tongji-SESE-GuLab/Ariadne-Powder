"""Index measured profiles under weaker priors; score the cell only afterwards."""

import argparse
from pathlib import Path
import gemmi
import numpy as np
from threadpoolctl import threadpool_limits
from challenges import CASES, read, EX
from powdercore import set_threads
from powdercore.jobs import dump, run_job
from powdercore.cli import hardware


def reduced(cell, sg):
    g = gemmi.GruberVector(gemmi.UnitCell(*cell), sg.centring_type())
    g.niggli_reduce()
    return np.array(g.parameters)


def score(config, folder, certificate):
    search = read(folder / "index.json")
    expected = gemmi.SpaceGroup(config["space_group"])
    truth = read(certificate / "final/fit.json")
    target = reduced(truth["cell"], expected)
    same = []
    matched = []
    selected = []
    for item in search["solutions"]:
        cell = reduced(item["cell"], gemmi.SpaceGroup(item["space_group"]))
        err = float(np.linalg.norm(target - cell) / np.linalg.norm(target))
        if err < 0.01:
            same.append((item, err))
            if expected.number in item["group_numbers"]:
                matched.append((item, err))
                if any(gemmi.SpaceGroup(g).number == expected.number for g in item["selected_groups"]):
                    selected.append((item, err))

    def best(rows, rank):
        return min((x[0][rank] for x in rows if x[0][rank] is not None), default=None)

    correct = None
    if selected:
        v, err = min(selected, key=lambda x: x[0]["rank_selected"])
        correct = dict(
            rank=v["rank_selected"],
            relative_metric_error=err,
            representative=v["space_group"],
            groups=v["selected_groups"],
            cell=v["cell"],
            predicted_densities=v["density_g_cm3"],
            held_out=v.get("additional_peaks"),
        )
    top = [s for s in search["solutions"] if s["rank_selected"] == 1]
    return dict(
        groups_searched=search["space_groups"],
        classes=search["extinction_classes"],
        hypotheses=search["hypotheses"],
        failed_classes=len(search["failed_classes"]),
        observed=len(search["observed_deg"]),
        held_out=len(search["held_out_deg"]),
        metric_rank_f1=best(same, "rank_f1"),
        metric_rank_recall=best(same, "rank_recall"),
        metric_rank_selected=best(same, "rank_selected"),
        group_rank_f1=best(matched, "rank_f1"),
        group_rank_recall=best(matched, "rank_recall"),
        group_rank_selected=best(selected, "rank_selected"),
        expected_group=expected.xhm(),
        matching=correct,
        prior=search["molecular_crystal"],
        leading_groups=sorted(set(g for s in top for g in s["selected_groups"])),
    )


def main(out, backend, reference, cases):
    out.mkdir(exist_ok=False, parents=True)
    summary = dict(hardware=hardware(backend), cases={})
    for key in cases:
        job = EX / "symmetry" / (key + ".json")
        cfg = read(job)
        if any(k in cfg for k in ("cell", "cif", "space_group", "space_groups", "solution")):
            raise ValueError("unexpected crystal prior")
        meta = run_job(job, out / key, backend=backend)
        # Read the solution and expected symmetry only after indexing.
        row = score(read(EX / "structure" / (key + ".json")), out / key, reference / key)
        row.update(wall_seconds=meta["wall_seconds"])
        summary["cases"][key] = row
        dump(out / "summary.json", summary)
        print(
            key,
            row["groups_searched"],
            row["classes"],
            row["metric_rank_selected"],
            row["group_rank_selected"],
            row["leading_groups"],
            round(meta["wall_seconds"], 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-o", type=Path, required=True)
    p.add_argument(
        "--reference", type=Path, required=True, help="Finished structures directory used only by score()"
    )
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--cases", nargs="+", choices=list(CASES))
    a = p.parse_args()
    set_threads(a.threads)
    with threadpool_limits(1, user_api="blas"):
        main(a.o, a.backend, a.reference, a.cases or list(CASES))
