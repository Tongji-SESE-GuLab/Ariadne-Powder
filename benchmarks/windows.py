"""Check Lorch-filtered experimental PDFs using identical data for both structural fits.

The explicitly mismatched control is an intentional diagnostic. It estimates
how a rectangular model response can bias displacements inferred from a PDF
whose high-Q oscillations have been attenuated.
"""

import argparse
from pathlib import Path
import csv
import numpy as np
from threadpoolctl import threadpool_limits
from powdercore import Pattern, set_threads
from powdercore.cli import hardware
from powdercore.jobs import reduction_job, load_config, dump, fit_pdf_job, pdf_model, joint_pdf_job
from artifacts import read_json

BASE = Path(__file__).resolve().parents[1] / "examples/total"
SAMPLES = ("ni", "si-ni", "ceo2", "pt", "sapphire", "batio3")


def replay(folder):
    """Direct scalar trapezoidal quadrature from the saved, unwindowed F(Q)."""
    q, fq = np.loadtxt(folder / "fq.csv", delimiter=",", skiprows=1).T
    r, gr = np.loadtxt(folder / "gr.csv", delimiter=",", skiprows=1).T
    d = np.diff(q)
    coeff = (np.r_[d[0], d[:-1] + d[1:], d[-1]] / np.pi) * fq
    t = q * np.pi / q[-1]
    positive = t > 0
    coeff[positive] *= np.sin(t[positive]) / t[positive]
    model = np.concatenate([np.sin(v[:, None] * q) @ coeff for v in np.array_split(r, 24)])
    return float(np.linalg.norm(model - gr) / np.linalg.norm(gr))


def run(out, be):
    out.mkdir(parents=True)
    rows = []
    for key in SAMPLES:
        cfg, _ = load_config(BASE / (key + ".json"))
        cfg["reduction"].update(window="lorch", transform="chirp")
        root = out / key
        root.mkdir()
        dump(root / "input.json", cfg)
        info = reduction_job(cfg, BASE, root, be)
        ref = read_json(root / "structure/fit.json")
        err = replay(root)
        options = cfg["fit"]
        p = Pattern.read(root / "gr.csv").select(*options["range"])
        control = root / "rectangular-control"
        control.mkdir()
        # Change only the response, retaining the exact same Q range and intensities.
        for phase in options.get("phases", [options]):
            phase["pdf"].update(
                window="none", qmin=info["Q_range_A_inverse"][0], qmax=info["Q_range_A_inverse"][1]
            )
        dump(control / "model.json", options)
        if "phases" in options:
            result = joint_pdf_job(
                [(dict(options, name="reduced"), p)], options, BASE, control, be, flat=True
            )
        else:
            result = fit_pdf_job(pdf_model(options, BASE, p, be), p, options, control)
        if not (ref["converged"] and result["converged"] and err < 1e-10):
            raise ValueError((key, ref["message"], result["message"], err))
        record = dict(
            sample=key,
            Qmax_A_inverse=info["Q_range_A_inverse"][1],
            direct_transform_L2=err,
            matched_Rw_percent=ref["Rw_percent"],
            mismatch_Rw_percent=result["Rw_percent"],
            matched_bounds="|".join(ref["at_bound"]),
            mismatch_bounds="|".join(result["at_bound"]),
        )
        for k, value in ref["parameters"].items():
            if k.endswith(".Uiso"):
                rows.append(
                    dict(**record, site=k, matched_Uiso_A2=value, mismatch_Uiso_A2=result["parameters"][k])
                )
        print(key, err, ref["Rw_percent"], result["Rw_percent"], flush=True)
    with (out / "sensitivity.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    dump(out / "summary.json", dict(hardware=hardware(be), results=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    set_threads(args.threads)
    with threadpool_limits(1, user_api="blas"):
        run(args.output, args.backend)
