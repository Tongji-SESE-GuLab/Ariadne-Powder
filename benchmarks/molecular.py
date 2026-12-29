"""SF6 high-Q fits using only measured interference and atom counts."""

from pathlib import Path
import argparse
from threadpoolctl import threadpool_limits
from powdercore import set_threads
from powdercore.jobs import dump, load_config, molecular_job
from powdercore.cli import hardware
from pdf_series import record

EX = Path(__file__).resolve().parents[1] / "examples" / "pdf"


def run(out, backend):
    out.mkdir(exist_ok=False, parents=True)
    rows = []
    for key in ("octahedral", "free"):
        cfg, base = load_config(EX / f"sf6-{key}.json")
        for low in (5.0, 7.0, 9.0, 11.0, 13.0):
            cfg["q_range"][0] = low
            folder = out / f"{key}-{low:g}"
            folder.mkdir()
            dump(folder / "input.json", cfg)
            result = molecular_job(cfg, base, folder, backend)
            d, c, t = [r["distance_A"] for r in result["pairs"]]
            rows.append(
                dict(
                    model=key,
                    qmin_A_inverse=low,
                    S_F_A=d,
                    F_F_cis_A=c,
                    F_F_trans_A=t,
                    cis_deviation_A=c - 2**0.5 * d,
                    trans_deviation_A=t - 2 * d,
                    Rw_F_percent=result["Rw_percent"],
                    converged=result["converged"],
                    at_bound=result["at_bound"],
                )
            )
            if not result["converged"] or result["at_bound"] or not 1.54 < d < 1.58:
                raise ArithmeticError(f"inspect {folder}")
            print(key, low, d, c, t, result["Rw_percent"], flush=True)
    record(out / "windows.csv", rows)
    dump(out / "summary.json", dict(hardware=hardware(backend), fits=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-o", type=Path, required=True)
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    set_threads(a.threads)
    with threadpool_limits(1, user_api="blas"):
        run(a.o, a.backend)
