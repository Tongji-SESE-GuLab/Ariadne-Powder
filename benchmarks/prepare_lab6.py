"""Convert the APS SRM 660a file, including its original standard uncertainties."""

import argparse
from pathlib import Path
import numpy as np
from powdercore import Pattern, Instrument

EX = Path(__file__).resolve().parents[1] / "examples"


def prepare(path):
    if path.exists():
        raise FileExistsError(path)
    raw = EX / "raw/11bmb_3844.fxye"
    p = Pattern.read(raw, unit="cdeg").select(4.0, 27.5)
    if len(p.x) != 47001 or Instrument.read(raw.with_suffix(".prm")) != Instrument.read(EX / "aps.instprm"):
        raise ValueError("APS data or instrument mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        path,
        np.c_[p.x, p.y, p.sigma],
        fmt="%.12g",
        header="APS 11-BM scan 3844, SRM 660a. Columns: two_theta_deg intensity propagated_esd. Cropped 4 to 27.5 deg; centidegrees converted to degrees.",
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", required=True, type=Path)
    data = Pattern.read(prepare(parser.parse_args().o))
    ref = Pattern.read(EX / "lab6.xye")
    for v, w in zip((ref.x, ref.y, ref.sigma), (data.x, data.y, data.sigma)):
        np.testing.assert_allclose(v, w, atol=1.0e-13, rtol=1.0e-14)
    print(len(data.x), "points and instrument matched")
