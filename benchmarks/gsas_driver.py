"""Create a real GSAS-II project from the unthinned measured LaB6 scan."""

from pathlib import Path
from powdercore import gsas

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"


def make_lab6(folder, start_scale=0.4, start_x=0.22, vary_u=True, moving=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    g = gsas.load()
    path = folder / "lab6.gpx"
    cif = folder / "start.cif"
    from powdercore.crystal import Crystal
    from dataclasses import replace

    c = Crystal.read(EX / "lab6.cif")
    c = replace(c, sites=(c.sites[0], replace(c.sites[1], xyz=(start_x, 0.5, 0.5))))
    c.write(cif)
    project = g.sc.G2Project(newgpx=str(path))
    hist = project.add_powder_histogram(str(EX / "lab6.xye"), str(EX / "aps.instprm"), fmthint="Topas")
    phase = project.add_phase(str(cif), phasename="LaB6", histograms=[hist])
    hist.data["Sample Parameters"]["Scale"] = [float(start_scale), True]
    hist.set_refinements(
        {
            "Background": {
                "type": "chebyschev-1",
                "no. coeffs": 6,
                "refine": True,
                "coeffs": [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
        }
    )
    phase.set_refinements({"Atoms": {"La1": "U" if vary_u else " ", "B1": "XU" if vary_u else "X"}})
    # The supplied standard file already includes all observed broadening.
    sample = phase.data["Histograms"][hist.name]
    sample["Size"][1][0] = 1.0e6
    sample["Mustrain"][1][0] = 0.0
    if moving:
        phase.set_refinements({"Cell": True})
        hist.set_refinements({"Instrument Parameters": ["Zero", "U", "V", "W", "X", "Y"]})
    project.data["Controls"]["data"].update(
        {"max cyc": 40, "min dM/M": 1e-10, "deriv type": "analytic Hessian"}
    )
    project.save()
    return gsas.prepare(path, g)


def generate(folder, moving=False, start_x=0.22):
    from powdercore.jobs import load_config, dump

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    project = make_lab6(folder, moving=moving, start_x=start_x)
    cfg, _ = load_config(EX / ("lab6-moving.json" if moving else "lab6-fixed.json"))
    dump(
        folder / "job.json",
        dict(task="gsas", project="lab6.gpx", cif="start.cif", variables=cfg["variables"]),
    )
    print(f"Prepared {folder / 'job.json'} with {len(project.vary)} free parameters")
    return project


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Make a new GSAS-II LaB6 project and matching job")
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--moving", action="store_true")
    parser.add_argument("--start-x", type=float, default=0.22)
    options = parser.parse_args()
    generate(options.output, options.moving, options.start_x)
