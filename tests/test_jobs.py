"""File contracts including actual GSAS-II and an explicitly named TC protocol fixture."""

import json
import os
from pathlib import Path
import sys
import numpy as np
import pytest
from numpy.testing import assert_allclose

from powdercore import Crystal, Pattern, topas
from powdercore.cli import main
from powdercore.jobs import run_job, dump


def test_topas_phase_roundtrip(ex, tmp_path):
    c = Crystal.read(ex / "pdf/gapo4.cif")
    other = Crystal.read(ex / "ni.cif")
    target = tmp_path / "structure.inp"
    extra = tmp_path / "other.inp"
    topas.write_structure(c, target)
    topas.write_structure(other, extra)
    first = target.read_text()
    target.write_text("/*\n" + extra.read_text() + "*/\n' str\n" + first + "\n" + extra.read_text())
    candidate = topas.read_structure(target)
    assert candidate.sg.number == 152 and candidate.composition == c.composition
    assert_allclose(candidate.cell, c.cell, atol=1.0e-12)
    assert_allclose(candidate.atoms, c.atoms, atol=1.0e-13)
    assert topas.read_structure(target, 1).composition == other.composition
    bad = tmp_path / "expression.inp"
    bad.write_text(first.replace(" x ", " x =1+ ", 1))
    with pytest.raises(ValueError, match="numeric"):
        topas.read_structure(bad)


def test_tc_protocol_fixture(tmp_path):
    # A non-TOPAS executable tests process isolation, profile columns and
    # output parsing. No timings from this fixture enter a benchmark.
    path = tmp_path / "protocol.inp"
    data = tmp_path / "counts.xy"
    data.write_text("20 1 2 -1\n21 5 6 -1\n22 3 2 1\n")
    path.write_text(
        "from pathlib import Path\n"
        "Path('result.xy').write_text(Path('counts.xy').read_text())\n"
        "Path('protocol.out').write_text(\"r_wp 99\\n' r_wp 10\\nr_wp 2.8\\n\")\n"
        "Path('counts.xy').write_text('changed')\n"
    )
    p = Pattern([20, 21, 22], [1, 5, 3], [1.0, 0.5, 1.0])
    y = np.array([2, 6, 2])
    out = tmp_path / "trial"
    record = topas.run_tc(
        sys.executable, path, [data], out, profile="result.xy", pattern=p, calculated=y, repeats=2
    )
    assert len(record["runs"]) == 2
    for row in record["runs"]:
        assert row["outputs"]["protocol.out"] == {"r_wp": 2.8}
        assert row["comparison"]["relative_profile_l2"] == 0.0
    assert data.read_text().startswith("20 1")
    with pytest.raises(ValueError, match="identical"):
        topas.compare_profile(data, Pattern([21, 22, 23], p.y), y)
    data.write_text("20 1 2 1\n21 5 6 -1\n22 3 2 1\n")
    with pytest.raises(ValueError, match="difference"):
        topas.compare_profile(data, p, y)


def test_no_implicit_pickle(tmp_path):
    config = tmp_path / "gp.json"
    dump(config, dict(task="gsas", project="arbitrary.gpx"))
    with pytest.raises(ValueError, match="trusted"):
        run_job(config, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_cli_comparison(ex, tmp_path, capsys):
    config = ex / "lab6-fixed.json"
    dest = tmp_path / "fit"
    assert main(["run", str(config), "-o", str(dest)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["converged"] and record["points"] == 47001
    assert main(["run", str(config), "-o", str(dest)]) == 1
    assert "exists" in capsys.readouterr().err
    path = tmp_path / "four-col.txt"
    x, y, f, _, _, e = np.loadtxt(dest / "profile.csv", skiprows=1, delimiter=",").T
    np.savetxt(path, np.array([x, y, f, e]).T)
    assert main(["topas-compare", "--profile", str(path), "--config", str(config), "--fit", str(dest)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["relative_profile_l2"] == 0.0
    assert info["exported_rwp_percent"] == pytest.approx(record["rwp_percent"])


def test_gpx_reference(tmp_path, backend, request, monkeypatch):
    if not request.config.getoption("--gsas"):
        pytest.skip("pass --gsas with an installed GSAS-II")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from gsas_driver import generate

    project = generate(tmp_path / "input")
    info = run_job(tmp_path / "input/job.json", tmp_path / "result", trusted_gpx=True, backend=backend)
    refs, _ = project.refine()
    assert refs["converged"] and info["converged"]
    assert info["initial_profile_error"] < 1e-7 and info["initial_f2_error"] < 1e-8
    assert info["rwp_percent"] == pytest.approx(float(refs["Rwp"]), abs=1.0e-6)
    assert info["points"] == 47001
    assert info["gsas_rwp_percent"] == pytest.approx(float(refs["Rwp"]), abs=1.0e-6)
    assert info["relative_l2"] < 1.0e-7
    assert Crystal.read(tmp_path / "result/refined.cif").composition == {"La": 1, "B": 6}


def test_challenge_suite(tmp_path, backend, request, monkeypatch):
    if not request.config.getoption("--real-challenges"):
        pytest.skip("pass --real-challenges to include nine measured powder searches")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "benchmarks"))
    from challenges import CASES, run, verify

    previous = os.environ.get("POWDERCORE_CHALLENGES")
    for key in CASES:
        if previous:
            folder = Path(previous.format(backend=backend)) / key
            assert json.loads((folder / "run.json").read_text())["backend"] == backend
            row = verify(key, folder, save=False)
        else:
            row = run(key, tmp_path / key, backend)
        assert row["passed"], (key, row["checks"])


def test_moving_gpx_external_recalculation(tmp_path, backend, request, monkeypatch):
    if not request.config.getoption("--gsas"):
        pytest.skip("pass --gsas with an installed GSAS-II")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from gsas_driver import generate

    generate(tmp_path / "input", moving=True, start_x=0.28)
    out = tmp_path / "result"
    info = run_job(tmp_path / "input/job.json", out, trusted_gpx=True, backend=backend)
    check = json.loads((out / "gsas_check.json").read_text())
    pars = json.loads((out / "fit.json").read_text())["parameters"]
    assert len(pars) == 17 and pars["B1.x"] == pytest.approx(0.19865, abs=0.0001)
    assert info["converged"] and info["gsas_rwp_percent"] < 8.30
    assert abs(check["difference_pp"]) < 0.01 and check["relative_l2"] < 0.002
    x, y, f, g, w, delta = np.loadtxt(out / "gsas_check.csv", skiprows=1, delimiter=",").T
    assert len(x) == 47001
    assert_allclose(delta, g - f, atol=1e-10)
    for profile, key in [(f, "powdercore_rwp_percent"), (g, "gsas_rwp_percent")]:
        assert 100 * np.sqrt(np.dot(w, (y - profile) ** 2) / np.dot(w, y * y)) == pytest.approx(
            check[key], abs=1e-9
        )


def test_matched_lorch_data_and_fit(ex, backend, tmp_path):
    source = ex / "total"
    for key in ("ni", "si-ni"):
        cfg = json.loads((source / f"{key}.json").read_text())
        cfg["data"] = str(source / cfg["data"])
        for bg in cfg["backgrounds"]:
            bg["data"] = str(source / bg["data"])
        for phase in cfg["fit"].get("phases", [cfg["fit"]]):
            phase["cif"] = str(source / phase["cif"])
        cfg["reduction"].update(window="lorch", transform="chirp")
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps(cfg))
        dest = tmp_path / key
        run_job(path, dest, backend=backend)
        meta = json.loads((dest / "analysis.json").read_text())
        fit = json.loads((dest / "structure/fit.json").read_text())
        assert meta["converged"]
        fitted = fit["datasets"]["reduced"]["phases"].values() if key == "si-ni" else [fit]
        for record in fitted:
            assert record["window"] == "lorch"
            assert record["Q_range_A_inverse"] == meta["Q_range_A_inverse"]
        if key == "ni":
            continue
        # A saved F(Q) has not been windowed. A new transform should give the same two-phase PDF.
        cfg = dict(
            task="pdf-transform",
            data=str(dest / "fq.csv"),
            kind="fq",
            r_grid=cfg["r_grid"],
            transform=dict(window="lorch"),
            fit=cfg["fit"],
        )
        # Accept an omitted cutoff and an instrument setpoint rounded within one Q step.
        cfg["fit"]["phases"][0]["pdf"].pop("qmax")
        path.write_text(json.dumps(cfg))
        replay = tmp_path / "from-fq"
        run_job(path, replay, backend=backend)
        refit = json.loads((replay / "structure/fit.json").read_text())
        assert refit["Rw_percent"] == pytest.approx(fit["Rw_percent"], abs=2.0e-6)
        cfg["fit"]["phases"][0]["pdf"]["window"] = "none"
        path.write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match="same Fourier window"):
            run_job(path, tmp_path / "invalid", backend=backend)
