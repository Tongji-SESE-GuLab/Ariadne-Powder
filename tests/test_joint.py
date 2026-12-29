"""Independent nonnegative solves, residual derivatives and real-data controls."""

from dataclasses import replace
import json
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.optimize import nnls

from powdercore import Crystal, Pattern, Variable, PairModel, PDFDataset, PDFPhase, JointPDF
from powdercore.jobs import run_job
from powdercore.pdf import _variance_vector


def mixture(ex, backend):
    r = np.arange(155, 1300) * 0.01
    a = PairModel(
        Crystal.read(ex / "total/si.cif"),
        r,
        [Variable("cell.a", 5.35, 5.50), Variable("pdf.qdamp", 0, 0.12)],
        backend=backend,
        qmax=26,
        qdamp=0.0,
        delta2=0.85,
    )
    b = PairModel(
        Crystal.read(ex / "ni.cif"),
        r,
        [Variable("cell.a", 3.45, 3.6), Variable("pdf.qdamp", 0, 0.12)],
        backend=backend,
        qmax=26,
        qdamp=0.0,
        delta2=1.0,
    )
    y = 0.7 * a.calculate([5.416, 0.038]) + 0.17 * b.calculate([3.545, 0.038])
    phases = (PDFPhase("si", a, {"pdf.qdamp": "resolution"}), PDFPhase("ni", b, {"pdf.qdamp": "resolution"}))
    return PDFDataset("sample", Pattern(r, y, 0.25 + 0.02 * r), phases, use_sigma=True)


def test_projection(ex, backend):
    d = mixture(ex, backend)
    model = JointPDF([d])
    x = _variance_vector([5.43, 0.024, 3.526], model.squared)
    z = model._evaluate(x)

    # Finite-difference the *reoptimized* scales using a tall direct least
    # squares matrix. This includes the residual-dependent Jacobian term.
    def residual(u):
        v = u.copy()
        v[1] = np.sqrt(v[1])
        A = np.stack([ph.model.calculate(v[idx]) for ph, idx in zip(d.phases, model.maps[0])]).T
        w = 1.0 / d.pattern.sigma
        amp = nnls(A * w[:, None], d.pattern.y * w)[0]
        return w * (A @ amp - d.pattern.y) / np.linalg.norm(w * d.pattern.y)

    delta = 2e-8
    J = np.array([(residual(x + t) - residual(x - t)) / (2.0 * delta) for t in np.eye(len(x)) * delta])
    residual0 = residual(x)
    assert_allclose(z["cost"], residual0 @ residual0, rtol=1e-10)
    assert_allclose(z["g"], J @ residual0, rtol=1e-6, atol=1e-8)
    assert_allclose(z["H"], J @ J.T, rtol=2e-6, atol=1e-6)
    fit, pred, c = model.fit(tol=1.0e-13)
    assert fit["converged"] and not fit["inactive_variables"]
    assert_allclose(pred["sample"].sum(0), d.pattern.y, atol=1e-6)
    assert fit["parameters"]["@resolution"] == pytest.approx(0.038, abs=1.0e-7)
    assert c["sample"]["si"].cell[0] == pytest.approx(5.416, abs=1.0e-7)
    assert c["sample"]["ni"].cell[0] == pytest.approx(3.545, abs=1.0e-7)
    assert_allclose(
        [p["amplitude"] for p in fit["datasets"]["sample"]["phases"].values()], [0.7, 0.17], atol=1e-7
    )
    assert fit["gram_bytes_to_host_per_evaluation"] == (392 if backend == "cuda" else 0)


def test_inactive_and_singular(ex, backend):
    d = mixture(ex, backend)
    a, b = d.phases
    y = 0.85 * a.model.calculate() - 0.05 * b.model.calculate()
    pat = Pattern(d.pattern.x, y)
    model = JointPDF([replace(d, pattern=pat, use_sigma=False)])
    rec, curves, _ = model.fit()
    assert rec["converged"]
    assert rec["inactive_variables"] == ["sample.ni.cell.a"]
    assert rec["datasets"]["sample"]["phases"]["ni"]["amplitude"] == 0.0
    assert_allclose(curves["sample"][1], 0.0)
    with pytest.raises(ValueError, match="dependent"):
        JointPDF([replace(d, phases=(a, replace(a, name="duplicate")))]).fit()
    with pytest.raises(ValueError, match="uncertainties"):
        JointPDF([replace(d, pattern=pat)])
    with pytest.raises(ValueError, match="refinable"):
        JointPDF([replace(d, phases=(replace(a, share={"Ni.Uiso": "a"}),))])
    with pytest.raises(ValueError, match="inconsistent"):
        JointPDF([replace(d, phases=(replace(a, share={"cell.a": "a"}), replace(b, share={"cell.a": "a"})))])
    with pytest.raises(ValueError, match="identifiers"):
        JointPDF([replace(d, name="../test")])


def test_joint_file(ex, backend, tmp_path):
    folder = tmp_path / "ni"
    info = run_job(ex / "pdf/ni-joint.json", folder, backend=backend)
    assert info["converged"]
    fit = json.loads((folder / "fit.json").read_text())
    assert 6.08 < info["Rw_percent"] < 6.11
    for name, d in fit["datasets"].items():
        assert d["phases"]["Ni"]["parameters"]["pdf.delta2"] == fit["parameters"]["@Ni.delta2"]
        assert d["phases"]["Ni"]["coordination"][0]["coordination_number"] == 12
        assert Crystal.read(folder / name / "Ni.cif").composition == {"Ni": 4}
        y = np.loadtxt(folder / name / "profile.csv", delimiter=",", skiprows=1)
        a = np.loadtxt(folder / name / "phases.csv", delimiter=",", skiprows=1)
        assert_allclose(y[:, 2], a[:, 1])
        assert_allclose(y[:, 1] - y[:, 2], y[:, 4], atol=1e-12)
