"""Joint gradients vs a tall direct solve, absolute recovery and masked real data."""

from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from powdercore import BraggPDF, Crystal, Instrument, MovingModel, PairModel, Pattern, Variable
from powdercore.jobs import load_config, bragg_pdf_model, run_job
from powdercore.simulate import simulate
from powdercore.pattern import background


def joint_example(ex, backend):
    c = Crystal.read(ex / "ni.cif")
    common = [Variable("cell.a", 3.50, 3.55), Variable("Ni1.Uiso", 0.001, 0.02)]
    x = np.linspace(10.0, 80.0, 2101)
    inst = Instrument(1.1, W=50.0, X=4.0, full_tails=True)
    truth = np.array([3.522, 0.0059, 0.006, 0.029])
    target = replace(c, cell=tuple([truth[0]] * 3 + [90.0] * 3), sites=(replace(c.sites[0], uiso=truth[1]),))
    y = simulate(target, replace(inst, zero=truth[2]), x, scale=0.17, background=[2.0, 0.2, -0.1])[0]
    p = Pattern(x, y, 0.1 + 0.001 * x)
    bragg = MovingModel(
        p, c, inst, common + [Variable("instrument.zero", -0.02, 0.02)], terms=3, backend=backend, margin=0
    )
    r = np.arange(80, 550) * 0.02
    params = dict(qmin=0.95, qmax=26.5, qdamp=0.04, delta2=1.5, radiation="neutron", window="lorch")
    vs = common + [Variable("pdf.qdamp", 0, 0.2)]
    pair = PairModel(c, r, vs, backend=backend, **params)
    ref = PairModel(c, r, vs, **params)
    pdf = Pattern(r, 1.16 * ref.calculate(truth[[0, 1, 3]]), 0.3 + 0.02 * r)
    return (
        BraggPDF(
            bragg, pair, pdf, ["cell.a", "Ni1.Uiso"], weights=(1.0, 2.0), use_sigma=True, fit_range=(1.6, 8.0)
        ),
        truth,
        ref,
    )


def test_full_residual_against_normals(ex, backend):
    plan, truth, reference = joint_example(ex, backend)
    m = plan.bragg
    c = m.crystal
    p = m.pattern
    y = plan.pattern.y
    sw = np.sqrt(p.weight / m.norm)
    w = plan.pdf_weights / plan.pdf_norm

    # Direct rectangular least squares. Reoptimize both scales and background
    # at each finite-difference point, including the residual-dependent term.
    def residual(u):
        structure = replace(c, cell=tuple([u[0]] * 3 + [90.0] * 3), sites=(replace(c.sites[0], uiso=u[1]),))
        curve = simulate(structure, replace(m.inst, zero=u[2]), p.x)[0]
        basis = np.vstack((curve, background(p.x, 3))).T * sw[:, None]
        beta = np.linalg.lstsq(basis, sw * p.y, rcond=None)[0]
        f = reference.calculate([u[0], u[1], np.sqrt(u[3])])
        amp = (w * f) @ y / ((w * f) @ f)
        return np.r_[np.sqrt(1 / 3) * (basis @ beta - sw * p.y), np.sqrt((2 / 3) * w) * (amp * f - y)]

    v = plan._start
    block = plan._evaluate(v)
    r = residual(v)
    h = 1.0e-7
    jac = np.stack([(residual(v + d) - residual(v - d)) / (2 * h) for d in np.eye(len(v)) * h], axis=1)
    assert_allclose(block["cost"], r @ r, rtol=1e-9)
    assert_allclose(block["g"], jac.T @ r, rtol=1.0e-6, atol=2.0e-8)
    assert_allclose(block["H"], jac.T @ jac, rtol=2.0e-6, atol=2.0e-7)
    out, b, calc, crystal = plan.fit(tol=1.0e-13)
    assert out["converged"] and not out["at_bound"]
    assert_allclose(list(out["parameters"].values()), truth, atol=1.0e-7)
    assert_allclose(b.crystal.cell, crystal.cell, atol=1.0e-12)
    assert_allclose(b.crystal.atoms, crystal.atoms, atol=1.0e-12)
    assert_allclose(calc, y, atol=5.0e-7)
    assert_allclose(out["gr"]["scale"], 1.16, atol=1.0e-7)
    assert b.rwp < 1.0e-5


def test_real_ni_holdout_isolation(ex, backend, tmp_path):
    path = ex / "pdf/ni-bragg-pdf.json"
    cfg, base = load_config(path)
    meta = run_job(path, tmp_path / "result", backend=backend)
    summary = json.loads((tmp_path / "result/fit.json").read_text())
    assert meta["converged"] and meta["points"] == 3467
    assert summary["gr"]["holdout"]["Rw_percent"] == pytest.approx(9.273905, abs=0.0001)
    assert summary["bragg"]["rwp_percent"] == pytest.approx(2.992052, abs=0.0001)
    if backend == "cuda":
        assert summary["cuda"]["streams"] == 2 and summary["cuda"]["pdf_parameters_per_step_bytes"] == 40
    model = bragg_pdf_model(cfg, base, backend)
    pattern = model.pattern
    y = pattern.y.copy()
    y[~model.selection] += 1000.0
    changed = BraggPDF(
        model.bragg, model.pair, replace(pattern, y=y), model.shared, fit_range=cfg["gr"]["fit_range"]
    )
    row, b, f, c = changed.fit()
    assert row["parameters"] == pytest.approx(summary["parameters"], abs=1.0e-8)
    t = np.loadtxt(tmp_path / "result/gr/profile.csv", skiprows=1, delimiter=",")
    assert_allclose(t[:, 2], f, atol=1.0e-8)
    assert not t[t[:, 0] > 12.0, 3].any()
    assert_allclose(c.atoms, b.crystal.atoms)
    assert_allclose(c.cell, b.crystal.cell)
    with pytest.raises(ValueError, match="shared variables"):
        BraggPDF(model.bragg, model.pair, pattern, ["missing"])
    with pytest.raises(ValueError, match="weights"):
        BraggPDF(model.bragg, model.pair, pattern, model.shared, weights=(0.0, 1.0))


def test_oxide_coordinates_and_tied_oxygen(ex, backend):
    c = Crystal.read(ex / "total/batio3-tetragonal.cif")
    shared = [
        Variable("Ti1.z", 0.5, 0.55),
        Variable("O1.z", -0.05, 0.01),
        Variable("O1.Uiso", 0.0002, 0.02, {"O2.Uiso": 1.0}),
    ]
    initial, directions = c.directions(shared)
    truth = np.array([0.524, -0.016, 0.0065])
    target = c.updated(directions, truth - initial)
    inst = Instrument(0.73, W=37.0, X=1.1)
    x = np.linspace(8, 54, 2201)
    y = simulate(target, inst, x, scale=0.31, background=[120.0, 1.0])[0]
    b = MovingModel(Pattern(x, y), c, inst, shared, terms=2, backend=backend, margin=0)
    r = np.arange(75, 550) * 0.02
    model = PairModel(c, r, shared, qmax=21.0, radiation="neutron", backend=backend)
    g = PairModel(target, r, [], qmax=21.0, radiation="neutron").calculate()
    plan = BraggPDF(b, model, Pattern(r, 1.3 * g), [v.name for v in shared])
    info, fit, calc, refined = plan.fit(tol=1.0e-13)
    assert info["converged"] and info["Rw_percent"] < 1.0e-4
    assert_allclose(fit.crystal.atoms, target.atoms, atol=2.0e-7)
    assert_allclose(refined.atoms, target.atoms, atol=2.0e-7)
    assert_allclose(calc, 1.3 * g, atol=1.0e-6)


def test_reject_leaking_holdout(ex, tmp_path):
    from powdercore.jobs import bragg_pdf_job

    cfg, base = load_config(ex / "pdf/ni-bragg-pdf.json")
    cfg["gr"]["holdout"] = [12.0, 19.5]
    with pytest.raises(ValueError, match="holdout"):
        bragg_pdf_job(cfg, base, tmp_path, "cpu")
    assert not list(tmp_path.iterdir())
