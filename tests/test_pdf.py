"""Small-box PDF Jacobians, finite Q, constrained fits and envelopes."""

from dataclasses import replace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from powdercore import Crystal, Pattern, Variable, PairModel, PeriodicPDF, EnvelopePlan
from powdercore.jobs import load_config, observed, pdf_model
from powdercore.pdf import shells
from powdercore.rmc import rmc_transform
from conftest import relative


def test_first_shell(ex, backend):
    c = Crystal.read(ex / "ni.cif")
    d, n, rho = shells(c, 3.1, "neutron")
    assert_allclose(d, [3.52 / np.sqrt(2)], atol=6.0e-10, rtol=0)
    assert_allclose(n, [12.0])
    assert rho == pytest.approx(4 / 3.52**3)
    r = np.arange(150, 302) * 0.01
    m = PairModel(
        c, r, [], termination="pdffit", radiation="neutron", qmax=0, qdamp=0, delta2=0, backend=backend
    )
    w = 0.1
    y = (
        12 * np.exp(-0.5 * ((r - 3.52 / np.sqrt(2)) / w) ** 2) / (r * w * np.sqrt(2 * np.pi))
        - 4 * np.pi * r * rho
    )
    within = abs(r - 3.52 / np.sqrt(2)) < 4.9 * w
    assert_allclose(m.calculate()[within], y[within], rtol=4e-12, atol=4.0e-12)


def test_equivalent_periodic_models(ex, backend):
    c = Crystal.read(ex / "ni.cif")
    r = np.arange(75, 780) * 0.02
    settings = dict(radiation="neutron", qmax=27.0, qmin=0.75, backend=backend, margin=10)
    a = PeriodicPDF(c, r, **settings).calculate(uiso=0.005, qdamp=0.032, delta2=1.1, qbroad=0.004)
    b = PairModel(c, r, [], qdamp=0.032, delta2=1.1, qbroad=0.004, **settings).calculate()
    relative(a, b, 5e-9)


def test_pair_jacobian(ex, backend):
    c = Crystal.read(ex / "pdf/cdse.cif")
    r = np.arange(90, 911) * 0.02
    variables = [
        Variable("cell.a", 4.15, 4.46),
        Variable("cell.c", 6.93, 7.24),
        Variable("Se1.z", 0.32, 0.42),
        Variable("Se1.Uiso", 0.001, 0.05),
        Variable("Cd1.Uiso", 0.001, 0.05),
        Variable("pdf.qdamp", 0.01, 0.10),
        Variable("pdf.delta2", 0.0, 3.0),
        Variable("pdf.qbroad", 0.0, 0.05),
        Variable("pdf.diameter", 14.0, 39.0),
    ]
    model = PairModel(c, r, variables, qmin=0.55, qmax=17.5, diameter=27.037, qbroad=0.012, backend=backend)
    v = model.start.copy()
    v[2] += 0.005
    v[3] += 0.001
    y, j = model.calculate(v, True)
    assert np.isfinite(y).all()
    for i, step in enumerate([1.0e-6, 2.0e-6, 1.0e-7, 1.0e-7, 1.0e-7, 1.0e-7, 2.0e-6, 1.0e-7, 1.0e-5]):
        dq = np.eye(len(v))[i] * step
        fd = (model.calculate(v + dq) - model.calculate(v - dq)) / (2 * step)
        relative(j[i], fd, 3e-7)
    # Recompute the actual crystal using a new list to check metric/position tangents.
    y2 = PairModel(model.updated(v), r, [], qmin=0.55, qmax=17.5, diameter=27.037, qbroad=0.012).calculate()
    relative(y, y2, 3e-12)


@pytest.mark.parametrize("kind,cutoff", [("pdffit", 0.0), ("pdffit", 20.0), ("sine", 20.0)])
def test_size_envelope(ex, backend, kind, cutoff):
    c = Crystal.read(ex / "pdf/cdse.cif")
    r = np.arange(100, 780) * 0.02
    opt = dict(termination=kind, qmax=cutoff, qmin=0.0 if kind == "pdffit" else 0.9)
    plan = EnvelopePlan(PairModel(c, r, [], backend=backend, **opt))
    pars = np.array([[0.0, 0.0], [0.04, 21.0], [0.05, 39.0], [0.062, 17.5]])
    expected = np.array([PairModel(c, r, [], qdamp=q, diameter=d, **opt).calculate() for q, d in pars])
    plan.tile = 2
    relative(plan.calculate(pars), expected, 1.0e-12)
    p = Pattern(r, 1.32 * expected[1] + 0.05 * np.cos(r), 0.1 + 0.02 * r)
    rw, s = plan.scores(pars, p, use_sigma=True)
    amp = (expected @ (p.weight * p.y)) / (expected**2 @ p.weight)
    assert_allclose(s, amp, rtol=2.0e-12)
    assert_allclose(
        rw, 100 * np.sqrt((expected * s[:, None] - p.y) ** 2 @ p.weight / (p.weight @ p.y**2)), rtol=1.0e-10
    )
    if backend == "cuda":
        assert plan.last_payload["d2h_bytes"] == 16 * len(pars)
    with pytest.raises(ValueError):
        plan.calculate([[-0.1, 4]])


@pytest.mark.parametrize("name", ["ni-pdffit", "cdse-bulk", "lmo-Pbnm"])
def test_periodic_fit(ex, backend, name):
    cfg, base = load_config(ex / "pdf" / (name + ".json"))
    p = observed(cfg, base)
    model = pdf_model(cfg, base, p, backend)
    assert len(p.x) > 1500
    for budget in [1, 4, 80]:
        info, curve, c = model.fit(p, fused=True, iterations=budget)
        comp, y, d = model.fit(p, fused=False, iterations=budget)
        assert info["evaluations"] <= budget
        assert info["Rw_percent"] == pytest.approx(comp["Rw_percent"], abs=1e-6)
        relative(curve, y, 5e-7)
        assert_allclose(c.cell, d.cell, atol=2e-7, rtol=1e-8)
        if budget == 1:
            assert not info["converged"]
    if backend == "cuda":
        assert info["optimizer"] == "cuda_graph_lm"
        if name == "lmo-Pbnm":
            assert model._graph.parts > 0
    assert info["converged"]
    target = {"ni-pdffit": 5.658806, "cdse-bulk": 13.57294, "lmo-Pbnm": 11.0}
    if name != "lmo-Pbnm":
        assert info["Rw_percent"] == pytest.approx(target[name], abs=0.002)
    else:
        assert 10 < info["Rw_percent"] < 12
    assert p.sigma is not None
    wi, wcalc, _ = model.fit(p, use_sigma=True)
    wr = 100 * np.linalg.norm((wcalc - p.y) / p.sigma) / np.linalg.norm(p.y / p.sigma)
    assert wi["Rw_percent"] == pytest.approx(wr, rel=2e-13)
    with pytest.raises(ValueError):
        model.fit(replace(p, sigma=None), use_sigma=True)
    with pytest.raises(ValueError):
        model.fit(p, iterations=0)
    with pytest.raises(ValueError):
        model.fit(p, start=model.upper + 1)


def test_bad_pair(ex, backend):
    c = Crystal.read(ex / "ni.cif")
    r = np.arange(100, 380) * 0.02
    with pytest.raises(ValueError):
        PairModel(c, r, [], termination="pdffit", qmax=20, qmin=0.3, backend=backend)
    with pytest.raises(ValueError):
        PairModel(c, r, [], qmax=250, backend=backend)
    with pytest.raises(ValueError):
        PairModel(c, r, [], qmax=24, delta2=10.0, backend=backend).calculate()
    with pytest.raises(ValueError):
        PairModel(c, r, [], qmax=0.0, termination="pdffit", delta2=10.0, backend=backend).calculate()


@pytest.mark.parametrize("name,target", [("srtio3", 0.00791963), ("sf6", 0.15770441), ("gapo4", 0.00052903)])
def test_paired_rmc_files(ex, backend, name, target):
    cfg, base = load_config(ex / "pdf" / (name + ".json"))
    info, *_ = rmc_transform(base / cfg["data"], base / cfg["reference"], backend=backend, **cfg["transform"])
    assert info["relative_l2"] == pytest.approx(target, abs=1.0e-4)
    assert len(info["by_distance"]) == 4
    assert info["relative_l2"] < info["measured_interval_only_l2"]
    assert info["relative_l2_from_3p2_A"] < 0.003
    opts = dict(cfg["transform"])
    opts.pop("compare_range")
    _, q, f, r, y, calc = rmc_transform(base / cfg["data"], base / cfg["reference"], backend=backend, **opts)
    _, _, _, _, ref, other = rmc_transform(base / cfg["data"], r=r, backend=backend, **opts)
    assert ref is None
    assert_allclose(other, calc, rtol=1.0e-13, atol=1.0e-13)
    from powdercore.scattering import pdf_transform
    from scipy.integrate import quad

    raw = pdf_transform(q, f, r, kind="fq", backend=backend)
    for j in (0, 55, len(r) - 1):
        integral = quad(lambda t: 2 / np.pi * t * f[0] / q[0] * np.sin(t * r[j]), 0, q[0])[0]
        assert abs(calc[j] - raw[j] - integral) < 5e-13
    if name == "sf6":
        assert len(info["reference_zero_pair_intervals_A"]) == 3
        assert info["by_distance"][0]["relative_l2"] > 0.1


def test_zero_resolution_start(ex, backend):
    c = Crystal.read(ex / "ni.cif")
    r = np.arange(150, 1951) * 0.01
    variables = [Variable("pdf.qdamp", 0, 0.10), Variable("pdf.qbroad", 0, 0.08)]
    plan = PairModel(c, r, variables, qmax=27.0, qmin=0.95, qdamp=0.0, qbroad=0.0, backend=backend)
    _, physical = plan.calculate(jac=True)
    assert_allclose(physical, 0.0, atol=1e-15)
    data = Pattern(r, 0.91 * plan.calculate([0.039, 0.022]))
    for fused in [True, False]:
        info, calc, _ = plan.fit(data, fused=fused, iterations=80, tol=1.0e-11)
        assert info["converged"]
        assert_allclose(list(info["parameters"].values()), [0.91, 0.039, 0.022], rtol=1e-6)
        relative(calc, data.y, 1.0e-7)
    assert_allclose(plan.start, 0)
    with pytest.raises(ValueError):
        plan.fit(data, start=[-0.001, 0.015])


def test_lorch_response_and_solvers(ex, backend):
    """Explicit sine matrix vs the real FFT, DST-I, CPU fit and captured cuFFT graph."""
    from powdercore.scattering import host

    c = Crystal.read(ex / "ni.cif")
    r = np.arange(75, 525) * 0.02
    opts = dict(qmin=0.55, qmax=24.0, window="lorch", radiation="neutron", backend=backend, margin=8)
    v = [Variable("cell.a", 3.46, 3.61), Variable("Ni1.Uiso", 0.0001, 0.025)]
    plan = PairModel(c, r, v, **opts)
    q = np.arange(1, plan.n + 1) * np.pi / ((plan.n + 1) * plan.step)
    q = q[(q >= 0.55) & (q <= 24.0)]
    transform = np.sin(q[:, None] * (np.arange(1, plan.n + 1) * plan.step))
    spectral = (host(plan._raw(plan.start)) * host(plan.taper)) @ transform.T
    oracle = (spectral * np.sinc(q / 24.0)) @ np.sin(q[:, None] * r) * (2.0 / (plan.n + 1))
    y, jac = plan.calculate(jac=True)
    relative(np.vstack([y, jac]), oracle, 1.0e-11)
    shells = PeriodicPDF(c, r, **opts)
    relative(shells.calculate(delta2=1.0), y, 5e-9)
    env = EnvelopePlan(plan).calculate([[0.03, 0.0]])[0]
    relative(env, y, 2e-12)
    observed = Pattern(r, 1.3 * plan.calculate([3.53, 0.008]))
    result, curve, _ = plan.fit(observed, tol=1.0e-11)
    assert result["window"] == "lorch" and result["converged"]
    relative(curve, observed.y, 1e-7)
    assert_allclose(list(result["parameters"].values()), [1.3, 3.53, 0.008], atol=1e-7)
    with pytest.raises(ValueError, match="Lorch"):
        PairModel(c, r, [], qmax=24, window="lorch", termination="pdffit")
