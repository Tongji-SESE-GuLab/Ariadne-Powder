from dataclasses import replace
import numpy as np
import pytest
from numpy.testing import assert_allclose

from powdercore import Crystal, FixedPlan, Instrument, MovingModel, Pattern, Variable
from powdercore.pattern import profiles, to_csr
from powdercore.jobs import load_config, observed, instrument, variables
from powdercore.scattering import host
from powdercore.simulate import simulate
from powdercore.decompose import mixture, decompose
from powdercore.pawley import PawleyPlan
from conftest import relative


def test_read_formats(ex, tmp_path):
    p = Pattern.read(ex / "structure/cime.xdd").select(8.01, 84.99)
    assert p.y.size == 7699
    assert_allclose(p.y[[0, -1]], [2707, 939])
    assert_allclose(p.sigma**2, p.y)
    p = Pattern.read(ex / "structure/d8_00796.raw")
    assert_allclose(p.y[[0, -1]], [551, 179])
    assert p.x[np.argmax(p.y)] == pytest.approx(23.806596, abs=1e-8)
    p = Pattern.read(ex / "structure/Pbso4.raw")
    assert p.x[1] - p.x[0] == pytest.approx(0.02, abs=0.01)
    f = tmp_path / "bad.raw"
    f.write_bytes((ex / "structure/d8_00796.raw").read_bytes()[:-90])
    with pytest.raises(ValueError):
        Pattern.read(f)
    f = tmp_path / "bad.xdd"
    f.write_text("1 .1 2 1 1 1\n100 200")
    with pytest.raises(ValueError):
        Pattern.read(f)
    for name in ("11bmb_6231.fxye", "Quinoli.gda"):
        x = Pattern.read(ex / "structure" / name, unit="cdeg")
        assert np.all(x.sigma > 0) and x.x[-1] < 180
        with pytest.raises(ValueError):
            Pattern.read(ex / "structure" / name)
    with pytest.raises(ValueError):
        Pattern([1, 2], [1, 1], [0, 2])
    with pytest.raises(ValueError):
        Pattern([1, 2, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        Instrument(0.7, wavelength2=0.6)
    with pytest.raises(ValueError):
        Instrument(0.7, axis=(0, 0, 0))


@pytest.mark.parametrize("shl,order", [(0.0, 16), (0.03, 16), (0.019, 0)])
def test_profile_adjoint_and_normal(shl, order):
    x = np.linspace(11, 40, 3701)
    pos = np.array([13.54, 13.571, 23.041, 34.331])
    sig = np.array([2.0, 4.0, 6.0, 9.0])
    gam = np.array([0.9, 1.0, 3.0, 5.0])

    def bank(v, derivative=False):
        return profiles(x, *v, shl, derivatives=derivative, order=order, full=True)

    geom = np.array((pos, sig, gam))
    op = bank(geom, True)
    a = np.random.default_rng(14).uniform(size=(4, 4))
    w = np.linspace(0.3, 1.6, len(x))
    y = np.cos(x)
    B = np.array([np.ones_like(x), x, y])
    mat = to_csr(op, len(x)).toarray()
    assert_allclose(op.apply(a), a @ mat.T, rtol=2e-12, atol=1e-14)
    assert_allclose(op.adjoint(y), y @ mat, rtol=3e-12, atol=1e-12)
    g, c = op.gram(w, B)
    assert_allclose(g, (mat.T * w) @ mat, rtol=1e-11, atol=1e-12)
    assert_allclose(c, (mat.T * w) @ B.T, rtol=1e-11, atol=1e-12)
    d = np.repeat(np.eye(3)[:, :, None], 4, axis=2)
    j = op.shape_jac(d * a[0])
    for i, h in enumerate([1.0e-6, 1.0e-5, 1.0e-5]):
        fd = (bank(geom + d[i] * h).apply(a[:1]) - bank(geom - d[i] * h).apply(a[:1]))[0] / (2 * h)
        relative(j[i], fd, 1e-5)
    raw = op.apply(a)
    raw[1:] += j
    expected = np.c_[(raw * w) @ raw.T, (raw * w) @ B.T]
    assert_allclose(op.normal(a, d, w, B * w), expected, atol=1e-8, rtol=2e-9)


def test_gaussian_limit():
    x = np.linspace(10, 20, 10001)
    op = profiles(x, [15.0], [4.0], [0.0], full=True)
    y = op.apply([[1.0]])[0]
    expected = np.exp(-0.5 * ((x - 15) / 0.02) ** 2) / (0.02 * np.sqrt(2 * np.pi))
    assert_allclose(y, expected, atol=1e-13, rtol=1e-13)


def measured(ex, key):
    cfg, base = load_config(ex / key)
    return observed(cfg, base), Crystal.read(base / cfg["cif"]), instrument(cfg, base), variables(cfg)


@pytest.mark.parametrize("terms", [0, 6])
def test_projection(ex, backend, terms):
    p, c, inst, v = measured(ex, "lab6-fixed.json")
    z = np.array([[0.212, 0.005, 0.004], [0.186, 0.002, 0.006], [0.242, 0.004, 0.003], [0.292, 0.008, 0.007]])
    plan = FixedPlan.build(p, c, inst, v, terms=terms, backend=backend)
    full = FixedPlan.build(p, c, inst, v, terms=terms, compress=False, backend="cpu")
    s = full.scores(z)
    assert_allclose(plan.scores(z), s, rtol=3e-10)
    ix, top = plan.scores(z, top=2)
    assert_allclose(top, np.sort(s)[:2], rtol=3e-10)
    assert_allclose(ix, np.argsort(s)[:2])
    if backend == "cuda":
        assert plan.score_gpu.last_payload["d2h_bytes"] == 32
    r, j = plan._jacobian(z[0])
    step = np.eye(3) * 1.0e-7
    finite = np.array([(plan._jacobian(z[0] + u)[0] - plan._jacobian(z[0] - u)[0]) / 2e-7 for u in step])
    relative(j.T, finite, 5e-8)
    p2 = replace(p, y=p.y * 1.17)
    other = plan.with_observations(p2)
    assert_allclose(other.scores(z), s, rtol=3e-10)
    with pytest.raises(ValueError):
        plan.with_observations(replace(p, sigma=p.sigma * 1.5))
    u = plan.fit(start=z[0], fused=True)
    t = full.fit(start=z[0], fused=False)
    assert u.converged and t.converged
    relative(u.calculated, t.calculated, 1.0e-6)
    assert u.rwp == pytest.approx(t.rwp, abs=1.0e-8)
    if terms:
        assert u.params["B1.x"] == pytest.approx(0.199, abs=0.006)
    vv, code, n = plan.multistart(z, iterations=1)
    assert (n == 1).all()
    assert_allclose(vv, z, atol=1e-15)
    with pytest.raises(ValueError):
        plan.multistart(z, iterations=0)


def test_moving_model(ex, backend):
    p, c, i, v = measured(ex, "lab6-moving.json")
    m = MovingModel(p, c, i, v, backend=backend)
    assert m._can_fuse
    if backend == "cuda":
        assert m.device_steps
    a = m.fit(fused=True)
    b = m.fit(fused=False)
    assert a.converged and b.converged
    assert a.rwp < 9
    relative(a.calculated, b.calculated, 2.0e-7)
    assert_allclose(a.crystal.cell, b.crystal.cell, atol=3.0e-8)
    for lim in [1, 2, 5]:
        f = m.fit(fused=True, iterations=lim)
        g = m.fit(fused=False, iterations=lim)
        relative(f.calculated, g.calculated, 3.0e-7)
        assert f.evaluations <= lim
        if lim == 1:
            assert not f.converged


def test_peak_derivatives(ex, backend):
    p, c, i, v = measured(ex, "rutile.json")
    i = replace(i, size_um=0.72, microstrain=300.0, variable_slit=True)
    v = v + [
        Variable("instrument.ratio", 0.1, 0.9),
        Variable("instrument.size_um", 0.1, 1.2),
        Variable("instrument.microstrain", 100, 600),
        Variable("O1.x", 0.25, 0.35, {"O1.y": 1.0}),
    ]
    m = MovingModel(p, c, i, v, backend=backend, margin=0.0)
    for line in (True, False):

        def bragg(q):
            h = m.compiled[line]
            peaks, rows, shape = h.evaluate(m._cell(q), m._instrument(q), q)
            return np.asarray(peaks).copy(), host(rows).copy(), host(shape).copy()

        peaks, rows, shape = bragg(m.start)
        for j, var in enumerate(v):
            step = (var.upper - var.lower) * 1.0e-5
            dq = np.eye(len(v))[j] * step
            a, b, _ = bragg(m.start + dq)
            x, y, _ = bragg(m.start - dq)
            assert_allclose((a - x) / (2 * step), shape[j], atol=2.0e-6, rtol=3.0e-6)
            assert_allclose((b[0] - y[0]) / (2 * step), rows[1 + j], atol=5.0e-5, rtol=5.0e-6)


def test_decomposition_and_mixture(ex, backend):
    x = np.linspace(9.0, 95.0, 4301)
    a = Crystal.read(ex / "lab6.cif")
    b = Crystal.read(ex / "ni.cif")
    # A Pawley doublet shares F². Switch off dispersion across the two energies here.
    inst = Instrument(1.5406, W=5.0, X=2.0, wavelength2=1.5444, ratio=0.45, shl=0.015, anomalous=False)
    y, _ = simulate(a, inst, x, scale=0.87, background=[4.0, 1.0])
    z, _ = simulate(b, inst, x, scale=0.23)
    sigma = np.sqrt(y)
    m, curve = mixture(Pattern(x, y + z, sigma), [a, b], inst, terms=2, backend=backend)
    assert_allclose(m["scales"], [0.87, 0.23], rtol=1e-11)
    relative(curve, y + z, 1e-12)
    p = Pattern(x, y, sigma)
    pawley = decompose(p, a, inst, method="pawley", terms=2, backend=backend)
    assert pawley.rwp < 1.0e-7
    assert np.all(pawley.intensities >= 0)
    d = decompose(p, a, inst, method="lebail", terms=2, backend=backend, tolerance=1.0e-9, iterations=500)
    assert d.rwp < 1.0e-4 and d.converged
    plan = PawleyPlan(
        p,
        a.cell,
        a.group,
        replace(inst, zero=0.019),
        [Variable("cell.a", 4.12, 4.2), Variable("instrument.zero", -0.1, 0.1)],
        terms=2,
        backend=backend,
    )
    fit, calc, _ = plan.fit()
    assert fit["converged"]
    relative(calc, y, 1.0e-7)
    assert fit["parameters"]["instrument.zero"] == pytest.approx(0, abs=1.0e-7)
