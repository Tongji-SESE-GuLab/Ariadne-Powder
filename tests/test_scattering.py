"""Pair sums, direct quadratures, absolute background scaling and SAXS."""

from dataclasses import replace
import gemmi
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.special import spherical_jn

from powdercore import Pattern, ReductionPlan, debye, pdf_transform, normalized_sq
from powdercore.scattering import amplitude_table, host
from powdercore.jobs import load_config, observed, axis_grid
from powdercore.saxs import sphere_amplitude, hard_sphere_sf, SpherePlan
from conftest import relative


@pytest.mark.parametrize("typ", ["neutron", "xray"])
def test_debye(ex, backend, typ):
    rng = np.random.default_rng(6)
    x = rng.uniform(-15, 16, (46, 3))
    x[3] = x[0]
    x[7] = x[0] + [1e-6, 0, 0]
    u = np.where(np.arange(len(x)) % 2, 0.008, 0.0)
    el = np.resize(["Ni", "C", "O", "H"], len(x)).tolist()
    occ = rng.uniform(0.2, 1.0, len(x))
    q = np.arange(261) * 0.14
    ff = amplitude_table(el, q, typ, u) * occ[:, None]
    dist = np.linalg.norm(x[:, None] - x, axis=2)
    ref = np.array([f @ np.sinc(d * dist / np.pi) @ f for d, f in zip(q, ff.T)])
    assert ref[0] == pytest.approx(ff[:, 0].sum() ** 2, rel=1.0e-12)
    for method in ("direct", "moments"):
        y, info = debye(
            x, el, q, occupancies=occ, uiso=u, method=method, radiation=typ, backend=backend, return_info=True
        )
        relative(y, ref, 1.0e-11)
        if method == "moments":
            assert info["per_pair_sinc_error_bound"] < 1e-13
            # Half-period wrapping of radial bins at a much coarser dQ.
            z = debye(x, el, q[10::5], occupancies=occ, uiso=u, method=method, radiation=typ, backend=backend)
            relative(z, ref[10::5], 1.0e-11)
    nonuniform = q**1.1
    with pytest.raises(ValueError, match="aligned"):
        debye(x, el, nonuniform, method="moments", backend=backend)


def test_two_points_and_faber_ziman(backend):
    q = np.linspace(0, 23, 128)
    d = 2.42
    amp = gemmi.Element("Ni").neutron92.get_coefs()[0]
    y = debye([[0, 0, 0], [0, 0, d]], ["Ni", "Ni"], q, radiation="neutron", backend=backend)
    assert_allclose(y, 2 * amp**2 * (1 + np.sinc(d * q / np.pi)), rtol=3e-14)
    assert_allclose(
        normalized_sq(q, 0.5 * y, {"Ni": 1}, radiation="neutron"), 1 + np.sinc(d * q / np.pi), rtol=3e-14
    )
    with pytest.raises(ValueError):
        normalized_sq(q, y, {"C": -0.2})


@pytest.mark.parametrize("window", ["none", "lorch"])
def test_quadrature(backend, window):
    q = np.linspace(0.21, 22.71, 375)
    r = np.linspace(0.031, 19.95, 484)
    f = np.sin(2.71 * q) * np.exp(-0.003 * q * q)
    a = f * np.sinc(q / q[-1]) if window == "lorch" else f
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    ref = 2 / np.pi * trap(a * np.sin(r[:, None] * q), q, axis=1)
    for method in ("direct", "chirp", "auto"):
        y = pdf_transform(q, f, r, kind="fq", window=window, backend=backend, method=method)
        relative(y, ref, 3.0e-12)
        s = pdf_transform(q, 1 + f / q, r, kind="sq", window=window, backend=backend, method=method)
        relative(s, ref, 3.0e-12)
    with pytest.raises(ValueError):
        pdf_transform(q**1.01, f, r, method="chirp", backend=backend)


def test_multiple_background_batch(backend):
    q = np.arange(250) * 0.1
    r = np.arange(171) * 0.05 + 0.03
    signal = 100 * (1 + 0.08 * np.sinc(2.37 * q / np.pi))
    blank = Pattern(q, 20.0 + 0.5 * q)
    holder = Pattern(q[::2], 7.0 + q[::2])
    bg = 0.2 * blank.y + 1.3 * (7.0 + q)
    frames = np.array([bg + signal * i for i in (0.4, 1.0, 2.0, 3.0)])
    model = ReductionPlan(
        q,
        r,
        axis="q",
        mode="neutron",
        composition={"Ni": 1},
        qmax=20,
        qmaxinst=24,
        backgrounds=[(blank, 0.2), (holder, 1.3)],
        window="lorch",
        backend=backend,
        transform="chirp",
    )
    model.tile = 2
    scales, s, f, g = model.calculate(frames)
    assert_allclose(scales * [0.4, 1, 2, 3], scales[1], rtol=3e-13)
    assert_allclose((s - 1) * model.q, f, atol=3e-14)
    reference = pdf_transform(model.q, f[1], r, kind="fq", window="lorch", method="direct")
    for row in g:
        relative(row, reference, 1.0e-11)
    assert_allclose(model.calculate(frames, only_gr=True), g, atol=1.0e-13)
    if backend == "cuda":
        assert model.last_payload["tiles"] == 2
        assert model.last_payload["d2h_bytes"] == g.nbytes + 8 * len(g)
    with pytest.raises(ValueError):
        model.calculate(-frames[0])


@pytest.mark.parametrize("key", ["au-dna", "batio3", "ceo2", "menthol", "ni", "pt", "sapphire", "si-ni"])
def test_reduction_references(ex, key, backend):
    cfg, base = load_config(ex / "total" / (key + ".json"))
    p = observed(cfg, base)
    backgrounds = [(Pattern.read(base / b["data"]), b["scale"]) for b in cfg.get("backgrounds", [])]
    factor = Pattern.read(base / cfg["form_factor"]) if cfg.get("form_factor") else None
    m = ReductionPlan(
        p.x,
        axis_grid(cfg["r_grid"]),
        backgrounds=backgrounds,
        form_factor=factor,
        **cfg["reduction"],
        backend=backend,
    )
    scale, s, f, gr = m.calculate(p.y)
    assert scale > 0.0
    ref = Pattern.read(base / "reference" / (key + ".gr"))
    assert_allclose(ref.x, m.r, atol=1.0e-10)
    relative(gr, ref.y, 8.0e-5 if key == "sapphire" else 5.0e-6)
    if key == "au-dna":
        assert m.metadata["r_above_nyquist_points"] > 1000
    fq = base / "reference" / (key + ".fq")
    if fq.exists():
        ref = Pattern.read(fq)
        assert_allclose(ref.x, m.q, atol=1.0e-10, rtol=5.1e-6)
        relative(f, ref.y, 1.0e-4)


def test_sphere_integral_and_interaction(backend):
    radii = np.array([3.0, 24.0, 100.0])
    q = np.r_[0.0, 1.0e-10, 1.0e-6, 0.001, 0.0026, 0.023, 0.1, 0.4]
    y = sphere_amplitude(q, radii, backend)
    u = q[1:, None] * radii
    ref = 3 * spherical_jn(1, u) / u
    assert_allclose(y[0], 1.0)
    assert_allclose(y[1:], ref, atol=3.0e-10, rtol=1e-11)
    f = 0.13
    hard = host(hard_sphere_sf(q, 100, f, backend=backend))
    assert hard[0] == pytest.approx((1 - f) ** 4 / (1 + 2 * f) ** 2, rel=1e-12)
    a = (1 + 2 * f) ** 2 / (1 - f) ** 4
    b = -6 * f * (1 + 0.5 * f) ** 2 / (1 - f) ** 4
    for x, actual in zip(q, hard):
        avg = quad(lambda t: t * t * np.sinc(200 * x * t / np.pi) * (a + b * t + 0.5 * f * a * t**3), 0, 1)[0]
        assert actual == pytest.approx(1 / (1 + 24 * f * avg), rel=5.0e-11)


def test_log_normal_fit(backend):
    q = np.linspace(0.001, 0.15, 160)
    r = np.geomspace(10, 260, 159)
    t = Pattern(q, np.ones_like(q))
    y = SpherePlan(t, r).model(129.0, 0.12, 100.0, 0.25)
    m = SpherePlan(replace(t, y=y), r, backend=backend)
    info, calc = m.fit(median=113.0, sigma=0.16)
    assert info["converged"]
    assert_allclose(list(info["parameters"].values()), [129.0, 0.12, 100.0, 0.25], rtol=2.0e-9)
    relative(calc, y, 2.0e-10)
    s = m.grid_scores([[120, 0.11], [129.0, 0.12], [140, 0.13]])
    assert s.argmin() == 1
    w, b, fit = m.distribution(0.0001)
    assert w.min() >= 0
    relative(fit, y, 0.002)
