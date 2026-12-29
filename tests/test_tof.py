"""Independent quadrature and derivative tests of the TOF convolution."""

from dataclasses import replace
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
import pytest
from powdercore import Crystal, Pattern, TOFInstrument, TOFPawley, Variable, read_tof
from powdercore.jobs import load_config, variables
from powdercore.scattering import host
from conftest import relative


def test_hrpd_data(ex):
    p = read_tof(ex / "tof/sh1.xye", [800000, 5000000], packed=True)
    assert len(p.x) == 18327 and p.sigma.min() == 17
    assert p.x[p.y.argmax()] == 2956873.0
    with pytest.raises(ValueError):
        read_tof(ex / "tof/sh1.xye", [800000, 5000000])
    with pytest.raises(ValueError):
        read_tof(ex / "tof/sh1.xye", [0, 6.0e6], packed=True)


def example(ex):
    cfg, base = load_config(ex / "tof/ceo2.json")
    c = replace(Crystal.read(base / cfg["cif"]), cell=tuple(cfg["cell"]))
    return cfg, c, TOFInstrument(**cfg["instrument"])


def test_quadrature_tof(ex, backend):
    cfg, c, i = example(ex)
    x = np.array(
        [-110.0, -23.0, -7.0, -4.0, -1.5, -1.0, -0.23, 0.0, 0.7, 1.0, 3.0, 7.5, 16.0, 26.0, 50.0, 120.0]
    )
    p = Pattern(1.0e6 + x, np.arange(len(x)), np.linspace(1.0, 3.0, len(x)))
    m = TOFPawley(p, c, i, [], backend=backend, d_range=[3.0, 3.2], terms=1)
    peaks = np.array([[1.0e6, 1.0, 0.23, 0.19, 1.4]])

    def quadrature(r):
        def pv(t):
            return 0.77 * np.sqrt(4.0 * np.log(2) / np.pi) * np.exp(-4.0 * np.log(2) * t * t) + 0.23 * 2.0 / (
                np.pi * (1.0 + 4 * t * t)
            )

        def f(u):
            return (0.19 * pv(r + 0.19 * u) + 1.4 * pv(r - 1.4 * u)) * np.exp(-u) / 1.59

        return quad(
            f,
            0,
            45,
            epsabs=1.0e-14,
            epsrel=1.0e-12,
            points=[0.0, 0.5, 1.0, 2.0, 5.0, 8.0, 12.0, 16.0, 20.0, 25.0],
        )[0]

    def bank(a):
        return host(m.bank(a)).copy()[:, 0, :]

    y = bank(peaks)
    expected = np.array([quadrature(t) for t in p.x - 1.0e6]) / p.sigma
    relative(y[0], expected, 2e-9)
    for j, step in enumerate(1.0e-5 * np.eye(5)):
        num = (bank(peaks + step)[0] - bank(peaks - step)[0]) / ((peaks + step)[0, j] - (peaks - step)[0, j])
        relative(y[1 + j], num, 2.0e-6)


def test_tof_recovery(ex, backend):
    cfg, c, i = example(ex)
    p = read_tof(ex / "tof/sh1.xye", cfg["range"], packed=True)
    with pytest.raises(ValueError, match="calibrate"):
        TOFPawley(
            p,
            c,
            i,
            [Variable("dilation", 0.99, 1.01), Variable("t1", 1e5, 2e6)],
            d_range=cfg["d_range"],
            backend=backend,
        )
    # Use real raw data with the compact instrument hypothesis.
    model = TOFPawley(
        p,
        c,
        i,
        variables(cfg["calibration"]),
        backend=backend,
        estimate_t1=True,
        d_range=cfg["d_range"],
        order=cfg["order"],
    )
    result, y, b = model.fit()
    assert result["converged"] and not result["at_bound"]
    assert result["rwp_percent"] == pytest.approx(8.631553, abs=2e-5)
    assert all(r["area"] >= 0.0 for r in result["lines"])
    assert_allclose(result["weighted_sse"], p.weight @ ((p.y - y) ** 2), rtol=1.0e-10)
    assert np.all(b > 0)
