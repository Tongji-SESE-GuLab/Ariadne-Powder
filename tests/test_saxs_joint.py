"""SAXS interaction derivatives, shared parameters and row transfers."""

import json
import numpy as np
from numpy.testing import assert_allclose
import pytest

from powdercore import JointSAXS, Pattern
from powdercore.saxs import hard_sphere_sf, SpherePlan
from powdercore.jobs import run_job
from conftest import relative


def test_shared_tangent(backend):
    r = np.geomspace(25.0, 440.0, 257)
    q = np.r_[
        0.000001,
        0.0000014,
        0.0001,
        0.0002,
        0.5 / 320,
        1.99 / 320,
        2.0 / 320,
        2.01 / 320,
        np.linspace(0.007, 0.20, 205),
    ]
    p = Pattern(q, np.ones_like(q), 0.15 + 0.5 * q)
    other = Pattern(q[1::2], np.sin(q[1::2] * 50) + 2, np.ones_like(q[1::2]))
    model = JointSAXS({"a": p, "b": other}, r, backend=backend)
    v = model.start.copy()
    v[5:8] = [6.0, 0.1, 0.5]
    v[8:] = [190.0, 0.29, 3.0, 5.0, 0.1, 0.1]
    rows = model._evaluate(v, full=True)
    state = model.evaluate(v)
    for i, label in enumerate(model.labels):
        pattern = model.patterns[label]
        m, sd, radius, f, power, li, la, bg = v[model.maps[i]]
        single = SpherePlan(pattern, r, backend="cpu")
        form = single.model(m, sd, np.exp(li), 0.0)
        expected = (
            form * hard_sphere_sf(pattern.x, radius, f)
            + np.exp(la) * (pattern.x[0] / pattern.x) ** power
            + bg
        )
        assert_allclose(
            rows[0, model.parts[i]], (expected - pattern.y) / pattern.sigma, rtol=3.0e-11, atol=2.0e-10
        )
    jac = np.zeros((len(v), model.n))
    for ix, sl in zip(model.maps, model.parts):
        jac[ix, sl] = rows[1:, sl]
    assert_allclose(jac @ rows[0], state["g"], rtol=1.0e-9, atol=1.0e-8)
    assert_allclose(jac @ jac.T, state["H"], rtol=1.0e-9, atol=1.0e-8)
    for j, h in enumerate([1.0e-3, 1.0e-6, 1.0e-3, 1.0e-6, 2.0e-5, 1.0e-5, 1.0e-4, 1.0e-4]):
        step = np.eye(len(v))[j] * h
        fd = (model._evaluate(v + step, True)[0] - model._evaluate(v - step, True)[0]) / (2 * h)
        relative(fd, jac[j], 2.0e-6)
    with pytest.raises(ValueError, match="positive Q"):
        JointSAXS({"a": Pattern(q - q.min(), np.ones_like(q))}, r, backend=backend)


def test_ludox_shared(ex, tmp_path, backend):
    f = tmp_path / "joint"
    run = run_job(ex / "saxs/joint.json", f, backend=backend)
    z = json.loads((f / "fit.json").read_text())
    assert run["converged"] and run["points"] == 1447
    assert run["rwp_percent"] == pytest.approx(7.16212, abs=1e-4)
    assert len(z["parameters"]) == 38
    assert z["parameters"]["median_radius_A"] == pytest.approx(138.632, abs=0.003)
    assert np.all(
        np.diff([a["parameters"]["effective_volume_fraction"] for a in z["datasets"].values()]) > 0.0
    )
    assert z["conditional_esd"]["median_radius_A"] > 0.0
    for s in z["datasets"].values():
        for k in z["shared"]:
            assert s["parameters"][k] == z["parameters"][k]
    if backend == "cuda":
        assert z["iteration_transfer_bytes"] == {"h2d": 304, "d2h": 2160}
        assert z["final_residual_bytes"] == 8 * 1447
