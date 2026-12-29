"""Fixed-width CPD files and shared-parameter nonlinear derivatives."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from powdercore import Pattern, JointRietveld
from powdercore.jobs import load_config, multipattern_model


def test_std(ex):
    x = Pattern.read(ex / "cpd/PBSO4.XRA", unit="cdeg")
    n = Pattern.read(ex / "cpd/PBSO4.CWN", unit="cdeg")
    raw = Pattern.read(ex / "structure/Pbso4.raw")
    assert len(n.x) == 2919 and len(x.x) == 6001
    assert_allclose(n.x[[0, -1]], [10.0, 155.9])
    assert_allclose(n.y[:4], [220, 214, 219, 224])
    # Counts are averages over a detector multiplicity varying from 1 to 10.
    mult = n.weight * n.y
    assert_allclose(mult, np.rint(mult))
    assert_allclose(mult[[0, 40, 41, 42, -1]], [1, 1, 2, 2, 1])
    assert np.max(mult) == pytest.approx(10)
    assert_allclose(x.weight, 1.0 / np.maximum(x.y, 1))
    assert_allclose(x.x[[0, -1]], [10.0, 160.0])
    assert_allclose(x.x, raw.x, atol=0.0001)
    diff = np.flatnonzero(x.y != raw.y)
    assert len(diff) == 2 and np.all(x.x[diff] > 100)
    with pytest.raises(ValueError, match="unit"):
        Pattern.read(ex / "cpd/PBSO4.XRA")


def test_cpd_joint(ex, backend):
    cfg, base = load_config(ex / "cpd/joint.json")
    cfg["datasets"][1]["weight"] = 0.7
    plan = multipattern_model(cfg, base, backend)
    assert len(plan.shared) == 14 and plan.size == 6319
    with pytest.raises(ValueError, match="positive"):
        JointRietveld(plan.models, plan.shared, {"neutron": 0.0})
    x = plan.start
    stat = plan.evaluate(x)
    assert_allclose(stat["H"], stat["H"].T, rtol=2e-8, atol=1e-6)
    for key in ("O1.Uiso", "O3.x", "xray.instrument.zero", "neutron.instrument.zero"):
        j = plan.names.index(key)
        h = np.eye(len(x))[j] * 1.0e-6
        fd = (plan.evaluate(x + h)["cost"] - plan.evaluate(x - h)["cost"]) / (4.0e-6)
        assert_allclose(stat["g"][j], fd, rtol=5e-4, atol=1e-3)
    info, parts, cov = plan.fit()
    assert info["converged"] and info["at_bound"] == []
    a, b = parts["xray"], parts["neutron"]
    assert_allclose(a.crystal.atoms, b.crystal.atoms, atol=1e-13)
    assert_allclose(info["weighted_sse"], a.chi2 + 0.7 * b.chi2, rtol=1e-10)
    assert cov.shape == (len(info["parameters"]),) * 2 and np.linalg.eigvalsh(cov)[0] > 0.0
    assert_allclose(cov[:14, :14], a.cov[:14, :14])
    assert_allclose(cov[:14, :14], b.cov[:14, :14])
