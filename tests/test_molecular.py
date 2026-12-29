"""Finite molecule tests independent of the small-box PDF implementation."""

import copy
import numpy as np
import pytest
from numpy.testing import assert_allclose

from powdercore import MolecularPDF, Pattern, debye
from powdercore.jobs import load_config
from powdercore.scattering import amplitude_table
from conftest import relative


@pytest.mark.parametrize("radiation", ["xray", "neutron"])
def test_debye_pair_multiplicities(ex, backend, radiation):
    m = load_config(ex / "pdf/sf6-octahedral.json")[0]["molecule"]
    q = np.r_[0.0, 1.0e-6, np.linspace(0.01, 25, 400)]
    m["radiation"] = radiation
    plan = MolecularPDF(q, backend=backend, **m)
    d, sigma = 1.582, 0.065
    xyz = d * np.vstack((np.zeros(3), np.eye(3), -np.eye(3)))
    labels = ["S"] + ["F"] * 6
    f = amplitude_table(labels, q, radiation)
    coherent = debye(xyz, labels, q, radiation=radiation, backend=backend, method="direct")
    expected = 7 * q * (coherent - (f * f).sum(0)) / (f.sum(0) ** 2) * np.exp(-0.5 * (q * sigma) ** 2)
    v = np.array([d, sigma, sigma, sigma])
    y, J = plan.calculate(v, jac=True)
    relative(y, expected, 1e-12)
    for i, step in enumerate(np.eye(len(v)) * 1e-6):
        numerical = (plan.calculate(v + step) - plan.calculate(v - step)) / 2e-6
        relative(J[i], numerical, 5e-8)
    r, calc, w = plan.fit(Pattern(q, 1.12 * y), q_range=(4.0, 25.0), tol=1.0e-13)
    assert r["converged"] and r["Rw_percent"] < 1e-5
    assert np.all(w[q < 4.0] == 0.0)
    assert_allclose(calc, 1.12 * y, atol=2.0e-7)
    bad = copy.deepcopy(m)
    bad["pairs"][2]["multiplicity"] = 2
    with pytest.raises(ValueError, match="15 unordered"):
        MolecularPDF(q, backend=backend, **bad)
