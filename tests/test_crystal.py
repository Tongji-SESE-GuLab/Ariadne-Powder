"""Independent complex-amplitude sums and crystallographic conventions."""

from dataclasses import replace
import gemmi
import numpy as np
import pytest
from numpy.testing import assert_allclose

from powdercore import Crystal, Site, StructurePlan, Variable, Bond
from powdercore.chemistry import neighbors, coordination, unwrap_molecule
from powdercore.fit import restraints
from powdercore.pair import isotropic
from conftest import relative


def independent_f2(c, h, rad, wavelength, pair):
    # Enumerate crystallographic copies with the public Gemmi operation API.
    # In particular do not call Crystal.orbit, scattering_table or either backend.
    total = np.zeros(len(h), complex)
    s2 = 0.25 * c.unit.calculate_1_d2_array(h)
    for site in c.sites:
        el = gemmi.Element(site.element)
        if rad == "neutron":
            ff = el.neutron92.get_coefs()[0]
        else:
            a = el.it92.get_coefs()
            ff = a[8] + sum(a[i] * np.exp(-a[i + 4] * s2) for i in range(4))
            if wavelength and el.atomic_number >= 3:
                ff = ff + complex(*gemmi.cromer_liberman(el.atomic_number, 12398.41984332 / wavelength))
        seen = set()
        for op in c.sg.operations():
            pos = np.array(op.apply_to_xyz(site.xyz))
            key = tuple(np.rint(pos * 1.0e8).astype(int) % 100000000)
            if key in seen:
                continue
            seen.add(key)
            if site.uij:
                v = np.array([op.apply_to_hkl(q.tolist()) for q in h])
                v = v * np.array(c.unit.reciprocal().parameters[:3])
                a, b, d, e, f, g = site.uij
                u = np.array([[a, e, f], [e, b, g], [f, g, d]])
                dw = np.exp(-2 * np.pi**2 * np.sum((v @ u) * v, axis=1))
            else:
                dw = np.exp(-8 * np.pi**2 * site.uiso * s2)
            total += site.occ * ff * dw * np.exp(2j * np.pi * (h @ pos))
    value = abs(total) ** 2
    if pair:
        return 0.5 * (value + independent_f2(c, -h, rad, wavelength, False))
    return value


def mono():
    return Crystal(
        (6.1, 8.8, 7.6, 90.0, 113.0, 90.0),
        "P 21/c",
        (
            Site("Fe", "Fe", (0.13, 0.29, 0.71), 0.59, uij=(0.005, 0.007, 0.011, 0.001, -0.002, 0.0015)),
            Site("O1", "O", (0.35, 0.16, 0.84), 0.31, 0.012),
            Site("N1", "N", (0.0, 0.0, 0.0), uiso=0.004),
        ),
    )


@pytest.mark.parametrize("radiation,average", [("xray", True), ("xray", False), ("neutron", True)])
def test_force_amplitude(backend, radiation, average):
    h = np.random.default_rng(45).integers(-5, 6, (121, 3), dtype=np.int32)
    h[:6] = [[0, 0, 0], [1, 2, 0], [0, 1, 0], [0, 0, 1], [1, 0, 2], [-1, -2, 0]]
    c = mono()
    for g in (c, replace(c, group="P 1"), replace(c, group="P 21")):
        target = independent_f2(g, h, radiation, 1.5406, average)
        model = StructurePlan(g, h, wavelength=1.5406, radiation=radiation, average=average, backend=backend)
        assert_allclose(model.evaluate(), target, atol=2e-10, rtol=2e-11)
        if radiation == "xray" and g.group == "P 1":
            assert np.isclose(target[1], target[5]) == average


def test_multiplicities_and_cif(ex, tmp_path):
    c = Crystal.read(ex / "ni.cif")
    assert c.composition == {"Ni": 4}
    h, m = c.reflections(1.01)
    assert set(m) == {6, 8, 12, 24}
    assert all((row % 2 == row[0] % 2).all() for row in h)
    assert len(neighbors(c, (0, 0, 0), 2.55)) == 12
    assert coordination(c, {"Ni-Ni": 2.55})[0]["coordination_number"] == 12
    for c in [c, mono(), Crystal.read(ex / "pdf/cdse.cif")]:
        fn = tmp_path / "atoms.cif"
        c.write(fn)
        d = Crystal.read(fn)
        assert d.sg.number == c.sg.number
        assert_allclose(d.cell, c.cell, atol=1e-13)
        assert_allclose(c.atoms, d.atoms, atol=1e-13)
        assert_allclose(c.orbit, d.orbit, atol=1e-13)
        if c.group == "P 21/c":
            assert isotropic(d).sites[0].uiso > 0 and d.sites[0].uiso == 0


def test_gradient_occupancy_ties_and_cache(backend):
    c = mono()
    variables = [
        Variable("Fe.x", 0.05, 0.22, {"O1.y": -0.65}),
        Variable("Fe.occ", 0.2, 0.8, {"O1.occ": -1.0}),
        Variable("O1.Uiso", 0.0001, 0.03),
    ]
    h, _ = c.reflections(0.96)
    ref = StructurePlan(c, h, variables, cache=False, wavelength=0.72, backend="cpu")
    plan = StructurePlan(c, h, variables, wavelength=0.72, backend=backend)
    z = ref.start + np.array([0.02, -0.03, 0.001])
    f, j = plan.evaluate(z, True)
    assert_allclose(f, ref.evaluate(z), rtol=1e-11, atol=2.0e-10)
    for i, step in enumerate([2.0e-7, 1.0e-6, 1.0e-7]):
        v = np.eye(3)[i] * step
        relative(j[i], (ref.evaluate(z + v) - ref.evaluate(z - v)) / (2 * step), 1e-8)
    a = np.array([z, plan.start])
    assert_allclose(plan.batch(a), [ref.evaluate(q) for q in a], rtol=5e-11, atol=3e-10)
    with pytest.raises(ValueError, match="outside"):
        plan.evaluate([0.14, 0.5, -0.6])


def test_validation():
    c = mono()
    assert c.multiplicity.tolist() == [4, 4, 2]
    for variable in [
        Variable("Fe.Uiso", 0, 0.1),
        Variable("N1.y", -0.1, 0.1),
        Variable("O1.occ", 0, 1, {"Fe.occ": -1.0}),
    ]:
        with pytest.raises(ValueError):
            c.directions([variable])
    for h in ([[1.5, 2, 0]], [[1.0, 2.0]], [[np.nan, 0.0, 1]]):
        with pytest.raises(ValueError):
            StructurePlan(c, h)
    with pytest.raises(ValueError):
        Site("O", "O", (0, 0, 0), uij=(0, 0, 0, 1, 0, 0))
    with pytest.raises(ValueError):
        replace(c, group="P m -3 m")
    with pytest.raises(ValueError):
        c.updated(*[c.directions([Variable("O1.x", 0.3, 0.5)])[1], np.array([np.nan])])


def test_symmetry_bonds_and_lattice_wrap():
    c = Crystal(
        (10, 10, 10, 90, 90, 90),
        "P 1",
        (Site("C1", "C", (0.94, 0.2, 0.1)), Site("O1", "O", (0.08, 0.2, 0.1))),
    )
    u, edges = unwrap_molecule(c, {"C-O": 1.6})
    assert edges == [(0, 1)] and u.sites[1].xyz[0] == pytest.approx(1.08)
    _, dirs = c.directions([Variable("O1.x", 0, 0.2)])
    b = Bond("C1", "O1", 1.4, 0.02, image=(1, 0, 0), max_error=0.05)
    y, j, geo = restraints(c, dirs, np.zeros(1), [b])
    assert_allclose(y, 0, atol=1e-12)
    assert_allclose(j, 500.0)
    assert geo[0]["accepted"]
    with pytest.raises(ValueError):
        restraints(c, dirs, np.zeros(1), [replace(b, op="-x,-y,-z")])


def test_iza_mfi_large_cell(ex, backend):
    """288-atom ZSM-5, 3226 unique reflections and anomalous scattering."""
    c = Crystal.read(ex / "zsm5.cif")
    assert c.composition == {"Si": 96, "O": 192}
    h, _ = c.reflections(1.20)
    assert len(h) == 3226
    plan = StructurePlan(c, h, wavelength=0.71073, radiation="xray", average=True, backend=backend)
    ref = independent_f2(c, h, "xray", 0.71073, True)
    relative(plan.evaluate(), ref, 2.0e-12)
