"""Conventional crystallographic cells, physical occupancies and independent variables."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Mapping

import gemmi as gm
import numpy as np

from . import _native

B_PER_U = 8 * np.pi**2
_FIELDS = ("x", "y", "z", "occ", "Uiso")


@dataclass(frozen=True)
class Site:
    label: str
    element: str
    xyz: tuple[float, float, float]
    occ: float = 1.0
    uiso: float = 0.0
    # CIF U11,U22,U33,U12,U13,U23 in squared angstrom.
    uij: tuple[float, ...] | None = None
    disorder: int = 0

    def __post_init__(self):
        atom = gm.Element(self.element)
        if not self.label or atom.atomic_number == 0 or self.element != atom.name:
            raise ValueError(f"unrecognized label/element {self.label!r}, {self.element!r}")
        if not 0 <= self.occ <= 1 or not 0 <= self.uiso < np.inf:
            raise ValueError(f"{self.label}: invalid occupancy or displacement")
        if len(self.xyz) != 3 or not np.isfinite(self.xyz).all():
            raise ValueError(f"{self.label}: invalid fractional coordinates")
        if self.uij is not None:
            if self.uiso or len(self.uij) != 6 or not np.isfinite(self.uij).all():
                raise ValueError(f"{self.label}: invalid anisotropic displacement")
            if np.linalg.eigvalsh(_tensor(self.uij)).min() < -1e-10:
                raise ValueError(f"{self.label}: non-positive-semidefinite Uij")


def _tensor(u):
    a, b, c, d, e, f = u
    return np.array([[a, d, e], [d, b, f], [e, f, c]])


@dataclass(frozen=True)
class Variable:
    """An absolute primary parameter with optional tied changes per unit change."""

    name: str
    lower: float
    upper: float
    ties: Mapping[str, float] | None = None

    def __post_init__(self):
        if not np.isfinite([self.lower, self.upper]).all() or self.lower >= self.upper:
            raise ValueError(f"set finite, ordered bounds for {self.name}")
        if self.ties and (self.name in self.ties or not np.isfinite(list(self.ties.values())).all()):
            raise ValueError("invalid parameter tie")


@dataclass(frozen=True)
class Crystal:
    cell: tuple[float, ...]
    group: str
    sites: tuple[Site, ...]
    name: str = "phase"

    def __post_init__(self):
        uc = self.unit
        if len(self.cell) != 6 or not np.isfinite([*self.cell, uc.volume]).all() or min(self.cell[:3]) <= 0:
            raise ValueError("invalid cell metric")
        if not all(0 < x < 180 for x in self.cell[3:]) or uc.volume <= 1e-8:
            raise ValueError("singular cell")
        if not self.sites or len(self.labels) != len(self.sites):
            raise ValueError("require sites with unique, nonempty labels")
        if not uc.is_compatible_with_spacegroup(self.sg, 1e-5):
            raise ValueError(f"cell is incompatible with {self.sg.xhm()}")

    @cached_property
    def labels(self):
        return {s.label: i for i, s in enumerate(self.sites)}

    @cached_property
    def unit(self):
        return gm.UnitCell(*self.cell)

    @cached_property
    def sg(self):
        return gm.SpaceGroup(self.group)

    @cached_property
    def metric(self):
        return np.array(self.unit.reciprocal_metric_tensor().as_mat33())

    @cached_property
    def atoms(self):
        return np.array([(*s.xyz, s.occ, s.uiso) for s in self.sites], dtype=float)

    @classmethod
    def read(cls, path, block=None):
        doc = gm.cif.read_file(str(path))
        if block is None and len(doc) != 1:
            raise ValueError("select a single CIF data block by name")
        b = doc[0] if block is None else doc[block]
        for tag in ("_symmetry_Int_Tables_number", "_space_group_IT_number", "_space_group.IT_number"):
            raw = b.find_value(tag)
            if raw and gm.cif.as_string(raw).isdigit() and raw != gm.cif.as_string(raw):
                b.set_pair(tag, gm.cif.as_string(raw))
        st = gm.make_small_structure_from_block(b)
        if st.spacegroup is None:
            raise ValueError("CIF needs a recognized space group and setting")
        if st.check_spacegroup():
            raise ValueError(f"conflicting CIF space group: {st.check_spacegroup()}")
        for tag in ("fract_x", "fract_y", "fract_z", "occupancy"):
            col = b.find_values("_atom_site_" + tag)
            if (tag != "occupancy" and len(col) != len(st.sites)) or any(gm.cif.is_null(v) for v in col):
                raise ValueError(f"missing or unknown atom_site_{tag}")
        sites = []
        for s in st.sites:
            if s.charge:
                raise ValueError(f"{s.label}: explicit ionic types require a chosen form-factor table")
            u = tuple(s.aniso.elements_pdb())
            sites.append(
                Site(
                    s.label,
                    s.element.name,
                    tuple(s.fract),
                    s.occ,
                    0.0 if any(u) else s.u_iso,
                    u if any(u) else None,
                    s.disorder_group,
                )
            )
        return cls(tuple(st.cell.parameters), st.spacegroup.xhm(), tuple(sites), st.name)

    def write(self, path):
        doc = gm.cif.Document()
        b = doc.add_new_block("".join(c if c.isalnum() or c in "-_" else "_" for c in self.name) or "phase")
        for tag, x in zip(
            ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma"), self.cell
        ):
            b.set_pair("_cell_" + tag, f"{x:.15g}")
        b.set_pair("_space_group_IT_number", str(self.sg.number))
        b.set_pair("_space_group_name_H-M_alt", gm.cif.quote(self.sg.xhm()))
        b.set_pair("_space_group_name_Hall", gm.cif.quote(self.sg.hall))
        sym = b.init_loop("_space_group_symop_", ["operation_xyz"])
        for op in self.sg.operations():
            sym.add_row([gm.cif.quote(op.triplet())])
        tab = b.init_loop(
            "_atom_site_",
            [
                "label",
                "type_symbol",
                "fract_x",
                "fract_y",
                "fract_z",
                "occupancy",
                "U_iso_or_equiv",
                "adp_type",
                "disorder_group",
            ],
        )
        for s in self.sites:
            ueq = self.unit.calculate_u_eq(gm.SMat33d(*s.uij)) if s.uij else s.uiso
            tab.add_row(
                [
                    gm.cif.quote(s.label),
                    s.element,
                    *(f"{v:.15g}" for v in (*s.xyz, s.occ, ueq)),
                    "Uani" if s.uij else "Uiso",
                    str(s.disorder) if s.disorder else ".",
                ]
            )
        if any(s.uij for s in self.sites):
            tab = b.init_loop("_atom_site_aniso_", ["label", "U_11", "U_22", "U_33", "U_12", "U_13", "U_23"])
            for s in self.sites:
                if s.uij:
                    tab.add_row([gm.cif.quote(s.label), *(f"{v:.15g}" for v in s.uij)])
        doc.write_file(str(path))

    @cached_property
    def operations(self):
        return np.array([op.float_seitz() for op in self.sg.operations()])[:, :3]

    @cached_property
    def _orbit_info(self):
        rot = self.operations[:, :, :3]
        tr = self.operations[:, :, 3]
        star = np.sqrt(np.diag(self.metric))
        orth = np.array(self.unit.orth.mat)
        rows, stabilizers = [], []
        for i, s in enumerate(self.sites):
            xyz = rot @ s.xyz + tr
            # Equivalence is by lattice translation within this atom's orbit only.
            # Keep the map for testing admissible special-position displacements.
            delta = xyz[:, None, :] - xyz[None, :, :]
            cart = (delta - np.rint(delta)) @ orth.T
            same = np.einsum("ijk,ijk->ij", cart, cart) < 1e-8
            unique = np.flatnonzero(~np.tril(same, -1).any(axis=1))
            if not np.all(same[:, unique].sum(axis=1) == 1) or len(rot) % len(unique):
                raise ValueError(f"{s.label}: ambiguous nearly special position")
            stabilizers.append(rot[same[0]] - rot[0])
            if s.uij:
                us = np.outer(star, star) * _tensor(s.uij)
                trans = rot @ us @ rot.transpose(0, 2, 1)
                if not np.allclose(trans[same[0]], trans[0], atol=1e-10):
                    raise ValueError(f"{s.label}: Uij breaks site symmetry")
            for op in unique:
                u = trans[op][(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)] if s.uij else (0.0,) * 6
                rows.append((i, *rot[op].ravel(), *tr[op], *u, float(bool(s.uij))))
        return np.asarray(rows, dtype=float), stabilizers

    @property
    def orbit(self):
        return self._orbit_info[0]

    @property
    def multiplicity(self):
        return np.bincount(self.orbit[:, 0].astype(int), minlength=len(self.sites))

    @property
    def composition(self):
        result = {}
        for s, m in zip(self.sites, self.multiplicity):
            result[s.element] = result.get(s.element, 0.0) + float(m * s.occ)
        return result

    def expanded(self):
        orb = self.orbit
        i = orb[:, 0].astype(int)
        xyz = np.einsum("nij,nj->ni", orb[:, 1:10].reshape(-1, 3, 3), self.atoms[i, :3]) + orb[:, 10:13]
        return np.mod(xyz, 1), i

    def directions(self, variables):
        def target(name):
            label, field = name.rsplit(".", 1)
            if label not in self.labels or field not in _FIELDS:
                raise ValueError(f"unknown variable {name}")
            return self.labels[label], _FIELDS.index(field)

        d = np.zeros((len(self.sites), 5, len(variables)))
        v0 = np.empty(len(variables))
        main = {p.name for p in variables}
        if len(main) != len(variables):
            raise ValueError("duplicate variable")
        for j, p in enumerate(variables):
            i, c = target(p.name)
            d[i, c, j] = 1.0
            v0[j] = self.atoms[i, c]
            if not p.lower <= v0[j] <= p.upper:
                raise ValueError(f"{p.name} starts outside bounds")
            for name, coef in (p.ties or {}).items():
                if name in main:
                    raise ValueError(f"cannot bind independent variable {name} twice")
                i, c = target(name)
                d[i, c, j] = coef
        for i, stab in enumerate(self._orbit_info[1]):
            if np.any(np.abs(stab @ d[i, :3]) > 1e-9):
                raise ValueError(f"{self.sites[i].label}: displacement breaks site symmetry")
            if self.sites[i].uij and np.any(d[i, 4]):
                raise ValueError("Uiso cannot vary at an anisotropic site")
        lo = np.array([p.lower for p in variables]) - v0
        hi = np.array([p.upper for p in variables]) - v0
        if (
            np.min(self.atoms[:, 3:] + np.minimum(d[:, 3:] * lo, d[:, 3:] * hi).sum(2)) < -1e-12
            or np.max(self.atoms[:, 3] + np.maximum(d[:, 3] * lo, d[:, 3] * hi).sum(1)) > 1 + 1e-12
        ):
            raise ValueError("bounds permit nonphysical occupancy or Uiso")
        return v0, d

    def updated(self, directions, delta):
        vals = self.atoms + directions @ np.asarray(delta)
        obj = replace(
            self,
            sites=tuple(
                replace(s, xyz=tuple(row[:3]), occ=float(row[3]), uiso=float(row[4]))
                for s, row in zip(self.sites, vals)
            ),
        )
        if not np.array_equal(obj.multiplicity, self.multiplicity):
            raise ValueError("refinement crossed a special position")
        return obj

    def reflections(self, dmin, dmax=0.0):
        if not 0 < dmin < np.inf or (dmax and not dmin < dmax < np.inf):
            raise ValueError("invalid d-spacing range")
        h = gm.make_miller_array(self.unit, self.sg, dmin, dmax, unique=True)
        if not len(h):
            raise ValueError("no allowed Bragg reflections")
        ops = self.sg.operations()
        # Orbit-stabilizer theorem. Include -h only if outside the point-group orbit.
        mult = len(ops) // ops.epsilon_factor_array(h).astype(np.int32)
        mult *= 2 - ops.centric_flag_array(h).astype(np.int32)
        order = np.argsort(self.unit.calculate_1_d2_array(h), kind="stable")
        return h[order], mult[order]


def scattering_table(elements, s2, radiation="xray", wavelength=None, corrections=None):
    """Neutral IT92 or bound coherent neutron amplitudes. s2=(sin(theta)/lambda)^2."""
    if radiation not in {"xray", "neutron"}:
        raise ValueError("radiation must be xray or neutron")
    s2 = np.asarray(s2, float)
    f0, fpp = [], []
    cache = {}
    for symbol in elements:
        if symbol not in cache:
            el = gm.Element(symbol)
            if el.atomic_number == 0:
                raise ValueError(f"unknown element {symbol!r}")
            if radiation == "xray":
                if not el.it92:
                    raise ValueError(f"no IT92 coefficients for {symbol}")
                c = np.array(el.it92.get_coefs())
                f = c[8] + c[:4] @ np.exp(-c[4:8, None] * s2)
            else:
                bc = el.neutron92.get_coefs()[0]
                if bc == 0 and symbol not in (corrections or {}):
                    raise ValueError(f"need a bound scattering length for {symbol}")
                f = np.full_like(s2, bc)
            if corrections and symbol in corrections:
                fp, imag = corrections[symbol]
            elif wavelength is not None and radiation == "xray" and el.atomic_number >= 3:
                if not np.isfinite(wavelength) or wavelength <= 0:
                    raise ValueError("invalid wavelength")
                fp, imag = gm.cromer_liberman(el.atomic_number, 12398.41984332 / wavelength)
            else:
                fp, imag = 0.0, 0.0
            cache[symbol] = f + fp, imag
        a, b = cache[symbol]
        f0.append(a)
        fpp.append(b)
    return np.asarray(f0), np.asarray(fpp)


class StructurePlan:
    """Fixed metric and hkl, changing ASU. CPU and CUDA use the same compiled inputs."""

    def __init__(
        self,
        crystal,
        hkl,
        variables=(),
        *,
        radiation="xray",
        wavelength=None,
        corrections=None,
        table=None,
        average=True,
        cache=True,
        backend="cpu",
    ):
        self.crystal = crystal
        self.variables = tuple(variables)
        self.start, self.directions = crystal.directions(self.variables)
        self.lower = np.array([v.lower for v in self.variables])
        self.upper = np.array([v.upper for v in self.variables])
        raw = np.asarray(hkl)
        if (
            raw.ndim != 2
            or raw.shape[1] != 3
            or not len(raw)
            or not np.isfinite(raw).all()
            or (np.abs(raw) > 100000).any()
            or (raw != np.rint(raw)).any()
        ):
            raise ValueError("expected finite integer h,k,l rows")
        self.hkl = h = np.ascontiguousarray(raw, np.int32)
        self.s2 = s2 = 0.25 * crystal.unit.calculate_1_d2_array(h)
        if table is None:
            table = scattering_table(
                [s.element for s in crystal.sites], s2, radiation, wavelength, corrections
            )
        table = tuple(np.ascontiguousarray(col, dtype=float) for col in table)
        if (
            len(table) != 2
            or table[0].shape != (len(crystal.sites), len(h))
            or table[1].shape != (len(crystal.sites),)
        ):
            raise ValueError("expected one real form-factor row and one imaginary amplitude per site")
        impl = _native.Factors
        if backend == "cuda":
            from .cuda import CudaFactors

            impl = CudaFactors
        elif backend != "cpu":
            raise ValueError(f"unknown backend {backend}")
        self.backend = backend
        self.engine = impl(h, s2, crystal.atoms, crystal.orbit, *table, self.directions, average, cache)

    def evaluate(self, values=None, jac=False):
        if values is None:
            delta = np.zeros_like(self.start)
        else:
            vector = np.asarray(values, float)
            if (
                vector.shape != self.start.shape
                or not np.isfinite(vector).all()
                or np.any((vector < self.lower - 1e-13) | (vector > self.upper + 1e-13))
            ):
                raise ValueError("parameter vector outside its declared domain")
            delta = vector - self.start
        f2, j = self.engine.evaluate(delta, jac)
        return (f2, j) if jac else f2

    def batch(self, values):
        a = np.asarray(values, float)
        if a.ndim != 2 or a.shape[1] != len(self.start) or not len(a) or not np.isfinite(a).all():
            raise ValueError("expected a finite matrix of candidates")
        if np.any((a < self.lower) | (a > self.upper)):
            raise ValueError("parameter matrix outside its declared domain")
        return self.engine.batch(np.ascontiguousarray(a - self.start))
