"""Shared binary64 host/device reflection plan for moving conventional cells."""

from __future__ import annotations

import gemmi as gm
import numpy as np

from . import _native


def _metric6(g):
    return np.array([g[0, 0], g[1, 1], g[2, 2], 2 * g[0, 1], 2 * g[0, 2], 2 * g[1, 2]]) * 0.25


def _coefficients(crystal, lam, radiation, anomalous):
    result = []
    for s in crystal.sites:
        el = gm.Element(s.element)
        if radiation == "neutron":
            b = el.neutron92.get_coefs()[0]
            if b == 0.0:
                raise ValueError("missing neutron scattering length")
            result.append([0.0] * 8 + [b, 0.0])
        else:
            a = el.it92.get_coefs()
            fp, fpp = (
                gm.cromer_liberman(el.atomic_number, 12398.41984332 / lam)
                if (anomalous and el.atomic_number >= 3)
                else (0.0, 0.0)
            )
            result.append([*a[:8], a[8] + fp, fpp])
    return np.array(result)


def derivative_metric(crystal, group):
    """d(A^-1)=-A^-1(dA)A^-1 and d ln(V)=tr(A^-1 dA)/2."""
    g = crystal.metric
    direct = np.array(crystal.unit.metric_tensor().as_mat33())
    c = crystal.cell
    d = np.zeros((3, 3))
    for col in group:
        if col < 3:
            d[col, :] += direct[col, :] / c[col]
            d[:, col] += direct[:, col] / c[col]
        else:
            i, j = ((1, 2), (0, 2), (0, 1))[col - 3]
            d[i, j] = d[j, i] = -c[i] * c[j] * np.sin(np.deg2rad(c[col])) * np.pi / 180
    return np.r_[_metric6(-g @ d @ g), 0.5 * (g * d).sum()]


class MovingReflections:
    def __init__(self, model, line):
        c = model.crystal
        inst = model.inst
        self.lam = inst.wavelength2 if line else inst.wavelength
        self.n = n = len(model.h)
        self.k = k = model.k
        self.start = model.start
        self.line = line
        self.inst_cols = model.inst_cols
        self.cell_cols = model.cell_cols
        self.base_metric = np.r_[_metric6(c.metric), 1.0 / c.unit.volume]
        self.cubic = c.sg.crystal_system_str() == "cubic"
        self.table = (
            _coefficients(c, self.lam, inst.radiation, inst.anomalous)
            if model._external_ff is None
            else model._external_ff
        )
        orb = c.orbit
        self.idx = idx = orb[:, 0].astype(np.int32)
        self.no = len(idx)
        rotation = orb[:, 1:10].reshape(-1, 3, 3)
        self.base = c.atoms[idx].copy()
        self.base[:, :3] = np.einsum("nij,nj->ni", rotation, self.base[:, :3]) + orb[:, 10:13]
        dirs = np.zeros((k, len(idx), 5))
        d = model.ad[idx].copy()
        d[:, :3] = rotation @ d[:, :3]
        dirs[model.atom_cols] = d.transpose(2, 0, 1)
        self.dirs = dirs
        self.h = np.ascontiguousarray(model.h.T, np.int32)
        self.mult = np.ascontiguousarray(model.mult, float)
        self.gpu = model.gpu
        if self.gpu:
            from .cuda import cp

            self.const = tuple(cp.asarray(a) for a in (self.h, self.mult, self.table, idx, self.base, dirs))
            self.state = cp.empty_like(self.const[4])
            self.lines = cp.empty((3, n))
            self.coeff = cp.empty((k + 1, n))
            self.shape = cp.empty((k, 3, n))
        az = np.deg2rad(inst.azimuth)
        self.pol = (1.0 - inst.polarization) * np.cos(az) ** 2 + inst.polarization * np.sin(az) ** 2
        if inst.radiation == "neutron":
            self.pol = 0.0

    def tables(self, c, inst):
        metric = np.zeros((self.k + 1, 7))
        if not self.cell_cols:
            metric[0] = self.base_metric
        elif self.cubic:
            a = c.cell[0]
            metric[0, :3] = 0.25 / a**2
            metric[0, 6] = 1.0 / a**3
            i = next(iter(self.cell_cols)) + 1
            metric[i, :3] = -0.5 / a**3
            metric[i, 6] = 3.0 / a
        else:
            metric[0, :6] = _metric6(c.metric)
            metric[0, 6] = 1.0 / c.unit.volume
            for i, cols in self.cell_cols.items():
                metric[i + 1] = derivative_metric(c, cols)
        instrument = np.zeros((self.k + 1, 10))
        size = 0.0 if inst.size_um is None else 1.8 * self.lam / (np.pi * inst.size_um)
        instrument[0] = [
            self.lam,
            inst.zero,
            inst.U,
            inst.V,
            inst.W,
            inst.X + size,
            inst.Y + 0.018 * inst.microstrain / np.pi,
            inst.Z,
            self.pol,
            inst.displacement_mm / inst.radius_mm,
        ]
        names = ("wavelength", "zero", "U", "V", "W", "X", "Y", "Z")
        for i, key in self.inst_cols.items():
            if key == "displacement_mm":
                instrument[i + 1, 9] = 1.0 / inst.radius_mm
            elif key == "microstrain":
                instrument[i + 1, 6] = 0.018 / np.pi
            elif key == "size_um":
                instrument[i + 1, 5] = -size / inst.size_um
            elif key != "ratio":
                instrument[i + 1, names.index(key)] = 1.0
        return metric, instrument

    def evaluate(self, c, inst, v):
        metric, instrument = self.tables(c, inst)
        delta = v - self.start
        if self.gpu:
            from .cuda import cp, launch, _ints

            # Only changing parameters cross PCIe, in one compact allocation.
            n, no, k = self.n, self.no, self.k
            row = cp.asarray(np.concatenate((delta, metric.ravel(), instrument.ravel())))
            h, m, ff, idx, base, dirs = self.const
            launch("states", self.state.size, (row, base, dirs, self.state, *_ints(no, k, 1)))
            launch(
                "bragg_kernel",
                n,
                (
                    h,
                    m,
                    ff,
                    idx,
                    self.state,
                    dirs,
                    row[k:],
                    row[k + 7 * (k + 1) :],
                    self.lines,
                    self.coeff,
                    self.shape,
                    *_ints(n, no, k),
                ),
            )
            # Position/width arrays for branch-dependent FCJ quadrature only.
            peaks, coeff, shape = self.lines.get(), self.coeff, self.shape
        else:
            state = self.base + np.einsum("i,ijk->jk", delta, self.dirs)
            peaks, coeff, shape = _native.bragg(
                self.h, self.mult, self.table, self.idx, state, self.dirs, metric, instrument
            )
        if inst.variable_slit:
            xp = cp if self.gpu else np
            th = xp.asarray(peaks[0]) * (np.pi / 360.0)
            factor = xp.sin(th)
            coeff *= factor
            coeff[1:] += coeff[0] * (np.pi / 360.0) / xp.tan(th) * shape[:, 0]
        if self.line:
            for i, key in self.inst_cols.items():
                if key == "ratio":
                    coeff[i + 1] = coeff[0]
            if "ratio" not in self.inst_cols.values():
                coeff *= inst.ratio
            else:
                for i in range(self.k + 1):
                    if self.inst_cols.get(i - 1) != "ratio":
                        coeff[i] *= inst.ratio
        return peaks, coeff, shape
