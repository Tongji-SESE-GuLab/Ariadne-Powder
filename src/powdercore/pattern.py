"""Observed profiles, instrument functions and packed Bragg peak operators."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import io
import re
import struct

import numpy as np
from scipy import sparse

from . import _native


def grid(x):
    v = np.asarray(x, dtype=float)
    if v.ndim != 1 or v.size < 2 or not np.isfinite(v).all() or np.any(np.diff(v) <= 0):
        raise ValueError("axis must be finite, strictly increasing and one-dimensional")
    return v


def bruker_v2(path, bank=None):
    """Decode fixed-step RAW2 blocks, retaining original single-precision axis fields."""
    data = Path(path).read_bytes()
    if data[:4] != b"RAW2" or len(data) < 276:
        raise ValueError("expected a Bruker RAW2 file")
    count = struct.unpack_from("<I", data, 4)[0]
    if bank is None:
        if count != 1:
            raise ValueError("specify a 1-based scan number")
        bank = 1
    if not 1 <= bank <= count:
        raise ValueError("unknown RAW scan")
    offset = 256
    for scan in range(1, bank + 1):
        if offset + 20 > len(data):
            raise ValueError("truncated RAW2 header")
        size, n = struct.unpack_from("<HH", data, offset)
        step, start = struct.unpack_from("<ff", data, offset + 12)
        offset += size
        if size < 20 or n < 2 or offset + 4 * n > len(data) or not step > 0:
            raise ValueError("invalid RAW2 record")
        if scan == bank:
            y = np.frombuffer(data, dtype="<f4", count=n, offset=offset).astype(float)
            if np.any(y < 0):
                raise ValueError("negative counts need explicit uncertainties")
            return np.column_stack((start + step * np.arange(n), y, np.sqrt(np.maximum(y, 1.0))))
        offset += 4 * n


def bruker_v3(path, bank=None):
    """Read fixed-step Bruker RAW1.01, preserving native counts and angular grid."""
    data = Path(path).read_bytes()
    if not data.startswith(b"RAW1.01") or len(data) < 1016:
        raise ValueError("expected a Bruker RAW1.01 file")
    count = struct.unpack_from("<i", data, 12)[0]
    if bank is None:
        if count != 1:
            raise ValueError("specify a 1-based scan number")
        bank = 1
    if not 1 <= bank <= count:
        raise ValueError("unknown RAW scan")
    pos = 712
    for scan in range(1, bank + 1):
        if pos + 260 > len(data):
            raise ValueError("truncated RAW header")
        head, n = struct.unpack_from("<ii", data, pos)
        start = struct.unpack_from("<d", data, pos + 16)[0]
        step = struct.unpack_from("<d", data, pos + 176)[0]
        extra = struct.unpack_from("<i", data, pos + 256)[0]
        # The instrument can append a 40-byte zero trailer to the last scan.
        # Shifting the start by the trailer size would move every peak by ten bins.
        if count == 1:
            trailing = len(data) - pos - head - extra - 4 * n
            if trailing and (trailing != 40 or any(data[-40:])):
                raise ValueError("unknown RAW scan trailer")
        pos += head + extra
        if head < 260 or extra < 0 or n < 2 or pos + 4 * n > len(data) or not step > 0:
            raise ValueError("invalid RAW scan record")
        if scan == bank:
            y = np.frombuffer(data, dtype="<f4", count=n, offset=pos).astype(float)
            if np.any(y < 0):
                raise ValueError("negative counts need explicit uncertainties")
            return np.column_stack((start + step * np.arange(n), y, np.sqrt(np.maximum(y, 1.0))))
        pos += 4 * n


def read_columns(path, *, bank=None, unit=None):
    """XY, XYE, CSV, PDFget GR, single or explicitly selected GSAS FXYE bank."""
    path = Path(path)
    if path.suffix.lower() == ".raw":
        with path.open("rb") as f:
            tag = f.read(4)
        return bruker_v2(path, bank) if tag == b"RAW2" else bruker_v3(path, bank)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if path.suffix.lower() == ".xdd":
        # Fixed-step TOPAS text with first/step/last in degrees and counts.
        header = lines[0].split() if lines else []
        if len(header) not in (3, 6) or (
            len(header) == 6 and [float(s) for s in header[3:]] != [1.0, 1.0, 1.0]
        ):
            raise ValueError("unrecognized fixed-step XDD header")
        start, step, end = map(float, header[:3])
        if not (np.isfinite([start, step, end]).all() and step > 0 and end > start):
            raise ValueError("invalid XDD axis")
        y = np.array(" ".join(lines[1:]).split(), float)
        if abs((end - start) / step + 1 - len(y)) > 1e-5 or not np.isfinite(y).all() or np.any(y < 0):
            raise ValueError("invalid XDD count data or grid length")
        return np.column_stack((start + step * np.arange(len(y)), y, np.sqrt(np.maximum(y, 1.0))))
    starts = [i for i, s in enumerate(lines) if re.match(r"^\s*BANK\s+\d+", s, re.I)]
    if starts:
        if bank is None and len(starts) > 1:
            raise ValueError("specify BANK number for multi-bank data")
        starts.append(len(lines))
        for i, j in zip(starts, starts[1:]):
            row = lines[i].split()
            if bank is not None and int(row[1]) != bank:
                continue
            if row[4].upper() in ("CONST", "CONS") and row[-1].upper() == "ESD":
                # GSAS fixed-width records contain five (I, sigma) pairs each.
                if unit not in ("deg", "cdeg"):
                    raise ValueError("declare the angular unit for GSAS ESD data")
                fields = [
                    v[k : k + 8]
                    for v in lines[i + 1 : j]
                    for k in range(0, len(v), 8)
                    if v[k : k + 8].strip()
                ]
                n = int(row[2])
                if len(fields) != 2 * n:
                    raise ValueError("wrong GSAS ESD data length")
                x = float(row[5]) + float(row[6]) * np.arange(n)
                return np.column_stack(
                    (x * (0.01 if unit == "cdeg" else 1.0), np.array(fields, float).reshape(n, 2))
                )
            if row[4].upper() in ("CONST", "CONS") and (row[-1].upper() == "STD" or len(row) == 9):
                # Each fixed-width GSAS STD entry is I2 (# detectors) and
                # F6.0 (average counts). Nchan and Nrec exclude padded entries.
                if unit not in ("deg", "cdeg"):
                    raise ValueError("declare the angular unit for GSAS STD data")
                n, nrec = map(int, row[2:4])
                if nrec != (n + 9) // 10 or j - i - 1 < nrec:
                    raise ValueError("truncated GSAS STD bank")
                entries = [line[k : k + 8] for line in lines[i + 1 : i + 1 + nrec] for k in range(0, 80, 8)][
                    :n
                ]
                if any(not a[2:].strip() for a in entries):
                    raise ValueError("missing GSAS STD count")
                counts = np.array([float(a[2:]) for a in entries])
                detectors = np.array([max(1, int(a[:2].strip() or 1)) for a in entries])
                if np.any(counts < 0):
                    raise ValueError("negative average intensity needs explicit uncertainties")
                x = float(row[5]) + float(row[6]) * np.arange(n)
                return np.column_stack(
                    (
                        x * (0.01 if unit == "cdeg" else 1.0),
                        counts,
                        np.sqrt(np.maximum(counts, 1.0) / detectors),
                    )
                )
            if row[-1].upper() not in {"FXY", "FXYE"}:
                raise ValueError("expected free-format GSAS FXY or FXYE")
            if unit not in ("deg", "cdeg"):
                raise ValueError("declare GSAS FXYE angular unit deg or cdeg")
            a = np.loadtxt(io.StringIO("\n".join(lines[i + 1 : j])), ndmin=2)
            if len(a) != int(row[2]):
                raise ValueError("FXYE data length differs from BANK record")
            if unit == "cdeg":
                a[:, 0] *= 0.01
            return a
        raise ValueError("unknown GSAS BANK")
    if path.suffix.lower() == ".chi" and len(lines) > 4 and lines[3].strip().isdigit():
        # FIT2D uses three title lines, an integer count, then rows.
        count = int(lines[3])
        data = np.loadtxt(io.StringIO("\n".join(lines[4:])), ndmin=2)
        if len(data) != count:
            raise ValueError("CHI data length differs from point count")
        return data
    if path.suffix.lower() in (".gr", ".fq", ".sq", ".iq"):
        starts = [i + 1 for i, s in enumerate(lines) if s.startswith("#L ")]
        if starts:
            lines = lines[starts[-1] :]
    for i, s in enumerate(lines):
        if re.match(r"^\s*[+.-]?\d", s):
            sep = "," if "," in s else None
            return np.loadtxt(io.StringIO("\n".join(lines[i:])), delimiter=sep, ndmin=2)
    raise ValueError(f"no numeric data in {path}")


@dataclass(frozen=True)
class Pattern:
    x: np.ndarray
    y: np.ndarray
    sigma: np.ndarray | None = None

    def __post_init__(self):
        x = grid(self.x)
        y = np.asarray(self.y, float)
        if x.shape != y.shape or not np.isfinite(y).all():
            raise ValueError("one finite intensity per point required")
        if self.sigma is not None:
            sigma = np.asarray(self.sigma, float)
            if x.shape != sigma.shape or not np.isfinite(sigma).all() or np.any(sigma <= 0):
                raise ValueError("uncertainty must be finite and positive")
            object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)

    @property
    def weight(self):
        return np.ones_like(self.y) if self.sigma is None else 1.0 / self.sigma**2

    @classmethod
    def read(cls, path, *, bank=None, unit=None):
        a = read_columns(path, bank=bank, unit=unit)
        if Path(path).suffix.lower() == ".gr" and a.shape[1] == 4:
            return cls(a[:, 0], a[:, 1], a[:, 3] if np.any(a[:, 3]) else None)
        if a.shape[1] not in (2, 3):
            raise ValueError("use 2theta, intensity[, standard deviation]")
        return cls(*a.T)

    def select(self, low, high):
        # Decimal text endpoints and generated grids can differ by a few ulps.
        # In particular, 8.01 + 7698 * .01 is just above 84.99 in binary64.
        if not low < high:
            raise ValueError("select an increasing interval")
        tol = 8 * np.finfo(float).eps * max(1.0, abs(self.x[0]), abs(self.x[-1]))
        idx = (self.x >= low - tol) & (self.x <= high + tol)
        return Pattern(self.x[idx], self.y[idx], None if self.sigma is None else self.sigma[idx])


@dataclass(frozen=True)
class Instrument:
    wavelength: float
    U: float = 0.0
    V: float = 0.0
    W: float = 16.0
    X: float = 1.0
    Y: float = 0.0
    Z: float = 0.0
    zero: float = 0.0
    shl: float = 0.0
    polarization: float = 0.5
    azimuth: float = 0.0
    size_um: float | None = None
    microstrain: float = 0.0
    radiation: str = "xray"
    wavelength2: float | None = None
    ratio: float = 0.5
    md: float = 1.0
    axis: tuple[int, int, int] = (0, 0, 1)
    anomalous: bool = True
    full_tails: bool = False
    axial_rule: str = "integral"
    displacement_mm: float = 0.0
    radius_mm: float = 200.0
    variable_slit: bool = False

    def __post_init__(self):
        if self.axial_rule not in {"integral", "gsas"}:
            raise ValueError("axial_rule should be integral or gsas")
        if self.radiation not in {"xray", "neutron"}:
            raise ValueError("expected xray or neutron")
        if not np.isfinite(
            [
                self.wavelength,
                self.U,
                self.V,
                self.W,
                self.X,
                self.Y,
                self.Z,
                self.zero,
                self.shl,
                self.polarization,
                self.azimuth,
                self.microstrain,
                self.ratio,
                self.md,
                self.displacement_mm,
                self.radius_mm,
            ]
        ).all():
            raise ValueError("nonfinite instrument input")
        if not (
            self.wavelength > 0
            and 0 <= self.polarization <= 1
            and 0 <= self.shl < 1
            and self.md > 0
            and self.radius_mm > 0
            and self.microstrain >= 0
            and self.ratio >= 0
        ):
            raise ValueError("nonphysical instrument values")
        if self.size_um is not None and not 0 < self.size_um < np.inf:
            raise ValueError("domain size must be positive")
        if self.wavelength2 is not None and not self.wavelength < self.wavelength2 < np.inf:
            raise ValueError("second wavelength must be greater than the first")
        if len(self.axis) != 3 or not np.isfinite(self.axis).all() or not np.any(self.axis):
            raise ValueError("invalid preferred orientation axis")

    @classmethod
    def read(cls, path):
        if Path(path).suffix.lower() == ".prm":
            cards = {}
            for line in Path(path).read_text().splitlines():
                if line.startswith("INS  1"):
                    cards[line[6:12].strip()] = line[12:].split()
                if line.startswith("INS   BANK") and int(line.split()[-1]) != 1:
                    raise ValueError("select one PRM bank")
            if cards.get("PRCF1", [""])[0] != "3" or "PXCR" not in Path(path).read_text():
                raise ValueError("expected GSAS type 3 monochromatic PXCR")
            l, l2, z, p = map(float, cards["ICONS"][:4])
            u, v, w, x4 = map(float, cards["PRCF11"][:4])
            x, y, h1, h2 = map(float, cards["PRCF12"][:4])
            if (
                l2
                or x4
                or h1 != h2
                or any(float(v) for k in ("PRCF13", "PRCF14", "PRCF15") for v in cards.get(k, []))
            ):
                raise ValueError("convert this extended PRM to .instprm")
            return cls(
                l, U=u, V=v, W=w, X=x, Y=y, shl=h1 + h2, zero=z * 0.01, polarization=p, axial_rule="gsas"
            )
        entries = {}
        for row in Path(path).read_text().splitlines():
            for part in row.split("#")[0].split(";"):
                if not part.strip():
                    continue
                tag, value = part.split(":", 1)
                if tag.strip() in entries:
                    raise ValueError("multiple instrument blocks require an explicit bank")
                entries[tag.strip()] = value.strip()
        kind = entries.get("Type", "")
        if kind not in {"PXC", "PNC"}:
            raise ValueError("expect a constant-wavelength PXC or PNC instrument")
        names = {
            "Lam": "wavelength",
            "Lam1": "wavelength",
            "Lam2": "wavelength2",
            "Zero": "zero",
            "Polariz.": "polarization",
            "SH/L": "shl",
            "Azimuth": "azimuth",
            "I(L2)/I(L1)": "ratio",
            **{s: s for s in "UVWXYZ"},
        }
        if "W" not in entries or not ("Lam" in entries or {"Lam1", "Lam2"} <= entries.keys()):
            raise ValueError("missing wavelength or Gaussian width W")
        values = {names[k]: float(v) for k, v in entries.items() if k in names}
        values.setdefault("X", 0.0)
        return cls(**values, radiation="xray" if kind == "PXC" else "neutron", axial_rule="gsas")

    def reflections(self, crystal, x, margin=0.0):
        a, b = max(0.0, x[0] - self.zero - margin), min(179.999999, x[-1] - self.zero + margin)
        dmin = self.wavelength / (2 * np.sin(np.deg2rad(b * 0.5)))
        dmax = (self.wavelength2 or self.wavelength) / (2 * np.sin(np.deg2rad(a * 0.5))) if a else 0.0
        return crystal.reflections(dmin, dmax)

    def peaks(self, crystal, hkl, mult, *, secondary=False):
        lam = self.wavelength2 if secondary else self.wavelength
        d = crystal.unit.calculate_d_array(hkl)
        arg = lam / (2 * d)
        if np.any(arg >= 1):
            raise ValueError("Bragg angle outside physical domain")
        theta = np.arcsin(arg)
        pos = np.rad2deg(2 * theta - 2 * self.displacement_mm / self.radius_mm * np.cos(theta)) + self.zero
        if np.any((pos <= 0) | (pos >= 180)):
            raise ValueError("invalid shifted Bragg position")
        th = np.deg2rad(pos / 2)
        t = np.tan(th)
        sig = self.U * t * t + self.V * t + self.W
        gam = self.X / np.cos(th) + self.Y * t + self.Z
        if self.size_um is not None:
            gam += 1.8 * lam / (np.pi * self.size_um * np.cos(th))
        gam += 0.018 * self.microstrain * t / np.pi
        if np.any(sig <= 0) or np.any(gam < 0):
            raise ValueError("width function becomes nonphysical")
        corr = mult / (2 * crystal.unit.volume * np.sin(th) ** 2 * np.cos(th))
        if self.radiation == "xray":
            az = np.deg2rad(self.azimuth)
            a = (1.0 - self.polarization) * np.cos(az) ** 2 + self.polarization * np.sin(az) ** 2
            corr *= 1.0 - a * np.sin(2 * th) ** 2
        if self.variable_slit:
            corr *= np.sin(th)
        if self.md != 1.0:
            G = crystal.metric
            u = np.array(self.axis)
            norm = u @ G @ u
            terms = np.zeros_like(d)
            ops = crystal.sg.operations().sym_ops
            for op in ops:
                hu = hkl @ (np.asarray(op.rot) / op.DEN)
                cos2 = np.clip((hu @ (G @ u) * d) ** 2 / norm, 0.0, 1.0)
                terms += (self.md**2 * cos2 + (1.0 - cos2) / self.md) ** (-1.5)
            corr *= terms / len(ops)
        if secondary:
            corr *= self.ratio
        return pos, sig, gam, corr


@lru_cache(12)
def quadrature(order=16):
    if order == 0:
        return np.empty((2, 0))
    t, w = np.polynomial.legendre.leggauss(order)
    return np.array([0.5 * (t + 1), 0.5 * w])


def profiles(x, pos, sig, gam, shl=0.0, *, full=False, derivatives=False, order=16):
    """Normalized intensity densities per degree."""
    return _native.Profiles(x, pos, sig, gam, shl, quadrature(order), full, derivatives)


def to_csr(bank, n):
    starts, ptr, values = bank.packed()
    counts = np.diff(ptr)
    row = np.arange(len(values)) + np.repeat(starts - ptr[:-1], counts)
    return sparse.csc_matrix((values, row, ptr), shape=(n, len(starts))).tocsr()


def background(x, terms, kind="chebyschev-1"):
    if terms < 0 or terms > 64 or int(terms) != terms:
        raise ValueError("invalid background count")
    u = 2 * (x - x[0]) / (x[-1] - x[0]) - 1
    if terms == 0:
        return np.empty((0, len(x)))
    if kind == "chebyschev-1":
        return np.ascontiguousarray(np.polynomial.chebyshev.chebvander(u, terms - 1).T)
    if kind == "chebyschev":
        return np.ascontiguousarray(np.polynomial.polynomial.polyvander(u, terms - 1).T)
    raise ValueError(f"unsupported background {kind}")
