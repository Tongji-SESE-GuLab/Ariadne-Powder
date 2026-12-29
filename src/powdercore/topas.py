"""Numeric TOPAS structure interchange and optional local TC comparison."""

from __future__ import annotations

from pathlib import Path
import json
import re
import shutil
import subprocess
import time

import numpy as np

from .crystal import Crystal, Site, B_PER_U
from .fit import weighted_rwp

_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
_VALUE = rf"(?:@|[!]?[A-Za-z_]\w*)?\s*({_NUM})\x60?(?:_{_NUM})?"


def _text(path):
    source = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    # Skip block comments, quoted strings are preserved. A block may contain
    # an earlier trial structure or expected solution in tutorial inputs.
    token = re.compile(r""""[^"\n]*"|/\*.*?\*/|'[^\n]*""", re.S)
    return token.sub(lambda m: m[0] if m[0].startswith('"') else " ", source)


def read_structure(path, phase=0):
    """Read a conventional numeric str block. Never evaluate macros or parameter expressions."""
    blocks = re.split(r"(?im)^\s*(?:str|hkl_Is|xdd|xo_Is)\b", _text(path))
    sections = [b for b in blocks[1:] if re.search(r"(?im)^\s*site\s+", b)]
    if not (0 <= phase < len(sections)):
        raise ValueError("expected a structural phase with numeric site records")
    data = sections[phase]

    def scalar(key):
        g = re.search(rf'(?im)^\s*{key}\s+("[^"\n]+"|[^\s]+)\s*$', data)
        if not g:
            raise ValueError(f"missing or ambiguous TOPAS {key}")
        return g[1].strip('"')

    cubic = re.search(rf"(?im)^\s*Cubic\s*\(\s*(?:[@!]?\w*\s*,\s*)?({_NUM})\x60?\s*\)\s*$", data)
    if cubic:
        cell = (float(cubic[1]),) * 3 + (90.0,) * 3
    else:
        cell = []
        for name in ("a", "b", "c", "al", "be", "ga"):
            match = re.search(rf"(?im)^\s*{name}\s+{_VALUE}\s*$", data)
            if not match:
                raise ValueError("numeric conventional cell required for TOPAS import")
            cell.append(float(match[1]))
    sites = []
    for line in data.splitlines():
        if not re.match(r"^\s*site\s", line, re.I):
            continue
        g = re.fullmatch(
            rf"\s*site\s+(\S+)\s+x\s+{_VALUE}\s+y\s+{_VALUE}\s+z\s+{_VALUE}"
            rf"\s+occ\s+([A-Za-z]{{1,2}})\s+{_VALUE}\s+beq\s+{_VALUE}\s*",
            line,
            re.I,
        )
        if not g:
            raise ValueError(f"need numeric x/y/z, one occ and beq on each site line: {line.strip()}")
        label, x, y, z, element, occ, beq = g.groups()
        sites.append(
            Site(label, element.title(), tuple(map(float, (x, y, z))), float(occ), float(beq) / B_PER_U)
        )
    name = scalar("phase_name") if re.search(r"(?im)^\s*phase_name\b", data) else Path(path).stem
    return Crystal(tuple(cell), scalar("space_group"), tuple(sites), name)


def write_structure(crystal, path):
    """Export numeric structure records. The user supplies instrument and refinement controls."""
    if any(s.uij or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s.label) for s in crystal.sites):
        raise ValueError("use isotropic sites and simple site names for TOPAS export")
    if not re.fullmatch(r"[A-Za-z0-9_+ .()-]+", crystal.name):
        raise ValueError("use a simple phase name for TOPAS export")
    rows = ["str", f'  phase_name "{crystal.name}"', f'  space_group "{crystal.sg.xhm()}"']
    for tag, v in zip(("a", "b", "c", "al", "be", "ga"), crystal.cell):
        rows.append(f"  {tag} {v:.16g}")
    for s in crystal.sites:
        x, y, z = s.xyz
        rows.append(
            f"  site {s.label} x {x:.16g} y {y:.16g} z {z:.16g} occ {s.element} {s.occ:.16g} beq {s.uiso * B_PER_U:.16g}"
        )
    Path(path).write_text("\n".join(rows) + "\n")


def metrics(path):
    text = _text(path)
    return {
        key: float(g[-1])
        for key in ("r_wp", "r_p", "r_exp", "gof", "r_bragg")
        if (g := re.findall(rf"(?i)\b{key}\s+({_NUM})", text))
    }


def compare_profile(path, pattern, calculated):
    """Compare exported X Yobs Ycalc [Ydiff] without interpolation or intensity scaling."""
    raw = np.loadtxt(path, ndmin=2)
    if len(raw) != len(pattern.x) or raw.shape[1] not in (3, 4) or not np.isfinite(raw).all():
        raise ValueError("expected one finite X Yobs Ycalc [Ydiff] row per observed point")
    x, y, ref = raw[:, :3].T
    if not np.allclose(x, pattern.x, rtol=0.0, atol=5e-7) or not np.allclose(
        y, pattern.y, rtol=5.0e-6, atol=1.0e-6
    ):
        raise ValueError("TOPAS and PowderCore must use identical axes and observations")
    if raw.shape[1] == 4 and np.max(abs(raw[:, 3] - y + ref)) > 1e-5 * max(1.0, np.max(abs(y))):
        raise ValueError("TOPAS difference column is inconsistent")
    w = pattern.weight
    calculated = np.asarray(calculated, float)
    if calculated.shape != ref.shape or not np.isfinite(calculated).all():
        raise ValueError("expected a finite calculated profile on the observed grid")
    return dict(
        points=len(x),
        powdercore_rwp_percent=weighted_rwp(pattern.y, calculated, w),
        exported_rwp_percent=weighted_rwp(pattern.y, ref, w),
        relative_profile_l2=float(np.linalg.norm(ref - calculated) / max(1e-300, np.linalg.norm(ref))),
        max_absolute_difference=float(np.max(np.abs(ref - calculated))),
    )


def run_tc(exe, inp, files, out, *, profile=None, pattern=None, calculated=None, repeats=3, timeout=600):
    """Run an explicitly selected local executable with a trusted user-supplied INP.

    Every repetition starts from a fresh copy. Timings cover process startup
    through exit. Input/output macros run with the current user's permissions.
    """
    exe = Path(exe).expanduser().resolve(strict=True)
    inp = Path(inp).resolve(strict=True)
    paths = [inp] + [Path(f).resolve(strict=True) for f in files]
    if not exe.is_file() or not all(v.is_file() for v in paths) or inp.suffix.lower() != ".inp":
        raise ValueError("expected a TC executable, an INP and explicit input files")
    names = {v.name.casefold() for v in paths}
    if len(names) != len(paths) or any(v.name.startswith("-") for v in paths):
        raise ValueError("conflicting input names")
    if profile is not None and (
        Path(profile).name != profile or profile.casefold() in names or pattern is None or calculated is None
    ):
        raise ValueError("supply a local output basename and a matching fit")
    if not 1 <= repeats <= 1000 or not 0 < timeout < np.inf:
        raise ValueError("invalid TC benchmark budget")
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    trials = []
    for i in range(repeats):
        dest = folder / f"run-{i + 1:03}"
        dest.mkdir()
        for source in paths:
            shutil.copyfile(source, dest / source.name)
        t = time.perf_counter()
        proc = subprocess.run(
            [str(exe), inp.name],
            cwd=dest,
            timeout=timeout,
            check=False,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        seconds = time.perf_counter() - t
        (dest / "tc.log").write_bytes(proc.stdout)
        if proc.returncode:
            raise RuntimeError(f"TC returned {proc.returncode}. See {dest / 'tc.log'}")
        outputs = [p for p in dest.iterdir() if p.suffix.lower() == ".out" and p.name.casefold() not in names]
        row = dict(process_seconds=seconds, outputs={p.name: metrics(p) for p in outputs})
        if profile is not None:
            row["comparison"] = compare_profile(dest / profile, pattern, calculated)
        elif not outputs:
            raise RuntimeError("TC produced no new .out file or requested profile")
        trials.append(row)
    result = dict(
        command=[exe.name, inp.name],
        timing="TC process including startup and file I/O",
        process_seconds_median=float(np.median([r["process_seconds"] for r in trials])),
        runs=trials,
    )
    (folder / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
