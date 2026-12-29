"""Adapter for a local GSAS-II installation. GPX uses pickle. Open trusted files only.

Calls the public GSAS-II scripting and refinement APIs. No installed code is edited.
"""

from __future__ import annotations

import contextlib
import copy
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def load(root=None):
    path = root or os.getenv("GSASII_ROOT")
    if path:
        p = Path(path).expanduser().resolve()
        if (p / "GSASIIscriptable.py").is_file():
            p = p.parent
        if not (p / "GSASII" / "GSASIIscriptable.py").is_file():
            raise ValueError("GSASII_ROOT should contain GSASII/GSASIIscriptable.py")
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from GSASII import GSASIIscriptable, GSASIIstrMain, GSASIIstrIO, GSASIIstrMath
    from GSASII import GSASIImapvars, GSASIIpwd, GSASIIElem, GSASIIspc

    return SimpleNamespace(
        sc=GSASIIscriptable,
        main=GSASIIstrMain,
        data=GSASIIstrIO,
        math=GSASIIstrMath,
        constraints=GSASIImapvars,
        pwd=GSASIIpwd,
        elem=GSASIIElem,
        spc=GSASIIspc,
    )


def prepare(path, g2=None):
    """Prepare the in-memory inputs of RefineCore for a non-sequential GPX."""
    g = g2 or load()
    api, mv = g.data, g.constraints
    file = str(Path(path).resolve())
    mv.InitVars()
    controls = api.GetControls(file)
    controls["newLeBail"] = False
    calc = controls.copy()
    constraints, fixed = api.ReadConstraints(file)
    restraints = api.GetRestraints(file)
    hist, phases = api.GetUsedHistogramsAndPhases(file)
    if not hist or not phases:
        raise ValueError("need an active phase and powder histogram")
    rb = api.GetRigidBodies(file)
    vr, pr = api.GetRigidBodyModels(rb, Print=False)
    atoms, indices, vp, pp, pawley, ff, ef, orb, bl, mag, wave = api.GetPhaseData(
        phases, restraints, rb.get("RBIds", {"Vector": [], "Residue": []}), Print=False
    )
    calc.update(
        atomIndx=indices,
        Natoms=atoms,
        FFtables=ff,
        EFtables=ef,
        ORBtables=orb,
        BLtables=bl,
        MFtables=mag,
        maxSSwave=wave,
    )
    vh, ph, ch = api.GetHistogramPhaseData(phases, hist, Controls=calc, Print=False)
    calc.update(ch)
    twin, twfixed = api.makeTwinFrConstr(phases, hist, vh)
    constraints.extend(twin)
    fixed.extend(twfixed)
    vi, pi, hd, ci = api.GetHistogramData(hist, Print=False)
    calc.update(ci)
    params = {**pr, **pp, **ph, **pi}
    api.GetFprime(calc, hist)
    vary = vr + vp + vh + vi
    error = mv.EvaluateMultipliers(constraints, params)
    if error:
        raise ValueError(error)
    error, *_ = mv.GenerateConstraints(vary, constraints, fixed, params)
    if error:
        raise ValueError(error)
    mv.normParms(params)
    mv.Map2Dict(params, vary)
    mv.Dict2Map(params)
    if any(controls.get("parmFrozen", {}).values()):
        raise ValueError("resolve frozen parameters before importing this project")
    return Project(g, controls, hist, phases, restraints, rb, params, hd, vary, calc, pawley)


class Project:
    """GSAS-II global symmetry constraints apply to one active project per process."""

    def __init__(self, g, controls, hist, phases, restraints, rb, params, hd, vary, calc, pawley):
        self.g, self.controls, self.hist, self.phases = g, controls, hist, phases
        self.restraints, self.rb, self.params, self.hd = restraints, rb, params, hd
        self.vary, self.calc, self.pawley = vary, calc, pawley

    def clone(self):
        obj = copy.copy(self)
        obj.__dict__.update(copy.deepcopy({k: v for k, v in vars(self).items() if k != "g"}))
        return obj

    def profile(self):
        name, h = next(iter(self.hist.items()))
        x = h["Data"][0]
        x1, x2 = np.searchsorted(x, h["Limits"][1])
        return self.g.math.getPowderProfile(
            self.params,
            self.hd,
            x[x1 : x2 + 1],
            self.vary,
            h,
            self.phases,
            self.calc,
            self.pawley,
            histogram=name,
        )

    def refine(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = self.g.main.RefineCore(
                self.controls,
                self.hist,
                self.phases,
                self.restraints,
                self.rb,
                self.params,
                self.hd,
                self.vary,
                self.calc,
                self.pawley,
                False,
                buf,
                None,
            )
        if not result[0]:
            raise RuntimeError(buf.getvalue())
        return result[1], result[3]


def from_project(project, crystal, variables, *, backend="cpu", compress=True):
    """Compile the constant-profile part of an in-memory GSAS-II PXC project.

    Check the actual initial curve and every reflection against the live engine.
    This catches drift in the instrument format, site order or scattering factors.
    """
    from .crystal import StructurePlan
    from .fit import FixedPlan
    from .pattern import Pattern, background
    from . import _native

    p = project
    if len(p.phases) != 1 or len(p.hist) != 1:
        raise ValueError("select one phase and one histogram")
    name, phase = next(iter(p.phases.items()))
    h = next(iter(p.hist.values()))
    hx = f":{h['hId']}:"
    px = f"{phase['pId']}::"
    hp = f"{phase['pId']}{hx}"
    if p.calc[hx + "histType"] != "PXC" or hx + "Lam1" in p.params:
        raise ValueError("frozen-profile GPX import expects single-line PXC")
    if phase["General"].get("doPawley") or p.params.get(hp + "LeBail") or p.params.get(hp + "Extinction", 0):
        raise ValueError("non-structural or extinction-dependent intensities")
    if p.params.get(hp + "BabA", 0):
        raise ValueError("Babinet correction is not constant per site")
    if p.restraints and any(
        isinstance(v, dict)
        and any(
            isinstance(vv, dict) and any(isinstance(it, list) and len(it) for it in vv.values())
            for vv in v.values()
        )
        for v in p.restraints.values()
    ):
        raise ValueError("explicit GPX restraints must be modeled independently")
    x, y, w, *_ = h["Data"]
    a, b = np.searchsorted(x, h["Limits"][1])
    sel = slice(a, b + 1)
    if any(np.ma.getmaskarray(v[sel]).any() for v in (x, y, w)):
        raise ValueError("select an unmasked region")
    pattern = Pattern(
        *(np.ascontiguousarray(v[sel], float) for v in (x, y)), 1.0 / np.sqrt(np.asarray(w[sel]))
    )
    ref_y, ref_bg = p.profile()
    ref = h["Reflection Lists"][name]["RefList"]
    prm = p.params
    scale = prm[hx + "Scale"]
    if scale <= 0:
        raise ValueError("need a positive starting scale")
    coefs = [prm[hx + f"Back;{i}"] for i in range(64) if hx + f"Back;{i}" in prm]
    bg = background(pattern.x, len(coefs), p.calc[hx + "bakType"])
    if not np.allclose(np.array(coefs) @ bg, ref_bg, rtol=1e-9, atol=1e-9):
        raise ValueError("additional or unsupported background components")
    sq = 0.25 / ref[:, 4] ** 2
    ff = []
    im = []
    for i, site in enumerate(crystal.sites):
        atom = prm[px + f"Atype:{i}"]
        if atom != site.element or not np.isclose(crystal.multiplicity[i], prm[px + f"Amul:{i}"]):
            raise ValueError(f"site mismatch at {site.label}")
        tab = p.calc["FFtables"][atom]
        ff.append(p.g.elem.ScatFac(tab, sq) + tab[hx + "FP"])
        im.append(tab[hx + "FPP"])
    structure = StructurePlan(
        crystal, ref[:, :3], variables, table=(np.asarray(ff), np.asarray(im)), average=False, backend=backend
    )
    err = np.max(np.abs(structure.evaluate() - ref[:, 9])) / max(1.0, np.max(ref[:, 9]))
    if err > 1.0e-9:
        raise ValueError(f"CIF/GPX structure-factor mismatch {err:.3g}")
    starts = []
    cols = []
    shl = max(0.002, prm[hx + "SH/L"])
    for row in ref:
        pos, sig, gam = row[5:8]
        _, l, r = p.g.pwd.getWidthsCW(pos, sig, gam, shl)
        i, j = np.searchsorted(pattern.x, [pos - l, pos + r])
        starts.append(i)
        if j - i > 1:
            col = p.g.pwd.getFCJVoigt3(pos, sig, gam, shl, pattern.x[i:j])[0]
            cols.append(np.ascontiguousarray(col, float))
        else:
            cols.append(np.zeros(j - i))
    bank = _native.Profiles(len(pattern.x), np.array(starts, np.int32), cols)
    model = FixedPlan(pattern, structure, bank, ref[:, 11].copy() / scale, bg, compress=compress)
    model.initial_f2_error = float(err)
    calc = model.profile(structure.start, scale)
    model.initial_profile_error = float(np.max(np.abs(calc - ref_y)) / max(1.0, np.max(np.abs(ref_y))))
    if model.initial_profile_error > 1.0e-7:
        raise ValueError(f"GPX profile mismatch {model.initial_profile_error:.3g}")
    return model


def moving_from_project(project, crystal, variables, *, backend="cpu"):
    """Compile a PXC, isotropic, single-line moving profile in GPX scale units.

    Verify the frozen GPX operator first, then compare the independent binary64
    shape implementation over every observed channel before optimizing.
    """
    from .refine import MovingModel
    from .pattern import Instrument, profiles

    variables = tuple(variables)
    atom_vars = [v for v in variables if not v.name.startswith(("cell.", "instrument."))]
    checked = from_project(project, crystal, atom_vars, backend="cpu", compress=False)
    h = next(iter(project.hist.values()))
    name, phase = next(iter(project.phases.items()))
    hx = f":{h['hId']}:"
    hp = f"{phase['pId']}{hx}"
    prm = project.params
    for key in ("Size", "Mustrain"):
        if project.calc.get(hp + key + "Type") != "isotropic" or prm[hp + key + ";mx"] != 1.0:
            raise ValueError("moving GPX requires isotropic Lorentzian sample broadening")
    if project.calc[hx + "bakType"] != "chebyschev-1":
        raise ValueError("select a chebyschev-1 background for moving GPX")
    for key in ("DisplaceX", "DisplaceY", "Absorption", "Transparency", "Shift"):
        if prm.get(hx + key, 0.0) != 0.0:
            raise ValueError(f"clear GPX {key} before moving refinement")
    ref = h["Reflection Lists"][name]["RefList"]
    if not np.allclose(ref[:, 12:15], 1.0, rtol=1.0e-10, atol=1.0e-10):
        raise ValueError("non-unit GPX intensity corrections need a dedicated model")
    if any(s.uij is not None for s in crystal.sites) or len(variables) > 16:
        raise ValueError("moving GPX requires isotropic displacement with <=16 nonlinear variables")
    inst = Instrument(
        wavelength=prm[hx + "Lam"],
        shl=max(0.002, prm[hx + "SH/L"]),
        zero=prm[hx + "Zero"],
        polarization=prm[hx + "Polariz."],
        azimuth=prm[hx + "Azimuth"],
        size_um=prm[hp + "Size;i"],
        microstrain=prm[hp + "Mustrain;i"],
        axial_rule="gsas",
        **{k: prm[hx + k] for k in "UVWXYZ"},
    )
    tab = []
    for s in crystal.sites:
        f = project.calc["FFtables"][s.element]
        tab.append([*f["fa"], *f["fb"], f["fc"] + f[hx + "FP"], f[hx + "FPP"]])
    # getFCJVoigt3 is per centidegree. Native profiles are per degree.
    hkl = np.ascontiguousarray(ref[:, :3], np.int32)
    mult = np.ascontiguousarray(ref[:, 3] * 0.01 * prm[hp + "Scale"])
    model = MovingModel(
        checked.data,
        crystal,
        inst,
        variables,
        backend=backend,
        terms=len(checked.B),
        _gpx_tables=(hkl, mult, np.asarray(tab, float)),
    )
    pos, sig, gam, corr = inst.peaks(crystal, hkl, mult)
    if np.max(np.abs(ref[:, 5:8] - np.column_stack((pos, sig, gam)))) > 1.0e-6:
        raise ValueError("mismatch in initial GPX peak positions or widths")
    bank = profiles(checked.data.x, pos, sig, gam, inst.shl, order=0)
    scale = prm[hx + "Scale"]
    y = bank.apply((corr * scale * checked.factors.evaluate())[None])[0]
    y0 = checked.profile(checked.start, scale)
    model.initial_f2_error = checked.initial_f2_error
    model.initial_profile_error = float(np.max(abs(y - y0)) / max(1.0, abs(y0).max()))
    model.initial_profile_l2 = float(np.linalg.norm(y - y0) / np.linalg.norm(y0))
    if model.initial_profile_error > 5.0e-3:
        raise ValueError(f"inconsistent initial moving profile {model.initial_profile_error:.5g}")
    return model


def recalculate(project, start, result):
    """Evaluate a final PXC solution on a private GSAS-II project copy.

    Coordinates in GSAS-II's refinement dictionary are corrections, while
    the site occupancies, displacement parameters and metric are absolute.
    No GPX on disk is changed.
    """
    from .fit import weighted_rwp

    p = project.clone()
    hist = next(iter(p.hist.values()))
    phase = next(iter(p.phases.values()))
    hx = f":{hist['hId']}:"
    px = f"{phase['pId']}::"
    hp = f"{phase['pId']}{hx}"
    vals = p.params
    crystal = result.crystal

    def update(key, value):
        if key not in vals:
            raise ValueError(f"missing GSAS-II parameter {key}")
        vals[key] = float(value)

    if crystal.cell != start.cell:
        G = crystal.metric
        for j, t in enumerate([*G.diagonal(), 2 * G[0, 1], 2 * G[0, 2], 2 * G[1, 2]]):
            update(px + f"A{j}", t)
    for j, (a, b) in enumerate(zip(start.sites, crystal.sites)):
        for axis, x, y in zip("xyz", a.xyz, b.xyz):
            if x != y:
                key = px + f"dA{axis}:{j}"
                update(key, vals.get(key, 0.0) + y - x)
        if a.occ != b.occ:
            update(px + f"Afrac:{j}", b.occ)
        if a.uiso != b.uiso:
            update(px + f"AUiso:{j}", b.uiso)
    for name, x in result.params.items():
        if name == "scale":
            update(hx + "Scale", x)
        elif name.startswith("bg") and name[2:].isdigit():
            update(hx + "Back;" + name[2:], x)
        elif name.startswith("instrument."):
            key = name.split(".", 1)[1]
            if key == "zero" or key in "UVWXYZ":
                update(hx + ("Zero" if key == "zero" else key), x)
            elif key in ("size_um", "microstrain"):
                update(hp + ("Size;i" if key == "size_um" else "Mustrain;i"), x)
            else:
                raise ValueError(f"no GSAS-II mapping for {name}")
    constraints = {
        k: vals[k]
        for k in vals
        if isinstance(k, str) and k.startswith((hx, px, hp)) and isinstance(vals[k], (int, float, np.number))
    }
    p.g.constraints.Dict2Map(vals)
    changed = [k for k, x in constraints.items() if not np.isclose(x, vals[k], atol=1e-10, rtol=1e-10)]
    if changed:
        raise ValueError("trial violates GPX parameter constraints: " + ", ".join(changed))
    peaks, bg = p.profile()
    curve = np.asarray(peaks + bg, float)
    delta = curve - result.calculated
    pattern = result.pattern
    if not np.isfinite(delta).all() or not np.linalg.norm(curve) > 0:
        raise ValueError("invalid GSAS-II final profile")
    rwp = weighted_rwp(pattern.y, curve, pattern.weight)
    info = dict(
        points=len(curve),
        gsas_rwp_percent=rwp,
        powdercore_rwp_percent=result.rwp,
        difference_pp=rwp - result.rwp,
        relative_l2=float(np.linalg.norm(delta) / np.linalg.norm(curve)),
        max_absolute_difference=float(abs(delta).max()),
    )
    return info, curve
