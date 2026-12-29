"""Profile decomposition and fixed-geometry multiphase fitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import nnls, lsq_linear

from .crystal import StructurePlan
from .fit import weighted_rwp
from .pattern import background, profiles, to_csr
from .scattering import array_module, host


@dataclass
class Decomposition:
    calculated: np.ndarray
    background: np.ndarray
    intensities: np.ndarray
    groups: list
    rwp: float
    iterations: int
    converged: bool


def _bank(pattern, c, inst):
    h, m = inst.reflections(c, pattern.x)
    blocks = []
    for line in [False, True] if inst.wavelength2 is not None else [False]:
        pos, sig, gam, corr = inst.peaks(c, h, m, secondary=line)
        p = profiles(
            pattern.x,
            pos,
            sig,
            gam,
            inst.shl,
            full=inst.full_tails,
            order=0 if inst.axial_rule == "gsas" else 16,
        )
        blocks.append((p, corr, pos))
    return h, blocks


def _groups(pattern, c, inst):
    """Fit one integrated amplitude for each exact peak-shape coincidence."""
    h, banks = _bank(pattern, c, inst)
    a = to_csr(banks[0][0], len(pattern.x))
    if len(banks) == 2:
        a = a + to_csr(banks[1][0], len(pattern.x)).multiply(banks[1][1] / banks[0][1])
    peaks = banks[0][2]
    starts = np.flatnonzero(np.r_[True, np.diff(peaks) > 1e-9])
    ends = np.r_[starts[1:], len(h)]
    groups = [dict(two_theta_deg=float(peaks[i]), hkl=h[i:j].tolist()) for i, j in zip(starts, ends)]
    return a[:, starts].tocsr(), groups


def decompose(
    pattern, crystal, instrument, *, method="pawley", terms=6, backend="cpu", iterations=500, tolerance=1e-7
):
    """Nonnegative Pawley WLS or iterative Le Bail intensity partition with full overlap."""
    if method not in {"pawley", "lebail"} or iterations < 1 or tolerance <= 0:
        raise ValueError("invalid decomposition settings")
    a, groups = _groups(pattern, crystal, instrument)
    B = background(pattern.x, terms)
    w = pattern.weight
    sqrtw = np.sqrt(w)
    y = pattern.y
    if terms >= len(y):
        raise ValueError("too many background coefficients")
    # Normalize peak columns in detector space to avoid scale-dependent NNLS conditioning.
    scale = np.sqrt(np.asarray(a.power(2).T @ w).ravel())
    if np.any(scale <= 0):
        raise ValueError("peak outside sampled range or no measured support")
    mat = a.multiply(1 / scale).tocsr()
    xp = array_module(backend)
    if method == "pawley":
        if np.prod(mat.shape, dtype=float) <= 2.0e7 and mat.shape[1] < 2000:
            design = xp.asarray(mat.toarray()) * xp.asarray(sqrtw)[:, None]
            target = xp.asarray(y * sqrtw)
            if terms:
                basis = xp.asarray(B * sqrtw)
                # Background projection reduces each candidate intensity problem.
                d = basis @ basis.T
                c = design.T @ basis.T
                inv = xp.asarray(np.linalg.inv(host(d)))
                design -= basis.T @ (inv @ c.T)
                target -= basis.T @ (inv @ (basis @ target))
            if backend == "cpu":
                val, _ = nnls(design, target, maxiter=max(iterations, 3 * len(scale)))
            else:
                # A square-root factorization of the GPU Gram avoids streaming
                # a full observation-by-reflection matrix over PCIe.
                g = host(design.T @ design)
                r = host(design.T @ target)
                eig, v = np.linalg.eigh(0.5 * (g + g.T))
                good = eig > np.finfo(float).eps * len(eig) * max(eig[-1], 1.0)
                if not good.any():
                    raise ValueError("unidentified Pawley intensities")
                root = np.sqrt(eig[good])
                val, _ = nnls(
                    root[:, None] * v[:, good].T,
                    (v[:, good].T @ r) / root,
                    maxiter=max(iterations, 3 * len(scale)),
                )
            bg = np.linalg.lstsq((B * sqrtw).T, (y - mat @ val) * sqrtw, rcond=None)[0]
            step = 1
            converged = True
        else:
            if backend == "cuda":
                raise ValueError("use iterative Le Bail or CPU sparse Pawley for this bank")
            matrix = sparse.hstack((mat, sparse.csr_matrix(B.T)), format="csr").multiply(sqrtw[:, None])
            limits = (np.r_[np.zeros(len(scale)), np.full(terms, -np.inf)], np.inf)
            ls = lsq_linear(
                matrix, y * sqrtw, bounds=limits, tol=tolerance, max_iter=iterations, lsq_solver="lsmr"
            )
            val, bg = ls.x[: len(scale)], ls.x[len(scale) :]
            step = ls.nit
            converged = bool(ls.success)
    else:
        basis = xp.asarray(B)
        measured = xp.asarray(y)
        weights = xp.asarray(w)
        d = xp.asarray(np.linalg.inv((B * w) @ B.T))
        if backend == "cuda":
            from .cuda import CudaRender

            forward = CudaRender(mat)
            adjoint = CudaRender(mat.T)
            mv = lambda x: forward.device(x[None])[0]
            tmv = lambda x: adjoint.device(x[None])[0]
        else:
            mv = lambda x: mat @ x
            tmv = lambda x: mat.T @ x
        # Le Bail partitions integrated counts. Inverse variances belong only
        # to the least-squares background, not to the area of a diffraction line.
        dx = xp.asarray(np.gradient(pattern.x))
        areas = tmv(dx)
        # Nonnegative initial peak areas from a low-quantile baseline.
        val = xp.maximum(tmv(weights * xp.maximum(measured - np.quantile(y, 0.05), 0.0)), 1e-10)
        converged = False
        for step in range(1, iterations + 1):
            current = mv(val)
            bg = d @ (basis @ (weights * (measured - current)))
            net = measured - bg @ basis
            ratio = xp.where(current > 1e-24, xp.maximum(net, 0.0) / xp.maximum(current, 1.0e-24), 0.0)
            new = val * tmv(dx * ratio) / areas
            if step % 5 == 0 or step == iterations:
                change = xp.linalg.norm(new - val) / xp.maximum(xp.linalg.norm(val), 1.0e-20)
                if float(change) < tolerance:
                    converged = True
                    val = new
                    break
            val = new
        val = host(val)
        bg = np.linalg.lstsq((B * sqrtw).T, (y - mat @ val) * sqrtw, rcond=None)[0]
    bgcalc = bg @ B
    calc = mat @ val + bgcalc
    return Decomposition(calc, bgcalc, val / scale, groups, weighted_rwp(y, calc, w), int(step), converged)


def mixture(pattern, phases, instrument, *, terms=6, backend="cpu"):
    """Nonnegative phase scales with a common background at fixed geometry."""
    if not phases:
        raise ValueError("at least one phase required")
    array_module(backend)
    design = []
    for c in phases:
        h, banks = _bank(pattern, c, instrument)
        y = np.zeros_like(pattern.x)
        for i, (bank, corr, _) in enumerate(banks):
            lam = instrument.wavelength2 if i else instrument.wavelength
            f = StructurePlan(
                c,
                h,
                backend=backend,
                radiation=instrument.radiation,
                wavelength=lam if instrument.anomalous else None,
            ).evaluate()
            renderer = bank
            if backend == "cuda":
                from .cuda import CudaRender

                renderer = CudaRender(to_csr(bank, len(y)))
            y += renderer.apply((corr * f)[None])[0]
        design.append(y)
    a = np.vstack((*design, background(pattern.x, terms))).T
    w = np.sqrt(pattern.weight)
    norm = np.linalg.norm(a * w[:, None], axis=0)
    if np.any(norm == 0) or np.linalg.cond(a * w[:, None] / norm) > 1.0e10 or len(w) < len(norm):
        raise ValueError("collinear or unidentified phases/background")
    lo = np.r_[np.zeros(len(design)), np.full(terms, -np.inf)]
    ls = lsq_linear(a * w[:, None] / norm, pattern.y * w, bounds=(lo, np.inf), method="bvls")
    if not ls.success:
        raise RuntimeError(ls.message)
    t = ls.x / norm
    y = a @ t
    return dict(
        scales=t[: len(design)].tolist(),
        names=[c.name for c in phases],
        background=t[len(design) :].tolist(),
        rwp_percent=weighted_rwp(pattern.y, y, pattern.weight),
    ), y
