"""Finite-cluster Debye scattering, coherent normalization and G(r) transforms."""

from __future__ import annotations

from math import factorial
import numpy as np
from scipy.fft import next_fast_len

from . import _native
from .crystal import scattering_table
from .pattern import grid


def array_module(backend):
    if backend == "cpu":
        return np
    if backend == "cuda":
        from .cuda import cp

        return cp
    raise ValueError("unknown backend")


def host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _uniform(x):
    return np.allclose(np.diff(x), x[1] - x[0], rtol=2.0e-12, atol=4.0e-15)


def amplitude_table(elements, q, radiation, uiso=None):
    s2 = (np.asarray(q) / (4 * np.pi)) ** 2
    f, _ = scattering_table(elements, s2, radiation)
    if uiso is not None:
        f *= np.exp(-0.5 * np.asarray(uiso)[:, None] * np.asarray(q) ** 2)
    return f


def normalized_sq(q, coherent, composition, radiation="xray"):
    """Faber-Ziman normalization of absolute coherent intensity per atom."""
    q = grid(q)
    c = np.array(list(composition.values()), float)
    if not len(c) or not np.isfinite(c).all() or c.min() < 0 or c.sum() <= 0 or q[0] < 0:
        raise ValueError("invalid composition or momentum grid")
    intensity = np.asarray(coherent, float)
    if intensity.shape != q.shape or not np.isfinite(intensity).all():
        raise ValueError("invalid coherent intensity")
    c /= c.sum()
    f = amplitude_table(list(composition), q, radiation)
    mean2 = (c @ f) ** 2
    if np.any(mean2 < 1e-14):
        raise ValueError("vanishing mean scattering amplitude")
    return 1 + (intensity - c @ (f * f)) / mean2


def _cuda_moments(xyz, id, occ, types, step, bins, order):
    from .cuda import cp, _kernel, _ints

    n = len(xyz)
    if n > 8 * 65535:
        raise ValueError("process very large clusters as blocks")
    pairs = types * (types + 1) // 2
    m = cp.zeros((pairs, order, bins))
    z, s = cp.zeros(pairs), cp.zeros(pairs)
    _kernel(cp.cuda.Device().id, "distance_moments")(
        ((n + 31) // 32, (n + 7) // 8),
        (32, 8),
        (cp.asarray(xyz), cp.asarray(id), cp.asarray(occ), m, z, s, *_ints(n, bins, order), float(step)),
    )
    return m, z, s


def debye(
    xyz,
    elements,
    q,
    *,
    radiation="xray",
    occupancies=None,
    uiso=None,
    backend="cpu",
    method="auto",
    order=13,
    oversample=8,
    return_info=False,
):
    """Orientational mean of |sum_i o_i f_i exp(-U_i Q²/2) exp(i Q.r_i)|².

    Cartesian angstrom coordinates describe a finite particle. Partial occupancies
    multiply amplitudes. No configurational diffuse term is inferred.
    """
    q = np.ascontiguousarray(grid(q))
    x = np.ascontiguousarray(xyz, float)
    n = len(x)
    if q[0] < 0 or x.shape != (n, 3) or len(elements) != n or not n or not np.isfinite(x).all():
        raise ValueError("invalid particle coordinates or q grid")
    occ = np.ones(n) if occupancies is None else np.ascontiguousarray(occupancies, float)
    u = np.zeros(n) if uiso is None else np.asarray(uiso, float)
    if (
        occ.shape != (n,)
        or u.shape != (n,)
        or not np.isfinite([occ, u]).all()
        or np.any(u < 0)
        or np.any(occ < 0)
        or np.any(occ > 1)
    ):
        raise ValueError("invalid displacement or occupancy")
    if not (2 <= order <= 24 and int(order) == order and 4 <= oversample <= 64):
        raise ValueError("invalid moment order or sampling ratio")
    if method not in {"auto", "moments", "direct"}:
        raise ValueError("expected auto, moments or direct")
    xp = array_module(backend)
    species = list(dict.fromkeys(zip(elements, u)))
    types = len(species)
    lookup = {v: i for i, v in enumerate(species)}
    ids = np.array([lookup[v] for v in zip(elements, u)], np.int32)
    ff = amplitude_table([v[0] for v in species], q, radiation, [v[1] for v in species])
    dq = q[1] - q[0]
    offset = int(round(q[0] / dq))
    aligned = _uniform(q) and abs(q[0] - offset * dq) < 1.0e-11 * dq
    nfft = next_fast_len(int(np.ceil(oversample * (len(q) + offset))), real=True)
    step = 2 * np.pi / (nfft * dq)
    max_r = float(np.linalg.norm(np.ptp(x, axis=0)))
    bins = int(max_r / step) + 2
    npairs = types * (types + 1) // 2
    feasible = aligned and npairs * order * bins < 40000000 and nfft < 8000000
    if method == "auto":
        method = "moments" if feasible and n >= 32 else "direct"
    if method == "direct":
        if backend == "cpu":
            intensity = _native.direct(x, q, ff, ids, occ)
        else:
            from .cuda import direct_device

            intensity = direct_device(x, q, ff, ids, occ).get()
        meta = {"method": "direct", "atoms": n, "q_points": len(q)}
    else:
        if not feasible:
            raise ValueError("moments require an aligned uniform Q grid and manageable species/ADP count")
        kernel = _native.moments if xp is np else _cuda_moments
        m, z, total = kernel(x, ids, occ, types, step, bins, order)
        # Fold any bins beyond one Fourier period. The sampled Q are integer multiples of dq.
        if bins > nfft:
            for i in range(nfft, bins, nfft):
                count = min(nfft, bins - i)
                m[:, :, :count] += m[:, :, i : i + count]
            m = m[:, :, :nfft]
        qd = xp.asarray(q)
        factors = xp.asarray(ff)
        self_weight = xp.asarray(np.bincount(ids, weights=occ**2, minlength=types))
        intensity = self_weight @ (factors * factors)
        ai, bi = np.tril_indices(types)
        # Bounded FFT scratch even for many element pairs. Horner evaluation
        # retains the exact radial moments instead of rounding pair distances.
        size = max(1, min(npairs, (64 << 20) // (16 * order * nfft)))
        nonzero = qd != 0
        div = xp.where(nonzero, qd, 1.0)
        for t in range(0, npairs, size):
            sl = slice(t, t + size)
            # rfft uses a negative sign. The imaginary part is negated below.
            transform = xp.fft.rfft(m[sl], nfft, axis=-1)[:, :, offset : offset + len(q)]
            value = transform[:, -1]
            for j in range(order - 2, -1, -1):
                value = transform[:, j] - 1j * qd * value
            weight = xp.where(nonzero, z[sl, None] - value.imag / div, total[sl, None])
            intensity += xp.sum(weight * factors[ai[sl]] * factors[bi[sl]], axis=0)
        intensity = host(intensity)
        # |dr|<=step/2 and |dr|<=r. An absolute sinc error bound for the
        # Taylor remainder, excluding floating point rounding.
        bound = (q[-1] * step * 0.5) ** (order - 1) / factorial(order)
        meta = dict(
            method="moments",
            atoms=n,
            q_points=len(q),
            pair_types=npairs,
            fft_length=nfft,
            order=order,
            radial_step_A=step,
            per_pair_sinc_error_bound=float(bound),
        )
    return (intensity, meta) if return_info else intensity


def pdf_transform(q, values, r, *, kind="sq", window="none", backend="cpu", method="auto"):
    """2/pi integral F(Q) sin(Qr) dQ by trapezoidal quadrature on the supplied grid."""
    q, r = grid(q), grid(r)
    if q[0] < 0 or r[0] < 0 or method not in {"auto", "direct", "chirp"}:
        raise ValueError("invalid axis or transform method")
    v = np.asarray(values, float)
    if v.shape != q.shape or not np.isfinite(v).all():
        raise ValueError("invalid reciprocal-space data")
    if kind not in {"sq", "fq"} or window not in {"none", "lorch"}:
        raise ValueError("use sq or fq and none or lorch")
    f = (v - 1) * q if kind == "sq" else v.copy()
    if window == "lorch":
        f *= np.sinc(q / q[-1])
    weights = np.diff(q)
    f *= np.r_[weights[0], weights[:-1] + weights[1:], weights[-1]] / np.pi
    xp = array_module(backend)
    a = xp.asarray(f)
    if method == "auto":
        method = "chirp" if _uniform(q) and _uniform(r) else "direct"
    if method == "chirp":
        if not (_uniform(q) and _uniform(r)):
            raise ValueError("chirp transform needs uniform input and output axes")
        # exp(i*dq*dr*j*k) factorization valid for arbitrary offsets and spacings.
        nq, nr = len(q), len(r)
        size = next_fast_len(nq + nr - 1)
        phi = (q[1] - q[0]) * (r[1] - r[0])
        j = xp.arange(nq, dtype=xp.float64)
        k = xp.arange(nr, dtype=xp.float64)
        b = xp.arange(1 - nq, nr, dtype=xp.float64)
        pre = a * xp.exp(1j * (0.5 * phi * j * j + xp.asarray(q) * r[0]))
        filt = xp.exp(-0.5j * phi * b * b)
        post = xp.exp(1j * (0.5 * phi * k * k + q[0] * (r[1] - r[0]) * k))
        conv = xp.fft.ifft(xp.fft.fft(pre, size) * xp.fft.fft(filt, size))
        result = xp.imag(conv[nq - 1 : nq - 1 + nr] * post)
    else:
        block = max(1, (16 << 20) // (8 * len(q)))
        rd = xp.asarray(r)
        qd = xp.asarray(q)
        result = xp.empty_like(rd)
        for i in range(0, len(r), block):
            result[i : i + block] = xp.sin(rd[i : i + block, None] * qd) @ a
    return host(result)
