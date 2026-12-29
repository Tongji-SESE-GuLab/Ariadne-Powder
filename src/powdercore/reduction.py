"""Raw one-dimensional scattering to S, F and G by smooth background estimation.

Juhás et al., J. Appl. Cryst. 46, 560–566 (2013), equations 4–10.
The estimated polynomial is subtracted in S before applying the Q window.
"""

from __future__ import annotations

import numpy as np
from scipy import fft
from scipy.linalg import solve_triangular

from . import _native
from .pattern import grid, Pattern
from .scattering import _uniform, amplitude_table, array_module, host


def _stencil(source, target):
    # Constant end extrapolation is explicit. The values at Q below the
    # measured start are reported separately in the metadata.
    j = np.clip(np.searchsorted(source, target, side="right") - 1, 0, len(source) - 2).astype(np.int32)
    w = np.clip((target - source[j]) / (source[j + 1] - source[j]), 0.0, 1.0)
    return j, w


def _contrast(q, mode, composition, form_factor, lengths, table):
    if mode == "sas":
        if not isinstance(form_factor, Pattern) or composition or lengths:
            raise ValueError("small-angle PDF requires a measured form-factor intensity P(Q)")
        if q[0] < form_factor.x[0] - 1e-9 or q[-1] > form_factor.x[-1] + 1e-9:
            raise ValueError("P(Q) must span the selected Q range")
        P = np.interp(q, form_factor.x, form_factor.y)
        if P.min() <= 0.0:
            raise ValueError("positive form-factor intensities required")
        return P, P
    if mode not in ("xray", "neutron") or form_factor is not None:
        raise ValueError("provide composition for xray or neutron, form_factor for sas")
    if not isinstance(composition, dict) or not len(composition):
        raise ValueError("provide element counts or atomic fractions, e.g. {'Ce':1, 'O':2}")
    names = list(composition)
    c = np.array(list(composition.values()), float)
    if not np.isfinite(c).all() or np.any(c <= 0):
        raise ValueError("expected positive element counts")
    c /= c.sum()
    if lengths and (mode != "neutron" or not set(lengths).issubset(names)):
        raise ValueError("scattering length overrides must name elements in a neutron sample")
    if mode == "neutron" or table == "it92":
        f = amplitude_table(names, q, mode)
        for i, name in enumerate(names):
            if lengths and name in lengths:
                f[i] = float(lengths[name])
    elif table == "wk":
        import periodictable as pt

        if q[-1] > 24 * np.pi:
            raise ValueError("Q exceeds Waasmaier-Kirfel range")
        values = []
        for name in names:
            element = getattr(pt, name, None) if isinstance(name, str) else None
            if element is None or not hasattr(element, "xray") or element.symbol != name:
                raise ValueError(f"unknown element {name}")
            values.append(element.xray.f0(q))
        f = np.asarray(values, float)
    else:
        raise ValueError("X-ray form factors must be wk or it92")
    mu2 = (c @ f) ** 2
    if not np.isfinite(f).all() or mu2.min() < 1e-14:
        raise ValueError("vanishing coherent contrast or undefined scattering factors")
    return mu2, c @ (f * f)


def _projectors(q, degree):
    # Orthogonal projection onto Q, Q², ... in a better conditioned basis.
    # One thin QR produces both integer fits because these spaces are nested.
    order = int(np.ceil(degree))
    if order > min(len(q) - 2, 40):
        raise ValueError("reduce rpoly or use a denser experimental grid")
    if not order:
        return np.empty((len(q), 0)), np.empty((0, len(q)))
    v = np.polynomial.legendre.legvander(2 * (q - q[0]) / np.ptp(q) - 1, order - 1)
    U, R = np.linalg.qr(q[:, None] * v, mode="reduced")
    second = solve_triangular(R.T, v.T, lower=True, check_finite=False)
    second[-1] *= degree - (order - 1)
    # Algebraically raw @ diag(q) @ U @ diag(weights) @ inv(R).T @ V.T.
    return q[:, None] * U, second


class ReductionPlan:
    """Reusable plan for same-geometry detector frames, including the blank.

    x is in degrees 2theta or inverse angstrom. Background scans share these
    units. r is in angstrom. A SAS form factor always uses inverse angstrom.
    Degree is measured on the sampled [Qmin,Qinst] interval in F(Q).
    """

    def __init__(
        self,
        x,
        r,
        *,
        qmax,
        qmaxinst=None,
        qmin=0.0,
        composition=None,
        mode="xray",
        axis="twotheta",
        wavelength=None,
        zero=0.0,
        rpoly=0.9,
        backgrounds=(),
        form_factor=None,
        lengths=None,
        table="wk",
        window="none",
        backend="cpu",
        dq=None,
        transform="fft",
    ):
        self.x, self.r = grid(x), grid(r)
        self.backend = backend
        self.xp = xp = array_module(backend)
        if self.r[0] < 0 or not _uniform(self.r):
            raise ValueError("use a nonnegative evenly spaced r grid")
        qmaxinst = qmax if qmaxinst is None else qmaxinst
        if (
            not np.isfinite([qmaxinst, qmin, qmax, rpoly, zero]).all()
            or not 0 <= qmin < qmax <= qmaxinst
            or rpoly < 0
        ):
            raise ValueError("need 0 <= qmin < qmax <= qmaxinst and nonnegative rpoly")
        if axis == "twotheta":
            if wavelength is None or not 0 < wavelength < np.inf:
                raise ValueError("provide wavelength in angstrom for degree input")

            def momentum(a):
                if a[-1] - zero > 180.0 or a[0] - zero <= -180.0:
                    raise ValueError("2theta outside the physical scan")
                return (4 * np.pi / wavelength) * np.sin((a - zero) * (np.pi / 360))
        elif axis == "q" and zero == 0:

            def momentum(a):
                return a
        else:
            raise ValueError("axis must be twotheta or q, zero is in degrees")
        raw_q = grid(momentum(self.x))
        selected = raw_q[(raw_q >= qmin) & (raw_q <= qmaxinst)]
        if len(selected) < 4:
            raise ValueError("need four or more measured Q points")
        if dq is None:
            dq = (selected[-1] - selected[0]) / (len(selected) - 1)
        if not 0 < dq < np.inf or qmaxinst / dq > 4.0e6 or qmaxinst > raw_q[-1] + dq:
            raise ValueError("Q grid too large or qmaxinst beyond the detector range")
        start = int(np.ceil(qmin / dq - 1e-10))
        stop = int(np.floor(qmaxinst / dq + 1e-10)) + 1
        end = int(np.floor(qmax / dq + 1e-10)) + 1
        if end - start < 3:
            raise ValueError("too few sampled Q points")
        q = dq * np.arange(start, stop, dtype=float)
        j, w = _stencil(raw_q, q)
        bkg = np.zeros_like(q)
        for pattern, scale in backgrounds:
            if not isinstance(pattern, Pattern) or not 0 <= scale < np.inf:
                raise ValueError("give (background pattern, nonnegative scale) pairs")
            bq = grid(momentum(pattern.x))
            if bq[-1] + dq < q[-1] or bq[0] > max(raw_q[0], q[0]) + dq:
                raise ValueError("empty container does not span the selected data")
            bkg += scale * np.interp(q, bq, pattern.y)
        mu2, self_term = _contrast(q, mode, composition, form_factor, lengths, table)
        coeff = np.array([(1 - w) / mu2, w / mu2, bkg / mu2, self_term / mu2], order="C")
        degree = np.ptp(q) * rpoly / np.pi
        project = _projectors(q, degree)
        self.stencil = xp.asarray(j)
        self.coeff = xp.asarray(coeff)
        self.project = tuple(xp.asarray(np.ascontiguousarray(a)) for a in project)
        self.n = len(q)
        self.first = start
        self.keep = end - start
        self.q = q[: self.keep]
        self.dq = float(dq)
        if window not in ("none", "lorch"):
            raise ValueError("Fourier window must be none or lorch")
        self.window = window
        q_weight = self.q * np.sinc(self.q / self.q[-1]) if window == "lorch" else self.q
        self.transform = transform
        dr = self.r[1] - self.r[0]
        self.subsample = None
        self.fft_dq = self.dq
        self.fft_first = self.first
        self.fft_keep = self.keep
        if transform == "fft":
            # Interpolate from an oversampled reciprocal-grid sine transform.
            # Include both Q endpoints with full weight, as in the reference grids.
            extra = 0
            if self.r[-1] > np.pi / dq:
                # An interpolated F grid can display the extension requested for
                # a SAS experiment. Independent resolution remains pi / original dq.
                self.fft_dq = np.pi / self.r[-1]
                start_fft = int(np.ceil(qmin / self.fft_dq - 1.0e-10))
                end_fft = int(np.floor(self.q[-1] / self.fft_dq + 1.0e-10)) + 1
                if end_fft > 4000000 or end_fft - start_fft < 2:
                    raise ValueError("excessive r range or narrow Q interval")
                qf = self.fft_dq * np.arange(start_fft, end_fft)
                ix, frac = _stencil(self.q, qf)
                adj = np.ones_like(qf)
                if self.q[0] > 0:
                    adj = np.minimum(1.0, qf / self.q[0])
                self.subsample = tuple(xp.asarray(v) for v in (ix, (1.0 - frac) * adj, frac * adj))
                self.fft_first = start_fft
                self.fft_keep = len(ix)
                extra = 1
            minsize = max(int(np.ceil(2 * np.pi / (self.fft_dq * dr))), 2 * (self.fft_first + self.fft_keep))
            length = 1 << ((minsize - 1).bit_length() + extra)
            if length > 2**24:
                raise ValueError("reduce FFT length or choose chirp")
            lookup = self.r * (length * self.fft_dq / (2 * np.pi))
            ix = np.minimum(lookup.astype(np.int32), length - 2)
            self.out_index = xp.asarray(ix)
            self.out_mix = xp.asarray(lookup - ix)
        elif transform == "chirp":
            # Trapezoidal integral at the exact output points. The convolution
            # kernel, phase factors and endpoint weights are reused for all frames.
            length = fft.next_fast_len(self.keep + len(r) - 1)
            if length > 2**24:
                raise ValueError("excessive chirp transform")
            i = np.arange(self.keep)
            k = np.arange(len(self.r))
            diff = np.arange(1 - self.keep, len(r), dtype=float)
            phi = dq * dr
            q_weight = q_weight.copy()
            q_weight[[0, -1]] *= 0.5
            self.pre = xp.asarray(np.exp(1j * (0.5 * phi * i * i + self.q * self.r[0])) * (2 * dq / np.pi))
            self.post = xp.asarray(np.exp(1j * (0.5 * phi * k * k + self.q[0] * dr * k)))
            self.chirp = xp.asarray(fft.fft(np.exp(-0.5j * phi * diff * diff), length))
        else:
            raise ValueError("choose fft or chirp")
        self.length = length
        self.qwindow = xp.asarray(q_weight)
        self.tile = min(4096, max(1, (128 << 20) // (length * 64 + 80 * self.n)))
        self.metadata = dict(
            backend=backend,
            mode=mode,
            table=table if mode == "xray" else None,
            q_points=self.keep,
            r_points=len(self.r),
            Q_range_A_inverse=[float(self.q[0]), float(self.q[-1])],
            Qinst_sampled_A_inverse=float(q[-1]),
            Qstep_A_inverse=self.dq,
            Qmeasured_A_inverse=[float(raw_q[0]), float(raw_q[-1])],
            low_Q_constant_points=int((self.q < raw_q[0]).sum()),
            R_nyquist_A=float(np.pi / dq),
            r_above_nyquist_points=int((self.r > np.pi / dq).sum()),
            polynomial_degree_F=float(degree),
            rpoly_A=float(rpoly),
            window=window,
            transform=transform,
            fft_length=length,
            transform_dq=self.fft_dq,
            backgrounds=len(backgrounds),
            composition=composition,
        )
        self.last_payload = {}

    def _block(self, frames):
        xp = self.xp
        nf = len(frames)
        if xp is np:
            zm, scale = _native.normalize_frames(frames, self.stencil, self.coeff)
        else:
            from .cuda import _kernel, _ints

            zm = xp.empty((nf, self.n))
            scale = xp.empty(nf)
            _kernel(xp.cuda.Device().id, "normalize_frames")(
                (nf,),
                (256,),
                (xp.asarray(frames), self.stencil, self.coeff, zm, scale, *_ints(len(self.x), self.n)),
            )
        if self.project[0].shape[1]:
            zm -= (zm @ self.project[0]) @ self.project[1]
        if self.subsample is not None:
            j, left, right = self.subsample
            f = zm[:, : self.keep] * self.qwindow
            f = f[:, j] * left + f[:, j + 1] * right
        if self.transform == "chirp":
            lib = fft if xp is np else xp.fft
            y = lib.fft(zm[:, : self.keep] * self.qwindow * self.pre, self.length, axis=-1)
            conv = lib.ifft(y * self.chirp, axis=-1)
            G = xp.imag(self.post * conv[:, self.keep - 1 : self.keep - 1 + len(self.r)])
        elif xp is np:
            band = np.zeros((nf, self.length // 2 + 1), dtype=np.complex128)
            if self.subsample is None:
                f = zm[:, : self.keep] * self.qwindow
            band[:, self.fft_first : self.fft_first + self.fft_keep].imag = -f
            values = fft.irfft(band, n=self.length, axis=-1, workers=min(nf, _native.num_threads()))
            ix = self.out_index
            G = (values[:, ix] + self.out_mix * (values[:, ix + 1] - values[:, ix])) * (
                self.length * self.fft_dq / np.pi
            )
        else:
            from .cuda import launch, _ints

            stride = self.length // 2 + 1
            band = xp.zeros((nf, stride), dtype=xp.complex128)
            if self.subsample is None:
                launch(
                    "sine_spectrum",
                    self.keep,
                    (zm, self.qwindow, band, *_ints(self.n, self.keep, self.first, stride)),
                    rows=nf,
                )
            else:
                band[:, self.fft_first : self.fft_first + self.fft_keep].imag = -f
            values = xp.fft.irfft(band, n=self.length, axis=-1)
            G = xp.empty((nf, len(self.r)))
            launch(
                "sample_sine",
                len(self.r),
                (
                    values,
                    self.out_index,
                    self.out_mix,
                    G,
                    *_ints(len(self.r), self.length),
                    float(self.length * self.fft_dq / np.pi),
                ),
                rows=nf,
            )
        return scale, zm[:, : self.keep], G

    def calculate(self, intensities, *, only_gr=False):
        """One frame or a row-major stack. Return (scale,S,F,G) or G only.

        F is the corrected signal before any optional termination window.
        """
        a = np.ascontiguousarray(intensities, dtype=float)
        single = a.ndim == 1
        if single:
            a = a[None, :]
        if a.ndim != 2 or a.shape[1] != len(self.x) or not len(a) or not np.isfinite(a).all():
            raise ValueError("each frame needs one finite value per detector channel")
        nf = len(a)
        scales = np.empty(nf)
        G = np.empty((nf, len(self.r)))
        if not only_gr:
            zm = np.empty((nf, self.keep))
        for i in range(0, nf, self.tile):
            sl = slice(i, i + self.tile)
            scale, z, g = self._block(a[sl])
            if self.xp is np:
                G[sl] = g
                scales[sl] = scale
                if not only_gr:
                    zm[sl] = z
            else:
                # One host read and one synchronization per batch.
                buf = host(self.xp.concatenate([scale[:, None], g] + ([] if only_gr else [z]), axis=1))
                scales[sl] = buf[:, 0]
                G[sl] = buf[:, 1 : 1 + len(self.r)]
                if not only_gr:
                    zm[sl] = buf[:, 1 + len(self.r) :]
        if not np.isfinite(scales).all() or np.min(scales) <= 0.0 or not np.isfinite(G).all():
            raise ValueError("nonpositive or invalid normalization, check background and composition")
        if self.backend == "cuda":
            self.last_payload = dict(
                h2d_bytes=a.nbytes,
                d2h_bytes=G.nbytes + scales.nbytes + (0 if only_gr else zm.nbytes),
                tiles=(nf + self.tile - 1) // self.tile,
            )
        if only_gr:
            return G[0] if single else G
        if single:
            return float(scales[0]), 1 + zm[0], self.q * zm[0], G[0]
        return scales, 1 + zm, self.q * zm, G
