"""Resident binary64 PDF model, cuFFT termination and bounded least squares."""

from __future__ import annotations

import numpy as np
from cupy.cuda import cufft

from .cuda import cp, _ints, _kernel, _pinned, launch


class PairGraph:
    """One reusable CUDA graph for all PDFs on a shared crystallographic plan."""

    def __init__(self, model, *, parts=None, observations=None):
        self.device = cp.cuda.Device().id
        self.coupled = observations is not None
        self.k = k = model.k
        if not 0 < k <= 16:
            raise ValueError("the CUDA optimizer supports one to sixteen nonlinear variables")
        self.q = q = k + 1
        self.n = n = model.n
        self.nr = nr = len(model.r)
        self.first = model.first
        self.step = model.step
        self.sine = model.termination == "sine"
        self.length = length = 2 * (n + 1) if self.sine else model.pad if model.qmax else 0
        self.base = cp.asarray(model._meta(model._fit_start))
        self.axes = cp.asarray(model._gradient_axes)
        self.reference = model._fit_start.copy()
        self.lower = model._fit_lower.copy()
        self.upper = model._fit_upper.copy()
        self.records = model.records
        self.controls = cp.asarray(np.concatenate((model._fit_start, model._fit_lower, model._fit_upper)))
        self.taper = model.taper if self.sine else self.base
        self.use_response = self.sine and model.window_name == "lorch"
        self.response = model.window if self.use_response else self.base
        if self.sine:
            # A real FFT has DC at 0, while the sine table starts at its first nonzero mode.
            self.low, self.high = model.mode_low + 1, model.mode_high + 1
        else:
            self.low, self.high = 0, model.cut
        # One contiguous upload for observations, weights and the start vector.
        self.rows = cp.empty((q + 2) * nr + k + 3, dtype=cp.float64)
        self.signal = self.rows[: (q + 1) * nr].reshape((q + 1, nr))
        self.input = self.rows[q * nr :]
        self.weight = self.input[nr : 2 * nr]
        self.initial = self.input[2 * nr : 2 * nr + k]
        self.limit = self.input[-3:]
        self.host = _pinned(self.input.shape)
        self.meta = cp.empty_like(self.base)
        self.delta = cp.empty(k)
        self.state = cp.empty(5 + 16 * 2 + 16 * 16)
        self.status = _pinned((5 + k,))
        self.tiles = (n + 31) // 32
        m = len(model.records)
        if parts is None:
            parts = 16 if m >= 1000 and m * self.tiles < 24000000 and q * n < 800000 else 0
        if not 0 <= parts <= 64 or m * self.tiles * bool(parts) > 64000000:
            raise ValueError("excessive GPU PDF tile storage")
        self.parts = parts
        if parts:
            self.items = cp.empty((m, 6 + 2 * k))
            self.bins = cp.empty((self.tiles, m), dtype=cp.int32)
            self.counts = cp.zeros(self.tiles + 1, dtype=cp.int32)
        self.raw = cp.empty((max(1, parts), q, n))
        if length:
            self.time = cp.empty((q, length))
            self.freq = cp.empty((q, length // 2 + 1), dtype=cp.complex128)
        self.tri = tuple(x[:-1] for x in np.triu_indices(q + 1))
        self.count = len(self.tri[0])
        self.indices = cp.asarray(np.column_stack(self.tri).astype(np.int32))
        self.normal = cp.empty(self.count)
        self.saved = cp.empty(self.count + nr)
        self.output = _pinned(self.saved.shape)
        self.resident_upload_bytes = sum(
            v.nbytes for v in (self.base, self.axes, self.records, self.controls, self.indices)
        ) + (model.taper.nbytes if self.sine else 0)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.stream.wait_event(cp.cuda.get_current_stream().record())
        self.reset = _kernel(self.device, "moving_reset")
        self.iterate = _kernel(self.device, "moving_step")
        self.steps_per_graph = 4
        with self.stream:
            if length:
                self.forward = cufft.Plan1d(length, cufft.CUFFT_D2Z, q)
                self.inverse = cufft.Plan1d(length, cufft.CUFFT_Z2D, q)
            # Trigger module initialization and cuFFT scratch allocation before capture.
            self.input.fill(0.0)
            self.weight.fill(1.0)
            self._reset()
            self._evaluate()
            if self.coupled:
                y, weight = observations
                self.host[:nr] = y
                self.host[nr : 2 * nr] = weight
                self.norm = float(weight @ (y * y))
                self.input[: 2 * nr].set(self.host[: 2 * nr], stream=self.stream)
                self.stream.begin_capture()
                try:
                    self._evaluate()
                finally:
                    self.graph = self.stream.end_capture()
                return
            _kernel(self.device, "pdf_save")
            self.stream.begin_capture()
            try:
                for _ in range(self.steps_per_graph):
                    self._evaluate()
                    self.iterate(
                        (1,),
                        (256,),
                        (
                            self.state,
                            self.delta,
                            self.normal,
                            self.initial,
                            self.controls,
                            self.limit,
                            0.0,
                            0.0,
                            *_ints(k, 0, -2),
                        ),
                    )
                    launch(
                        "pdf_save",
                        self.saved.size,
                        (self.state, self.normal, self.signal, self.saved, *_ints(self.count, nr)),
                    )
            finally:
                self.graph = self.stream.end_capture()

    def _reset(self):
        self.reset((1,), (256,), (self.state, self.delta, self.initial, np.int32(self.k)))

    def _evaluate(self):
        n, k, q, nr = self.n, self.k, self.q, self.nr
        _kernel(self.device, "pdf_meta")(
            (1,), (32,), (self.base, self.axes, self.delta, self.meta, np.int32(k))
        )
        m = len(self.records)
        if self.parts:
            self.counts.fill(0)
            launch(
                "pdf_index",
                m,
                (
                    self.records,
                    self.meta,
                    self.delta,
                    self.items,
                    self.counts,
                    self.bins,
                    *_ints(k, m, n),
                    float(self.step),
                ),
            )
            _kernel(self.device, "pdf_tiles8" if k <= 8 else "pdf_tiles16")(
                (self.tiles, self.parts),
                (128,),
                (self.items, self.counts, self.bins, self.raw, *_ints(k, m, n), float(self.step)),
            )
            launch(
                "pdf_merge", n, (self.raw, self.counts, self.meta, *_ints(k, n, self.parts), float(self.step))
            )
        else:
            self.raw.fill(0.0)
            _kernel(self.device, "pair_scatter")(
                (m,), (128,), (self.records, self.meta, self.delta, self.raw, *_ints(k, n), float(self.step))
            )
            launch("pair_finish", n, (self.raw, self.meta, *_ints(k, n), float(self.step)))
        if self.length:
            L = self.length
            launch(
                "pdf_pack",
                L,
                (self.raw, self.taper, self.time, *_ints(n, self.first, L, int(self.sine))),
                rows=q,
            )
            self.forward.fft(self.time, self.freq, cufft.CUFFT_FORWARD)
            launch(
                "pdf_mask",
                L // 2 + 1,
                (self.freq, self.response, *_ints(L // 2 + 1, self.low, self.high, self.use_response)),
                rows=q,
            )
            self.inverse.fft(self.freq, self.time, cufft.CUFFT_INVERSE)
            start = self.first + 1 if self.sine else 0
            launch("pdf_crop", nr, (self.time, self.signal, *_ints(start, nr, L), 1.0 / L), rows=q)
        else:
            launch("pdf_crop", nr, (self.raw, self.signal, *_ints(self.first, nr, n), 1.0), rows=q)
        _kernel(self.device, "pdf_gram")(
            (self.count,), (256,), (self.signal, self.weight, self.indices, self.normal, np.int32(nr))
        )

    def enqueue_normal(self, v):
        """Stage a PDF step independently of the simultaneous Bragg stream."""
        if not self.coupled or self.device != cp.cuda.Device().id:
            raise RuntimeError("a coupled CUDA plan needs its creation device")
        vec = self.host[2 * self.nr : -3]
        np.subtract(v, self.reference, out=vec)
        with self.stream:
            self.delta.set(vec, stream=self.stream)
            self.graph.launch(stream=self.stream)
            self.normal.get(out=self.output[: self.count], stream=self.stream, blocking=False)

    def normal_result(self):
        self.stream.synchronize()
        result = np.empty((self.q + 1, self.q + 1))
        result[self.tri] = result[self.tri[::-1]] = self.output[: self.count]
        result[-1, -1] = self.norm
        return result

    def fit(self, y, weight, initial, iterations, tol):
        if self.coupled:
            raise RuntimeError("coupled plans require an external parameter update")
        if self.device != cp.cuda.Device().id:
            raise RuntimeError("a CUDA plan is bound to its creation device")
        nr = self.nr
        self.host[:nr] = y
        self.host[nr : 2 * nr] = weight
        self.host[2 * nr : -3] = initial - self.reference
        self.host[-3:] = tol, iterations, float(weight @ (y * y))
        launches = 0
        with self.stream:
            self.input.set(self.host, stream=self.stream)
            self._reset()
            for _ in range(0, iterations, self.steps_per_graph):
                self.graph.launch(stream=self.stream)
                launches += 1
                self.state[: len(self.status)].get(out=self.status, stream=self.stream, blocking=False)
                self.stream.synchronize()
                if self.status[0] != 0:
                    break
            code = int(self.status[0])
            if code in (0, -1, -5):
                raise ValueError("unidentified parameter, invalid PDF scale or nonphysical pair width")
            self.saved.get(out=self.output, stream=self.stream, blocking=False)
            self.stream.synchronize()
        matrix = np.empty((self.q + 1, self.q + 1))
        matrix[self.tri] = matrix[self.tri[::-1]] = self.output[: self.count]
        matrix[-1, -1] = self.host[-1]
        v = np.clip(self.reference + self.status[5:], self.lower, self.upper)
        self.last_payload = dict(
            plan_h2d_bytes=self.resident_upload_bytes,
            h2d_bytes=self.host.nbytes,
            d2h_bytes=launches * self.status.nbytes + self.output.nbytes,
            graphs=launches,
            distance_partitions=self.parts,
            device_steps=int(self.status[1]),
            slots=launches * self.steps_per_graph,
        )
        return v, matrix[:-1], self.output[self.count :].copy(), code, int(self.status[1])
