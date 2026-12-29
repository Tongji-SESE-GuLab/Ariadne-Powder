"""Resident shared-size SAXS plan. Fixed buffers are kept alive through graph replay."""

import numpy as np
from .cuda import cp, _kernel, _pinned, _ints, launch


class SphereGraph:
    def __init__(self, plan):
        self.banks = len(plan.labels)
        self.offset = cp.asarray(plan.offset, dtype=cp.int32)
        self.pair = cp.asarray(np.column_stack(np.triu_indices(9)), dtype=cp.int32)
        self.host_in = _pinned((2 + 6 * self.banks,))
        self.host_in[:] = plan.pack(plan.start)
        self.state = cp.asarray(self.host_in)
        self.local = self.state[2:]
        self.weights = cp.empty((3, len(plan.r)))
        self.form = cp.empty((3, plan.n))
        self.rows = cp.empty((9, plan.n))
        self.packed = cp.empty((self.banks, 45))
        self.host_out = _pinned(self.packed.shape)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.stream.wait_event(cp.cuda.get_current_stream().record())
        with self.stream:
            self._step(plan)
            self.stream.begin_capture()
            self._step(plan)
            self.graph = self.stream.end_capture()

    def _step(self, p):
        device = cp.cuda.Device().id
        _kernel(device, "sas_weights")(
            (1,), (256,), (p.logr, p.logw, self.state, self.weights, *_ints(len(p.r)))
        )
        launch("sas_project", 32 * p.n, (p.kernel, self.weights, self.form, *_ints(len(p.r), p.n)))
        launch("sas_tangent", p.n, (p.data, self.form, p.bank, self.local, self.rows, *_ints(p.n)))
        _kernel(device, "sas_gram")(
            (45, self.banks), (128,), (self.rows, self.offset, self.pair, self.packed, *_ints(p.n))
        )

    def evaluate(self, params, full=False, residual_only=False):
        self.host_in[:] = params
        with self.stream:
            self.state.set(self.host_in, stream=self.stream)
            self.graph.launch(stream=self.stream)
            if residual_only:
                return self.rows[0].get(stream=self.stream)
            if full:
                return self.rows.get(stream=self.stream)
            self.packed.get(out=self.host_out, stream=self.stream, blocking=False)
        self.stream.synchronize()
        result = np.empty((self.banks, 9, 9))
        i, j = np.triu_indices(9)
        result[:, i, j] = self.host_out
        result[:, j, i] = self.host_out
        return result
