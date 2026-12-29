"""Batched FP64 charge flipping with cuFFT and a five-cycle CUDA Graph."""

import numpy as np
from cupy.cuda import cufft
from cupyx.scipy.fft import get_fft_plan
from .cuda import cp, _ints, _kernel, launch


def flip_cycles(plan, initial, lo, hi, cycles):
    batch = len(initial)
    n = int(np.prod(plan.half))
    m = len(plan.index)
    origin = cp.cuda.get_current_stream()
    stream = cp.cuda.Stream(non_blocking=True)
    stream.wait_event(origin.record())
    device = cp.cuda.Device().id
    with stream:
        rho = cp.empty_like(initial)
        work = cp.empty((batch, *plan.half), dtype=cp.complex128)
        spectrum = cp.empty_like(work)
        phase = cp.empty((batch, m), dtype=cp.complex128)
        before = cp.empty_like(phase)
        best = cp.empty_like(phase)
        amplitudes = cp.empty((batch, m))
        errors = cp.full(batch, cp.inf)
        steps = cp.zeros(batch, dtype=cp.int32)
        at = cp.zeros_like(steps)
        forward = get_fft_plan(rho, axes=(-3, -2, -1), value_type="R2C")
        backward = get_fft_plan(spectrum, shape=plan.shape, axes=(-3, -2, -1), value_type="C2R")
        select = _kernel(device, "flip_select")
        scale = 1.0 / int(np.prod(plan.shape))

        def project(measure):
            spectrum.fill(0.0)
            launch(
                "flip_compact",
                m,
                (work, spectrum, plan.indices, plan.target, phase, before, amplitudes, *_ints(m, n, measure)),
                rows=batch,
            )

        def iterate(count):
            for i in range(count):
                backward.fft(spectrum, rho, cufft.CUFFT_INVERSE)
                launch("flip_real", rho.size, (rho, scale, float(lo), float(hi), np.int32(rho.size)))
                forward.fft(rho, work, cufft.CUFFT_FORWARD)
                project(i == count - 1)
            select(
                (batch,),
                (256,),
                (
                    amplitudes,
                    before,
                    plan.target,
                    plan.weight,
                    best,
                    errors,
                    at,
                    steps,
                    plan.norm,
                    *_ints(count, m),
                ),
            )

        forward.fft(initial, work, cufft.CUFFT_FORWARD)
        project(False)
        count = min(5, cycles)
        iterate(count)
        blocks, tail = divmod(cycles - count, 5)
        if blocks:
            stream.begin_capture()
            try:
                iterate(5)
            finally:
                graph = stream.end_capture()
            for _ in range(blocks):
                graph.launch(stream=stream)
        if tail:
            iterate(tail)
        # The host needs the four best hypotheses for continuous origin
        # alignment. Finish this stream before retiring workspaces and plans.
        stream.synchronize()
    return best, errors, at
