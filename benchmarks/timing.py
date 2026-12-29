"""Timing tools shared by reference comparisons. Times are in milliseconds."""

from datetime import datetime, timezone
from pathlib import Path
import os
import platform
import subprocess
import time

import numpy as np

from powdercore.cli import hardware


def barrier(backend):
    if backend == "cuda":
        from powdercore.cuda import cp

        cp.cuda.runtime.deviceSynchronize()


def timed(fn, backend="cpu", loops=1):
    barrier(backend)
    t = time.perf_counter_ns()
    for _ in range(loops):
        output = fn()
    barrier(backend)
    return output, (time.perf_counter_ns() - t) * 1e-6 / loops


def statistics(values):
    p = np.percentile(values, [10, 50, 90])
    return dict(
        p10_ms=float(p[0]), median_ms=float(p[1]), p90_ms=float(p[2]), samples_ms=list(map(float, values))
    )


def measure(fn, backend="cpu", *, repeat=7, loops=1, warm=1):
    for _ in range(warm):
        fn()
    values = []
    for _ in range(repeat):
        result, t = timed(fn, backend, loops=loops)
        values.append(t)
    return result, dict(loops=loops, **statistics(values))


def environment(backends):
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                x.split(":", 1)[1].strip()
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")
            ),
            cpu,
        )
    info = dict(
        start_utc=datetime.now(timezone.utc).isoformat(),
        cpu=cpu,
        logical_processors=os.cpu_count(),
        omp_num_threads=os.getenv("OMP_NUM_THREADS"),
        blas_threads=1,
        cpu_env=hardware("cpu"),
    )
    if "cuda" in backends:
        info["cuda_env"] = hardware("cuda")
    return info


def compare(ref, values):
    ref = np.asarray(ref, float)
    values = np.asarray(values, float)
    if ref.shape != values.shape or not np.isfinite(ref).all() or not np.isfinite(values).all():
        raise ValueError("inconsistent reference output")
    delta = np.abs(ref - values)
    scale = np.linalg.norm(ref)
    if not scale > 0:
        raise ValueError("zero reference signal")
    return dict(
        max_absolute=float(delta.max()),
        max_relative_to_peak=float(delta.max() / np.max(np.abs(ref))),
        relative_l2=float(np.linalg.norm(delta) / scale),
    )


def speed(ref, bench):
    return float(ref["median_ms"] / bench["median_ms"])
