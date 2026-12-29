"""Command line for PowderCore. No NVIDIA dependencies on the CPU path."""

from __future__ import annotations
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import platform
import sys

import gemmi
import numpy as np
import scipy

from . import Crystal, __version__, num_threads, set_threads
from .jobs import run_job, load_config, observed, _scalar


def hardware(backend):
    info = dict(
        powdercore=__version__,
        backend=backend,
        threads=num_threads(),
        platform=platform.platform(),
        python=platform.python_version(),
        machine=platform.machine(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        gemmi=gemmi.__version__,
    )
    if backend == "cuda":
        from .cuda import cp

        d = cp.cuda.Device()
        rt = cp.cuda.runtime
        name = rt.getDeviceProperties(d.id)["name"]
        info.update(
            cupy=cp.__version__,
            gpu=name.decode() if isinstance(name, bytes) else name,
            device_id=d.id,
            compute_capability=d.compute_capability,
            runtime=int(rt.runtimeGetVersion()),
            driver=int(rt.driverGetVersion()),
        )
    return info


def _output(p):
    p.add_argument("-o", "--output", type=Path, required=True, help="New output path")


def _backend(p):
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, help="Native CPU workers. Small BLAS solves use one thread.")


def parser():
    root = argparse.ArgumentParser(
        prog="powdercore", description="Powder diffraction and scattering analysis"
    )
    root.add_argument("--version", action="version", version=__version__)
    sub = root.add_subparsers(dest="command", required=True)
    _backend(sub.add_parser("info", help="Report numerical environment and selected device"))
    view = sub.add_parser("report", help="Create an offline HTML report from a result directory")
    view.add_argument("directory", type=Path)
    _output(view)
    run = sub.add_parser("run", help="Run one JSON configuration")
    run.add_argument("config", type=Path)
    run.add_argument("--trusted-gpx", action="store_true", help="Allow loading a trusted GPX file (pickle)")
    _output(run)
    _backend(run)
    for cmd in ("topas-import", "topas-export"):
        p = sub.add_parser(cmd, help="Convert numeric TOPAS structure records and CIF")
        p.add_argument("input", type=Path)
        if cmd == "topas-import":
            p.add_argument("--phase", default=0, type=int, help="Zero-based structural phase")
        _output(p)
    for cmd in ("topas-benchmark", "topas-compare"):
        p = sub.add_parser(cmd, help="Run trusted local TC or compare an exported profile")
        if cmd == "topas-benchmark":
            p.add_argument("--exe", required=True, type=Path)
            p.add_argument("--inp", required=True, type=Path)
            p.add_argument("--file", dest="files", type=Path, action="append", default=[])
            p.add_argument("--repeats", type=int, default=3)
            p.add_argument("--timeout", type=float, default=600.0)
            _output(p)
        p.add_argument(
            "--profile", required=cmd == "topas-compare", help="X Yobs Ycalc [Ydiff] whitespace file"
        )
        p.add_argument("--config", type=Path, help="Corresponding powder job")
        p.add_argument("--fit", type=Path, help="PowderCore output directory containing profile.csv")
    return root


def _comparison(a):
    if a.config is None or a.fit is None:
        raise ValueError("profile comparison requires --config and --fit")
    cfg, base = load_config(a.config)
    p = observed(cfg, base)
    raw = np.loadtxt(a.fit / "profile.csv", delimiter=",", skiprows=1, ndmin=2)
    if (
        raw.shape[1] < 3
        or len(raw) != len(p.x)
        or not np.isfinite(raw).all()
        or not np.allclose(raw[:, 0], p.x, rtol=0, atol=1.0e-9)
        or not np.allclose(raw[:, 1], p.y, rtol=1.0e-10, atol=1.0e-9)
    ):
        raise ValueError("PowderCore fit and job have different observations")
    return p, raw[:, 2]


def execute(a):
    if a.command == "report":
        from .view import report

        return report(a.directory, a.output)
    if a.command in ("run", "info"):
        if a.threads is not None:
            set_threads(a.threads)
        if a.command == "info":
            return hardware(a.backend)
        return run_job(a.config, a.output, backend=a.backend, trusted_gpx=a.trusted_gpx)
    from . import topas

    if a.command == "topas-compare":
        return topas.compare_profile(a.profile, *_comparison(a))
    if a.command == "topas-benchmark":
        p, calc = _comparison(a) if a.profile is not None else (None, None)
        return topas.run_tc(
            a.exe,
            a.inp,
            a.files,
            a.output,
            profile=a.profile,
            pattern=p,
            calculated=calc,
            repeats=a.repeats,
            timeout=a.timeout,
        )
    if a.output.exists():
        raise FileExistsError(a.output)
    if a.command == "topas-import":
        c = topas.read_structure(a.input, a.phase)
        c.write(a.output)
    else:
        c = Crystal.read(a.input)
        topas.write_structure(c, a.output)
    return dict(output=str(a.output), cell=list(c.cell), space_group=c.group, sites=len(c.sites))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        try:
            from threadpoolctl import threadpool_limits

            guard = threadpool_limits(limits=1, user_api="blas")
        except ImportError:
            guard = nullcontext()
        with guard:
            result = execute(args)
        print(json.dumps(result, indent=2, default=_scalar, allow_nan=False, ensure_ascii=False))
        return 2 if result.get("converged") is False or result.get("candidate_count") == 0 else 0
    except (
        ValueError,
        TypeError,
        RuntimeError,
        KeyError,
        IndexError,
        ImportError,
        OSError,
        np.linalg.LinAlgError,
    ) as exc:
        print(f"powdercore: {exc}", file=sys.stderr)
        return 1
