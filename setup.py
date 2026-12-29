import os
from pathlib import Path
import sys
from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension

# Preserve IEEE exceptional values and reproducibility. No fast-math.
flags = ["/O2"] if sys.platform == "win32" else ["-O3", "-fno-math-errno"]
links = []
if os.environ.get("POWDERCORE_OPENMP", "1") != "0":
    if sys.platform == "darwin":
        candidates = [
            Path(v)
            for v in (
                os.environ.get("OMP_LIBDIR"),
                "/opt/homebrew/opt/libomp/lib",
                "/usr/local/opt/libomp/lib",
                Path(sys.base_prefix) / "lib",
            )
            if v
        ]
        path = next((p for p in candidates if (p / "libomp.dylib").exists()), None)
        if path:
            flags += ["-Xpreprocessor", "-fopenmp"]
            links += [f"-L{path}", "-lomp", f"-Wl,-rpath,{path}"]
    elif sys.platform == "win32":
        flags.append("/openmp")
    else:
        flags.append("-fopenmp")
        links.append("-fopenmp")
setup(
    ext_modules=[
        Pybind11Extension(
            "powdercore._native",
            ["native/module.cpp"],
            cxx_std=17,
            depends=[
                "src/powdercore/saxs_kernel.h",
                "src/powdercore/tof_kernel.h",
                "native/tof.h",
                "src/powdercore/molecular_kernel.h",
                "native/vendor/pocketfft_hdronly.h",
                "native/pdf_fit.h",
                "native/lm.h",
                "native/reduce.h",
                "native/moving.h",
                "native/flip.h",
                "native/bragg.h",
                "native/index.h",
                "native/pose.h",
                "src/powdercore/pose_kernel.h",
                "native/pair.h",
                "src/powdercore/pair_kernel.h",
                "src/powdercore/index_kernel.h",
                "src/powdercore/bragg_kernel.h",
                "src/powdercore/pdf_kernel.h",
                "src/powdercore/small_lm.h",
                "native/factors.h",
                "native/profiles.h",
                "native/scattering.h",
            ],
            extra_compile_args=flags,
            extra_link_args=links,
        )
    ]
)
