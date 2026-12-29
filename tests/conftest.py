"""Explicit hardware selection. A requested CUDA run must actually use the device."""

from pathlib import Path
import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from powdercore import set_threads, num_threads

EX = Path(__file__).resolve().parents[1] / "examples"


def pytest_addoption(parser):
    parser.addoption("--cuda", action="store_true", help="Also require all CUDA numerical paths")
    parser.addoption("--work-threads", type=int, default=4)
    parser.addoption("--gsas", action="store_true", help="Run original GSAS-II comparisons in GSASII_ROOT")
    parser.addoption("--real-challenges", action="store_true", help="Solve all measured structure cases")


def pytest_generate_tests(metafunc):
    if "backend" in metafunc.fixturenames:
        targets = ["cpu", "cuda"] if metafunc.config.getoption("--cuda") else ["cpu"]
        metafunc.parametrize("backend", targets)


@pytest.fixture(scope="session", autouse=True)
def limits(request):
    before = num_threads()
    set_threads(request.config.getoption("--work-threads"))
    if request.config.getoption("--cuda"):
        from powdercore.cuda import cp

        assert cp.cuda.runtime.getDeviceCount() >= 1
    with threadpool_limits(limits=1, user_api="blas"):
        yield
    set_threads(before)


@pytest.fixture
def ex():
    return EX


def relative(actual, expected, tol):
    delta = np.linalg.norm(np.array(actual) - expected)
    base = np.linalg.norm(expected)
    assert np.isfinite(delta) and delta <= tol * max(base, 1.0e-13), (delta, base, delta / max(base, 1e-13))
