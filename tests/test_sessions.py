"""Check that onnxruntime sessions (each with its own thread pool) do not pile up as more models are traced."""
import gc
import os
import subprocess
import sys

import numpy as np
import pytest

import jaxort
from jaxort import _runtime


def _thread_count():
    if sys.platform.startswith("linux"):
        return len(os.listdir("/proc/self/task"))
    if sys.platform == "darwin":
        listing = subprocess.run(["ps", "-M", "-p", str(os.getpid())], capture_output=True, text=True, check=True)
        return len(listing.stdout.splitlines()) - 1  # one line per thread after the header
    pytest.skip("no way to count threads on this platform")


@pytest.fixture
def backend(monkeypatch):
    backend = jaxort.get_backend()
    if not isinstance(backend, _runtime.PythonBackend):
        pytest.skip("only the onnxruntime backend creates thread pools")
    monkeypatch.setattr(backend, "RECENT_SESSIONS", 8, raising=False)
    return backend


# Every distinct model used to keep its session (about 3 threads each) for the life of the process, so ~1360
# models hit macOS's limit of 4096 threads per process and further sessions failed in pthread_create.
def test_dropped_models_release_threads(backend):
    threads_before = _thread_count()
    for index in range(300):
        assert jaxort.jit(lambda value, index=index: value * index + 1)(np.float32(2.0)) == 2 * index + 1
    gc.collect()
    assert len(backend.sessions) <= backend.RECENT_SESSIONS
    # 300 retained sessions would add ~900 threads; the recent ones add at most a few dozen.
    assert _thread_count() - threads_before < 100


# A jitted function keeps its session alive after it leaves the recent list, and later identical models share it.
def test_held_model_keeps_its_session(backend):
    held = jaxort.jit(lambda value: value * 7.5 - 1)
    assert held(np.float32(2.0)) == 14.0
    for index in range(50):
        jaxort.jit(lambda value, index=index: value * index + 2)(np.float32(1.0))
    gc.collect()
    sessions_before = jaxort.STATS["sessions"]
    assert held(np.float32(4.0)) == 29.0
    assert jaxort.jit(lambda value: value * 7.5 - 1)(np.float32(0.0)) == -1.0  # same model bytes as `held`
    assert jaxort.STATS["sessions"] == sessions_before


# Re-tracing the same model on every call (eager vmap) reuses the recent session instead of creating one per call.
def test_retraced_model_reuses_session(backend):
    sessions_before = jaxort.STATS["sessions"]
    for _ in range(5):
        jaxort.vmap(lambda value: value * 3 + 0.25)(np.array([1.0, 2.0], np.float32))
        gc.collect()
    assert jaxort.STATS["sessions"] - sessions_before <= 1
