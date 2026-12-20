"""Check that onnxruntime sessions (each with its own thread pool) do not pile up as more models are traced."""
import collections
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
    # Start from an empty recent list, so that sessions left by earlier tests are freed now and not while a
    # test counts threads (restored afterwards).
    monkeypatch.setattr(backend, "recent", collections.OrderedDict(), raising=False)
    gc.collect()
    return backend


# Every distinct model used to keep its session for the life of the process. Each session owns a thread pool
# (cores - 1 threads, e.g. 3 on a 4-core Linux runner), so ~1360 models hit macOS's limit of 4096 threads per
# process and further sessions failed in pthread_create. The bound below is relative to the threads one
# session costs on the machine running the test.
def test_dropped_models_release_threads(backend):
    held_before = _thread_count()
    held = [jaxort.jit(lambda value, index=index: value * index - 7) for index in range(10)]
    for func in held:
        func(np.float32(2.0))
    threads_per_session = (_thread_count() - held_before) / len(held)
    if threads_per_session < 1:
        pytest.skip("onnxruntime sessions start no threads on this machine")
    del held, func
    gc.collect()

    threads_before, sessions_before = _thread_count(), len(backend.sessions)
    for index in range(300):
        assert jaxort.jit(lambda value, index=index: value * index + 1)(np.float32(2.0)) == 2 * index + 1
    gc.collect()
    assert len(backend.sessions) - sessions_before <= backend.RECENT_SESSIONS
    # 300 retained sessions would add 300 * threads_per_session; at most the recent ones (plus a few) may stay.
    assert _thread_count() - threads_before <= (backend.RECENT_SESSIONS + 4) * threads_per_session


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


def test_web_backend_keeps_scalar_inputs_scalar(monkeypatch):
    # The browser backend sends each input as bytes plus its shape. A 0-d input must keep the shape (): with
    # np.ascontiguousarray it became (1,), and onnxruntime-web rejected models whose outputs follow the input's shape.
    import types

    sent = []

    class Helpers:
        @staticmethod
        def run(model_hash, feeds):
            sent.extend(feeds)
            return []

    monkeypatch.setitem(sys.modules, "pyodide", types.ModuleType("pyodide"))
    monkeypatch.setitem(sys.modules, "pyodide.ffi", types.SimpleNamespace(to_js=lambda value: value))
    backend = object.__new__(_runtime.WebBackend)
    backend.helpers = Helpers()
    backend._sync = lambda promise: promise
    backend.run(_runtime._WebSession("model"), {"x": np.array(3, np.float32), "y": np.ones((2, 3), np.float32)[:, ::2]})
    assert [(name, dims) for name, _, dims, _ in sent] == [("x", []), ("y", [2, 2])]
    assert sent[1][3] == np.ones((2, 2), np.float32).tobytes()
