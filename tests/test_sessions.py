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
    monkeypatch.setattr(backend, "MAX_SESSIONS", 8, raising=False)
    # Start from an empty cache, so that sessions left by earlier tests are freed now and not while a test counts
    # threads (restored afterwards).
    monkeypatch.setattr(backend, "sessions", collections.OrderedDict(), raising=False)
    gc.collect()
    return backend


def _threads_per_session():
    """Threads one onnxruntime session starts on this machine (skips the test if it starts none)."""
    held_before = _thread_count()
    held = [jaxort.jit(lambda value, index=index: value * index - 7) for index in range(4)]
    for func in held:
        func(np.float32(2.0))
    threads_per_session = (_thread_count() - held_before) / len(held)
    if threads_per_session < 1:
        pytest.skip("onnxruntime sessions start no threads on this machine")
    return threads_per_session


# Every distinct model used to keep its session for the life of the process. Each session owns a thread pool
# (cores - 1 threads, e.g. 3 on a 4-core Linux runner), so ~1360 models hit macOS's limit of 4096 threads per
# process and further sessions failed in pthread_create. The bound below is relative to the threads one
# session costs on the machine running the test.
def test_dropped_models_release_threads(backend):
    threads_per_session = _threads_per_session()
    gc.collect()
    threads_before = _thread_count()
    for index in range(300):
        assert jaxort.jit(lambda value, index=index: value * index + 1)(np.float32(2.0)) == 2 * index + 1
    gc.collect()
    assert len(backend.sessions) <= backend.MAX_SESSIONS
    # 300 retained sessions would add 300 * threads_per_session; at most MAX_SESSIONS (plus a few) may stay.
    assert _thread_count() - threads_before <= (backend.MAX_SESSIONS + 4) * threads_per_session


# A jitted function keeps one model per shape it was traced for, and used to keep each one's session (and thread
# pool) for as long as the function lived: one function called on 200 shapes held 200 sessions and 1000 threads here.
# The sessions are now bounded by MAX_SESSIONS however many models stay in use, and every shape still computes.
def test_one_function_on_many_shapes_keeps_few_sessions(backend):
    threads_per_session = _threads_per_session()
    gc.collect()
    threads_before = _thread_count()
    function = jaxort.jit(lambda value: value * 2.0 + 1.0)
    for size in range(1, 101):
        np.testing.assert_array_equal(function(np.arange(size, dtype=np.float32)), np.arange(size) * 2.0 + 1.0)
    gc.collect()
    assert len(backend.sessions) <= backend.MAX_SESSIONS
    assert _thread_count() - threads_before <= (backend.MAX_SESSIONS + 4) * threads_per_session
    np.testing.assert_array_equal(function(np.ones(1, np.float32)), [3.0])  # an evicted shape loads its session again


# A held function whose session was evicted loads its model again on the next call, and an identical model traced
# afterwards shares that session.
def test_evicted_session_is_loaded_again(backend):
    held = jaxort.jit(lambda value: value * 7.5 - 1)
    assert held(np.float32(2.0)) == 14.0
    for index in range(50):
        jaxort.jit(lambda value, index=index: value * index + 2)(np.float32(1.0))
    gc.collect()
    sessions_before = jaxort.STATS["sessions"]
    assert held(np.float32(4.0)) == 29.0
    assert jaxort.STATS["sessions"] == sessions_before + 1
    assert jaxort.jit(lambda value: value * 7.5 - 1)(np.float32(0.0)) == -1.0  # same model bytes as `held`
    assert jaxort.STATS["sessions"] == sessions_before + 1


# Re-tracing the same model on every call (eager vmap) reuses the recent session instead of creating one per call.
def test_retraced_model_reuses_session(backend):
    sessions_before = jaxort.STATS["sessions"]
    for _ in range(5):
        jaxort.vmap(lambda value: value * 3 + 0.25)(np.array([1.0, 2.0], np.float32))
        gc.collect()
    assert jaxort.STATS["sessions"] - sessions_before <= 1


# A jitted function keeps one session per shape it was traced for. Each session used to keep onnxruntime's CPU memory
# arena, the buffers of its largest run: calling one function on 100 shapes of (rows, 4096) float32 (80 MB of inputs
# in all) grew the process by 206 MB, 2.6 times the inputs. Calls with ever new shapes, as in JAX's own test suite,
# filled the memory that way. Without the arena the growth is 36 MB. The measurement runs in a new process: after
# other tests, freed memory that the allocator keeps would count as growth too.
_MEASURE_GROWTH = """
import gc
import numpy as np
import jaxort

def resident_bytes():
    with open("/proc/self/status") as status:
        return int(next(line for line in status if line.startswith("VmRSS")).split()[1]) * 1024

function = jaxort.jit(lambda value: jaxort.numpy.sin(value * 2.0))
function(np.ones((1, 4096), np.float32))
gc.collect()
resident_before, input_bytes = resident_bytes(), 0
for rows in range(2, 102):
    value = np.full((rows, 4096), 0.25, np.float32)
    np.testing.assert_allclose(function(value), np.sin(value * 2.0), rtol=1e-6)
    input_bytes += value.nbytes
gc.collect()
print((resident_bytes() - resident_before) / input_bytes)
"""


def test_live_sessions_do_not_keep_their_buffers():
    if not sys.platform.startswith("linux"):
        pytest.skip("reads the resident set size from /proc")
    process = subprocess.run([sys.executable, "-c", _MEASURE_GROWTH], capture_output=True, text=True, check=False)
    assert process.returncode == 0, process.stderr[-2000:]
    growth_per_input_byte = float(process.stdout.split()[-1])
    assert growth_per_input_byte < 1.0
