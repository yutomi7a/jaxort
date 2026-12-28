"""Runs ONNX models.

- Browser (Pyodide): runs on jax-js (`_jax_js.py`), which waits for JavaScript with Pyodide's `run_sync`
- Plain Python: runs on onnxruntime (the Python package), for development only (ADR 0002)

A model with the same bytes is loaded only once and reused: jax-js compiles it once for each set of input shapes, and
onnxruntime keeps one session (memo models call `jax.vmap` many times, which produces the same graph over and over).
"""
from __future__ import annotations

import collections
import hashlib
import sys
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import numpy as np

from . import _onnx

# Counters since import: models built, their total nodes and bytes, sessions created, and runs.
STATS = {"traces": 0, "nodes": 0, "bytes": 0, "sessions": 0, "runs": 0}


def check_sha256(url: str, data: bytes, expected: str, release: str) -> None:
    """Raise unless data, downloaded from url, has the SHA-256 expected."""
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for {url}: expected {expected}, got {actual}. jaxort loads only the files of {release}."
        )


async def download_checked(base_url: str, hashes: Mapping[str, str], release: str) -> dict[str, bytes]:
    """In Pyodide, download the files named in `hashes` from base_url and check each against its SHA-256."""
    from pyodide.http import pyfetch

    files = {}
    for name, sha256 in hashes.items():
        url = base_url + name
        response = await pyfetch(url)
        if not response.ok:
            raise RuntimeError(f"Downloading {url} failed: HTTP {response.status}")
        files[name] = await response.bytes()
        check_sha256(url, files[name], sha256, release)
    return files


# Models are identified by the hash of their bytes (used for caching, not for security).
def _key(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


class Backend(Protocol):
    """What set_backend accepts: `load` returns a handle (key) for a model, `run` runs it on named inputs."""

    def load(self, data: bytes) -> Any: ...

    def run(self, key: Any, feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]: ...


class _Model:
    """What a _SessionCache backend's `load` returns: the model's hash and bytes, not its session. The session lives in
    the backend's cache, which may evict it; the next run then loads the model again from these bytes."""

    __slots__ = ("data", "model_hash")

    def __init__(self, model_hash: str, data: bytes) -> None:
        self.model_hash, self.data = model_hash, data


class _SessionCache:
    """Model loading of the onnxruntime backend: at most MAX_SESSIONS live sessions, the least recently used evicted.

    Every session holds memory and an intra-op thread pool (5 threads on a 4-core Linux machine, about 3 on an 8-core
    Mac). Callers hold only a `_Model`, so
    sessions are bounded however many models stay in use: a jitted function keeps one model per shape it was traced
    for, and calling one on 200 shapes used to keep 200 sessions and 1000 threads alive (which also made creating
    another session 20 times slower). Re-creating an evicted session costs about 0.5 ms for a small model. Identical
    model bytes share one session, so code that traces the same model again on every call (eager vmap, loops outside
    jit) reuses it.
    """

    MAX_SESSIONS = 64

    def __init__(self) -> None:
        # model hash -> live session handle, least recently used first
        self.sessions: collections.OrderedDict[str, Any] = collections.OrderedDict()

    def _create(self, model_hash: str, data: bytes) -> Any:
        """Load the model and return a handle that keeps its session alive (implemented by each backend)."""
        raise NotImplementedError

    def _run(self, handle: Any, feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        """Run a live session (implemented by each backend)."""
        raise NotImplementedError

    def _session(self, model: _Model) -> Any:
        """The model's live session, created (and the least recently used one evicted) if it has none."""
        handle = self.sessions.get(model.model_hash)
        if handle is None:
            handle = self._create(model.model_hash, model.data)
            STATS["sessions"] += 1
            self.sessions[model.model_hash] = handle
            while len(self.sessions) > max(self.MAX_SESSIONS, 1):
                self.sessions.popitem(last=False)  # dropping the handle releases the session
        else:
            self.sessions.move_to_end(model.model_hash)
        return handle

    # The session is created now, so that an invalid model fails when it is traced, not at its first run.
    def load(self, data: bytes) -> _Model:
        model = _Model(_key(data), data)
        self._session(model)
        return model

    def run(self, key: _Model, feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        return self._run(self._session(key), feeds)


class PythonBackend(_SessionCache):
    """Runs on onnxruntime (the Python package). The handle is the InferenceSession itself."""

    name = "onnxruntime"

    def __init__(self) -> None:
        try:
            import onnxruntime
        except ImportError:
            raise ImportError(
                "jaxort computes in the browser (Pyodide) on jax-js. In plain Python, which is for its development and "
                "tests only, it needs onnxruntime: pip install onnxruntime"
            ) from None

        super().__init__()
        self.ort = onnxruntime
        # onnxruntime's global thread pool would also bound the threads, but once it exists every session
        # created with default options in the process fails, including the user's own.

    def _create(self, model_hash: str, data: bytes) -> Any:
        options = self.ort.SessionOptions()
        options.log_severity_level = 3
        # With its CPU memory arena, a session keeps the buffers of its largest run (about twice its output) for as
        # long as it lives, and a jitted function keeps one session per shape it was traced for. Without the arena,
        # buffers are freed after each run; run times stay within a few percent.
        options.enable_cpu_mem_arena = False
        return self.ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])

    def _run(self, handle: Any, feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        return handle.run(None, feeds)


# The backend in use; created on first use.
_backend: Backend | None = None


def in_pyodide() -> bool:
    return sys.platform == "emscripten" or "pyodide" in sys.modules


# Pick the backend that matches the environment: onnxruntime in Python, jax-js in Pyodide. Each is loaded at its
# first computation.
def get_backend() -> Backend:
    global _backend
    if _backend is None:
        if in_pyodide():
            from ._jax_js import JaxJsBackend  # _jax_js imports this module

            _backend = JaxJsBackend()
        else:
            _backend = PythonBackend()
    return _backend


def set_backend(backend: Backend) -> None:
    """Replace the ONNX backend (an object with `load(bytes) -> key` and `run(key, feeds) -> list`)."""
    global _backend
    _backend = backend


def build_and_load(nodes: Sequence[_onnx.Node], initializers: Sequence[tuple[str, np.ndarray]],
                   inputs: Sequence[_onnx.ValueInfo], outputs: Sequence[_onnx.ValueInfo]) -> Session:
    """Serialize the graph to an ONNX model, load it, and return its `Session`."""
    data = _onnx.model(nodes, initializers, inputs, outputs)
    STATS["traces"] += 1
    STATS["nodes"] += len(nodes)
    STATS["bytes"] += len(data)
    return Session(get_backend(), data)


# A loaded model together with the backend that runs it.
class Session:
    def __init__(self, backend: Backend, data: bytes) -> None:
        self.backend = backend
        self.data = data  # ONNX model bytes (kept so they can be exported, e.g. by `jaxort.export`)
        self.key = backend.load(data)

    def run(self, feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        STATS["runs"] += 1
        return self.backend.run(self.key, feeds)
