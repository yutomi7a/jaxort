"""Runs ONNX models on jax-js in Pyodide (`_jax_js.py`), which waits for JavaScript with Pyodide's `run_sync`.

A model with the same bytes is loaded only once and reused: jax-js compiles it once for each set of input shapes (memo
models call `jax.vmap` many times, which produces the same graph over and over). Plain Python has no backend: jaxort
needs onnxruntime nowhere (ADR 0002, 2027-01-01), and its first computation there raises, unless `set_backend` has
installed a backend. Models are loaded at their first run, so exporting one (`export_onnx`) works there too.
"""
from __future__ import annotations

import hashlib
import sys
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import numpy as np

from . import _onnx

# Counters since import: models built, their total nodes and bytes, programs compiled by jax-js ("sessions"), and
# runs.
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


# The backend in use; created on first use.
_backend: Backend | None = None


def in_pyodide() -> bool:
    return sys.platform == "emscripten" or "pyodide" in sys.modules


# jax-js in Pyodide, loaded at its first computation. Plain Python has none (ADR 0002, 2027-01-01).
def get_backend() -> Backend:
    global _backend
    if _backend is None:
        if not in_pyodide():
            raise RuntimeError(
                "jaxort computes only in Pyodide, on jax-js: plain Python has no backend (ADR 0002). "
                "jaxort.set_backend() installs one of your own."
            )
        from ._jax_js import JaxJsBackend  # _jax_js imports this module

        _backend = JaxJsBackend()
    return _backend


def set_backend(backend: Backend) -> None:
    """Replace the ONNX backend (an object with `load(bytes) -> key` and `run(key, feeds) -> list`)."""
    global _backend
    _backend = backend


def build_session(nodes: Sequence[_onnx.Node], initializers: Sequence[tuple[str, np.ndarray]],
                  inputs: Sequence[_onnx.ValueInfo], outputs: Sequence[_onnx.ValueInfo]) -> Session:
    """Serialize the graph to an ONNX model and return its `Session`, which loads it on the backend at its first run."""
    data = _onnx.model(nodes, initializers, inputs, outputs)
    STATS["traces"] += 1
    STATS["nodes"] += len(nodes)
    STATS["bytes"] += len(data)
    return Session(data)


# A model, loaded on the backend at its first run: exporting its bytes (`export_onnx`) needs no backend, so it works
# in plain Python too.
class Session:
    def __init__(self, data: bytes) -> None:
        self.data = data  # ONNX model bytes
        self.backend: Backend | None = None
        self.key: Any = None

    def run(self, feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        if self.backend is None:
            backend = get_backend()
            self.key = backend.load(self.data)
            self.backend = backend
        STATS["runs"] += 1
        return self.backend.run(self.key, feeds)
