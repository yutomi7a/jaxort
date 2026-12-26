"""Runs ONNX models.

- Browser (Pyodide): runs on onnxruntime-web in JavaScript and waits for the result with Pyodide's `run_sync`
- Plain Python: runs on onnxruntime (the Python package)

A model with the same bytes is loaded only once and its session is reused (memo models call `jax.vmap` many times,
which produces the same graph over and over).
"""
from __future__ import annotations

import base64
import collections
import hashlib
import json
import sys
import weakref
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import numpy as np

from . import _onnx

# onnxruntime-web release that the browser downloads from the CDN.
ORT_VERSION = "1.23.2"
ORT_URL = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/"
# The files of that release that jaxort loads, and their SHA-256: onnxruntime-web's module, Emscripten's module and
# the WebAssembly binary. Each is downloaded once, from ORT_URL or the URL given to init_web, and checked before it
# is used; onnxruntime-web gets the checked bytes and downloads nothing itself.
ORT_FILES = {
    "ort.wasm.min.mjs": "69751720f611e37d1ce2fa3c6ebaa80f949014752636c5f8887a63d40feadcc7",
    "ort-wasm-simd-threaded.mjs": "90a557d15c02bac4504d95b67f431d8594635ed2a0a62a7f2cd83d090ff91d3e",
    "ort-wasm-simd-threaded.wasm": "45eaee27761ad883742a8d4b8fce1538d60ce43b51adf1726fafccc59b8c1a15",
}

# Counters since import: models built, their total nodes and bytes, sessions created, and runs.
STATS = {"traces": 0, "nodes": 0, "bytes": 0, "sessions": 0, "runs": 0}

# NumPy dtype <-> onnxruntime-web tensor type name.
_ORT_TYPE = {
    np.dtype("float32"): "float32",
    np.dtype("int32"): "int32",
    np.dtype("uint32"): "uint32",
    np.dtype("int64"): "int64",
    np.dtype("bool"): "bool",
    np.dtype("uint8"): "uint8",
    np.dtype("int8"): "int8",
    np.dtype("float64"): "float64",
}
_FROM_ORT = {v: k for k, v in _ORT_TYPE.items()}


# JavaScript installed once as globalThis.__jaxort. It
# - init: imports onnxruntime-web (single-threaded WASM) from the checked files (see WebBackend.init)
# - load / release: create and free one InferenceSession per model hash (Python decides when; see WebBackend)
# - run: converts [name, type, dims, bytes] feeds to tensors and returns the outputs as bytes
_JS_HELPERS = """
(() => {
  const helpers = globalThis.__jaxort = globalThis.__jaxort || { sessions: {} };
  // ortModule, emscriptenModule: data: URLs of the two modules. wasmBinary: a Uint8Array.
  helpers.init = async (ortModule, emscriptenModule, wasmBinary) => {
    if (!helpers.ort) {
      const ort = await import(ortModule);
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths = { mjs: emscriptenModule };
      ort.env.wasm.wasmBinary = wasmBinary;
      ort.env.logLevel = 'error';
      helpers.ort = ort;
    }
    return true;
  };
  const TYPED = {
    float32: Float32Array, int32: Int32Array, uint32: Uint32Array, int64: BigInt64Array, bool: Uint8Array,
    uint8: Uint8Array, int8: Int8Array, float64: Float64Array,
  };
  helpers.load = async (key, bytes) => {
    if (!helpers.sessions[key]) {
      helpers.sessions[key] = await helpers.ort.InferenceSession.create(bytes.slice(), { logSeverityLevel: 3 });
    }
    return true;
  };
  // Forget the session at once and free its WebAssembly memory in the background.
  helpers.release = (key) => {
    const session = helpers.sessions[key];
    delete helpers.sessions[key];
    if (session) session.release().catch(() => {});
  };
  // feeds: [[name, type, dims, bytes(Uint8Array)]]. Result: [[type, dims, bytes]] (in output order)
  helpers.run = async (key, feeds) => {
    const session = helpers.sessions[key];
    const inputTensors = {};
    for (const [name, type, dims, bytes] of feeds) {
      const buffer = bytes.slice().buffer;  // copy into a fresh, aligned buffer for the typed array
      inputTensors[name] = new helpers.ort.Tensor(type, new TYPED[type](buffer), dims);
    }
    const outputs = await session.run(inputTensors);
    return session.outputNames.map((outputName) => {
      const tensor = outputs[outputName];
      const data = tensor.data;
      return [tensor.type, Array.from(tensor.dims), new Uint8Array(data.buffer, data.byteOffset, data.byteLength)];
    });
  };
  return helpers;
})()
"""


def check_sha256(url: str, data: bytes, expected: str, release: str = f"onnxruntime-web {ORT_VERSION}") -> None:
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
    """Model loading shared by the backends: at most MAX_SESSIONS live sessions, the least recently used evicted.

    Every session holds memory, and on onnxruntime also an intra-op thread pool (5 threads on a 4-core Linux machine,
    about 3 on an 8-core Mac); onnxruntime-web keeps its model in WebAssembly memory. Callers hold only a `_Model`, so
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
        import onnxruntime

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


class _WebSession:
    """Handle of a session that lives in JavaScript; the session is released when the handle is collected."""

    __slots__ = ("model_hash", "__weakref__")

    def __init__(self, model_hash: str) -> None:
        self.model_hash = model_hash


class WebBackend(_SessionCache):
    """Browser: runs on onnxruntime-web and waits for the result with Pyodide's run_sync."""

    name = "onnxruntime-web"

    def __init__(self, ort_url: str = ORT_URL) -> None:
        from pyodide.code import run_js

        super().__init__()
        self.helpers = run_js(_JS_HELPERS)
        self.ort_url = ort_url
        self.ready = False

    # Load onnxruntime-web ahead of time (used by jaxort.init_web). Each file is downloaded and checked here, and
    # onnxruntime-web runs from the checked bytes. The modules are imported from data: URLs, and in them
    # import.meta.url is replaced by the URL each was downloaded from: both work out the binary's URL from it
    # (even when given the binary), which fails for a data: URL. The replacement is applied to checked bytes, so the
    # code that runs is the code checked.
    async def init(self) -> None:
        if self.ready:
            return
        from pyodide.ffi import to_js

        files = await download_checked(self.ort_url, ORT_FILES, f"onnxruntime-web {ORT_VERSION}")

        def module_url(name: str) -> str:
            source = files[name].decode().replace("import.meta.url", json.dumps(self.ort_url + name))
            return "data:text/javascript;base64," + base64.b64encode(source.encode()).decode()

        await self.helpers.init(module_url("ort.wasm.min.mjs"), module_url("ort-wasm-simd-threaded.mjs"),
                                to_js(files["ort-wasm-simd-threaded.wasm"]))
        self.ready = True

    # Block until a JavaScript promise resolves (requires JSPI).
    def _sync(self, promise: Any) -> Any:
        from pyodide.ffi import run_sync

        return run_sync(promise)

    def _create(self, model_hash: str, data: bytes) -> _WebSession:
        from pyodide.ffi import to_js

        if not self.ready:
            self._sync(self.init())
        self._sync(self.helpers.load(model_hash, to_js(data)))
        handle = _WebSession(model_hash)
        weakref.finalize(handle, self.helpers.release, model_hash)
        return handle

    def _run(self, handle: _WebSession, feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        from pyodide.ffi import to_js

        # Arrays cross the Python / JavaScript boundary as raw bytes plus dtype and shape.
        js_feeds = []
        for name, array in feeds.items():
            array = np.asarray(array, order="C")  # ascontiguousarray would turn a 0-d array into a 1-d one
            js_feeds.append(to_js([name, _ORT_TYPE[array.dtype], list(array.shape), array.tobytes()]))
        outputs = self._sync(self.helpers.run(handle.model_hash, to_js(js_feeds)))
        results = []
        # .copy() because frombuffer gives a read-only view.
        for item in outputs:
            type_name, dims, data = item[0], list(item[1]), item[2].to_bytes()
            dtype = _FROM_ORT[type_name]
            results.append(np.frombuffer(data, dtype=dtype).reshape(dims).copy())
        return results


# The backend in use; created on first use.
_backend: Backend | None = None


def in_pyodide() -> bool:
    return sys.platform == "emscripten" or "pyodide" in sys.modules


# Pick the backend that matches the environment: onnxruntime in Python, jax-js in Pyodide (which runs on
# onnxruntime-web what it cannot run itself). Each is loaded at its first computation.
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
