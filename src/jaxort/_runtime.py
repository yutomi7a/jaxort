"""Runs ONNX models.

- Browser (Pyodide): runs on onnxruntime-web in JavaScript and waits for the result with Pyodide's `run_sync`
- Plain Python: runs on onnxruntime (the Python package)

A model with the same bytes is loaded only once and its session is reused (memo models call `jax.vmap` many times,
which produces the same graph over and over).
"""
import collections
import hashlib
import sys
import weakref

import numpy as np

from . import _onnx

# onnxruntime-web release that the browser downloads from the CDN.
ORT_VERSION = "1.23.2"
ORT_URL = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/"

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
# - init: imports onnxruntime-web (single-threaded WASM)
# - has / load: caches one InferenceSession per model hash
# - run: converts [name, type, dims, bytes] feeds to tensors and returns the outputs as bytes
_JS_HELPERS = """
(() => {
  const helpers = globalThis.__jaxort = globalThis.__jaxort || { sessions: {} };
  helpers.init = async (ortUrl) => {
    if (!helpers.ort) {
      helpers.ort = await import(ortUrl + 'ort.wasm.min.mjs');
      helpers.ort.env.wasm.numThreads = 1;
      helpers.ort.env.wasm.wasmPaths = ortUrl;
      helpers.ort.env.logLevel = 'error';
    }
    return true;
  };
  const TYPED = {
    float32: Float32Array, int32: Int32Array, uint32: Uint32Array, int64: BigInt64Array, bool: Uint8Array,
    uint8: Uint8Array, int8: Int8Array, float64: Float64Array,
  };
  helpers.has = (key) => key in helpers.sessions;
  helpers.load = async (key, bytes) => {
    if (!helpers.sessions[key]) {
      helpers.sessions[key] = await helpers.ort.InferenceSession.create(bytes.slice(), { logSeverityLevel: 3 });
    }
    return true;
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


# Models are identified by the hash of their bytes (used for caching, not for security).
def _key(data):
    return hashlib.sha1(data).hexdigest()


class PythonBackend:
    """Runs on onnxruntime (the Python package)."""

    name = "onnxruntime"

    def __init__(self):
        import onnxruntime

        self.ort = onnxruntime
        # Each session owns an intra-op thread pool (about 3 threads on an 8-core Mac), so keeping every session
        # alive ran into the OS thread limit (4096 per process on macOS) after ~1360 models. Sessions are now held
        # by whoever uses them: the key returned by load is the session itself, kept by the jit cache entry.
        # `sessions` (model hash -> session, weak) lets identical models share a live session, and `recent` keeps
        # the last RECENT_SESSIONS loaded strongly, so code that re-traces the same model on every call (eager
        # vmap, loops outside jit) reuses the session instead of creating a new one each time.
        # onnxruntime's global thread pool would also bound the threads, but once it exists every session
        # created with default options in the process fails, including the user's own.
        self.sessions = weakref.WeakValueDictionary()
        self.recent = collections.OrderedDict()

    RECENT_SESSIONS = 256

    # Create the session only if no live session has these bytes.
    def load(self, data):
        key = _key(data)
        session = self.sessions.get(key)
        if session is None:
            options = self.ort.SessionOptions()
            options.log_severity_level = 3
            session = self.ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
            self.sessions[key] = session
            STATS["sessions"] += 1
        self.recent[key] = session
        self.recent.move_to_end(key)
        while len(self.recent) > self.RECENT_SESSIONS:
            self.recent.popitem(last=False)
        return session

    def run(self, key, feeds):
        return key.run(None, feeds)


class WebBackend:
    """Browser: runs on onnxruntime-web and waits for the result with Pyodide's run_sync."""

    name = "onnxruntime-web"

    def __init__(self, ort_url=ORT_URL):
        from pyodide.code import run_js

        self.helpers = run_js(_JS_HELPERS)
        self.ort_url = ort_url
        self.ready = False

    # Load onnxruntime-web ahead of time (used by jaxort.init_web).
    async def init(self):
        await self.helpers.init(self.ort_url)
        self.ready = True

    # Block until a JavaScript promise resolves (requires JSPI).
    def _sync(self, promise):
        from pyodide.ffi import run_sync

        return run_sync(promise)

    def load(self, data):
        from pyodide.ffi import to_js

        if not self.ready:
            self._sync(self.helpers.init(self.ort_url))
            self.ready = True
        key = _key(data)
        if not self.helpers.has(key):
            self._sync(self.helpers.load(key, to_js(data)))
            STATS["sessions"] += 1
        return key

    def run(self, key, feeds):
        from pyodide.ffi import to_js

        # Arrays cross the Python / JavaScript boundary as raw bytes plus dtype and shape.
        js_feeds = []
        for name, array in feeds.items():
            array = np.ascontiguousarray(array)
            js_feeds.append(to_js([name, _ORT_TYPE[array.dtype], list(array.shape), array.tobytes()]))
        outputs = self._sync(self.helpers.run(key, to_js(js_feeds)))
        results = []
        # .copy() because frombuffer gives a read-only view.
        for item in outputs:
            type_name, dims, data = item[0], list(item[1]), item[2].to_bytes()
            dtype = _FROM_ORT[type_name]
            results.append(np.frombuffer(data, dtype=dtype).reshape(dims).copy())
        return results


# The backend in use; created on first use.
_backend = None


def in_pyodide():
    return sys.platform == "emscripten" or "pyodide" in sys.modules


# Pick the backend that matches the environment.
def get_backend():
    global _backend
    if _backend is None:
        _backend = WebBackend() if in_pyodide() else PythonBackend()
    return _backend


def set_backend(backend):
    """Replace the ONNX backend (an object with `load(bytes) -> key` and `run(key, feeds) -> list`)."""
    global _backend
    _backend = backend


def build_and_load(nodes, initializers, inputs, outputs):
    """Serialize the graph to an ONNX model, load it, and return its `Session`."""
    data = _onnx.model(nodes, initializers, inputs, outputs)
    STATS["traces"] += 1
    STATS["nodes"] += len(nodes)
    STATS["bytes"] += len(data)
    return Session(get_backend(), data)


# A loaded model together with the backend that runs it.
class Session:
    def __init__(self, backend, data):
        self.backend = backend
        self.data = data  # ONNX model bytes (kept so they can be exported, e.g. by `jaxort.export`)
        self.key = backend.load(data)

    def run(self, feeds):
        STATS["runs"] += 1
        return self.backend.run(self.key, feeds)
