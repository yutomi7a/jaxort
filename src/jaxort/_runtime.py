"""Runs ONNX models.

- Browser (Pyodide): runs on onnxruntime-web in JavaScript and waits for the result with Pyodide's `run_sync`
- Plain Python: runs on onnxruntime (the Python package)

A model with the same bytes is loaded only once and its session is reused (memo models call `jax.vmap` many times,
which produces the same graph over and over).
"""
import hashlib
import sys

import numpy as np

from . import _onnx

ORT_VERSION = "1.23.2"
ORT_URL = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/"

STATS = {"traces": 0, "nodes": 0, "bytes": 0, "sessions": 0, "runs": 0}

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


_JS_HELPERS = """
(() => {
  const g = globalThis.__jaxort = globalThis.__jaxort || { sessions: {} };
  g.init = async (ortUrl) => {
    if (!g.ort) {
      g.ort = await import(ortUrl + 'ort.wasm.min.mjs');
      g.ort.env.wasm.numThreads = 1;
      g.ort.env.wasm.wasmPaths = ortUrl;
      g.ort.env.logLevel = 'error';
    }
    return true;
  };
  const TYPED = {
    float32: Float32Array, int32: Int32Array, uint32: Uint32Array, int64: BigInt64Array, bool: Uint8Array,
    uint8: Uint8Array, int8: Int8Array, float64: Float64Array,
  };
  g.has = (key) => key in g.sessions;
  g.load = async (key, bytes) => {
    if (!g.sessions[key]) {
      g.sessions[key] = await g.ort.InferenceSession.create(bytes.slice(), { logSeverityLevel: 3 });
    }
    return true;
  };
  // feeds: [[name, type, dims, bytes(Uint8Array)]]. Result: [[type, dims, bytes]] (in output order)
  g.run = async (key, feeds) => {
    const sess = g.sessions[key];
    const f = {};
    for (const [name, type, dims, bytes] of feeds) {
      const buf = bytes.slice().buffer;  // copy into a fresh, aligned buffer for the typed array
      f[name] = new g.ort.Tensor(type, new TYPED[type](buf), dims);
    }
    const out = await sess.run(f);
    return sess.outputNames.map((n) => {
      const t = out[n];
      const d = t.data;
      return [t.type, Array.from(t.dims), new Uint8Array(d.buffer, d.byteOffset, d.byteLength)];
    });
  };
  return g;
})()
"""


def _key(data):
    return hashlib.sha1(data).hexdigest()


class PythonBackend:
    """Runs on onnxruntime (the Python package)."""

    name = "onnxruntime"

    def __init__(self):
        import onnxruntime

        self.ort = onnxruntime
        self.sessions = {}

    def load(self, data):
        key = _key(data)
        if key not in self.sessions:
            so = self.ort.SessionOptions()
            so.log_severity_level = 3
            self.sessions[key] = self.ort.InferenceSession(data, so, providers=["CPUExecutionProvider"])
            STATS["sessions"] += 1
        return key

    def run(self, key, feeds):
        return self.sessions[key].run(None, feeds)


class WebBackend:
    """Browser: runs on onnxruntime-web and waits for the result with Pyodide's run_sync."""

    name = "onnxruntime-web"

    def __init__(self, ort_url=ORT_URL):
        from pyodide.code import run_js

        self.g = run_js(_JS_HELPERS)
        self.ort_url = ort_url
        self.ready = False

    async def init(self):
        await self.g.init(self.ort_url)
        self.ready = True

    def _sync(self, promise):
        from pyodide.ffi import run_sync

        return run_sync(promise)

    def load(self, data):
        from pyodide.ffi import to_js

        if not self.ready:
            self._sync(self.g.init(self.ort_url))
            self.ready = True
        key = _key(data)
        if not self.g.has(key):
            self._sync(self.g.load(key, to_js(data)))
            STATS["sessions"] += 1
        return key

    def run(self, key, feeds):
        from pyodide.ffi import to_js

        js_feeds = []
        for name, arr in feeds.items():
            arr = np.ascontiguousarray(arr)
            js_feeds.append(to_js([name, _ORT_TYPE[arr.dtype], list(arr.shape), arr.tobytes()]))
        out = self._sync(self.g.run(key, to_js(js_feeds)))
        results = []
        for item in out:
            typ, dims, data = item[0], list(item[1]), item[2].to_bytes()
            dt = _FROM_ORT[typ]
            results.append(np.frombuffer(data, dtype=dt).reshape(dims).copy())
        return results


_backend = None


def in_pyodide():
    return sys.platform == "emscripten" or "pyodide" in sys.modules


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
    """Serialize the graph to an ONNX model, load it, and return the session key."""
    data = _onnx.model(nodes, initializers, inputs, outputs)
    STATS["traces"] += 1
    STATS["nodes"] += len(nodes)
    STATS["bytes"] += len(data)
    return Session(get_backend(), data)


class Session:
    def __init__(self, backend, data):
        self.backend = backend
        self.data = data  # ONNX model bytes (kept so they can be exported, e.g. by `jaxort.export`)
        self.key = backend.load(data)

    def run(self, feeds):
        STATS["runs"] += 1
        return self.backend.run(self.key, feeds)
