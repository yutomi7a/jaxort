"""Experimental: run real JAX (the `jax` package) where jaxlib cannot be installed, such as Pyodide.

JAX itself is pure Python; what it lacks in the browser is jaxlib, which bundles XLA. `install()` puts a stand-in
for jaxlib in front of the import system, so that `import jax` loads the real JAX package on top of:

- jaxlib's own host-side C++ code (pytree, config, utils, weakref_lru_cache, pretty printer, canonicalize_value),
  compiled to WebAssembly as the `_jaxlib_wasm` module (see `jaxlib_wasm/` in the repository), and
- Python stand-ins for the parts of jaxlib that JAX needs while tracing (see `_jaxlib.py`).

Tracing works as in JAX (`jax.make_jaxpr`, `jax.grad`, `jax.vmap`, ...), because it is JAX's own code. Computations
are exported to ONNX with jax2onnx and run on jaxort's backend (onnxruntime, or onnxruntime-web in Pyodide); see
`_execute.py`. Only JAX 0.12.1 is supported, since JAX requires the exact jaxlib version it was released with.
"""
from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import Any

from . import _execute, _jaxlib, _stub

__all__ = ["JAXLIB_VERSION", "install"]

JAXLIB_VERSION = _jaxlib.JAXLIB_VERSION


def install(native: Any = None) -> ModuleType:
    """Make `import jax` load real JAX without jaxlib, and return the `jax` module.

    `native` is the module with jaxlib's compiled host code; by default `_jaxlib_wasm`, which must be importable
    (for example, its .so file on `sys.path`). Must be called before anything imports `jax` or `jaxlib`.
    """
    jaxlib = sys.modules.get("jaxlib")
    if isinstance(jaxlib, _stub.StubModule) and "jax" in sys.modules:
        return sys.modules["jax"]  # already installed
    if jaxlib is not None or "jax" in sys.modules:
        raise RuntimeError("jaxort.realjax.install() must run before `jax` or `jaxlib` is imported")
    if native is None:
        native = importlib.import_module("_jaxlib_wasm")
    missing = [name for name in _jaxlib.NATIVE_SUBMODULES if not hasattr(native, name)]
    if missing:
        raise ImportError(f"{native!r} lacks the submodules {missing}; rebuild it from jaxlib_wasm/")
    _stub.install(_jaxlib.replacements(native))
    import jax

    if jax.__version__ != JAXLIB_VERSION:
        raise ImportError(f"jaxort.realjax supports jax {JAXLIB_VERSION} only, but jax {jax.__version__} is installed")
    _execute.install()
    return jax
