# jaxlib_wasm: jaxlib's host-side modules for Pyodide

JAX is pure Python, but it imports jaxlib, whose single native library bundles XLA (over 300 MB) and has no
WebAssembly build. Most of what JAX needs from jaxlib while *tracing* has nothing to do with XLA, though: pytrees,
configuration state, a few caches, the pretty printer and value canonicalization. This directory compiles exactly
those C++ sources of jaxlib 0.12.1, unchanged except where noted below, into one Pyodide extension module,
`_jaxlib_wasm`. `jaxort.realjax` uses it to run the real `jax` package in the browser.

This is an unofficial build, not affiliated with or endorsed by Google or the JAX authors.

| Submodule | jaxlib source | Name in JAX |
|---|---|---|
| `pytree` | `jaxlib/pytree.cc` | `jaxlib._jax.pytree` |
| `config` | `jaxlib/config.cc` | `jaxlib._jax.config` |
| `utils` | `jaxlib/utils.cc` | `jaxlib.utils` |
| `weakref_lru_cache` | `jaxlib/weakref_lru_cache*.cc` | `jaxlib.weakref_lru_cache` |
| `pretty_printer` | `jaxlib/_pretty_printer.cc` | `jaxlib._pretty_printer` |
| `canonicalize` | the canonicalize_value part of `jaxlib/py_values.cc` | `jaxlib._jax.canonicalize_value` and its setters |

The module is about 1.5 MB. It targets Pyodide 314.0.8 (Python 3.14, Emscripten 5.0.3); marimo's WebAssembly
notebooks use Pyodide 314 too.

## Building

Needs `uv`, `git`, `cmake`, `curl` and `unzip`, plus Node.js 22+ for the smoke test.

```sh
bash setup_toolchain.sh   # once: about 2 minutes and 2 GB, everything under toolchain/
bash build.sh             # about 20 seconds: _jaxlib_wasm.cpython-314-wasm32-emscripten.so
cd test && npm install && node smoke.mjs ../_jaxlib_wasm.cpython-314-wasm32-emscripten.so
```

`setup_toolchain.sh` installs:

1. `pyodide-build` 0.39.4 and `nanobind` 3.1.0 in a Python 3.14 virtual environment,
2. Pyodide's cross-build environment (the Python headers) and Emscripten with Pyodide's patches, through
   `pyodide xbuildenv install` / `install-emscripten`,
3. abseil-cpp, built with Pyodide's flags (`-fPIC -fwasm-exceptions -sSUPPORT_LONGJMP=wasm`),
4. the NumPy C headers of Pyodide's own NumPy wheel (wasm32 configuration).

Set `WORK=/some/dir` for both scripts to keep the toolchain elsewhere.

## Changes to the jaxlib sources

The sources come from the `jax-v0.12.1` tag of jax-ml/jax (`jaxlib/`) and from openxla/xla (`xla/python/nb_numpy.*`,
`xla/python/safe_static_init.h`, `xla/tsl/python/lib/core/numpy.*`). Changes:

| File | Change |
|---|---|
| `pytree.cc` | The two protobuf serialization functions and their bindings are removed |
| `utils.cc`, `weakref_lru_cache_module.cc`, `_pretty_printer.cc` | `NB_MODULE(name, m)` becomes a plain function that fills a submodule (one line each) |
| `canonicalize_value.cc` / `.h` (new) | Lines 94-111, 877-1038 and 1415-1477 of `py_values.cc` and the matching declarations of `py_values.h`, as they are. The includes are cut down to what this part uses (adding `nanobind/stl/string.h`, which `py_values.cc` got through other headers), and `InitCanonicalizeValueHandlers` does not register `PyArray`, which needs XLA |
| `module.cc` (new) | Puts the submodules together. The canonicalize bindings are copied from `jaxlib/jax.cc` and `jaxlib/jax_jit.cc` |
| Stand-in headers (new) | `jaxlib/pytree.pb.h` (a forward declaration), `xla/pjrt/exceptions.h` (`XlaRuntimeError` only), `tsl/profiler/lib/traceme.h` (a no-op `TraceMe`), `tsl/platform/platform.h` (empty) |

The jaxlib and XLA sources are under the Apache License 2.0 (`LICENSE` here).
