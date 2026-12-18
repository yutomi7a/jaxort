# In the browser (Pyodide / marimo WASM)

In Pyodide, jaxort runs its models on onnxruntime-web. The calls stay ordinary synchronous Python functions.

## Requirements

- A browser with **WebAssembly JSPI** (Chrome, Edge, ...), which `pyodide.ffi.run_sync` needs.
- A wheel of jaxort served where the page can fetch it: `uv build --wheel` writes it to `dist/`.

## Setup

<!-- not run -->
```python
import micropip
await micropip.install("jaxort-0.4.0-py3-none-any.whl")   # URL of the wheel

import jaxort
await jaxort.init_web()    # load onnxruntime-web now (otherwise at the first computation)
jaxort.install()           # only needed for libraries that `import jax`
```

Libraries that declare a dependency on `jax`, such as [memo](https://github.com/kach/memo), need a mock `jax`
package to install. The mock is empty and only satisfies the dependency, so `jaxort.install()` is still required
before importing them:

<!-- not run -->
```python
micropip.add_mock_package("jax", "0.4.30")
await micropip.install("memo-lang==1.3.3")
import memo    # after jaxort.install()
```

memo reads the source of a model, so define models in a file or a notebook cell, not in a string passed to `exec`.

## Where onnxruntime-web comes from

By default it is downloaded from jsDelivr (`jaxort.ORT_URL`, release `jaxort.ORT_VERSION`). To serve it yourself,
pass the URL of its `dist/` directory, ending in `/`:

<!-- not run -->
```python
await jaxort.init_web("https://example.org/onnxruntime-web/dist/")
```

It runs single-threaded on WebAssembly.

## Differences from plain Python

Results may differ slightly between onnxruntime (CPU) and onnxruntime-web, because some kernels differ. The
repository runs the same checks on both (`tests/web/`).
