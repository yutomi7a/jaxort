# In the browser (Pyodide / marimo WASM)

In Pyodide, jaxort runs its models on onnxruntime-web. The calls stay ordinary synchronous Python functions.

## Requirements

- A browser with **WebAssembly JSPI** (Chrome, Edge, ...), which `pyodide.ffi.run_sync` needs.
- A wheel of jaxort served where the page can fetch it: `uv build --wheel` writes it to `dist/`.

## Setup

<!-- not run -->
```python
import micropip
await micropip.install("jaxort-<version>-py3-none-any.whl")   # URL of the wheel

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
pass the URL of a directory that holds the files of `jaxort.ORT_FILES`, from the `dist/` directory of that release,
ending in `/`:

<!-- not run -->
```python
await jaxort.init_web("https://example.org/onnxruntime-web/dist/")
```

jaxort downloads three files: onnxruntime-web's module, Emscripten's module and the WebAssembly binary. It checks
each against the SHA-256 in `jaxort.ORT_FILES` before using it, from jsDelivr or from your own URL, and raises a
`RuntimeError` naming the file if one differs, so another release of onnxruntime-web is refused too. onnxruntime-web
then runs from the checked bytes and downloads nothing itself. The two modules are imported from `data:` URLs, so a
page with a Content Security Policy must allow `data:` in `script-src`.

It runs single-threaded on WebAssembly.

## jax-js and WebGPU (experimental)

[jax-js](https://github.com/ekzhang/jax-js) can compute the models instead of onnxruntime-web. Use `init_jax_js` in
place of `init_web`:

<!-- not run -->
```python
await jaxort.init_jax_js()                    # WebGPU for models on large grids, WebAssembly for the others
await jaxort.init_jax_js(device="wasm")       # or always one of them: "wasm" or "webgpu"
```

It downloads about 170 KB compressed, instead of 3.8 MB for onnxruntime-web. With `device="auto"`, a model whose
largest intermediate array has 100,000 elements or more runs on WebGPU if the browser has it: a run there costs a few
milliseconds however small the model is.

Models that jax-js cannot run, such as `lax` loops, factorizations and `jax.random`, run on onnxruntime-web, which
is downloaded when the first of them comes up. `jaxort.get_backend().runs` counts the runs on each, and `.fallbacks`
the reasons.

Results are less exact than on onnxruntime:

- On WebGPU, sums are computed in float32, not float64: a sum of 100,000 equal values was off by 1.5e-4 of its value.
  Functions such as `log` are the GPU's own, which are less accurate; `betaln(1e6, 1)`, a small difference of large terms,
  was off by 0.3%. Subnormal numbers become 0.
- A quotient may be off by one ulp, and the sign of 0 is not kept.

The files are checked against `JAX_JS_FILES` (in `jaxort._jax_js`) as those of onnxruntime-web are.

## Differences from plain Python

Results may differ slightly between onnxruntime (CPU) and onnxruntime-web, because some kernels differ. The
repository runs the same checks on both (`tests/web/`).
