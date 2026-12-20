# jaxort

**jaxort** (JAX on ONNX Runtime) is a stand-in for `jax` / `jax.numpy` that needs neither JAX nor XLA. It lets code
written for JAX run where JAX cannot be installed, above all Python in the browser (Pyodide, marimo's WASM notebooks).

A function decorated with `jax.jit` is traced once, its computation is recorded as an [ONNX](https://onnx.ai/) graph,
and the graph runs on onnxruntime, or [onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web) in the browser.
The original goal is to run probabilistic models written in [memo](https://github.com/kach/memo) (memo-lang) in the
browser **without changing their source**. memo is pure Python and compiles models into `@jax.jit` functions, so
swapping `jax` for jaxort lets real memo run as is.

```python
import jaxort
jaxort.install()          # from now on, `import jax` loads jaxort (jaxort.uninstall() undoes it)

import jax
import jax.numpy as np
from memo import memo     # real memo-lang (pip install memo-lang --no-deps)

@memo
def L0[u: U, o: O]():
    ...
L0()                      # recorded as ONNX and computed with onnxruntime
```

Without `install()`, write `import jaxort as jax` and `import jaxort.numpy as jnp`.

## Documentation

The manuals are in [`docs/`](docs/index.md): a [user guide](docs/user_guide/getting_started.md) that follows JAX's own
documentation, the [differences from JAX](docs/user_guide/differences_from_jax.md), an
[API reference](docs/reference/api.md) with the [coverage of JAX's API](docs/reference/coverage.md), and a
[developer guide](docs/developer_guide/architecture.md). `uv run --group docs zensical serve` builds them as a site.

## Installation

From a checkout of this repository:

```sh
pip install ".[local]"          # plain Python: jaxort + onnxruntime
uv build --wheel                # dist/jaxort-0.5.0-py3-none-any.whl, for Pyodide / marimo
```

The only hard dependency is NumPy. In plain Python the `local` extra adds onnxruntime. In the browser, onnxruntime-web
is loaded from a CDN instead (see [Using it in the browser](#using-it-in-the-browser-pyodide--marimo-wasm)).

## How it works

- **Tracing**: a `jit` function is traced once per combination of argument types. Computations on argument-dependent
  values are recorded as ONNX nodes. Values that do not depend on the arguments (memo's domains and constant tables)
  are computed eagerly with NumPy.
- **Batch axis**: every recorded value has a leading batch axis B. A single call uses B=1, and `jax.vmap` folds the
  mapped axis into B, so N points are computed in one run.
- **ONNX serialization**: Pyodide has no `onnx` package, so jaxort writes the protobuf itself (`_onnx.py`, IR version 9,
  opset 18). The `onnx` package is only used in tests.
- **Execution** (`_runtime.py`): onnxruntime in plain Python. In Pyodide, onnxruntime-web runs in JavaScript and is
  awaited with `pyodide.ffi.run_sync`, so calls stay ordinary synchronous functions.
- **Sessions**: identical model bytes share one onnxruntime session. A session lives as long as a jitted function uses
  it, and the 256 most recently loaded sessions are also kept, so code that re-traces the same model on every call
  (eager `vmap`, loops outside `jit`) does not rebuild it. Unused sessions are released rather than kept for the life
  of the process: on onnxruntime each one owns a thread pool, and on onnxruntime-web its model stays in WebAssembly
  memory until released.

## What is supported

```python
import jaxort as jax
import jaxort.numpy as jnp

key = jax.random.PRNGKey(0)
k1, k2 = jax.random.split(key)
x = jax.random.normal(k1, (1000,))             # close to real JAX (see below)

def U(q):                                      # potential (-log p)
    return 0.5 * jnp.sum(q ** 2)

def leapfrog(q, p):
    def step(i, s):
        q, p = s
        p = p - 0.05 * jax.grad(U)(q)          # grad works inside loops
        q = q + 0.1 * p
        return q, p - 0.05 * jax.grad(U)(q)
    return jax.lax.fori_loop(0, 10, step, (q, p))   # one ONNX Loop
```

- **Transformations**: `jit` (pytree arguments and results, `static_argnums`; array arguments are model inputs, so new
  values do not re-trace), `vmap` (`in_axes` of 0 or None), `eval_shape`.
- **`jax.grad`**: reverse-mode differentiation that walks the recorded graph backwards. `value_and_grad`, `argnums`,
  `has_aux`, pytree arguments, second derivatives (`hessian`, `grad(grad(f))`), `jacrev` (`jacobian` and `jacfwd` are
  the same function) and `vmap(grad(f))`. Differentiation through `scan` and fixed-count `fori_loop` works: the
  per-iteration values are recomputed and gradients flow through a reverse loop.
- **`jax.random`**: JAX's threefry2x32 (the `jax_threefry_partitionable=True` layout) computed with uint32 operations.
  `PRNGKey` / `key`, `key_data`, `wrap_key_data`, `split`, `fold_in`, `bits`, `uniform`, `randint`, `bernoulli`,
  `categorical`, `choice` (including weighted `replace=False` for `axis=0`), `permutation`, `shuffle`, `rademacher`,
  `normal`, `truncated_normal`, `exponential`, `gumbel`, `laplace`, `logistic`, `cauchy`, `multivariate_normal`,
  `gamma`, `loggamma`, `beta`, `dirichlet` and `poisson`. A key is a uint32 array of shape `(2,)`; `jax.random.key`
  returns the same thing. Every sampler reproduces JAX's draws for the same key, up to the rounding described
  [below](#numerical-agreement-with-jax). `gamma`, `loggamma`, `beta` and `dirichlet` can be differentiated once with
  respect to their shape parameters.
- **`jax.lax`**: `scan`, `fori_loop`, `while_loop` and `map` become ONNX Loop (outside `jit` the loop is still one
  model). `cond`, `switch` and `select` with a traced predicate compute every branch and select, like vmapped JAX; with
  a concrete predicate only one branch runs. Also `stop_gradient`, `integer_pow`, `rsqrt`, `clamp`, `iota`,
  `reduce_sum` / `reduce_max` / `reduce_min` and elementwise ops (`lax.add`, `lax.exp`, ...).
- **Linear algebra**: `jnp.linalg` (`cholesky`, `solve`, `inv`, `slogdet`, `det`, `norm`) and `jax.scipy.linalg`
  (`cholesky`, `cho_factor`, `cho_solve`, `solve_triangular`, `solve`, `inv`, `det`), on traced values and with
  gradients and hessians. ONNX has no factorization ops, so Cholesky, triangular solves and LU (with partial pivoting)
  are ONNX Loops with one iteration per row; their gradients use explicit rules, not the loops. Leading batch axes and
  `vmap` work. As in JAX, a matrix that is not positive definite gives NaN from `cholesky`.
- **`jax.scipy.stats`**: `norm`, `binom`, `bernoulli`, `poisson`, `gamma`, `beta`, `expon`, `uniform`, `t`,
  `dirichlet` and `multivariate_normal` (log densities and densities; some also cdf / sf / ppf).
- **Other modules**: `jax.numpy` (most elementwise, reduction, indexing and shape functions), `jax.nn` (`relu`,
  `sigmoid`, `softplus`, `log_sigmoid`, `softmax`, `log_softmax`, `logsumexp`, `one_hot`), `jax.scipy.special` (`betaln`, `erf`, `expit`,
  `factorial`, `gammaln`, `logsumexp`, `xlogy`, `xlog1py`), `jax.tree_util` / `jax.tree`, `jax.typing`.
- **Dtypes**: float32, int32, int64, uint32 and bool, as in JAX with x64 disabled.

## Numerical agreement with JAX

The tests compare against real JAX, bit for bit where possible.

- **Bit for bit**: `split`, `bits`, `randint`, `categorical`, `choice` (also weighted without replacement), `permutation`,
  `poisson` (rates up to about 100; above that a few draws can differ) and `uniform` on `[0, 1)`; float powers with a known integer exponent (`x ** 2`, `jnp.power(x, 3)`), in value, gradient and second
  derivative, because they are recorded as multiplications like `lax.integer_pow`; and `where`, including `-0.0`.
- **Within rounding**: `normal`, `gamma`, `loggamma`, `beta`, `dirichlet` and the other continuous transforms match to
  about 2e-5. Bounded `uniform` can differ from JAX by a few ulp.
- **Where JAX itself depends on the CPU**: XLA sometimes fuses `a * b + c` into one fused multiply-add (FMA). Whether
  it does depends on the CPU and on how the expression is compiled, and jaxort cannot follow that. So
  `uniform(minval, maxval)` can differ from JAX by a few ulp. When `maxval - minval` is not finite (e.g.
  `[-3e38, 3e38)` or `[0, inf)`), jaxort returns NaN, which is what JAX gives on macOS arm64; other XLA builds return
  ±inf or `minval`. An HMC chain gives the same numbers on onnxruntime and onnxruntime-web, but differs from JAX by
  about 3e-5 because XLA fuses its leapfrog updates.
- **Subnormal numbers**: XLA on CPU flushes them to zero; onnxruntime keeps them.

## Using it in the browser (Pyodide / marimo WASM)

```python
import micropip
await micropip.install("jaxort-0.5.0-py3-none-any.whl")   # URL of the wheel
micropip.add_mock_package("jax", "0.4.30")                # an empty jax, for memo-lang's dependency on it
await micropip.install("memo-lang==1.3.3")
import jaxort
await jaxort.init_web()   # load onnxruntime-web now (otherwise on the first computation)
jaxort.install()
```

- `run_sync` uses WebAssembly JSPI, so the browser must support JSPI (Chrome, Edge, ...).
- onnxruntime-web is loaded from jsDelivr by default (`jaxort.ORT_URL`); pass another URL with `init_web(ort_url)`.
- memo reads the model source, so define models in a file or a marimo / Jupyter cell (strings passed to `exec` do not
  work).

## Experimental: real JAX in the browser (`jaxort.realjax`)

`jaxort.realjax` runs the real `jax` package (0.12.1 only) in Pyodide instead of jaxort's own stand-in. JAX's Python
code does the tracing and the transformations, so everything JAX can trace works, with JAX's own results and error
messages (only the `ValueError` for static arguments that cannot be hashed or compared is worded differently).
What JAX lacks in the browser is jaxlib; `jaxort.realjax` replaces it with:

- `_jaxlib_wasm`, jaxlib's own host-side C++ modules (pytrees, config, caches, pretty printer, value
  canonicalization) compiled for Pyodide 314. Build it with the scripts in [`jaxlib_wasm/`](jaxlib_wasm/README.md).
- Python stand-ins for the rest of what JAX needs while tracing (`realjax/_jaxlib.py`); everything that needs XLA
  is a placeholder.

Computations are exported to ONNX with [jax2onnx](https://github.com/enpasos/jax2onnx) and run on jaxort's backend,
onnxruntime-web 1.31.1 in the browser (opset 26, for JAX's threefry random bits).

```python
import micropip, sys
await micropip.install("jaxort-0.5.0-py3-none-any.whl")
await micropip.install(["jax==0.12.1", "opt_einsum", "jax2onnx==0.20.0", "onnx==1.23.2", "onnx_ir==1.2.0"], deps=False)
sys.path.insert(0, "/path/to/folder/with/_jaxlib_wasm")   # _jaxlib_wasm.cpython-314-wasm32-emscripten.so
import jaxort.realjax
jax = jaxort.realjax.install()   # from now on `import jax` is the real JAX
```

Costs compared with jaxort's own stand-in: about 18 MB more to download (JAX, jax2onnx, onnx) and about 7 seconds
to start (mostly importing jax2onnx). `tests/test_realjax.py` and `tests/test_realjax_pyodide.py` compare traced
jaxprs and computed values with JAX on jaxlib.

## Exporting the ONNX model and inspecting the runtime

`export_onnx(*args)` on a jitted function returns the bytes of the model recorded for that argument signature. The
pytree leaves of the arguments become inputs `x0`, `x1`, ..., each with a leading batch axis `B`. It returns None when
every output is a constant.

```python
f = jaxort.jit(lambda a: jaxort.numpy.exp(a) * 2)
open("f.onnx", "wb").write(f.export_onnx(np.float32(1.0)))
```

`jaxort.STATS` counts traces, recorded nodes, model bytes, sessions created and runs. `jaxort.get_backend()` returns
the backend in use, and `jaxort.set_backend()` replaces it with any object that has `load(bytes) -> key` and
`run(key, feeds) -> list`.

## Limitations

- Differentiation **through** `while_loop` (or `fori_loop` with a traced trip count) is not supported; JAX cannot do
  it either.
- `grad` records the function before differentiating it, so a differentiated function cannot use a Python `if` on the
  differentiated values (or recursion whose depth depends on them). Use `lax.cond` or `jnp.where`. Recursion whose depth
  is set by a Python number is unrolled when tracing and can be differentiated.
- `x.at[...]` has only `set`. A traced index cannot be combined with a slice.
- `vmap` supports only `in_axes` of 0 or None and `out_axes` of 0.
- Some `jax.numpy` functions cannot be used on traced values. Untraced values fall back to NumPy. In `jnp.linalg` these
  include `eigh`, `svd`, `qr`, `lstsq` and the matrix norms that need singular values (`ord=2`, `-2`, `'nuc'`).
- Second derivatives of `gamma`, `loggamma`, `beta` and `dirichlet` samples with respect to their shape parameters raise
  `NotImplementedError`.
- The gradient of `det` at an exactly singular matrix is NaN (JAX's cofactor rule keeps it finite).
- No `custom_vjp` / `custom_jvp`, float64 (x64 mode), devices, sharding or `pmap`. `cond` / `switch` with a traced
  predicate evaluate every branch rather than using an ONNX `If`.

## Performance

Measured on a 4-core Linux CPU:

- First call (trace, export and session creation): 2–14 ms.
- Later calls: under 0.2 ms for small inputs. At 1M elements, `grad` (which keeps the forward computation) and a
  traced `cond` (which evaluates every branch) are the slowest cases. Each call copies its inputs (about 0.5 ms per
  1M elements).
- `where` with two traced float operands, and therefore a traced `cond`, costs about twice a single ONNX Where.
  onnxruntime's Where turns `-0.0` into `+0.0`, and keeping the sign takes three Where nodes and a multiply.
- The factorizations run one Loop iteration per row, so they suit small matrices: on a laptop, `cholesky` takes about
  0.2 ms at n = 10, 2 ms at n = 100 and 20 ms at n = 300; LU-based `solve` and `slogdet` about four times as long.

## Development

```sh
uv sync --extra test                                      # the exact versions in uv.lock
uv run --extra test pytest -q --ignore=tests/test_pyodide.py
(cd tests/web && pnpm install) && uv run --extra test pytest -q tests/test_pyodide.py   # Pyodide + onnxruntime-web
```

- The tests compare values, gradients and second derivatives with real JAX (installed only for tests) and accuracy
  with float64 NumPy. They also check the ONNX writer, an end-to-end memo model, and session and thread cleanup.
- `tests/test_pyodide.py` runs the checks in `tests/web/` in Pyodide on onnxruntime-web (Node.js 22 or newer) and
  compares them with plain Python.
- `tests/test_realjax.py` checks `jaxort.realjax` on CPython, with jaxlib's own compiled modules in place of the
  WebAssembly build. Its computation tests also need `uv pip install jax2onnx==0.20.0`.
  `tests/test_realjax_pyodide.py` runs it in Pyodide 314: `(cd tests/web_realjax && pnpm install)` and set
  `JAXLIB_WASM` to the path of a `_jaxlib_wasm` build.
- CI (GitHub Actions, Ubuntu) installs exactly `uv.lock` and runs both, and then `ty check` with jax2onnx installed.
  To move to a newer JAX, run `uv lock --upgrade-package jax --upgrade-package jaxlib` and commit the lock.

## References

- [kach/memo](https://github.com/kach/memo): probabilistic programming using JAX

- [jameskermode/marimo-jax-onnx-demo](https://github.com/jameskermode/marimo-jax-onnx-demo): exporting JAX to ONNX and
  running it in marimo's WASM version
- [google/jaxonnxruntime](https://github.com/google/jaxonnxruntime): the opposite direction (ONNX to JAX); useful for
  op correspondences

## License

MIT, except for [`jaxlib_wasm/`](jaxlib_wasm/README.md): it contains sources of JAX and XLA, some of them modified, under
the [Apache License 2.0](jaxlib_wasm/LICENSE). The wheel and the source distribution of jaxort do not include them.

jaxort and `_jaxlib_wasm` are unofficial: they are not affiliated with or endorsed by Google or the JAX authors.
