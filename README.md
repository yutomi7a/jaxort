# jaxort

**jaxort** is a stand-in for `jax` / `jax.numpy` that needs neither JAX nor XLA. It lets code
written for JAX run where JAX cannot be installed, above all Python in the browser (Pyodide, marimo's WASM notebooks).

A function decorated with `jax.jit` is traced once, its computation is recorded as an [ONNX](https://onnx.ai/) graph,
and the graph runs in the browser on [jax-js](https://github.com/ekzhang/jax-js) (WebAssembly or WebGPU), or on
onnxruntime in plain Python (for development only).
The original goal is to run probabilistic models written in [memo](https://github.com/kach/memo) (memo-lang) in the
browser **without changing their source**. memo is pure Python and compiles models into `@jax.jit` functions, so
swapping `jax` for jaxort lets real memo run as is.

```python
import jaxort
jaxort.install()          # from now on, `import jax` loads jaxort (jaxort.uninstall() undoes it)

import jax
import jax.numpy as np
from memo import memo     # real memo-lang (in Pyodide, see "Using it in the browser" below)

@memo
def L0[u: U, o: O]():
    ...
L0()                      # recorded as ONNX and computed on jax-js (on onnxruntime in plain Python)
```

Without `install()`, write `import jaxort as jax` and `import jaxort.numpy as jnp`.

## Documentation

The manuals are in [`docs/`](https://github.com/yutomi7a/jaxort/blob/main/docs/index.md): a
[user guide](https://github.com/yutomi7a/jaxort/blob/main/docs/user_guide/getting_started.md) that follows JAX's own
documentation, the [differences from JAX](https://github.com/yutomi7a/jaxort/blob/main/docs/user_guide/differences_from_jax.md), an
[API reference](https://github.com/yutomi7a/jaxort/blob/main/docs/reference/api.md) with the
[coverage of JAX's API](https://github.com/yutomi7a/jaxort/blob/main/docs/reference/coverage.md), and a
[developer guide](https://github.com/yutomi7a/jaxort/blob/main/docs/developer_guide/architecture.md).
`uv run --group docs zensical serve` builds them as a site.

## Installation

From a checkout of this repository:

```sh
pip install . onnxruntime       # plain Python, for development: jaxort and onnxruntime
uv build --wheel                # dist/jaxort-<version>-py3-none-any.whl, for Pyodide / marimo
```

jaxort depends only on NumPy (2.0 or newer); jax-js is loaded from a CDN in the browser (see
[Using it in the browser](#using-it-in-the-browser-pyodide--marimo-wasm)). Plain Python is for development and tests
only, and computing there needs onnxruntime, which is not a dependency: install it yourself.

## How it works

- **Tracing**: a `jit` function is traced once per combination of argument types. Computations on argument-dependent
  values are recorded as ONNX nodes. Values that do not depend on the arguments (memo's domains and constant tables)
  are computed eagerly with NumPy.
- **Batch axis**: every recorded value has a leading batch axis B. A single call uses B=1, and `jax.vmap` folds the
  mapped axis into B, so N points are computed in one run.
- **ONNX serialization**: Pyodide has no `onnx` package, so jaxort writes the protobuf itself (`_onnx.py`, IR version 9,
  opset 18). jaxort does not use the `onnx` package.
- **Execution** (`_runtime.py`, `_jax_js.py`): onnxruntime in plain Python. In Pyodide, jax-js runs in JavaScript
  and is awaited with `pyodide.ffi.run_sync`, so calls stay ordinary synchronous functions. A model jax-js cannot
  run (such as a loop too long to unroll) raises `NotImplementedError`, which says why.
- **Caching**: jax-js compiles a model once for each combination of input shapes it is called with, and identical
  model bytes share the compiled program, so code that re-traces the same model on every call (eager `vmap`, loops
  outside `jit`) does not compile it again. At most 64 programs stay live, the least recently used is released, and a
  released one is compiled again when it runs. Plain Python keeps onnxruntime sessions the same way (at most 64, each
  with its own thread pool).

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
  `sigmoid`, `softplus`, `log_sigmoid`, `softmax`, `log_softmax`, `logsumexp`, `one_hot`), `jax.scipy.special` (`betaln`, `erf`, `erfc`, `expit`,
  `factorial`, `gammaln`, `logsumexp`, `xlogy`, `xlog1py`), `jax.tree_util` / `jax.tree`, `jax.typing`.
- **Dtypes**: float32, int32, int64, uint32 and bool, as in JAX with x64 disabled.

## Numerical agreement with JAX

Until 2026-12-28 the tests compared jaxort with real JAX, bit for bit where possible. Agreement with JAX's values is
no longer a goal (ADR 0002), and what follows was measured then, not tested since.

- **Bit for bit**: `split`, `bits`, `randint`, `categorical`, `choice` (also weighted without replacement), `permutation`,
  `poisson` (rates up to about 100; above that a few draws can differ) and `uniform` on `[0, 1)`; float powers with a
  known integer exponent (`x ** 2`, `jnp.power(x, 3)`), in value, gradient and second derivative, because they are
  recorded as multiplications like `lax.integer_pow`. `where` was too, `-0.0` included, until 2026-12-28; it no
  longer keeps `-0.0`.
- **Within rounding**: `normal`, `gamma`, `loggamma`, `beta`, `dirichlet` and the other continuous transforms match to
  about 2e-5. Bounded `uniform` can differ from JAX by a few ulp.
- **Where JAX itself depends on the CPU**: XLA sometimes fuses `a * b + c` into one fused multiply-add (FMA). Whether
  it does depends on the CPU and on how the expression is compiled, and jaxort cannot follow that. So
  `uniform(minval, maxval)` can differ from JAX by a few ulp. When `maxval - minval` is not finite (e.g.
  `[-3e38, 3e38)` or `[0, inf)`), jaxort returns NaN, which is what JAX gives on macOS arm64; other XLA builds return
  ±inf or `minval`. An HMC chain differs from JAX by about 3e-5 because XLA fuses its leapfrog updates.
- **Subnormal numbers**: XLA on CPU flushes them to zero. jax-js keeps them on WebAssembly and flushes them on
  WebGPU.

## Using it in the browser (Pyodide / marimo WASM)

```python
import micropip
await micropip.install("jaxort-<version>-py3-none-any.whl")   # URL of the wheel
micropip.add_mock_package("jax", "0.4.30")                # an empty jax, for memo-lang's dependency on it
await micropip.install("memo-lang==1.3.3")
import jaxort
await jaxort.init_jax_js()   # load jax-js now (otherwise on the first computation)
jaxort.install()
```

- `run_sync` uses WebAssembly JSPI, so the browser must support JSPI (Chrome, Edge, ...).
- jax-js is loaded from jsDelivr by default; pass another URL to `init_jax_js(url)`. Each file is checked against
  its SHA-256 (`jaxort._jax_js.JAX_JS_FILES`) before it is used. jax-js computes some things differently (a quotient
  may be an ulp off, additions of 0 can change the sign of 0, WebGPU sums in float32 and flushes subnormals): see the
  browser guide.
- `init_web` and the fallback to onnxruntime-web are gone: a model that jax-js cannot run raises
  `NotImplementedError`, which says why.
- memo reads the model source, so define models in a file or a marimo / Jupyter cell (strings passed to `exec` do not
  work).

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
- `x.at[...]` has only `set` and `add`. A traced index cannot be combined with a slice.
- `vmap` supports only `in_axes` of 0 or None and `out_axes` of 0.
- Some `jax.numpy` functions cannot be used on traced values. Untraced values fall back to NumPy. In `jnp.linalg` these
  include `eigh`, `svd`, `qr`, `lstsq` and the matrix norms that need singular values (`ord=2`, `-2`, `'nuc'`).
- Second derivatives of `gamma`, `loggamma`, `beta` and `dirichlet` samples with respect to their shape parameters raise
  `NotImplementedError`.
- The gradient of `det` at an exactly singular matrix is NaN (JAX's cofactor rule keeps it finite).
- No `custom_vjp` / `custom_jvp`, float64 (x64 mode), devices, sharding or `pmap`. `cond` / `switch` with a traced
  predicate evaluate every branch rather than using an ONNX `If`.
- On jax-js, a loop with a known number of iterations is unrolled, and one whose iterations come to more than 20,000
  operations in all (`fori_loop(0, 30_000, ...)`) raises `NotImplementedError`.
- Plain Python on onnxruntime is for development only, and nothing tests it. Since jaxort was simplified for jax-js
  on 2026-12-28, some cases fail there (with onnxruntime 1.32: a uint32 sum, a bool `argmax`), some give other values
  (an int32 sum that overflows saturates; `sigmoid` is onnxruntime's approximation, 0 from x = -18 on), and
  `INT_MIN // -1` kills the process with SIGFPE (see ADR 0002).

## Performance

In the browser (jax-js; see the
[browser guide](https://github.com/yutomi7a/jaxort/blob/main/docs/user_guide/browser.md#jax-js-and-webgpu)):

- jax-js is about 170 KB compressed, downloaded at the first computation or by `init_jax_js`.
- A model whose largest intermediate array has 100,000 elements or more runs on WebGPU where the browser has it (with
  `device="auto"`); a run there costs a few milliseconds however small the model is.
- Loops with a known number of iterations are unrolled, so their first call compiles every iteration: 1.2 s for a
  `scan` of 1,000 steps. A `while_loop` calls its body once an iteration: 66 ms for 1,000 iterations of a small body.

In plain Python on onnxruntime (4-core Linux CPU, measured before 2026-12-28):

- First call (trace, export and session creation): 2–14 ms. Later calls: under 0.2 ms for small inputs, plus about
  0.5 ms per 1M elements for copying the inputs.
- Float `max` and `min` cost about 1.4 times a plain ONNX ReduceMax: onnxruntime, and jax-js on WebGPU, skip NaN, so
  a separate check makes the result NaN, as in JAX.
- The factorizations run one Loop iteration per row, so they suit small matrices: `cholesky` takes about 0.2 ms at
  n = 10, 2 ms at n = 100 and 20 ms at n = 300; LU-based `solve` and `slogdet` about four times as long.

## Development

```sh
uv sync --extra test                                      # the exact versions in uv.lock
(cd tests/web && pnpm install) && uv run --extra test pytest -q   # Pyodide + jax-js
```

- The tests run in Pyodide only: `tests/test_pyodide.py` runs the checks in `tests/web/` on jax-js (Node.js 22 or
  newer), among them an end-to-end memo model, and compares them with snapshots of jax-js's results
  (`tests/web/expected/`).
- CI (GitHub Actions, Ubuntu) installs exactly `uv.lock` and runs them. The coverage page is generated from the JAX
  release in uv.lock (`uv run --group coverage python scripts/gen_coverage.py`).

## References

- [kach/memo](https://github.com/kach/memo): probabilistic programming using JAX

- [jameskermode/marimo-jax-onnx-demo](https://github.com/jameskermode/marimo-jax-onnx-demo): exporting JAX to ONNX and
  running it in marimo's WASM version
- [google/jaxonnxruntime](https://github.com/google/jaxonnxruntime): the opposite direction (ONNX to JAX); useful for
  op correspondences

## License

MIT.

jaxort is an independent project. It is not affiliated with or endorsed by Google, the JAX authors, the jax-js
project, or the ONNX and ONNX Runtime projects: it implements JAX's public API so that code written for JAX can run on
it.

## Package name

`jaxort` originally stood for "JAX on ONNX Runtime" (ORT). Since jaxort no longer runs on ONNX Runtime, the name is
kept as it is, without standing for anything.
