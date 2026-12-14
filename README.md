# jaxort

**jaxort** (JAX on ONNX Runtime) is a stand-in for `jax` / `jax.numpy`. It lets code written for JAX run
where JAX is not available, especially Python in the browser (Pyodide and marimo's WASM notebooks).

A function decorated with `jax.jit` is traced once when called, its computation is recorded as an
[ONNX](https://onnx.ai/) graph, and the graph is run with onnxruntime
([onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web) in the browser).
The main goal is to run probabilistic agent models written in [memo](https://github.com/kach/memo) (memo-lang)
in the browser **without changing their source**. memo is pure Python and compiles models into `@jax.jit` functions,
so swapping `jax` for jaxort lets real memo run as is.

```python
import jaxort
jaxort.install()          # from now on, `import jax` loads jaxort

import jax
import jax.numpy as np
from memo import memo     # real memo-lang (pip install memo-lang --no-deps)

@memo
def L0[u: U, o: O]():
    ...
L0()                      # recorded as ONNX and computed with onnxruntime
```

You can also skip `install()` and write `import jaxort as jax` and `import jaxort.numpy as jnp`.

## How it works

- **Tracing**: a `jit` function is traced once per combination of argument types. Computations on
  argument-dependent values (`_trace.Traced`) are recorded as ONNX nodes; values that do not depend on the arguments
  (memo's domains and constant tables) are computed eagerly with NumPy.
- **Batch axis**: every recorded value has a leading batch axis B. A single call uses B=1, and
  `jax.vmap` folds the mapped axis into the batch axis, so N points are computed in a single run.
- **ONNX serialization**: Pyodide has no `onnx` package, so jaxort uses a small writer that emits protobuf directly
  (`_onnx.py`, IR version 9 / opset 18). The `onnx` package is only used in tests to check correctness.
- **Execution** (`_runtime.py`): onnxruntime in plain Python; in Pyodide, onnxruntime-web in JavaScript, awaited with
  `pyodide.ffi.run_sync`, so calls stay ordinary synchronous functions. A model with the same bytes is loaded only once
  and its session is reused.

## Random numbers, control flow and differentiation (`jax.random` / `jax.lax` / `jax.grad`)

The following are supported, focusing on what probabilistic programming (MCMC, HMC) needs.

```python
import jaxort as jax
import jaxort.numpy as jnp

key = jax.random.PRNGKey(0)
k1, k2 = jax.random.split(key)
x = jax.random.normal(k1, (1000,))            # same random numbers as real JAX

def U(q):                                      # potential (-log p)
    return 0.5 * jnp.sum(q ** 2)

def leapfrog(q, p):
    def step(i, s):
        q, p = s
        p = p - 0.05 * jax.grad(U)(q)          # grad works inside loops
        q = q + 0.1 * p
        return q, p - 0.05 * jax.grad(U)(q)
    return jax.lax.fori_loop(0, 10, step, (q, p))   # becomes a single ONNX Loop
```

- **`jax.random`**: computes JAX's threefry2x32 (with the `jax_threefry_partitionable=True` layout) using uint32
  additions, XORs and shifts. `PRNGKey` / `key`, `split`, `fold_in`, `bits`, `uniform`, `randint`, `bernoulli`,
  `categorical`, `choice` (also `replace=False` without `p`), `permutation` and `rademacher` match JAX bit for bit; `normal`, `gumbel`, `exponential`, `laplace`,
  `logistic`, `cauchy`, `truncated_normal` and `multivariate_normal` (with a concrete `cov`) match up to ~2e-5
  rounding differences. A key is a uint32 array of shape `(2,)`, and `jax.random.key` returns the same thing.
- **`jax.lax`**: `scan`, `fori_loop`, `while_loop` and `map` are recorded as ONNX Loop; `cond`, `switch` and `select`
  compute both branches and select (same as vmapped JAX). Called outside `jit`, the whole loop is still computed as one model.
  `stop_gradient` and elementwise ops (`lax.add`, `lax.exp`, ...) are also available.
- **`jax.grad`**: reverse-mode automatic differentiation by walking the recorded graph backwards. Supports `value_and_grad`,
  `argnums`, `has_aux`, pytree (e.g. dict) arguments, second derivatives (`hessian`, `grad(grad(f))`), `jacrev`
  (`jacobian` / `jacfwd` are the same function) and `vmap(grad(f))`. Differentiation through `scan` and fixed-count
  `fori_loop` also works (per-iteration values are recomputed and gradients flow through a reverse loop).
- Also included: `jax.tree_util` / `jax.tree`, `jax.nn` (`relu`, `softplus`, `log_softmax`, `one_hot`, ...),
  `jax.scipy.special` (`gammaln`, `factorial`, ...), `jax.scipy.stats.norm` / `binom`, and `x.at[...].set` on constant arrays.
- `jit` supports pytree arguments and return values and `static_argnums`; array arguments become ONNX inputs
  (changing their values does not trigger re-recording).

## Using it in the browser (Pyodide / marimo WASM)

```python
import micropip
await micropip.install("jaxort-0.3.1-py3-none-any.whl")   # URL of the wheel
await micropip.install("memo-lang==1.3.3", deps=False)     # memo-lang declares a dependency on jax, hence deps=False
import jaxort
await jaxort.init_web()   # load onnxruntime-web (otherwise it is loaded on the first computation)
jaxort.install()
```

- `run_sync` uses WebAssembly JSPI, so a browser with JSPI support (Chrome, Edge, ...) is required.
- onnxruntime-web is loaded from jsDelivr by default (`jaxort.ORT_URL`); change it with `init_web(ort_url)`.
- memo reads the model source, so write models in a file or a marimo / Jupyter cell (strings passed to `exec` do not work).

## Getting the exported ONNX

`export_onnx(*args)` on a jitted function returns the bytes of the ONNX model recorded for that argument signature
(scalar arguments become inputs `x0`, `x1`, ..., each with a leading batch axis `B`).

```python
f = jaxort.jit(lambda a: jaxort.numpy.exp(a) * 2)
open("f.onnx", "wb").write(f.export_onnx(np.float32(1.0)))
```

## Tests

```sh
uv venv && uv pip install -e ".[test]" marimo plotly
pytest                                       # ONNX writer, comparisons with NumPy, memo models
(cd tests/web && pnpm install) && pytest tests/test_pyodide.py   # Pyodide + onnxruntime-web (Node.js 22)
```

`tests/test_random.py`, `test_lax.py` and `test_grad.py` compare results against real JAX (installed only for tests).
An HMC chain (using random numbers, loops and differentiation together) also matches JAX.

## Limitations (for now)

- Differentiation **through** `while_loop` (and `fori_loop` with a traced trip count); JAX cannot do this either.
- Unlike JAX, `grad` also records the function before differentiating, so inside a differentiated function you cannot use
  a Python `if` on the differentiated values (or recursion whose depth depends on them); use `lax.cond` or `jnp.where`.
  Recursion whose depth is set by a Python-number argument is unrolled at trace time and can be differentiated.
- `jax.random` functions such as `permutation`, `shuffle`, `choice(replace=False)`, `gamma`, `beta`, `dirichlet` and `poisson`.
- `jax.vmap` supports only `in_axes` of 0 or None and `out_axes` of 0.
- Some `jax.numpy` functions cannot be used on traced values (they raise NotImplementedError). Untraced values use NumPy's functions directly.

## References

- [jameskermode/marimo-jax-onnx-demo](https://github.com/jameskermode/marimo-jax-onnx-demo): an example of exporting JAX to ONNX and running it in marimo's WASM version
- [google/jaxonnxruntime](https://github.com/google/jaxonnxruntime): the opposite direction (ONNX -> JAX); useful as a reference for op correspondences

## License

MIT.
