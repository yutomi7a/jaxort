# jaxort

jaxort is a JAX-compatible subset that runs JAX code as ONNX. It needs no JAX/XLA.
It targets environments where JAX cannot be installed, mainly Pyodide (WASM), where it runs on onnxruntime-web;
in plain Python it runs on onnxruntime. Use it as `import jaxort as jax` / `import jaxort.numpy as jnp`,
or call `jaxort.install()` so that third-party libraries doing `import jax` load jaxort instead.

## How it works
1. `jit` traces a function once per combination of argument types.
2. Argument-dependent values (`Traced`) are recorded as ONNX nodes; values that don't depend on arguments (`ConstArray`) are computed eagerly with NumPy.
3. Every recorded value has a leading batch axis B, so `vmap` folds the mapped axis into B and runs once.
4. The graph is serialized by a hand-written protobuf writer (IR 9, opset 18; Pyodide has no `onnx` package).
5. The model runs on onnxruntime-web (via Pyodide `run_sync`) or onnxruntime; sessions are cached by model bytes.

## Layout (src/jaxort, ~3k lines)
- `_trace.py` tracing core (`Traced`, `ConstArray`, jit, vmap, jnp ops)
- `_ad.py` reverse-mode AD over the recorded ONNX graph (grad, hessian; through scan / fixed-count fori_loop)
- `_onnx.py` ONNX protobuf writer
- `_runtime.py` ORT execution, session cache, `STATS` counters (traces/nodes/bytes/sessions/runs)
- `_tree.py` pytrees (tuples, lists, dicts in sorted key order, None)
- Public stand-ins: `numpy`, `lax`, `random`, `nn`, `scipy.special`, `scipy.stats.norm` / `binom`, `tree`, `tree_util`, `typing`

## Semantics vs JAX
- `random`: threefry2x32 (partitionable counter layout) using uint32 ops; bit-exact with JAX. `uniform` exact, `normal` within ~2e-5.
- `lax.scan` / `fori_loop` / `while_loop` / `map` → ONNX Loop; outside jit the loop is jitted internally.
- `cond` / `switch` with a traced predicate evaluate all branches and select with `where`; with a concrete predicate only one branch runs.
- Traced dtypes: float32, int32, int64, uint32, bool (float64 only internally in random and float32 sums), like JAX with x64 disabled.
- `jnp` names not implemented fall back to NumPy and raise NotImplementedError on traced values.

## Not supported yet (roadmap)
- More `jnp` functions on traced values
- `cond`/`switch` as real ONNX `If`
- while_loop differentiation (JAX lacks it too; low priority)
- custom_vjp / custom_jvp; devices, sharding, pmap
- float64 / x64 mode
- Removing the per-call input copy (~0.5 ms per 1M elements)

## Performance (4-core Linux CPU)
- First call (trace + export + session): 2–14 ms
- Per call: <0.2 ms for small inputs. At 1M elements, grad and traced `cond` are the slowest cases (grad keeps the forward nodes; `cond` evaluates every branch)

## Tests
- pytest: numpy ops, grad, lax, random, tree, ONNX writer, and an end-to-end test of a third-party library that imports `jax`
- `random`, `lax` and `grad` tests compare against real JAX (installed only for tests)
- `tests/web/`: runs the same checks in Pyodide + onnxruntime-web on Node.js 22
- CI: GitHub Actions (`.github/workflows/test.yml`)

## Naming
- Use descriptive names (`value`, `dtype`, `treedef`, `batch_ref`), not shorthand (`x`, `dt`, `td`, `ref`).
- Exception: public functions keep JAX's parameter names (`x`, `a`, `xs`, `key`, `f`, `p`, ...) so keyword calls work.
