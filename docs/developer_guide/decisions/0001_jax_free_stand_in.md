# ADR 0001: jaxort stays a stand-in for JAX that needs no JAX

- Status: accepted; its target and its follow-up on real programs are narrowed by
  [ADR 0002](0002_memo_on_jax_js.md)
- Date: 2026-12-22

## Context

jaxort was written to run [memo](https://github.com/kach/memo) models in the browser (Pyodide, marimo's WebAssembly
notebooks) without changing their source. It reimplements `jax` / `jax.numpy` itself: a `jit` function is traced,
values that depend on the arguments are recorded directly as ONNX nodes, values that do not are computed eagerly
with NumPy, and `grad` and `vmap` work on the recorded ONNX graph.

Four directions were considered:

- **A. The current design.** jaxort keeps its own tracer and records ONNX directly. Nothing but NumPy (and
  onnxruntime or onnxruntime-web) is needed at run time.
- **B. Real JAX exported with jax2onnx.** Tried as `jaxort.realjax` (kept on the `realjax-experiment` branch): the real
  `jax` package (0.12.1 only) ran in Pyodide on jaxlib's host-side C++ modules built for WebAssembly
  (`jaxlib_wasm`), and jaxprs were exported with jax2onnx. It worked, but it added about 18 MB to download and about
  7 seconds to start (mostly importing jax2onnx), tied jaxort to one JAX release and to private JAX functions
  (`pjit._pjit_call_impl_python`, `dispatch._device_put_impl`), and depended on jax2onnx's handling of random numbers
  and integer ops (jax2onnx 0.20 exported an int32 BitShift that onnxruntime rejects).
- **C. Real JAX as the front end, with jaxpr primitives lowered to ONNX by our own code.** JAX would provide the
  API, `grad`, `vmap` and custom derivatives; the ONNX side would only have to lower each primitive once.
- **D. A primitive-level IR inside jaxort** (something like a jaxpr) between `jnp` and ONNX, with differentiation and
  batching as transformations on it. This amounts to rewriting JAX's core; C reaches the same place at lower cost.

Measured on 2026-12-22 (onnxruntime on Linux, JAX 0.12.1):

- jaxort defines 212 of the 407 public names in `jax.numpy`, 76 of 228 in `jax.lax`, 8 of 60 in
  `jax.scipy.special` and 8 of 35 in `jax.nn` (comparing names only, not arguments).
- Each operation has three implementations: the NumPy path for constants, the ONNX lowering for traced values, and a
  differentiation rule for each ONNX op it emits.
- The two paths do not agree bit for bit. On 200,000 float32 inputs in [-20, 20], the constant and traced results
  differ in 40% of the elements for `exp`, 33% for `tanh`, 7% for `log1p`, 6% for `sin` and 2.5% for `erf`. NumPy
  and onnxruntime use different implementations of these functions. Both also differ from JAX.
- A jitted function called with a keyword argument is not traced: it runs on the constant path. `f(x, 2)` and
  `f(x, b=2)` for `f = jit(lambda a, b: jnp.exp(a) * b)` differ in 3,988 of 10,000 elements (by up to 2 ulp).

## Decision

jaxort follows **A**. It stays a reimplementation of the JAX API that needs neither JAX nor jaxlib at run time, and
it records ONNX directly from its own tracer.

- Its target is code like memo's: probabilistic models and numerical programs in Python in the browser, where the
  download size and the start-up time matter. Within that target, such code should run unchanged.
- Completeness of the JAX API is not a goal in itself. Which functions to add next follows from the programs that
  jaxort is meant to run, not from the list of JAX's names.
- Direction **C** is pursued in a separate project, **jaxodide**, started again from scratch. jaxort does not depend on
  jaxodide. Whether jaxodide reuses parts of jaxort (the ONNX writer, the runtime, or the lowerings) is decided there.
- **B** and **D** are not pursued. The `realjax-experiment` branch stays as a record of B.

## Consequences

- The limits that come from the design stay: `vmap` takes `in_axes` of 0 or None and `out_axes` of 0, `jacfwd` is
  `jacrev`, `cond` with a traced predicate evaluates every branch, and differentiation rules are written per ONNX op,
  including for the nodes that a lowering adds only to reproduce JAX's behaviour (such as the extra `Where` nodes that
  keep -0.0).
- Every new operation still costs three implementations and tests against JAX, so coverage grows by need.
- Because the same program can take the constant path or the traced path, keeping the two consistent is part of
  jaxort's correctness. This includes how a `jit` function is called (positional or keyword arguments).
- jaxort stays small: NumPy is its only hard dependency, and it starts without importing JAX.

## Follow-up work

These follow from the decision; each is a separate change.

- Trace `jit` functions that are called with keyword arguments, instead of running them on the constant path.
- Compare the constant path with the traced path for every operation in a test, and state how far they may differ
  (in ulp) where they cannot agree exactly.
- Keep a set of real programs (memo's examples and others in the target) and measure the share that runs unchanged.
- Bound the number of sessions a jitted function keeps alive (one per traced shape today).
- Publish jaxort on PyPI so that `micropip.install("jaxort")` works.
