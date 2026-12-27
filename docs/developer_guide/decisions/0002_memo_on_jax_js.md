# ADR 0002: jaxort runs memo in the browser on jax-js, and leaves onnxruntime

- Status: accepted
- Date: 2026-12-27
- Narrows [ADR 0001](0001_jax_free_stand_in.md): its design (A, a reimplementation that needs no JAX) stays; its
  target and its follow-up on real programs are replaced here.

## Context

ADR 0001 set jaxort's target as "code like memo's" and said that the functions to add follow from the programs
jaxort is meant to run. It asked for a set of real programs to measure against. That set was never made. Without it,
recent work was chosen by what JAX has or by what jax-js could not run yet: `jnp.sort`, `erfc`, `lax.dynamic_slice`,
`.at[].add`, trigonometric functions and loops on jax-js, and bit-exact edge values. Each is useful, but none was
asked for by a program.

On 2026-12-27:

- memo (memo-lang) is the only library that jaxort is meant to run. No other library in the target has come up.
- jax-js became the default backend in Pyodide (949bf568) to drop onnxruntime and make the whole package lighter.
- Plain Python on onnxruntime is not needed at all. It remains a required dependency outside Pyodide
  (`dependencies` in `pyproject.toml`), and the test suite runs on it.
- In Pyodide, what jax-js cannot run falls back to onnxruntime-web, which is downloaded when the first such model
  comes up. Of the 4,485 models that the test suite runs, 4,482 run on jax-js; the other 3 have loops too long to
  unroll.
- Much of jaxort's code exists only for onnxruntime's kernels, which onnxruntime-web shares:
  - three Where nodes and a Mul to keep -0.0 in `where` (`_trace/_select.py`)
  - the nan check of float `max` / `min` (`_propagate_nan` in `_trace/_reductions.py`)
  - widening bool and uint32 for reductions, CumSum, Where and TopK (`_WIDENED` in `_trace/_types.py`,
    `_trace/_sorting.py`)
  - guards against integer division by 0 and INT_MIN / -1, which raises or kills the process with SIGFPE
  - avoiding the Sigmoid kernel (`_sigmoid` in `_trace/_special.py`)
- jaxodide (`../jaxodide`, direction C of ADR 0001) runs real JAX on onnxruntime-web, and onnxruntime in CPython. It
  copied jaxort's `_onnx.py` and `_runtime.py` at 0f303614. Since then they changed in jaxort only to choose the
  jax-js backend. On 2026-12-27 jaxodide has no lowering yet for several primitives that jaxort implements:
  - `erfc`, `digamma`, `igamma`, `random_gamma_grad`
  - `cholesky`, `triangular_solve`, `lu`
  - `tan`, `sinh`, `asinh`, `acosh`, `atanh`

  jaxort also knows onnxruntime's kernels, from the workarounds above and from its tests against JAX.

## Decision

jaxort's target is **memo in the browser (Pyodide, marimo's WebAssembly notebooks) on jax-js**, with a package as
light as possible. Within that target, memo models should run unchanged.

- **The measure is memo:** the share of memo's examples and tests that run unchanged on jax-js, without falling back
  to onnxruntime-web. What to add or fix next follows from it, not from JAX's list of names.
- **Priorities, in this order:**
  1. results that differ from JAX without an error
  2. what memo needs and does not run, or runs only by falling back
  3. download size, start-up time and speed in the browser
  4. leaving onnxruntime, in the steps below

  API coverage for its own sake is not a goal.
- **The final goal is to run only on jax-js.** jaxort leaves onnxruntime in three steps, each a separate change made
  when the user decides:
  - **a.** onnxruntime is no longer a required dependency in plain Python. Tests may keep it as a test dependency.
  - **b.** The tests run without onnxruntime, for example on an executor of the same plans that jax-js runs.
  - **c.** The fallback to onnxruntime-web is removed, and jaxort no longer downloads it. Before that, every memo
    example has to run on jax-js. A model that jax-js still cannot run then raises an error that says why.
- **Before onnxruntime-specific code is removed, what jaxodide can use is handed over to it.** The candidates are:
  - the lowerings of the primitives listed above, with their tests against JAX
  - what jaxort's workarounds and tests found about onnxruntime's kernels
  - the edge-value checks (`tests/web/check_edges.py`)
  - the jax-js backend (`_plan.py`, `_jax_js.py`), if jaxodide wants to run on jax-js too

  What jaxodide takes, and in what form, is decided in jaxodide. jaxort does not depend on jaxodide.
- **ONNX stays jaxort's internal format** for now: `grad` and `vmap` work on the recorded ONNX graph. Whether to lower
  directly to jax-js once onnxruntime is gone is not decided here.

## Consequences

- Work on new JAX functions, and on bit-exact agreement where memo does not need it, stops unless memo asks for it.
  Silent differences from JAX still come first, wherever they are.
- Once step c is done, the workarounds that exist only for onnxruntime's kernels can be reviewed. Each one that
  jax-js does not need can be removed, with its differentiation rules and tests. Until then they stay: the fallback
  still runs them.
- After the handover, jaxort's `_onnx.py` and `_runtime.py` will diverge from jaxodide's copies. The rule that a fix
  to either file is committed in both projects then ends, and jaxodide keeps its copies on its own.
- Plain Python stays usable for development and tests until step b, but it is not a supported way to use jaxort.
  The documentation should say so when step a is made.
- The name "jaxort" (JAX on ONNX Runtime) no longer describes the runtime. A new meaning or name is not decided here.

## Follow-up work

Each is a separate change.

- Measure memo's examples and tests on jax-js in Pyodide: the share that runs unchanged, and the fallbacks with their
  reasons. This replaces ADR 0001's follow-up on a set of real programs.
- Fix the silent differences known on 2026-12-27:
  - A weakly typed loop carry, such as `fori_loop(0, 3, lambda i, c: c + 1.5, 0)`, stays int32 and gives 3. JAX
    promotes it to float32 and gives 4.5. The same happens in `scan`, `while_loop` and in tuple and list carries.
  - A loop body that changes the dtype of a strongly typed carry, such as `np.int32(0)` or `True`, is cast back
    silently. JAX raises TypeError.
- Hand over to jaxodide what it decides to take (see the list in Decision).
- Steps a, b and c, in that order.
