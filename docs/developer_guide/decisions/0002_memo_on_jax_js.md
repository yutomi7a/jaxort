# ADR 0002: jaxort runs memo in the browser on jax-js, and leaves onnxruntime

- Status: accepted
- Date: 2026-12-27; amended on 2026-12-28 (agreement with JAX's values and plain Python are not needed) and on
  2027-01-01 (onnxruntime is needed nowhere; development compares with real JAX only)
- Narrows [ADR 0001](0001_jax_free_stand_in.md): its design (A, a reimplementation that needs no JAX) stays; its
  target and its follow-up on real programs are replaced here.
- Widened by [ADR 0003](0003_optax_on_jax_js.md) on 2027-01-02: optax is a second target, after memo and after size and speed.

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
  jax-js backend. jaxodide lowers each primitive with XLA's semantics as the specification, compares its results with
  JAX's by their bytes, and uses JAX's own decomposition of a primitive where JAX has one (`mlir.lower_fun`). On
  2026-12-27, of the functions that jaxort implements and jaxodide does not lower yet:
  - JAX 0.12.2 decomposes `erfc`, `lgamma`, `digamma`, `igamma` and `igammac` itself, and `lu` has a generic
    decomposition (`_lu_python`). `random_gamma_grad` is not a primitive: it is written with other `lax` operations.
    jaxodide needs none of jaxort's versions of these.
  - `cholesky` and `triangular_solve` are LAPACK calls on CPU, which ONNX cannot make; jaxodide needs lowerings of its
    own. jaxort records both as ONNX Loops over rows (`_linalg.py`). `cholesky` is missing in 4 of the doctests of
    jaxodide's target set, `lu` in 3.
  - `tan`, `sinh`, `asinh`, `acosh`, `atanh`, `expm1`, `log2`, `exp2` and `atan2` are single StableHLO or CHLO
    operations. jaxort's formulas aim at float32 accuracy (several are computed in float64 and rounded once), not at
    XLA's bits, so they can serve jaxodide as references, not as its lowerings.
  - What jaxort found about onnxruntime's kernels (Where's -0.0, integer Div on 0 and INT_MIN / -1, NaN in ReduceMax
    and ReduceMin, TopK's order of equal values, integer reductions) is already in jaxodide's lowering
    (`AVOIDED_KERNELS` and its comments).

## Decision

jaxort's target is **memo in the browser (Pyodide, marimo's WebAssembly notebooks) on jax-js**, with a package as
light as possible. Within that target, memo models should run unchanged.

- **The measure is memo:** the share of memo's examples and tests that run unchanged on jax-js, without falling back
  to onnxruntime-web. What to add or fix next follows from it, not from JAX's list of names.
- **Priorities, in this order:**
  1. what memo needs and does not run, or runs only by falling back
  2. download size, start-up time and speed in the browser
  3. leaving onnxruntime, in the steps below

  API coverage for its own sake is not a goal. Decided on 2026-12-28: neither is agreement with JAX's values. Until
  then, results that differ from JAX without an error came first; now jaxort does not aim at JAX's bits, its ulps or
  its edge values, and its tests need not compare with JAX.
- **Plain Python is not needed** (decided on 2026-12-28), for running or for testing: the tests that run in plain
  Python (on onnxruntime, many of them compared with JAX) are removed, as step b.
- **onnxruntime is needed nowhere** (decided on 2027-01-01): not to run jaxort, not in its tests, and not in its
  development. Where development compares jaxort's results with something, original JAX is the reference, and it is
  enough: onnxruntime is not a reference. This replaces "plain Python stays usable for development with onnxruntime
  installed by hand" (Consequences, 2026-12-28).
- **The final goal is to run only on jax-js.** jaxort leaves onnxruntime in three steps, each a separate change made
  when the user decides:
  - **a.** (Done on 2026-12-28, after c.) onnxruntime is no longer a required dependency in plain Python. Tests may
    keep it as a test dependency. The `local` extra, which installed only onnxruntime, is removed too, since plain
    Python is not needed. Computing there without onnxruntime raises ImportError, which says to install it.
  - **b.** (Done on 2026-12-28, after c and a.) The tests that run in plain Python are removed (decided on 2026-12-28;
    it replaces "the tests run without onnxruntime, for example on an executor of the same plans that jax-js runs").
    What stays is tested in Pyodide: the checks of `tests/web/` are compared exactly with snapshots of jax-js's own
    results (`tests/web/expected/`, decided on 2026-12-28), which replace the comparison with onnxruntime in plain
    Python. All 30 plain Python test files were removed, including those that computed nothing on onnxruntime (the
    package metadata, the ONNX writer, pytrees, the plans, the examples of the manuals).
  - **c.** (Done on 2026-12-28, before a and b, as the user decided.) The fallback to
    onnxruntime-web is removed, and jaxort no longer downloads it. Before that, every memo
    example has to run on jax-js. A model that jax-js still cannot run then raises an error that says why.
    Decided on 2026-12-28: so does a counted Loop too long to unroll (more than `UNROLL_LIMIT` nodes in all, in
    `_plan.py`), rather than running on jax-js as a while loop: run so, a `scan` of 3,000 steps took 6.3 s on jax-js,
    against 26 ms on onnxruntime-web. On 2026-12-28 the two such models in the plain Python suite come from tests
    (a random walk under `grad`, and HMC).
- **Before onnxruntime-specific code is removed, what jaxodide can use is handed over to it.** The candidates are:
  - the ONNX Loops of `cholesky` and `triangular_solve` (`_linalg.py`), with their tests against JAX
  - jaxort's formulas for the functions listed above, as references
  - the edge-value checks (`tests/web/check_edges.py`)
  - the jax-js backend (`_plan.py`, `_jax_js.py`): jaxodide decided on 2026-12-27 to run on jax-js too, selectable
    with onnxruntime-web (its ADR 0001, decision 6), and keeps how it takes the backend over as open questions there

  What jaxodide takes, and in what form, is decided in jaxodide. jaxort does not depend on jaxodide.
- **ONNX stays jaxort's internal format** for now: `grad` and `vmap` work on the recorded ONNX graph. Whether to lower
  directly to jax-js once onnxruntime is gone is not decided here.

## Consequences

- Work on new JAX functions, and on agreement with JAX's values (bits, ulps, edge values), stops unless memo asks
  for it. Since 2026-12-28 a difference from JAX is not a defect in itself.
- Since step b, nothing in jaxort compares with JAX any more, and `jax` has left the test dependencies; it remains
  only in the `coverage` group, which generates the API coverage page. What jaxort's code says about matching JAX
  documents where it came from, not a promise.
- Once step c is done, the workarounds that exist only for onnxruntime's kernels can be reviewed. Each one that
  jax-js does not need can be removed, with its differentiation rules and tests. Until then they stay: the fallback
  still runs them.
- After the handover, jaxort's `_onnx.py` and `_runtime.py` will diverge from jaxodide's copies. The rule that a fix
  to either file is committed in both projects then ends, and jaxodide keeps its copies on its own.
- Until 2027-01-01, plain Python stayed usable for development with onnxruntime installed by hand, though it was not a
  supported way to use jaxort and nothing tested it since step b. Since 2027-01-01 onnxruntime is not needed for
  development either (see Decision), so the code that runs models on onnxruntime in plain Python, and what the
  documentation says about it, have no remaining use.
- On 2026-12-28 the plain Python suite (1,597 tests) ran 3,151 distinct models (a model and the shapes of its
  inputs). A plan for jax-js could be made for 3,149 of them; the other 2 have loops too long to unroll
  (`test_grad_through_loops[random_walk-jit]`, `test_hmc_matches_jax`) and would fall back to onnxruntime-web.
- The name "jaxort" (JAX on ONNX Runtime) no longer describes the runtime. A new meaning or name is not decided here.

## Follow-up work

Each is a separate change.

- Measure memo's examples and tests on jax-js in Pyodide: the share that runs unchanged, and the fallbacks with their
  reasons. This replaces ADR 0001's follow-up on a set of real programs.
- Fix the silent differences known on 2026-12-27 (done in 03222618):
  - A weakly typed loop carry, such as `fori_loop(0, 3, lambda i, c: c + 1.5, 0)`, stays int32 and gives 3. JAX
    promotes it to float32 and gives 4.5. The same happens in `scan`, `while_loop` and in tuple and list carries.
  - A loop body that changes the dtype of a strongly typed carry, such as `np.int32(0)` or `True`, is cast back
    silently. JAX raises TypeError.
- Hand over to jaxodide what it decides to take (see the list in Decision).
- Remove onnxruntime from the code and the documentation (decided on 2027-01-01): the execution on onnxruntime in plain
  Python (`_runtime.py`), the README's and the manuals' descriptions of it, and the mentions in CLAUDE.md. Done on
  2027-01-01, after demo_scripts/compare_jax.py was rewritten to run jaxort in Pyodide on jax-js: in plain Python
  there is no backend, and `get_backend()`, called by the first computation, raises RuntimeError unless
  `set_backend` has installed one.
- Steps a, b and c: all done on 2026-12-28, in the order c, a, b. For c, by then the memo examples measured ran on
  jax-js without a fallback, and of the 3,151 models of the plain Python suite only 2 fell back (loops too long to
  unroll, which now raise).
- Review the workarounds that exist only for onnxruntime's kernels (see Consequences), one change each. Done:
  keeping -0.0 in `where` (2026-12-28; 5.5% of the nodes of the memo examples measured, which ran 1.3% faster without
  it, and jax-js now keeps -0.0 there, which the product of the two selections had turned into +0.0). Kept: the nan
  check of float `max` / `min` (2026-12-28): jax-js needs it too on WebGPU, where max([1, nan, 3]) was 3 and
  max([nan, nan, nan]) -inf without it; on WebAssembly it changes nothing. It is 70 of the 20,142 nodes of the memo
  examples measured. Kept: the nan check of float `argmax` / `argmin` (2026-12-28): without it jax-js gave the length
  of the axis on WebAssembly, an index out of range (argmax([1, nan, 3]) was 3), and arbitrary indices on WebGPU. It
  is 40 nodes of the memo examples measured. Done: widening bool and uint32 (2026-12-28). jax-js gives the same results
  without it on WebAssembly and WebGPU for sums, products, max, min, argmax, argmin, cumsum, where, sort and argsort of
  uint32 (wrapping included), and for max, min, argmax, argmin, where and sorts of bool, which are now computed as they
  are; sums, products and cumulative sums of bool stay int32, as in JAX (jax-js's sum of bools was their or, its
  product failed, and on WebGPU its shaders did not compile). The memo examples measured had none of it (their nodes
  did not change); the checks of tests/web/ lost 189 of 14,881 nodes. Plain Python on onnxruntime, which has no
  kernels for them, no longer runs a uint32 sum or a bool argmax. Done: summing int32 in int64 (2026-12-28). jax-js
  wraps around on overflow as JAX does, with or without it, on WebAssembly and WebGPU (18 cases, 200,000 random
  values among them). The memo examples measured lost 66 of their 20,142 nodes. Plain Python on onnxruntime, whose
  int32 ReduceSum saturates, now gives 2147483647 for sum([2^31 - 1, 1, 5]) without an error, where JAX gives
  -2147483643. Kept: dividing integers by 1 in place of 0 (2026-12-28), since WebAssembly's integer division
  traps on 0 (every integer //, %, lax.div and lax.rem failed with "divide by zero" without it; WebGPU did not need it).
  Done: dividing INT_MIN by 1 in place of -1, which jax-js's division handles itself (results unchanged on WebAssembly
  and WebGPU). The memo examples measured have no integer division. Plain Python on onnxruntime, whose integer Div
  traps with SIGFPE there, now dies on INT_MIN // -1 (exit code 136 for a one-element array). Done: writing
  sigmoid out as 1 / (1 + e^-x) (2026-12-28). It is one ONNX Sigmoid again, which the plans run with jax-js's
  jax.nn.sigmoid, the same formula: within 2.1 ulp of float64 on WebAssembly (the formula: 1.6), the same on WebGPU,
  and no longer 0 where e^-x overflows (sigma(-100) is 3.8e-44, as in float64). The memo examples measured have no
  sigmoid. Plain Python on onnxruntime now gets its approximate kernel (0 from x = -18 on). Done: the workarounds
  for onnxruntime's graph optimizer (2026-12-28): the 1 of x ** -n expanded to the batch (DivMulFusion, Reciprocal),
  s - stop_gradient(s) for the sign of 0 in sinc's derivative (an Add of 0 dropped), an empty constant for
  broadcast_to a size of 0 (an Expand from 1 to 0 dropped), and a masked 1 / alpha in loggamma (DivMulFusion and
  Identity elimination made the model fail to load). jax-js gives the same results without them, except that the
  derivative of sinc at +0 is now -0 (JAX: +0). The memo examples measured have none of them. In plain Python,
  onnxruntime 1.32 still ran broadcast_to a size of 0 and loggamma correctly on 2026-12-28 (the workarounds came from
  older releases); x ** -n may round differently there. Kept: the
  uint32 shift amounts computed as min(s, 32) >> 5 rather than with a comparison, which onnxruntime lacks for uint32
  (2026-12-28): a comparison and a Cast would be two nodes as well, and jax-js runs Min and BitShift of uint32 as they
  are. The memo examples measured have no shifts. Kept: arctan2's float32 Atan refined by a Newton step in float64,
  and cosines computed as sines in arctan2 and in digamma's reflection, for onnxruntime's missing float64 Atan and
  onnxruntime-web's missing float64 Cos (2026-12-28). Both are more accurate on jax-js than its own float64 functions:
  a float64 Atan alone was 1.9 ulp off at most instead of 1.4 on WebAssembly, and 346 ulp instead of 9 at the 99.9th
  percentile on WebGPU; a float64 Cos in digamma's reflection 5,585 ulp instead of 3,488 (2.8 on average instead of
  1.9). A Cos in arctan2 would only save one node. The memo examples measured have neither function.
