# jaxort

jaxort is a JAX-compatible subset that runs JAX code as ONNX. It needs no JAX/XLA.
It targets environments where JAX cannot be installed, mainly Pyodide (WASM), where it runs on jax-js only (a model
jax-js cannot run raises NotImplementedError); in plain Python, for development and tests, it runs on onnxruntime.
Use it as `import jaxort as jax` / `import jaxort.numpy as jnp`, or call `jaxort.install()` so that third-party
libraries doing `import jax` load jaxort instead.
Scope (`docs/developer_guide/decisions/0001_jax_free_stand_in.md`): jaxort stays a reimplementation that needs no
JAX or jaxlib at run time. Running real JAX as the front end belongs to the separate project jaxodide, not here.
Goal (`docs/developer_guide/decisions/0002_memo_on_jax_js.md`): run memo unchanged in the browser on jax-js, with a
light package. Plain Python on onnxruntime is not a goal; on 2026-12-28 the onnxruntime-web fallback was dropped
(step c) and onnxruntime stopped being a dependency (step a; the test extra installs it). Priorities: what memo needs on jax-js, then browser size and speed.
API coverage for its own sake is not a goal, and since 2026-12-28 neither is agreement with JAX's values. Plain Python
is not needed: its tests (on onnxruntime, many compared with JAX) were removed on 2026-12-28 (ADR 0002, step b).

## How it works
1. `jit` traces a function once per combination of argument types.
2. Argument-dependent values (`Traced`) are recorded as ONNX nodes; values that don't depend on arguments (`ConstArray`) are computed eagerly with NumPy.
3. Every recorded value has a leading batch axis B, so `vmap` folds the mapped axis into B and runs once.
4. The graph is serialized by a hand-written protobuf writer (IR 9, opset 18; Pyodide has no `onnx` package).
5. The model runs on jax-js in Pyodide (via `run_sync`), or on onnxruntime in plain Python; sessions are cached by model bytes.

## Layout (src/jaxort, ~10k lines)
- `_trace/` tracing core and the jnp ops; `__init__.py` re-exports what the other modules use (`core.where`, ...)
  - `_array.py` (`Traced`, `ConstArray`), `_graph.py` (the graph being recorded), `_types.py` (aliases, dtypes)
  - `_primitives.py` (casts, broadcasting ops, `_with_vjp`), `_transforms.py` (jit, vmap, eval_shape), `_control.py` (Loop)
  - jnp ops: `_shaping.py`, `_select.py` (`where`), `_elementwise.py`, `_arithmetic.py`, `_reductions.py`,
    `_products.py`, `_indexing.py`, `_assembly.py` (stacking, splitting, grids, `select`), `_sorting.py` (`sort`, `argsort` by TopK); `_special.py` (jax.nn / jax.scipy.special), `_namespace.py` (names taken from NumPy)
- `_ad/` reverse-mode AD over the recorded ONNX graph (grad, hessian; through scan / fixed-count fori_loop)
  - `_values.py` (value lookup, `_sum_to`), `_rules.py` (one VJP rule per ONNX op), `_loops.py` (Loop differentiation),
    `_backward.py` (the backward pass), `_api.py` (grad, value_and_grad, jacrev, hessian)
- `_gamma_grad.py` d(Gamma sample)/d(shape) (`lax.random_gamma_grad`): digamma, an incomplete-gamma series and a continued fraction as ONNX Loops
- `_linalg.py` `jnp.linalg`: Cholesky, triangular solves and LU as ONNX Loops, each with its own VJP rule (`_with_vjp`)
- `_onnx.py` ONNX protobuf writer
- `_runtime.py` ORT execution in plain Python, session cache, `STATS` counters (traces/nodes/bytes/sessions/runs),
  the choice of backend, and the download of checked files (`download_checked`) that `_jax_js.py` uses
- `_plan.py` turns a model into steps with known shapes for runtimes other than onnxruntime (shapes and int64 indices are
  computed ahead with NumPy), and refuses what does not fit; `_jax_js.py` runs plans on jax-js, on WebAssembly or
  WebGPU, and raises NotImplementedError with the reason for a model a plan refuses. It is the backend in Pyodide;
  its files (`JAX_JS_FILES`) are downloaded once, checked against their SHA-256 and run from the checked bytes, and a
  new `JAX_JS_VERSION` needs new hashes (`tests/test_pyodide.py` compares them with node_modules). jax-js regroups
  float sums with constants and its `isnan` fails on GPUs, so `_jax_js.py` works around both: check a new jax-js
  release with `check_edges.py`, also on a GPU (`JAXORT_TEST_FIREFOX=1`, see "Testing changes")
- `_tree.py` pytrees (tuples, lists, dicts in sorted key order, None)
- Public stand-ins: `numpy` (and `numpy.linalg`), `lax`, `random`, `nn`, `scipy.linalg`, `scipy.special`,
  `scipy.stats` (norm, binom, bernoulli, poisson, gamma, beta, expon, uniform, t, dirichlet, multivariate_normal), `tree`, `tree_util`, `typing`

## Semantics vs JAX
- `random`: threefry2x32 (partitionable counter layout) using uint32 ops; bit-exact with JAX. `uniform` exact, `normal` within ~2e-5.
  `gamma` / `loggamma` / `beta` / `dirichlet` run JAX's Marsaglia-Tsang loop per element with JAX's keys (one batched ONNX Loop
  that freezes finished elements), so they agree with JAX to ~2e-5. Their gradient with respect to `a` (implicit
  reparameterization, `_gamma_grad.py`) agrees to ~1e-4 and is more accurate than XLA's float32 for a >= 1e4; samples
  below 1e-38 are not flushed to zero as XLA does. `poisson` runs JAX's Knuth / PTRS loops on one key stream and is
  bit-exact up to rates ~100 (a few draws differ above ~200: float32 rounding in the acceptance test).
- `lax.scan` / `fori_loop` / `while_loop` / `map` → ONNX Loop; outside jit the loop is jitted internally.
- `cond` / `switch` with a traced predicate evaluate all branches and select with `where`; with a concrete predicate only one branch runs.
- Float powers with a known integer exponent (`x ** 2`, `jnp.power(x, np.int32(3))`) are multiplications like `lax.integer_pow`,
  bit-exact with JAX in value and gradient; float exponents use ONNX `Pow`.
- Traced dtypes: float32, int32, int64, uint32, bool (float64 only internally in random and in float32 sums and cumulative sums), like JAX with x64 disabled.
- `jnp` names not implemented fall back to NumPy and raise NotImplementedError on traced values.
- Linear algebra matches JAX's conventions: only the read triangle is used, a non-positive-definite `cholesky` is NaN in
  the lower triangle, `slogdet` of a singular matrix is (0, -inf), `det` is sign * exp(logdet) (the pivot product for n <= 3).

## Not supported yet (roadmap)
- More `jnp` functions on traced values; `jnp.linalg` `eigh` / `svd` / `qr` / `lstsq`
- `cond`/`switch` as real ONNX `If`
- Second derivatives of gamma samples with respect to `a` (they raise; JAX's `grad(grad(...))` raises too, but its
  forward-mode `hessian` works)
- while_loop differentiation (JAX lacks it too; low priority)
- custom_vjp / custom_jvp; devices, sharding, pmap
- float64 / x64 mode
- Removing the per-call input copy (~0.5 ms per 1M elements)

## Performance (4-core Linux CPU)
- First call (trace + export + session): 2–14 ms
- Per call: <0.2 ms for small inputs. At 1M elements, grad and traced `cond` are the slowest cases (grad keeps the forward nodes; `cond` evaluates every branch)
- Factorizations (`cholesky`, LU) loop over rows: ~2 ms for Cholesky at n = 100, ~20 ms at n = 300; LU about 4x that
- `where` is one ONNX Where; since 2026-12-28 it does not keep -0.0 where onnxruntime's Where turns it into +0.0
  (keeping it took three Where nodes, an Equal, an Xor and a Mul, 5.5% of memo's nodes)
- Float `max` / `min` check for nan (onnxruntime and jax-js on WebGPU skip it, JAX propagates it): about 1.4x a plain
  ReduceMax (1.3 ms instead of 0.9 ms along one axis of 1000 x 1000; see `_propagate_nan` in `_trace/_reductions.py`).
  Reviewed and kept on 2026-12-28: on WebGPU, max([nan, nan, nan]) was -inf without it

## Tests
- Only `tests/test_pyodide.py`, since 2026-12-28 (ADR 0002, step b): it runs the scripts in `tests/web/` in Pyodide on
  jax-js (Node.js 22 or newer) and compares their results exactly with snapshots in `tests/web/expected/`
  (`JAXORT_UPDATE_EXPECTED=1` rewrites them; review the diff). It also tests the download and SHA-256 check of jax-js,
  the default backend, and the errors for models jax-js cannot run. pytest only drives it; nothing computes in plain
  Python, and nothing compares with JAX.
- CI: GitHub Actions (`.github/workflows/test.yml`), with `JAXORT_REQUIRE_NODE=1` so that missing tools fail

## Naming
- Use descriptive names (`value`, `dtype`, `treedef`, `batch_ref`), not shorthand (`x`, `dt`, `td`, `ref`).
- Exception: public functions keep JAX's parameter names (`x`, `a`, `xs`, `key`, `f`, `p`, ...) so keyword calls work.

## Types
- Every function annotates its parameters and return value. The shared aliases live in `_trace/_types.py`: `Array`
  (`Traced | ConstArray`, what jnp functions return), `ArrayLike` (what they accept, as in JAX: arrays and scalars, not
  lists), `ConstantLike`, `DTypeLike`, `Axis`, `ShapeLike`, `Shape`.
- `uv run --extra test --with ty ty check` must pass. Where the code knows a value is traced but ty cannot (e.g. after
  `_first_traced(...) is None`), use `typing.cast` with a short comment rather than changing behaviour.

## Workflow for changes
- One issue per commit. Each commit carries its own tests and leaves the full test suite green.
- Commit identity: author and committer are both `yutomi7a <39802664+yutomi7a@users.noreply.github.com>`.
  Do not rely on the machine's git config; commit with
  `git -c user.name=yutomi7a -c user.email=39802664+yutomi7a@users.noreply.github.com commit`.
  Never use a personal email address anywhere in history.
- Commit messages are in English: a short imperative subject, then a body saying what was wrong
  (with a concrete number or example) and how it is fixed. End with a `Co-Authored-By: Claude` trailer.
- Code comments, docstrings, error messages and docs are English only.
- The version is not written in any file: the build takes it from the git tags (hatch-vcs). A wheel built at the tag
  `vX.Y.Z` is X.Y.Z, and one built N commits later is X.Y.(Z+1).devN, so a wheel built from `main` is never
  mistaken for a released one. A push, a new feature or a fix needs no version change; features and fixes collect
  on `main` until the user decides to release them. Never write a version into `pyproject.toml` or
  `src/jaxort/__init__.py` (`__version__` reads the installed metadata), and make no "Bump" or "Start" commits
  (the last were for 0.5.1; 0.4.0 and 0.5.0 were set but never published).
  A release is a tag `vX.Y.Z` on a commit of `main`, made only when the user asks for one. While jaxort is 0.x, a
  release is a patch release (0.5.1), new features included, as JAX does; a minor release (0.6.0) is for breaking
  changes or a milestone, and only when the user asks for one.
  Tagging and publishing are the user's steps: a GitHub release `vX.Y.Z` runs `.github/workflows/publish.yml`, which
  checks that the build carries the tag's version (see `docs/developer_guide/contributing.md#releases`).
- jaxodide (`../jaxodide`) keeps a copy of `_onnx.py` and `_runtime.py`. A fix to either that applies to jaxodide
  too is committed in both projects, and each commit message names the other's commit.
- Stop after every commit. Once a commit is made, report its diff summary and test results and end the turn;
  wait for the user's reply before starting the next change, even when the request named several issues, a plan
  lists the next steps, or the next fix looks obvious. A fix committed in both jaxort and jaxodide (see above) is
  one step: commit it in both, then stop. On 2026-12-23, in both projects, several commits followed one another
  without a reply.
- Do not push.
- Never force-push or rewrite published history.

## Testing changes
- The development machine has 16 GB of memory. Run only tests that can be expected to fit in it, and estimate
  before starting. Run one test command at a time (not several in the background), give pytest-xdist few workers
  (`-n 4` at most), and if a run would not fit, say so instead of starting it. The tests take about a minute.
- Run anything heavy under a memory cap, so that it is killed instead of freezing the desktop:
  `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 <command>`. The machine has 13 GiB of usable RAM,
  60 GB of swap on disk and no OOM daemon, so running out of RAM means thrashing, not a quick kill: on 2026-12-22,
  JAX's own tests run through jaxodide on jaxort's backend, with 8 workers, grew to 11 GB of RAM and 57 GB of swap
  and froze it until a forced restart.
- Why such runs grow: every traced shape is a new model and an onnxruntime session, and each session has its own
  thread pool (5 threads, about 40 MB of address space here). Until the session cache was bounded (`MAX_SESSIONS`,
  64 live sessions over all models), a jitted function kept one session per shape for as long as it lived. Until ef77e5f9 each also kept its CPU memory arena
  (2.6 times its inputs); without it about 4 MB per live session remains, not explained yet. onnxruntime-web keeps
  no buffers per session, but its WebAssembly memory grows to about 3 times the largest run and never shrinks
  (a 93 MB input: 290 MB in onnxruntime-web and 410 MB in Pyodide).
- Before a long run, time one short run and estimate the whole. Output under `/tmp` is lost on a restart.
- Measure memory (RSS) in a fresh process: after other tests, memory the allocator keeps counts as growth. Compare speeds by alternating the variants, at least 5 runs each, and report the median and
  the range.
- Tests (Pyodide + jax-js, Node.js 22 or newer): after `(cd tests/web && pnpm install)`,
  `uv run --extra test pytest -q`. For one-off checks:
  `uv build --wheel -o /tmp/whl . && node tests/web/run_pyodide.mjs /tmp/whl/jaxort-*.whl SCRIPT.py`
  (Node.js 22 needs `--experimental-wasm-jspi` before the script; Node.js 26 rejects it).
- WebGPU: `JAXORT_TEST_FIREFOX=1 uv run --extra test pytest -q tests/test_pyodide.py -k webgpu` runs `check_edges.py` in a
  headless Firefox with a temporary profile. CI has no GPU, so run it by hand when `_plan.py` or `_jax_js.py` change.
- Every file a script downloads is checked against a SHA-256 written in the script before it is used
  (`tests/web/fetch_verified.mjs`); files that uv or pnpm install are checked against their lock files.
  The library does the same for jax-js in the browser (`JAX_JS_FILES` in `_jax_js.py`).
- New tests need not compare against real JAX (ADR 0002, 2026-12-28); what they check follows from what memo needs.
  Include edge inputs: 0, -0, tiny and huge values, inf, -inf, nan, and for integer
  division a divisor of 0 and INT_MIN / -1 (WebAssembly traps on both: jaxort divides by 1 in place of 0, and jax-js's
  division handles -1; in plain Python, onnxruntime traps with SIGFPE on INT_MIN / -1, killing the process, which
  jaxort no longer prevents since 2026-12-28). A comparison with a tolerance hides differences such as XLA's flushing of subnormals.
- Check that each new test fails on the code before the fix.

## Numerical conventions
- Match JAX's conventions, including at non-differentiable points (e.g. `abs'(0) = 1`, `relu'(0) = 0`,
  ties in `maximum` split the gradient in half).
- `where` does not stop NaN gradients: a masked branch with an infinite derivative gives 0 * inf = NaN.
  Make the inputs of each branch safe (mask the argument first) or take the value from a
  `stop_gradient` path and the gradient from a plain formula.
- Prefer formulations that stay accurate in float32 (e.g. compensated `log1p` / `expm1`). Report
  accuracy in ulp or relative error against a float64 reference.
- Results may differ slightly between onnxruntime (CPU) and jax-js; check both when a change depends on kernel
  behaviour.
