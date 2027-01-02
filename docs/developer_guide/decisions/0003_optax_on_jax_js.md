# ADR 0003: jaxort runs optax too

- Status: accepted
- Date: 2027-01-02
- Widens [ADR 0002](0002_memo_on_jax_js.md): memo stays the first target; optax is added below it, and below size and
  speed. Everything else in ADR 0002 stands.

## Context

ADR 0002 made memo the only library that jaxort is meant to run. On 2027-01-02, optax 0.2.9 and flax 0.12.12 were
imported on top of jaxort (`jaxort.install()`, no JAX installed) in plain Python, and their training steps were traced
and exported to ONNX (nothing computes in plain Python, so none of this ran on jax-js):

- optax uses 195 names of `jax`, of which jaxort lacks 30; 9 of them are needed to import it: `custom_vjp`,
  `custom_jvp`, `lax.Precision`, `flatten_util`, `tree_util.register_pytree_node_class` and the key types of
  `tree_util` (`DictKey`, `GetAttrKey`, `SequenceKey`, `FlattenedIndexKey`). optax no longer depends on chex.
- With stand-ins for those names, and for a few gaps on traced values (`jax.core.Tracer`, `jnp.result_type`,
  `jnp.isrealobj`, `.real`, `.imag`, `.conj`, `vdot(precision=)`, `tree_reduce(initializer=)`, and
  `isinstance(value, jax.Array)`, which is False for traced values because `jax.Array` is `numpy.ndarray`), the steps
  of `sgd`, `adam`, `adamw`, `lion` and `chain(clip_by_global_norm, adam)` under `jit(grad(...))` were traced.
  `adafactor` and `lbfgs` needed more. The stand-ins for `custom_vjp` and `custom_jvp` ignored the rules, which
  changes results (`scale_gradient`, for one).
- flax uses 361 names, of which jaxort lacks 114. `flax.linen` lacks 25 to import, mostly `jax.nn.initializers` and
  activations. Its lifted transforms (`nn.scan`, ...) build and evaluate jaxprs with `jax.interpreters.partial_eval`,
  which a reimplementation without jaxprs cannot provide; `flax.nnx` lacks 50 names, many of them JAX internals
  (`jax.new_ref`, `jax._src`, `jax.extend`, `jax.api_util`). Running real JAX as the front end is jaxodide's direction
  (ADR 0001).

## Decision

jaxort's targets are **memo and optax**, in the browser (Pyodide) on jax-js. optax's optimizers, composed and
applied to pytrees of parameters inside `jit(grad(...))` as optax's documentation shows, should run unchanged.

- **Priorities** (ADR 0002's, with optax added last):
  1. what memo needs and does not run
  2. download size, start-up time and speed in the browser
  3. what optax needs and does not run

  Where what optax needs would make the download or the start-up noticeably heavier, or memo slower, it waits.
- **What optax needs is implemented, not stubbed**: a name that exists only so that an import succeeds, but does
  something other than JAX's (a `custom_vjp` that ignores its rule), is not added. A name whose JAX meaning has no
  counterpart in jaxort (devices, sharding) is added only where optax needs it to import or to run on one device.
- **flax is not a target.** `flax.linen` without its lifted transforms may be looked at later, as a separate
  decision.
- optax is installed in Pyodide without its dependencies (`micropip.install("optax", deps=False)`: it requires jax
  and jaxlib) and imported after `jaxort.install()`.

## Consequences

- The work starts with the names optax needs to import, one change each: the key paths of pytrees, `custom_vjp`
  (on `_with_vjp`), `custom_jvp` (reverse mode through the rule, which is linear in the tangents), `jax.Array` as a
  type that traced values are instances of, then the smaller gaps listed in Context.
- A test that runs optax in Pyodide needs optax's wheel there, checked against its SHA-256 like every other download
  of the tests. Done on 2027-01-02: `tests/web/check_optax.py` trains with `adam`, `adamw` and `sgd` (with and
  without momentum) on jax-js, with optax 0.2.9 and absl-py 2.5.1 (which optax imports) installed by
  `run_pyodide.mjs` with `JAXORT_WITH_OPTAX=1`. Pyodide's Python 3.12 evaluates annotations at import, which CPython
  3.14 defers: that is how `jax.sharding.Sharding` came up there only.
