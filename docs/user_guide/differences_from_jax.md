# Differences from JAX

This page plays the role of JAX's "sharp bits" for code that moves from JAX to jaxort. Compared with JAX 0.12.1.

## Silent differences

These run without an error but do not do what JAX does. Check for them first.

| Code | JAX | jaxort | Write instead |
|---|---|---|---|
| gradient through a traced `lax.cond` / `switch` whose untaken branch has an infinite derivative | finite | **NaN** | [mask the branch input](control_flow.md#gradients-through-a-traced-cond-or-switch) |
| `hessian(f, has_aux=True)` | returns `(hessian, aux)` | differentiates `aux` too | `jacrev(jacrev(f, has_aux=True), has_aux=True)` |
| assigning into a result, `y[0] = 1` | raises | modifies it | `y.at[0].set(1)` |
| a Python int passed to `jit`, or `jnp.asarray(2)`, with a `uint32` value (weak types are not kept) | `uint32` | `int32` | `np.uint32(2)` |
| `isinstance(jnp.ones(3), jax.core.Tracer)` inside `jit` (a value that depends on no argument) | `True` | `False`: computed right away, as a constant | test the arguments |
| `isinstance(x, jax.Array)` (or `jnp.ndarray`) on a traced value | `True` | `False` | `hasattr(x, "shape")`, or test for what is not an array |

## Arrays and indexing

| | jaxort |
|---|---|
| array type | `numpy.ndarray` subclass outside transformations; traced values are not instances of it |
| methods of traced values | [a subset](arrays.md#methods-of-traced-arrays); use the `jnp` function |
| `jnp` functions not implemented for traced values (`median`, `interp`, `searchsorted`, ...) | [constants only](../reference/coverage.md#jaxnumpy) |
| `.at[...]` | only `set` and `add`; with constants only, out of bounds raises (JAX drops the update); a traced index cannot be mixed with a slice |
| traced index with a slice, `x[:, i]` | not supported |
| `jnp.dot` on traced values | 1-D and 2-D only (use `@` for stacks of matrices) |
| 64-bit types | none; no x64 mode |
| 8- and 16-bit types, `bfloat16` | the 8- and 16-bit types become `int32` or `float32` (also in `jax.dtypes.canonicalize_dtype`); no `bfloat16` |
| typed random keys (`jax.random.key`, `jax.dtypes.prng_key`) | keys are `uint32` arrays, as `PRNGKey` makes them |

## Transformations

| | jaxort |
|---|---|
| `vmap` | `in_axes` 0 or `None`, `out_axes` 0 |
| Python `if` on a differentiated value | not allowed, even without `jit` |
| `jacfwd` | computed in reverse mode |
| `hessian` of a `gamma`, `loggamma`, `beta` or `dirichlet` sample in its shape parameter | [raises](random.md#available-distributions) |
| `jax.vjp`, `jax.jvp`, `linearize` | not available |
| `custom_vjp` | the output is `fwd`'s wherever the arguments are traced, not only under `grad`; no `symbolic_zeros` |
| `custom_jvp` | its rule serves reverse mode only (there is no forward mode); the value is the function's, also under `value_and_grad`, where JAX gives the rule's; no `symbolic_zeros` |
| `precision=` of the products | every precision computes float32 in float32 (as JAX on CPU); no `lax.DotAlgorithm` |
| `preferred_element_type=` of the products | accepted and ignored |
| `checkpoint` / `remat`, `pure_callback`, `debug`, `make_jaxpr`, `config` | not available |
| `tree_util.register_dataclass`, `register_static` | not available (`register_pytree_node` and the like are) |
| `block_until_ready` | not available (calls are synchronous) |
| devices, sharding, `pmap` | not available; `jax.typeof(x).sharding` is that of one device (a mesh without axes), and `jax.sharding` has only its classes (`Sharding`, `NamedSharding`, `PartitionSpec`, `AbstractMesh`) |

`cond` and `switch` with a traced predicate compute every branch, so put no work in a branch that you rely on being
skipped.

## Random numbers

Keys are plain `uint32` arrays, only threefry2x32 is available, and some distributions are missing: see
[Random numbers](random.md).

## Numerical agreement

Until 2026-12-28 the tests compared jaxort with real JAX, bit for bit where possible. Agreement with JAX's values is
no longer a goal, and what follows was measured then, not tested since.

- **Bit for bit**: the integer random functions, `poisson` (rates up to about 100) and `uniform` on `[0, 1)`; float powers with a known integer exponent
  (`x ** 2`, `jnp.power(x, 3)`) in value, gradient and second derivative. `where` was too until 2026-12-28; it no
  longer keeps `-0.0`, and may give `+0.0` where JAX gives `-0.0`.
- **Within rounding**: `normal`, `gamma`, `loggamma`, `beta`, `dirichlet` and the continuous transforms built from the same
  uniform samples, usually to about 2e-5.
- **Float32 rounding in acceptance tests**: `poisson` rejection sampling compares log probabilities that reach 1e6, so for
  rates above a few hundred a few draws differ from JAX's (about 1 in 5000 at 1000, a few percent at 1e5).
- **XLA fusions**: XLA sometimes fuses `a * b + c` into one multiply-add, depending on the CPU and on how the
  expression is compiled. jaxort cannot follow that, so such results can differ by a few ulp, and iterative
  computations accumulate it (an HMC chain differs by about 3e-5).
- **Subnormal numbers**: XLA on CPU flushes them to zero. jax-js keeps them on WebAssembly and flushes them on WebGPU.

## Constant-only functions follow NumPy

A `jnp` name that jaxort does not implement is NumPy's function. On constants it follows NumPy, which can differ from
JAX, for example in out-of-bounds behavior. Array results are narrowed to 32-bit dtypes.

## Error messages

| Message | Meaning |
|---|---|
| `jnp.NAME on a traced value is not supported yet` | NumPy fallback reached inside a transformation |
| `traced value used in Python control flow` | `if`, `while`, `bool()` on a traced value: use `lax` control flow or `static_argnums` |
| `mixing slices and traced indices` | `x[:, i]` with traced `i`: transpose, then index the leading axis |
| `'Traced' object has no attribute 'NAME'` | use `jnp.NAME(x)` |

JAX's [error reference](https://docs.jax.dev/en/latest/101/errors.html) explains the tracing concepts; the messages
themselves differ.
