# API reference

Functions that exist in JAX link to JAX's documentation, which describes their meaning. This page lists what jaxort
accepts. [API coverage](coverage.md) lists every name.

## Transformations

| Signature | Notes |
|---|---|
| [`jit(f, *, static_argnums=(), static_argnames=())`](https://docs.jax.dev/en/latest/_autosummary/jax.jit.html) | Also usable as a decorator. Other keywords (`donate_argnums`, ...) are ignored. The result has [`export_onnx`](#export_onnxargs). |
| [`vmap(f, in_axes=0, out_axes=0)`](https://docs.jax.dev/en/latest/_autosummary/jax.vmap.html) | `in_axes`: 0 or `None`, or one per argument. `out_axes`: 0. |
| [`grad(fun, argnums=0, has_aux=False)`](https://docs.jax.dev/en/latest/_autosummary/jax.grad.html) | `holomorphic`, `allow_int` and `reduce_axes` are accepted and ignored. |
| [`value_and_grad(fun, argnums=0, has_aux=False)`](https://docs.jax.dev/en/latest/_autosummary/jax.value_and_grad.html) | As `grad`. |
| [`jacrev(fun, argnums=0, has_aux=False)`](https://docs.jax.dev/en/latest/_autosummary/jax.jacrev.html) | `jacobian` and `jacfwd` are the same function. |
| [`hessian(fun, argnums=0)`](https://docs.jax.dev/en/latest/_autosummary/jax.hessian.html) | `has_aux` is ignored: every output is differentiated. |
| [`eval_shape(f, *args)`](https://docs.jax.dev/en/latest/_autosummary/jax.eval_shape.html) | Describe inputs with `ShapeDtypeStruct(shape, dtype)`. |
| [`typeof(x)`](https://docs.jax.dev/en/latest/_autosummary/jax.typeof.html) | A `ShapedArray`: shape, dtype, `weak_type` (False for traced values), and the `sharding` of one device, whose mesh has no axes. |
| [`stop_gradient(x)`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.stop_gradient.html) | Also as `lax.stop_gradient`. |
| [`custom_vjp(fun, nondiff_argnums=())`](https://docs.jax.dev/en/latest/_autosummary/jax.custom_vjp.html) | With `defvjp(fwd, bwd)`. `symbolic_zeros` is not supported. |
| [`custom_jvp(fun, nondiff_argnums=())`](https://docs.jax.dev/en/latest/_autosummary/jax.custom_jvp.html) | With `defjvp(jvp)` or `defjvps(*jvps)`, for reverse mode. `symbolic_zeros` is not supported. |

## Modules

| Module | Stands in for | Guide |
|---|---|---|
| `jaxort.numpy` | [`jax.numpy`](https://docs.jax.dev/en/latest/jax.numpy.html) | [Arrays](../user_guide/arrays.md) |
| `jaxort.numpy.linalg` | `jax.numpy.linalg` | [Linear algebra](../user_guide/linalg_and_stats.md) |
| `jaxort.lax` | [`jax.lax`](https://docs.jax.dev/en/latest/jax.lax.html) | [Control flow](../user_guide/control_flow.md) |
| `jaxort.random` | [`jax.random`](https://docs.jax.dev/en/latest/jax.random.html) | [Random numbers](../user_guide/random.md) |
| `jaxort.nn` | [`jax.nn`](https://docs.jax.dev/en/latest/jax.nn.html) | [Special functions](../user_guide/linalg_and_stats.md#jaxscipyspecial-and-jaxnn) |
| `jaxort.scipy.linalg`, `.special`, `.stats` | [`jax.scipy`](https://docs.jax.dev/en/latest/jax.scipy.html) | [Linear algebra and statistics](../user_guide/linalg_and_stats.md) |
| `jaxort.tree`, `jaxort.tree_util` | [`jax.tree`](https://docs.jax.dev/en/latest/jax.tree.html), `jax.tree_util` | [Pytrees](../user_guide/transformations.md#pytrees) |
| `jaxort.dtypes` | [`jax.dtypes`](https://docs.jax.dev/en/latest/jax.dtypes.html) (`result_type`, `canonicalize_dtype`, `issubdtype`, `float0`, `prng_key`, ...) | [Arrays](../user_guide/arrays.md) |
| `jaxort.core` | [`jax.core`](https://docs.jax.dev/en/latest/jax.core.html): `Tracer` only, for `isinstance` checks | |
| `jaxort.sharding` | [`jax.sharding`](https://docs.jax.dev/en/latest/jax.sharding.html): `Sharding`, `NamedSharding`, `PartitionSpec` and `AbstractMesh` of one device, for annotations and `jax.typeof` | |
| `jaxort.flatten_util` | [`jax.flatten_util`](https://docs.jax.dev/en/latest/jax.flatten_util.html) (`ravel_pytree`) | [Pytrees](../user_guide/transformations.md#pytrees) |
| `jaxort.typing` | [`jax.typing`](https://docs.jax.dev/en/latest/jax.typing.html) | `ArrayLike`, `DTypeLike` |

### `jax.lax` operators

Besides control flow (`scan`, `fori_loop`, `while_loop`, `map`, `cond`, `switch`, `select`), `lax` has the elementwise
operators (`add`, `mul`, `exp`, `eq`, `shift_left`, ...), `div` and `rem` (which truncate toward zero), `clamp`,
`integer_pow`, `rsqrt`, `cumsum`, `dot`, `reduce_sum`, `reduce_max`, `reduce_min`, shape operations (`reshape`,
`transpose`, `broadcast`, `expand_dims`, `squeeze`, `concatenate`), `dynamic_slice` (with traced starts, clamped as in
JAX) and `convert_element_type`.

`lax.Precision` (`DEFAULT`, `HIGH`, `HIGHEST`, and JAX's names such as `"highest"`) is accepted as `precision=` by
`jnp.dot`, `matmul`, `vdot`, `tensordot`, `inner`, `vecdot` and `einsum`, and checked as JAX checks it. jax-js computes
float32 products in float32 whatever the precision, as JAX does on CPU, so it changes nothing else.
`preferred_element_type=` is accepted and ignored. There is no `lax.DotAlgorithm`.

`lax.full`, `lax.full_like` and `lax.iota` build constants: their fill value and sizes cannot be traced.

### `jax.random` distributions

| Signature | Notes |
|---|---|
| [`gamma(key, a, shape=None, dtype=None)`](https://docs.jax.dev/en/latest/_autosummary/jax.random.gamma.html) | Gamma with unit scale, one while loop for all elements; float32 by default. `method='exact'` only; differentiable once with respect to `a`. |
| [`loggamma(key, a, shape=None, dtype=None)`](https://docs.jax.dev/en/latest/_autosummary/jax.random.loggamma.html) | Logarithm of a Gamma sample, accurate for small `a`. |
| [`beta(key, a, b, shape=None, dtype=None)`](https://docs.jax.dev/en/latest/_autosummary/jax.random.beta.html) | Beta distribution; float32 by default. |
| [`dirichlet(key, alpha, shape=None, dtype=None)`](https://docs.jax.dev/en/latest/_autosummary/jax.random.dirichlet.html) | Normalizes Gamma samples along the final axis. |
| [`poisson(key, lam, shape=None, dtype=None)`](https://docs.jax.dev/en/latest/_autosummary/jax.random.poisson.html) | Integer counts; int32 by default. `method='exact'` only. |
| [`choice(key, a, shape=(), replace=True, p=None, axis=0)`](https://docs.jax.dev/en/latest/_autosummary/jax.random.choice.html) | Weighted `replace=False` is supported for a one-dimensional probability vector along axis 0, and matches JAX bit for bit. |

`gamma`, `loggamma`, `beta` and `dirichlet` use JAX's algorithm and keys, so their samples agree with JAX's to about 2e-5.
`poisson` agrees bit for bit up to rates of about 100; above that float32 rounding in the acceptance test can change a few draws.

## jaxort only

These have no counterpart in JAX.

### `install()`

Makes `import jax`, `import jax.numpy` and the other module names above load jaxort. Removes already-imported `jax`
and `memo` modules.

### `uninstall()`

Restores the modules as they were before `install()`.

### `await init_jax_js(url=JAX_JS_URL, device="auto")`

Pyodide only. Loads [jax-js](https://github.com/ekzhang/jax-js), the backend there, ahead of the first computation.
`device` is `"wasm"`, `"webgpu"`, or `"auto"`, which uses WebGPU for models on large grids. Raises `RuntimeError` if a
file cannot be downloaded or differs from its SHA-256 in `jaxort._jax_js.JAX_JS_FILES`. A model that jax-js cannot run
raises `NotImplementedError`. See [jax-js and WebGPU](../user_guide/browser.md#jax-js-and-webgpu).

### `export_onnx(*args)`

Method of a jitted function; also takes keyword arguments. Returns the ONNX model for this argument signature as
`bytes`, or `None`. It needs no backend, so it works in plain Python too. See
[ONNX export](../user_guide/onnx_and_runtime.md#exporting-a-model).

### `get_backend()`, `set_backend(backend)`

The object that loads and runs models: jax-js in Pyodide. Plain Python has none: there `get_backend()` raises
`RuntimeError` unless `set_backend` has installed one. See
[Backends](../user_guide/onnx_and_runtime.md#backends).

### `STATS`

Counters of traces, nodes, bytes, programs (compiled by jax-js) and runs. See [Counters](../user_guide/onnx_and_runtime.md#counters).
