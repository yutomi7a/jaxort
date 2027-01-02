# Arrays and `jax.numpy`

JAX's guide: [Arrays and `jax.numpy`](https://docs.jax.dev/en/latest/101/arrays.html).

```python
import jaxort as jax
import jaxort.numpy as jnp

x = jnp.arange(6.0).reshape(2, 3)
column_sums = jnp.sum(x, axis=0)     # [3. 5. 7.]
selected = jnp.where(x > 2, x, 0.0)
```

## Two kinds of array

- **Outside transformations**, and for values that do not depend on a function's arguments, an array is a subclass of
  `numpy.ndarray`. It works with NumPy, `float()`, `.tolist()` and plotting libraries without conversion. Unlike a JAX
  array, it **can be modified in place**; do not do this in code that should also run on JAX.
- **Inside `jit`, `grad` or `vmap`**, a value that depends on the arguments is a *traced* value. It has a shape and a
  dtype but no data.

`jax.Array` is `numpy.ndarray`. Use `jax.typing.ArrayLike` and `DTypeLike` in annotations, as in JAX. A traced
value is not a `numpy.ndarray`, so `isinstance(x, jax.Array)` is `False` for it, where JAX gives `True`.

## Which functions work on traced values

jaxort implements a part of `jax.numpy` for traced values. The other names are NumPy's own functions: they work on
constants, and raise `NotImplementedError` on traced values.

```python
middle = jnp.median(x)               # fine: x is a constant
```

<!-- jaxort only -->
```python
def middle_of(v):
    return jnp.median(v)

try:
    jax.jit(middle_of)(x)
except NotImplementedError as error:
    message = str(error)             # jnp.median on a traced value is not supported yet
```

The full list is in [API coverage](../reference/coverage.md).

## Methods of traced arrays

Traced values have fewer methods than JAX arrays. These work:

`astype`, `flatten`, `max`, `mean`, `min`, `ravel`, `reshape`, `squeeze`, `sum`, `transpose`, `T`, the arithmetic,
comparison and bit operators, `@`, indexing, `len` and iteration.

For anything else, call the `jnp` function: write `jnp.clip(x, 0, 1)` rather than `x.clip(0, 1)`, and likewise for
`prod`, `var`, `std`, `any`, `all`, `argmax`, `argmin`, `cumsum`, `dot`, `round`, `swapaxes`, `repeat`, `take` and
`diagonal`.

## Dtypes

jaxort behaves like JAX with its default [64-bit mode off](https://docs.jax.dev/en/latest/101/default_dtypes.html):

- Traced values are `float32`, `int32`, `uint32` or `bool`. `float64` and `int64` inputs are narrowed to 32 bits, and
  so are smaller float and integer types.
- As in JAX, an `int64` or `uint64` NumPy array passed to a `jnp` function is narrowed before it is used, wrapping
  around (`2**40 + 5` becomes `5`), also when the result is computed eagerly. The comparison operators of an eager
  jaxort array (`==`, `<`, ...) are the exception: they compare exactly, as NumPy does, so that NumPy's testing
  functions work on jaxort arrays.
- There is no x64 mode.
- Mixed operations follow JAX's [type promotion](https://docs.jax.dev/en/latest/101/type_promotion.html) for these
  types (for example `int32 / int32` is `float32`, `uint32 + 1` stays `uint32`). `jnp.result_type` and
  `jax.dtypes.result_type` give the dtype that operands promote to, also for traced values, and
  `jax.dtypes.canonicalize_dtype` the dtype that jaxort gives an array of a dtype (`float64` to `float32`).
- There is no `bfloat16` and no typed random key: keys are `uint32` arrays, as `jax.random.PRNGKey` makes them in JAX,
  so `jnp.issubdtype(key.dtype, jax.dtypes.prng_key)` is False.

## Indexing

```python
def pick(v, row):
    return v[row], v[:, 1:], v[..., 0], v[jnp.array([1, 0])]

picked = jax.jit(pick)(x, 1)
```

| Index | Constant array | Traced value |
|---|---|---|
| integers, slices, `...`, `None`, integer arrays | yes | yes |
| a traced integer or integer array | yes | yes |
| a traced index together with a slice (`x[:, i]`) | | **no** |
| a traced slice bound (`x[:n]`) | | no (not in JAX either) |
| a traced boolean mask (`x[x > 0]`) | | no: raises `IndexError` (as in JAX) |

A traced boolean mask selects a number of elements that is only known at run time, so indexing with one raises an
`IndexError`, as JAX's `NonConcreteBooleanIndexError` does. A constant mask works. Use `jnp.where` to keep the shape
instead:

```python
positive_total = jax.jit(lambda v: jnp.sum(jnp.where(v > 2, v, 0.0)))(x)
```

A negative index counts from the end. A traced index that is still out of bounds is clamped into its axis, as in JAX:
`x[0, i]` with `i = 5` on an axis of size 3 reads `x[0, 2]`.

## Updating arrays

`x.at[key].set(values)` and `x.at[key].add(values)` are the `.at` operations. They work on constants and on traced values:

```python
ones_at_start = jnp.zeros(3).at[0].set(1.0)

def set_element(v, index, value):
    return v.at[index].set(value)

updated = jax.jit(set_element)(jnp.zeros(3), 1, 5.0)     # [0. 5. 0.]
counts = jax.jit(lambda i: jnp.zeros(3).at[i].add(1.0))(jnp.array([0, 2, 2]))  # [1. 0. 2.]
```

The key, the array and the values may each be traced. As in JAX, a negative traced index counts from the end and an update
whose traced index is out of range is dropped. Several updates to one element keep the last one. A traced index cannot be
mixed with a slice (`x.at[i, 1:]`); use `jnp.where` with a mask there. With constants only, an index out of bounds raises
`IndexError`.

`add` adds every update, also several to one element. When the array or the values are traced, an index out of range drops
its update as in JAX, in a constant key of integers too (a key with a slice raises `IndexError` for it). Booleans raise
`TypeError`, as in JAX.

`set` is recorded as `where` over the elements, so it costs O(size of `x`) per update; `add` is one ONNX
`ScatterElements`. Both are differentiable with respect to both `x` and `values`.
