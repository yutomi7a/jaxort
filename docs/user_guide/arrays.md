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

`jax.Array` is `numpy.ndarray`. Use `jax.typing.ArrayLike` and `DTypeLike` in annotations, as in JAX.

## Which functions work on traced values

jaxort implements a part of `jax.numpy` for traced values. The other names are NumPy's own functions: they work on
constants, and raise `NotImplementedError` on traced values.

```python
table = jnp.einsum("ij->j", x)       # fine: x is a constant
```

<!-- jaxort only -->
```python
def column_sums_einsum(v):
    return jnp.einsum("ij->j", v)

try:
    jax.jit(column_sums_einsum)(x)
except NotImplementedError as error:
    message = str(error)             # jnp.einsum on a traced value is not supported yet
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
- There is no x64 mode.
- Mixed operations follow JAX's [type promotion](https://docs.jax.dev/en/latest/101/type_promotion.html) for these
  types (for example `int32 / int32` is `float32`, `uint32 + 1` stays `uint32`).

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
| a traced boolean mask (`x[x > 0]`) | | **never use it**, see below |

**Do not index a traced value with a boolean mask.** JAX raises `NonConcreteBooleanIndexError`; jaxort currently
treats the mask as the integers 0 and 1 and **returns a wrong array without an error**. Use `jnp.where` to keep the
shape instead:

```python
positive_total = jax.jit(lambda v: jnp.sum(jnp.where(v > 2, v, 0.0)))(x)
```

A traced index that is out of bounds raises an onnxruntime error, where JAX clamps it. A negative index counts from
the end in both.

## Updating arrays

`x.at[key].set(values)` works on constant arrays only, and is the only `.at` operation:

```python
ones_at_start = jnp.zeros(3).at[0].set(1.0)
```

Inside a traced function, build the result with `jnp.where`:

```python
def set_element(v, index, value):
    return jnp.where(jnp.arange(v.shape[0]) == index, value, v)

updated = jax.jit(set_element)(jnp.zeros(3), 1, 5.0)     # [0. 5. 0.]
```
