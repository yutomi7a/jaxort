# Control flow

JAX's guide: [Control flow and logical operators with `jit`](https://docs.jax.dev/en/latest/201/control-flow.html).

```python
import jaxort as jax
import jaxort.numpy as jnp
```

## Loops

`scan`, `fori_loop`, `while_loop` and `map` become one ONNX `Loop` node: the body is traced once, whatever the number
of iterations. This also holds when they are called outside `jit`.

```python
def cumulative(carry, x):
    carry = carry + x
    return carry, carry

total, partials = jax.lax.scan(cumulative, 0.0, jnp.arange(5.0))
factorial = jax.lax.fori_loop(1, 6, lambda i, acc: acc * i, 1)                       # 120
halved = jax.lax.while_loop(lambda v: v > 1.0, lambda v: v / 2.0, 40.0)              # 0.625
squares = jax.lax.map(lambda v: v * v, jnp.arange(4.0))
```

- The carry must keep its structure, shapes and dtypes, as in JAX: a body that changes a dtype raises TypeError. As
  in JAX, an initial carry that is a Python int or float is weakly typed and takes the dtype the body gives it
  (`fori_loop(0, 3, lambda i, c: c + x, 0)` with a float32 `x` is float32). jaxort has no weak arrays, so two cases
  differ: `jnp.asarray(0)` as initial carry, which is weak in JAX, raises instead; and inside the body the carry is
  int32, so `c + u` with a uint32 `u` stays int32 (uint32 in JAX). A Python scalar passed to a `jit` function is
  int32 or float32 there, not weak.
- `scan` supports `length` and `reverse`; `unroll` is ignored.
- `map` does not take `batch_size`.
- Under `vmap`, a `while_loop` runs until every batch element is finished; finished elements keep their value.

| Loop | `grad` |
|---|---|
| `scan`, `map` | yes |
| `fori_loop` with concrete bounds | yes |
| `fori_loop` with a traced bound, `while_loop` | no (nor in JAX) |

A plain Python `for` loop over a number known at trace time also works; it is unrolled into the graph.

## Conditionals

```python
def signed_square(x):
    return jax.lax.cond(x > 0, lambda v: v * v, lambda v: -v * v, x)

def apply_op(index, x):
    return jax.lax.switch(index, [jnp.sin, jnp.cos, jnp.exp], x)

a = jax.jit(signed_square)(-3.0)
b = jax.jit(apply_op)(1, 0.0)
c = jax.jit(lambda v: jnp.where(v > 0, v, -v))(jnp.array([-1.0, 2.0]))
```

With a concrete predicate only the chosen branch runs. With a **traced** predicate jaxort computes **every** branch
and selects the result, as JAX does for a `cond` under `vmap`.

### Gradients through a traced `cond` or `switch`

Because every branch is computed, a branch that is not taken can still spoil the gradient: if its derivative is
infinite or NaN at the given input, the gradient is NaN. JAX, outside `vmap`, only runs the taken branch.

<!-- jaxort only -->
```python
def unsafe(x):
    return jax.lax.cond(x > 0, jnp.sqrt, lambda v: v * 0.0, x)

nan_gradient = jax.grad(unsafe)(-1.0)     # nan in jaxort, 0.0 in JAX
```

Make the input of each branch safe before the branch uses it:

```python
def safe(x):
    positive = jnp.where(x > 0, x, 1.0)
    return jax.lax.cond(x > 0, lambda: jnp.sqrt(positive), lambda: x * 0.0)

zero_gradient = jax.grad(safe)(-1.0)      # 0.0
```

The same applies to `jnp.where`, in JAX as well as in jaxort.
