# Transformations: `jit`, `grad`, `vmap`

JAX's guides: [Transformations](https://docs.jax.dev/en/latest/101/transformations.html),
[Just-in-time compilation](https://docs.jax.dev/en/latest/201/jit.html),
[Pytrees](https://docs.jax.dev/en/latest/101/pytrees.html).

## `jax.jit`

```python
import jaxort as jax
import jaxort.numpy as jnp

@jax.jit
def scale(x, factor):
    return x * factor

a = scale(jnp.arange(3.0), 2.0)      # traces
b = scale(jnp.arange(3.0), 5.0)      # same shapes and dtypes: runs the same model
```

A function is traced once per combination of pytree structure, leaf shapes, leaf dtypes and static argument values.

A Python `if` or `while` cannot depend on a traced value. Mark the argument static, or use
[`lax` control flow](control_flow.md):

```python
def power(x, n):
    result = x
    for _ in range(n - 1):
        result = result * x
    return result

power_jit = jax.jit(power, static_argnums=1)    # one model per value of n
cubed = power_jit(jnp.arange(3.0), 3)
```

Arguments may also be passed by keyword. As in JAX, `static_argnames=("n",)` marks an argument static by name, and an
argument named in either `static_argnums` or `static_argnames` stays static whether it is passed by position or by
keyword.

## `jax.grad`

Reverse-mode differentiation of a function that returns a floating-point scalar.

```python
def f(x, y):
    return jnp.sum(x ** 2 * y)

x = jnp.array([1.0, 2.0])
y = jnp.array([3.0, 4.0])

dx = jax.grad(f)(x, y)                              # [ 6. 16.]
dx2, dy = jax.grad(f, argnums=(0, 1))(x, y)
value, dx3 = jax.value_and_grad(f)(x, y)
second = jax.hessian(f)(x, y)                       # 2x2
jac = jax.jacrev(lambda v: jnp.sin(v) * v[0])(x)    # 2x2
```

- `argnums` works as in JAX, and so does `has_aux`, except in `hessian`, which ignores it. Arguments may be pytrees.
- Second derivatives work: `jax.hessian`, `jax.grad(jax.grad(f))`.
- `jacobian` and `jacfwd` are `jacrev`: the values are JAX's, computed in reverse mode with one backward pass per
  output element. Forward mode (`jax.jvp`) and `jax.vjp` are not available.
- `scan` and `fori_loop` with a fixed trip count can be differentiated; `while_loop` cannot, as in JAX.
- `jax.stop_gradient` works.
- `custom_vjp` and `custom_jvp` are not available.

`grad` traces the function before differentiating it, so a Python `if` cannot depend on a differentiated value. In
JAX it can, when `grad` is used without `jit`. Arguments that are not differentiated and are plain Python numbers stay
concrete, so they can drive an `if` or a recursion depth:

```python
def tower(x, depth):
    return x if depth == 0 else tower(jnp.sin(x), depth - 1)

slope = jax.grad(tower)(1.0, 3)
```

## `jax.vmap`

```python
def dot(a, b):
    return jnp.sum(a * b)

batch_a = jnp.arange(6.0).reshape(2, 3)
batch_b = jnp.ones((2, 3))

dots = jax.vmap(dot)(batch_a, batch_b)                              # [ 3. 12.]
shared = jax.vmap(dot, in_axes=(0, None))(batch_a, jnp.ones(3))
per_example = jax.jit(jax.vmap(jax.grad(dot), in_axes=(0, None)))(batch_a, jnp.ones(3))
```

`vmap` does not loop: the mapped axis is folded into the model's batch axis, and the function runs once.

Only `in_axes` of 0 or `None` and `out_axes=0` are supported. To map another axis, move it to the front with
`jnp.moveaxis` first.

## `jax.eval_shape`

Traces a function to get the shapes and dtypes of its result without computing it:

```python
described = jax.eval_shape(lambda v: v.sum(axis=0), jax.ShapeDtypeStruct((4, 3), jnp.float32))
result_shape = described.shape       # (3,)
```

## Pytrees

Arguments and results of the transformations may be nested tuples, named tuples, lists, dicts and `None`, as in
[JAX](https://docs.jax.dev/en/latest/101/pytrees.html). Dicts are traversed in sorted key order.

```python
params = {"w": jnp.ones(3), "b": jnp.zeros(())}
doubled = jax.tree.map(lambda leaf: 2 * leaf, params)
leaves, structure = jax.tree.flatten(doubled)
```

Key paths are those of JAX: `jax.tree_util.tree_leaves_with_path(params)` gives `((DictKey(key='b'),), ...)` for
each leaf, and `jax.tree_util.keystr` writes a path as `['b']`. A tuple or list gives `SequenceKey`, a dict `DictKey`
and a named tuple `GetAttrKey`. `tree_flatten_with_path`, `tree_map_with_path` (and `jax.tree.flatten_with_path`,
`leaves_with_path`, `map_with_path`) work the same way.

Custom classes cannot be registered as pytree nodes; they are treated as leaves.
