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
- `jax.custom_vjp` and `jax.custom_jvp` work as in JAX (see below).

`grad` traces the function before differentiating it, so a Python `if` cannot depend on a differentiated value. In
JAX it can, when `grad` is used without `jit`. Arguments that are not differentiated and are plain Python numbers stay
concrete, so they can drive an `if` or a recursion depth:

```python
def tower(x, depth):
    return x if depth == 0 else tower(jnp.sin(x), depth - 1)

slope = jax.grad(tower)(1.0, 3)
```

`jax.custom_vjp` gives a function a gradient rule of its own, as in JAX: `fwd` returns the output and the residuals
that `bwd` needs, and `bwd` returns one cotangent per argument (None for a zero), with the arguments in
`nondiff_argnums` first. Outputs and arguments may be pytrees, and the result can be differentiated again.

```python
@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def clip_gradient(bound, x):
    return x

clip_gradient.defvjp(lambda bound, x: (x, None), lambda bound, residuals, g: (jnp.clip(g, -bound, bound),))
slope = jax.grad(lambda x: clip_gradient(0.5, x) ** 2)(3.0)  # 0.5 rather than 6
```

Where its arguments are traced (inside `jit`, `grad` or `vmap`), the output is `fwd`'s even when no gradient is taken;
JAX calls the function itself then. `symbolic_zeros` is not supported.

`jax.custom_jvp` gives a function a derivative rule as a JVP: `jvp(primals, tangents)` returns the output and its
tangent, linear in the tangents (`defjvps` takes one rule per argument). jaxort has no forward mode, so the rule serves
`grad` and the rest of reverse mode: jaxort records it in the backward pass and differentiates its tangent output with
respect to the tangents. A function without a gradient records nothing more than itself.

```python
@jax.custom_jvp
def log1pexp(x):
    return jnp.log(1.0 + jnp.exp(x))

@log1pexp.defjvp
def log1pexp_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    return log1pexp(x), x_dot * (1.0 - 1.0 / (1.0 + jnp.exp(x)))

slope = jax.grad(log1pexp)(100.0)  # 1.0; the chain rule gives nan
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

A class becomes a pytree node when it is registered, as in JAX: with `jax.tree_util.register_pytree_node(Class,
flatten, unflatten)`, where `flatten(node)` gives the children and aux data and `unflatten(aux_data, children)` builds
the node, or with the `register_pytree_node_class` decorator (`tree_flatten` and the class method `tree_unflatten`).
`register_pytree_with_keys` and `register_pytree_with_keys_class` give the children's keys too; otherwise a child's
key is its index (`FlattenedIndexKey`). An unregistered class, including a subclass of a registered one, is a leaf.

```python
@jax.tree_util.register_pytree_node_class
class Box:
    def __init__(self, value, name):
        self.value, self.name = value, name

    def tree_flatten(self):
        return (self.value,), self.name  # children, aux data

    @classmethod
    def tree_unflatten(cls, name, children):
        return cls(*children, name)

doubled = jax.jit(lambda box: Box(2 * box.value, box.name))(Box(jnp.ones(3), "weights"))
```

jit traces again for aux data that differs (compared with `==`), as JAX does.

`jax.flatten_util.ravel_pytree(tree)` gives the leaves as one 1-D array, in the dtype they promote to, and the function
that rebuilds the tree from such an array, each leaf in its own shape and dtype, as in JAX:

```python
from jax.flatten_util import ravel_pytree

flat, unravel = ravel_pytree({"w": jnp.ones((2, 2)), "b": jnp.zeros(())})  # flat has 5 elements
params = unravel(flat - 0.1 * jax.grad(lambda flat: loss(unravel(flat)))(flat))
```
