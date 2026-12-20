"""Trace a set of JAX programs with `jax.make_jaxpr` and print the jaxprs as JSON (last line of stdout).

Run with real JAX, or after `jaxort.realjax.install()`: the two outputs must be identical.
"""
import json

import jax
import jax.numpy as jnp
import numpy as np


def softplus_sum(x, y):
    return jnp.sum(jnp.log1p(jnp.exp(x * y)))


def control_flow(x):
    return jax.lax.cond(x > 0,
                        lambda v: jax.lax.fori_loop(0, 3, lambda i, c: c + i, v),
                        lambda v: jax.lax.while_loop(lambda c: c < 10, lambda c: c * 2, v), x)


def x64_product(x):
    with jax.enable_x64(True):
        return jax.make_jaxpr(lambda v: v * 2.0)(np.float64(x))


vector = np.arange(3, dtype=np.float32)
CASES = {
    "grad": lambda: jax.make_jaxpr(jax.grad(softplus_sum))(vector, vector),
    "vmap_grad": lambda: jax.make_jaxpr(jax.vmap(jax.grad(softplus_sum), in_axes=(0, None)))(
        np.ones((4, 3), np.float32), vector),
    "categorical": lambda: jax.make_jaxpr(lambda seed: jax.random.categorical(
        jax.random.key(seed), jnp.log(jnp.array([0.2, 0.3, 0.5])), shape=(5,)))(np.int32(0)),
    "split_uniform": lambda: jax.make_jaxpr(lambda seed: jax.random.uniform(
        jax.random.split(jax.random.key(seed))[1], (3,)))(np.int32(0)),
    "scan": lambda: jax.make_jaxpr(lambda xs: jax.lax.scan(lambda c, a: (c + a, c * a), 0.0, xs))(vector),
    "control_flow": lambda: jax.make_jaxpr(control_flow)(np.float32(1)),
    "jit_kwargs": lambda: jax.make_jaxpr(jax.jit(lambda a, *, b, c: a * b - c))(vector, c=vector, b=2.0),
    "static_traced": lambda: jax.make_jaxpr(jax.jit(lambda a, n: a ** n, static_argnums=1))(vector, 3),
    "static_argnums": lambda: jax.make_jaxpr(lambda a: jax.jit(lambda a, n: a ** n, static_argnums=1)(a, 3))(vector),
    "static_argnames": lambda: jax.make_jaxpr(lambda a: jax.jit(lambda a, *, n, m: a ** n + m,
                                                                 static_argnames=("n", "m"))(a, m=1, n=2))(vector),
    "static_unhashable": lambda: jax.jit(lambda a, n: a, static_argnums=1)(vector, [1]),
    "x64": lambda: x64_product(1.0),
    "python_scalars": lambda: jax.make_jaxpr(lambda a: a * 2 + 1.5 - 1j)(vector),
}
results = {}
for name, case in CASES.items():
    try:
        results[name] = str(case())
    except Exception as error:  # noqa: BLE001  (the error itself is the result to compare)
        results[name] = f"{type(error).__name__}: {error}"
print(json.dumps(results))
