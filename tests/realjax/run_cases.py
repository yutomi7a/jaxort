"""Compute a set of JAX programs and print the results as JSON (last line of stdout).

Run with real JAX, or after `jaxort.realjax.install()`, and compare the two outputs.
"""
import json

import jax
import jax.numpy as jnp
import numpy as np


def softplus_sum(x, y):
    return jnp.sum(jnp.log1p(jnp.exp(x * y)))


def sample(seed):
    key = jax.random.key(seed)
    categorical_key, normal_key, uniform_key = jax.random.split(key, 3)
    return (jax.random.categorical(categorical_key, jnp.log(jnp.array([0.2, 0.3, 0.5])), shape=(6,)),
            jax.random.normal(normal_key, (3,)), jax.random.uniform(uniform_key, (3,)))


def cumulative(xs):
    return jax.lax.scan(lambda carry, x: (carry + x, carry * x), 0.0, xs)


vector = np.arange(1, 4, dtype=np.float32)
CASES = {
    "jit": lambda: jax.jit(softplus_sum)(vector, vector),
    "grad": lambda: jax.grad(softplus_sum)(vector, vector),
    "vmap_grad": lambda: jax.vmap(jax.grad(softplus_sum), in_axes=(0, None))(np.ones((2, 3), np.float32), vector),
    "eager_ops": lambda: (jnp.arange(4.0) * 2 + jnp.ones(4)).sum(),
    "array_methods": lambda: jnp.array([[1.0, 2.0], [3.0, 4.0]]).T.mean(axis=0),
    "indexing": lambda: jnp.arange(10)[2:8:2],
    "random_jit": lambda: jax.jit(sample)(np.int32(0)),
    "random_eager": lambda: sample(1),
    "random_prngkey": lambda: jax.random.normal(jax.random.split(jax.random.PRNGKey(2))[1], (4,)),
    "key_data": lambda: jax.random.key_data(jax.random.fold_in(jax.random.key(3), 7)),
    "scan_jit": lambda: jax.jit(cumulative)(vector),
    "fori_loop": lambda: jax.jit(lambda x: jax.lax.fori_loop(0, 5, lambda i, c: c * 1.5 + i, x))(np.float32(1)),
    "cond": lambda: jax.jit(lambda x: jax.lax.cond(x > 2, jnp.sin, jnp.cos, x))(np.float32(3)),
    "logsumexp": lambda: jax.scipy.special.logsumexp(jnp.array([1.0, 2.0, 3.0])),
    "python_float": lambda: float(jax.jit(softplus_sum)(vector, vector)),
    "asarray_numpy": lambda: jnp.asarray(np.arange(6, dtype=np.float64).reshape(2, 3)) * 2,
    "device_put": lambda: jax.device_put(np.ones(3, np.int32)) + 1,
    "repr": lambda: repr(jnp.arange(3.0) / 3),
    "repr_weak": lambda: repr(jnp.asarray(2.0)),
    "str": lambda: str(jnp.eye(2)),
}


def to_json(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (tuple, list)):
        return [to_json(item) for item in value]
    array = np.asarray(value)
    return {"dtype": str(array.dtype), "shape": list(array.shape), "value": array.tolist()}


results = {}
for name, case in CASES.items():
    try:
        results[name] = to_json(case())
    except Exception as error:  # noqa: BLE001  (the error itself is the result to compare)
        results[name] = f"{type(error).__name__}: {error}"
print(json.dumps(results))
