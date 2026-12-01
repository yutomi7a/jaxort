"""Script that runs jax.random, jax.lax and jax.grad in both Pyodide and plain Python so their outputs can be compared.

Checks that uint32 ops (random), Loop (lax loops) and ScatterElements (grad) work on onnxruntime-web.
"""
import json
import sys

import numpy

import jax
import jax.numpy as jnp

sys.stderr.write(f"backend: {jax.get_backend().name}\n")
R, L = jax.random, jax.lax
key = R.PRNGKey(0)


def U(q):
    return 0.5 * (q[0] ** 2 / 4.0 + (q[1] - 0.5 * q[0] ** 2) ** 2)


def hmc_step(q, k):
    k1, k2 = R.split(k)
    p0 = R.normal(k1, q.shape)

    def step(i, s):
        q, p = s
        p = p - 0.1 * jax.grad(U)(q)
        q = q + 0.2 * p
        p = p - 0.1 * jax.grad(U)(q)
        return q, p

    q1, p1 = L.fori_loop(0, 10, step, (q, p0))
    h0, h1 = U(q) + 0.5 * jnp.sum(p0 ** 2), U(q1) + 0.5 * jnp.sum(p1 ** 2)
    q = jnp.where(jnp.log(R.uniform(k2)) < h0 - h1, q1, q)
    return q, q


res = {
    "split": R.split(key, 3),
    "uniform": jax.jit(lambda k: R.uniform(k, (8,)))(key),
    "normal": jax.jit(lambda k: R.normal(k, (8,)))(key),
    "categorical": jax.jit(lambda k: R.categorical(k, jnp.log(jnp.array([0.2, 0.3, 0.5])), shape=(8,)))(key),
    "randint": jax.jit(lambda k: R.randint(k, (8,), 0, 100))(key),
    "scan_ys": L.scan(lambda c, x: (c * 0.5 + x, c), 0.0, jnp.arange(5.0))[1],
    "while": L.while_loop(lambda s: s < 50.0, lambda s: s * 1.7, 1.0),
    "grad": jax.grad(lambda x: jnp.sum(jnp.sin(x) * x[::-1] ** 2))(jnp.array([0.1, 0.5, 2.0])),
    "hessian": jax.hessian(lambda x: jnp.sum(x ** 3))(jnp.array([1.0, 2.0])),
    "grad_scan": jax.grad(lambda a: jnp.sum(L.scan(lambda c, x: (c * a + jnp.sin(x), c ** 2), 0.0, jnp.arange(5.0))[1]))(0.8),
    "hmc": jax.jit(lambda k, q0: L.scan(hmc_step, q0, R.split(k, 50))[1])(key, jnp.zeros(2)),
}
print(json.dumps({k: numpy.asarray(v, dtype=float).round(5).tolist() for k, v in res.items()}))
