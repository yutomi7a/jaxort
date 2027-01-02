"""jax.core.Tracer (optax checks with it whether a value is traced, ADR 0003), compared with tests/web/expected/.

It runs unchanged on real JAX, which gave the same results on 2027-01-02 except for "jit constant jnp.ones": JAX traces
jnp.ones(3) inside jit, jaxort computes it right away, as a constant.
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy

# real JAX has no get_backend
sys.stderr.write(f"backend: {jax.get_backend().name if hasattr(jax, 'get_backend') else jax.default_backend()}\n")

seen = {}


def in_jit(x, y):
    seen["jit argument"] = isinstance(x, jax.core.Tracer)
    seen["jit Python float argument"] = isinstance(y, jax.core.Tracer)
    seen["jit derived"] = isinstance(x * 2, jax.core.Tracer)
    seen["jit constant jnp.ones"] = isinstance(jnp.ones(3), jax.core.Tracer)
    seen["jit NumPy constant"] = isinstance(numpy.ones(3), jax.core.Tracer)
    seen["jit Python float"] = isinstance(1.0, jax.core.Tracer)
    return x


def in_grad(x):
    seen["grad argument"] = isinstance(x, jax.core.Tracer)
    return x * x


def in_vmap(x):
    seen["vmap argument"] = isinstance(x, jax.core.Tracer)
    return x


def in_scan(carry, step):
    seen["scan carry"] = isinstance(carry, jax.core.Tracer)
    return carry + step, None


jax.jit(in_jit)(jnp.ones(2), 1.5)
jax.grad(in_grad)(2.0)
jax.vmap(in_vmap)(jnp.ones(2))
jax.lax.scan(in_scan, jnp.float32(0.0), jnp.arange(3, dtype=jnp.float32))
seen["eager array"] = isinstance(jnp.ones(2), jax.core.Tracer)
seen["eager float"] = isinstance(1.0, jax.core.Tracer)
seen["is a class"] = isinstance(jax.core.Tracer, type)
print(json.dumps(dict(sorted(seen.items()))))  # in key order, as the snapshots are
