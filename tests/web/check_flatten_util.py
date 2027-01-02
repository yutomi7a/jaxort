"""jax.flatten_util.ravel_pytree (optax uses it, ADR 0003), compared with tests/web/expected/.

It runs unchanged on real JAX, which gave the same results on 2027-01-02.
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy
from jax.flatten_util import ravel_pytree

# real JAX has no get_backend
sys.stderr.write(f"backend: {jax.get_backend().name if hasattr(jax, 'get_backend') else jax.default_backend()}\n")

edges = numpy.array([0.0, -0.0, 1e-30, -2.5, 3e38, numpy.inf, -numpy.inf, numpy.nan], numpy.float32)
trees = {
    "mixed": {"a": numpy.array([1, 2], numpy.float32), "b": numpy.int32(3),
              "c": (numpy.bool_(True), numpy.array([7], numpy.uint32))},
    "integers": [numpy.array([1, 2], numpy.int32), numpy.int32(3)],
    "bool and integer": [numpy.array([True, False], numpy.bool_), numpy.array([2], numpy.int32)],
    "empty": {},
    "None": (None, numpy.float32(1.0)),
    "Python scalars": [1.0, 2],
    "matrix": numpy.arange(6, dtype=numpy.float32).reshape(2, 3),
    "size 0": {"a": numpy.zeros((0, 3), numpy.float32), "b": edges},
}


def describe(tree):
    return jax.tree.map(lambda leaf: [str(jnp.asarray(leaf).dtype), list(jnp.shape(leaf)), jnp.asarray(leaf).tolist()],
                        tree)


def round_trip(tree):
    flat, unravel = ravel_pytree(tree)
    return {"back": describe(unravel(flat)), "flat": describe(flat)}  # in key order, as the snapshots are


def error(function, *args):
    try:
        function(*args)
    except Exception as raised:  # noqa: BLE001  (the type is what is compared)
        return type(raised).__name__
    return None


params = {"w": numpy.array([[1.0, -2.0], [0.5, 3.0]], numpy.float32), "b": numpy.float32(0.25), "steps": numpy.int32(4)}
flat_params, unravel_params = ravel_pytree(params)


def loss(flat):  # a loss written on the tree, differentiated with respect to the flat vector
    tree = unravel_params(flat)
    return (tree["w"] ** 2).sum() + 3.0 * tree["b"] + tree["steps"].astype(jnp.float32)


results = {name: round_trip(tree) for name, tree in trees.items()}
results.update({
    "traced (jit)": describe(jax.jit(lambda tree: ravel_pytree(tree)[0])({"x": edges, "y": numpy.float32(1.5)})),
    "unravel (jit)": describe(jax.jit(unravel_params)(flat_params * 2)),
    "grad through ravel": describe(jax.grad(lambda tree: (ravel_pytree(tree)[0] ** 2).sum())(
        {"a": numpy.array([1, 2], numpy.float32), "b": numpy.float32(3)})),
    "grad through unravel": describe(jax.grad(loss)(flat_params)),
    "vmap": describe(jax.vmap(lambda row: ravel_pytree({"row": row, "double": 2 * row})[0])(
        numpy.arange(6, dtype=numpy.float32).reshape(2, 3))),
    "errors": [error(unravel_params, jnp.ones(4)), error(unravel_params, jnp.ones(6, jnp.int32))],
})
print(json.dumps(results))
