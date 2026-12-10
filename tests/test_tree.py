"""Check pytrees, jit with pytree arguments and return values, and array arguments (not embedded as constants)."""
import collections

import numpy as np

import jaxort
import jaxort.numpy as jnp
from jaxort import tree_util


def test_flatten_roundtrip():
    Pair = collections.namedtuple("P", "a b")
    tree = {"z": [1, (2, None)], "a": Pair(3, {"k": 4})}
    leaves, treedef = tree_util.tree_flatten(tree)
    assert leaves == [3, 4, 1, 2]  # dicts in key order
    assert treedef.unflatten(leaves) == tree
    assert tree_util.tree_map(lambda value, other: value + other, tree, tree) == treedef.unflatten([6, 8, 2, 4])


# `calls` counts how often the Python function actually runs, that is, is traced.
def test_jit_pytree_and_array_inputs():
    calls = []

    def func(params, value):
        calls.append(1)
        return {"y": params["w"] * value + params["b"], "s": jnp.sum(value)}, value * 2

    jitted = jaxort.jit(func)
    for weight in (1.0, 2.0, 3.0):
        value = np.arange(3, dtype=np.float32) * weight
        result, doubled = jitted({"w": np.float32(weight), "b": np.float32(1.0)}, value)
        np.testing.assert_allclose(result["y"], weight * value + 1)
        np.testing.assert_allclose(result["s"], value.sum())
        np.testing.assert_allclose(doubled, value * 2)
    assert len(calls) == 1  # changing array values does not trigger re-recording


# A static argument is baked into the graph, which is re-recorded for each value.
def test_static_argnums():
    jitted = jaxort.jit(lambda value, factor: value * factor, static_argnums=1)
    assert float(jitted(np.float32(2.0), 3)) == 6.0
    assert float(jitted(np.float32(2.0), 4)) == 8.0


def test_vmap_pytree():
    result = jaxort.vmap(lambda params: {"a": params[0] * 2, "b": params[1] + params[0]})((np.arange(3.0), np.ones(3)))
    np.testing.assert_allclose(result["a"], [0, 2, 4])
    np.testing.assert_allclose(result["b"], [1, 2, 3])
