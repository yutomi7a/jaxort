"""Check pytrees, jit with pytree arguments and return values, and array arguments (not embedded as constants)."""
import collections

import numpy as np
import pytest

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


# Keyword arguments are traced like positional ones: the same model, so the same bits. Before, a call with any
# keyword ran f on NumPy, whose exp differs from onnxruntime's in the last bits (here in 3988 of 10000 elements).
def test_jit_keyword_arguments_are_traced():
    import jax
    calls = []

    def func(a, b):
        calls.append(1)
        return jnp.exp(a) * b

    value = np.random.default_rng(1).uniform(-20, 20, 10000).astype(np.float32)
    jitted = jaxort.jit(func)
    positional = np.asarray(jitted(value, np.float32(2)))
    by_keyword = np.asarray(jitted(value, b=np.float32(2)))
    only_keywords = np.asarray(jitted(b=np.float32(2), a=value))
    np.testing.assert_array_equal(by_keyword.view(np.uint32), positional.view(np.uint32))
    np.testing.assert_array_equal(only_keywords.view(np.uint32), positional.view(np.uint32))
    assert len(calls) == 3  # one recording per argument structure; new values reuse it
    jitted(value * 2, b=np.float32(3))
    assert len(calls) == 3
    expected = jax.jit(lambda a, b: jax.numpy.exp(a) * b)(value, b=np.float32(2))
    np.testing.assert_allclose(by_keyword, np.asarray(expected), rtol=1e-6)


# A pytree passed by keyword becomes model inputs, in the order export_onnx documents.
def test_jit_keyword_pytree_and_export():
    import onnx
    jitted = jaxort.jit(lambda scale, params: params["w"] * scale + params["b"])
    params = {"w": np.arange(3, dtype=np.float32), "b": np.float32(1)}
    np.testing.assert_allclose(jitted(np.float32(2), params=params), [1, 3, 5])
    model = onnx.load_from_string(jitted.export_onnx(np.float32(2), params=params))
    shapes = [[dim.dim_value or dim.dim_param for dim in value.type.tensor_type.shape.dim] for value in model.graph.input]
    assert shapes == [["B"], ["B"], ["B", 3]]  # scale, then params["b"] and params["w"] in key order


def _power(value, n):
    result = value
    for _ in range(n - 1):  # n must be a Python int
        result = result * value
    return result


# A static argument is static however it is passed, as in JAX: static_argnames are honoured, and each of
# static_argnums / static_argnames is completed from the other through the signature.
@pytest.mark.parametrize("static", [{"static_argnums": 1}, {"static_argnames": "n"}, {"static_argnames": ("n",)}])
def test_static_arguments_by_position_or_keyword(static):
    import jax
    value = np.linspace(-2, 2, 5, dtype=np.float32)
    expected = np.asarray(jax.jit(_power, **static)(value, 3))
    jitted = jaxort.jit(_power, **static)
    np.testing.assert_array_equal(jitted(value, 3), expected)
    np.testing.assert_array_equal(jitted(value, n=3), expected)
    np.testing.assert_array_equal(jitted(n=4, value=value), np.asarray(jax.jit(_power, **static)(n=4, value=value)))


def test_vmap_pytree():
    result = jaxort.vmap(lambda params: {"a": params[0] * 2, "b": params[1] + params[0]})((np.arange(3.0), np.ones(3)))
    np.testing.assert_allclose(result["a"], [0, 2, 4])
    np.testing.assert_allclose(result["b"], [1, 2, 3])
