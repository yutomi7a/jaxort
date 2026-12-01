"""Check pytrees, jit with pytree arguments and return values, and array arguments (not embedded as constants)."""
import collections

import numpy as np

import jaxort
import jaxort.numpy as jnp
from jaxort import tree_util


def test_flatten_roundtrip():
    P = collections.namedtuple("P", "a b")
    t = {"z": [1, (2, None)], "a": P(3, {"k": 4})}
    leaves, td = tree_util.tree_flatten(t)
    assert leaves == [3, 4, 1, 2]  # dicts in key order
    assert td.unflatten(leaves) == t
    assert tree_util.tree_map(lambda x, y: x + y, t, t) == td.unflatten([6, 8, 2, 4])


def test_jit_pytree_and_array_inputs():
    calls = []

    def f(p, x):
        calls.append(1)
        return {"y": p["w"] * x + p["b"], "s": jnp.sum(x)}, x * 2

    g = jaxort.jit(f)
    for w in (1.0, 2.0, 3.0):
        x = np.arange(3, dtype=np.float32) * w
        out, x2 = g({"w": np.float32(w), "b": np.float32(1.0)}, x)
        np.testing.assert_allclose(out["y"], w * x + 1)
        np.testing.assert_allclose(out["s"], x.sum())
        np.testing.assert_allclose(x2, x * 2)
    assert len(calls) == 1  # changing array values does not trigger re-recording


def test_static_argnums():
    g = jaxort.jit(lambda x, n: x * n, static_argnums=1)
    assert float(g(np.float32(2.0), 3)) == 6.0
    assert float(g(np.float32(2.0), 4)) == 8.0


def test_vmap_pytree():
    out = jaxort.vmap(lambda p: {"a": p[0] * 2, "b": p[1] + p[0]})((np.arange(3.0), np.ones(3)))
    np.testing.assert_allclose(out["a"], [0, 2, 4])
    np.testing.assert_allclose(out["b"], [1, 2, 3])
