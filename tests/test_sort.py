"""jnp.sort and jnp.argsort against real JAX: nan, -0 and ties, every axis, descending, the traced dtypes, vmap and
gradients."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")

EDGES = np.array([0.0, -0.0, 1e-30, 1.0, -1.0, 2.5, -3.5, 80.0, 1e30, -1e30, 3e38, np.inf, -np.inf, np.nan], np.float32)
# Every edge value with its negation (-nan included) and repeats, so that equal values, 0 and -0 among them, show their
# order.
FLOATS = np.concatenate([EDGES, -EDGES[::-1], EDGES[3:9]])
GRID = np.random.default_rng(0).integers(-3, 3, (4, 5, 6)).astype(np.float32)
INTEGERS = {"int32": np.array([0, 7, -1, 2**31 - 1, -2**31, 7, 0, -1], np.int32),
            "uint32": np.array([0, 1, 2**31, 2**32 - 1, 2**31, 2**31 - 1, 5, 1], np.uint32),
            "bool": np.array([True, False, True, True, False])}


def assert_same_bits(got, expected):
    """Equal values, dtypes and shapes, with -0 and the sign of nan compared too."""
    got, expected = np.ascontiguousarray(got), np.ascontiguousarray(expected)
    assert (got.dtype, got.shape) == (expected.dtype, expected.shape)
    np.testing.assert_array_equal(got.view(np.uint8) if got.dtype.kind == "f" else got,
                                  expected.view(np.uint8) if expected.dtype.kind == "f" else expected)


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("name", ["sort", "argsort"])
def test_edges_and_ties(name, descending):
    function = getattr(jnp, name)
    expected = getattr(jax.numpy, name)(FLOATS, descending=descending)
    assert_same_bits(jaxort.jit(lambda value: function(value, descending=descending))(FLOATS), expected)
    assert_same_bits(function(FLOATS, descending=descending), expected)  # constants, by NumPy


@pytest.mark.parametrize("axis", [0, 1, -1, None])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("name", ["sort", "argsort"])
def test_axes(name, descending, axis):
    function = getattr(jnp, name)
    expected = getattr(jax.numpy, name)(GRID, axis=axis, descending=descending)
    assert_same_bits(jaxort.jit(lambda value: function(value, axis=axis, descending=descending))(GRID), expected)


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("name", ["sort", "argsort"])
@pytest.mark.parametrize("dtype", INTEGERS)
def test_integers_and_bools(dtype, name, descending):
    function, value = getattr(jnp, name), INTEGERS[dtype]
    expected = getattr(jax.numpy, name)(value, descending=descending)
    assert_same_bits(jaxort.jit(lambda value: function(value, descending=descending))(value), expected)
    assert_same_bits(function(value, descending=descending), expected)


def test_vmap():
    for name in ("sort", "argsort"):
        assert_same_bits(jaxort.vmap(getattr(jnp, name))(GRID), jax.vmap(getattr(jax.numpy, name))(GRID))


def test_argsort_dtype():
    # int64 is int32 with x64 disabled, in JAX too
    for dtype in (np.int64, np.float32, np.uint32):
        assert_same_bits(jaxort.jit(lambda value: jnp.argsort(value, dtype=dtype))(FLOATS),
                         jax.numpy.argsort(FLOATS, dtype=dtype))


# The gradient of a sort moves each cotangent back to the element it came from, ties included; the hessian of a sum of
# cubes is diagonal.
def test_gradients():
    row = GRID[0, 0]
    def loss(module):
        return lambda value: (module.numpy.sort(value, descending=True) * module.numpy.arange(6.0) ** 2).sum()
    assert_tree_close(jaxort.grad(loss(jaxort))(row), jax.grad(loss(jax))(row), exact=True)
    def cubes(module):
        return lambda value: (module.numpy.sort(value, axis=0)[:2] ** 3).sum()
    assert_tree_close(jaxort.hessian(cubes(jaxort))(GRID[0]), jax.hessian(cubes(jax))(GRID[0]))


def test_empty_axes():
    for shape in ((2, 0), (0,)):
        empty = np.zeros(shape, np.float32)
        for name in ("sort", "argsort"):
            assert_same_bits(jaxort.jit(getattr(jnp, name))(empty), getattr(jax.numpy, name)(empty))


@pytest.mark.parametrize(("call", "error"), [
    (lambda module, value: module.numpy.sort(value[0, 0, 0]), ValueError),
    (lambda module, value: module.numpy.argsort(value, axis=3), ValueError),
    (lambda module, value: module.numpy.sort(value, kind="stable"), TypeError),
    (lambda module, value: module.numpy.argsort(value, order="x"), TypeError)], ids=["scalar", "axis", "kind", "order"])
def test_errors(call, error):
    with pytest.raises(error) as expected:
        jax.jit(lambda value: call(jax, value))(GRID)
    with pytest.raises(error, match=str(expected.value).split(".")[0]):
        jaxort.jit(lambda value: call(jaxort, value))(GRID)
