"""Result dtypes and values of operators under jit follow JAX's type promotion (x64 disabled)."""
import itertools

import numpy as np
import pytest

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")

LEFT = {
    "bool": np.array([True, False, True, False]),
    "int32": np.array([3, -2, 0, 5], np.int32),
    "uint32": np.array([3, 2, 0, 5], np.uint32),
    "float32": np.array([1.5, -2.0, 0.5, 3.0], np.float32),
}
# The integer and boolean operands contain zeros, to cover division by zero.
RIGHT = {
    "bool": np.array([True, True, False, False]),
    "int32": np.array([2, -1, 0, 0], np.int32),
    "uint32": np.array([2, 3, 0, 0], np.uint32),
    "float32": np.array([2.0, 3.0, -1.0, 2.0], np.float32),
}
SCALARS = [True, 0, 2, 2.0, np.int32(2), np.float32(2.0)]
BINARY = ["add", "subtract", "multiply", "divide", "power", "floor_divide", "mod", "maximum", "minimum", "equal",
          "not_equal", "less", "less_equal", "greater", "greater_equal"]
UNARY = ["negative", "abs", "square", "sign", "positive", "floor", "ceil", "round", "logical_not"]


def check(func, *args):
    """jaxort must return what JAX returns (dtype and values), or raise TypeError / ValueError where JAX does."""
    try:
        expected = np.asarray(jax.jit(lambda *values: func(jax.numpy, *values))(*args))
    except (TypeError, ValueError):
        with pytest.raises((TypeError, ValueError)):
            jaxort.jit(lambda *values: func(jnp, *values))(*args)
        return
    got = jaxort.jit(lambda *values: func(jnp, *values))(*args)
    assert got.dtype == expected.dtype
    np.testing.assert_allclose(got, expected, rtol=1e-6)


# JAX has no meaningful result for a negative integer power, and under jit it returns 0 (not NaN) for False / 0.
def _skip(name, left, right):
    right = np.asarray(right)
    if name == "power":
        return right.dtype.kind != "f" and np.any(right < 0)
    # float // 0 and % 0 are left out as well
    if name in ("floor_divide", "mod") and "f" in np.asarray(left).dtype.kind + right.dtype.kind:
        return np.any(right == 0)
    return name == "divide" and np.asarray(left).dtype == bool and np.any(right == 0)


@pytest.mark.parametrize("name", BINARY)
def test_binary_arrays(name):
    for left, right in itertools.product(LEFT.values(), RIGHT.values()):
        if not _skip(name, left, right):
            check(lambda np_, a, b: getattr(np_, name)(a, b), left, right)


@pytest.mark.parametrize("name", BINARY)
def test_binary_scalars(name):
    for array, scalar in itertools.product(LEFT.values(), SCALARS):
        if not _skip(name, array, scalar):
            check(lambda np_, a, scalar=scalar: getattr(np_, name)(a, scalar), array)
        if not _skip(name, scalar, array):
            check(lambda np_, a, scalar=scalar: getattr(np_, name)(scalar, a), array)


@pytest.mark.parametrize("name", UNARY)
def test_unary(name):
    for array in LEFT.values():
        check(lambda np_, a: getattr(np_, name)(a), array)


def test_where_dtypes():
    condition = np.array([True, False, True, False])
    for left, right in itertools.product(LEFT.values(), [*RIGHT.values(), *SCALARS]):
        check(lambda np_, c, a, right=right: np_.where(c, a, right), condition, left)


def test_negative_integer_power():
    base = np.array([2, -2, 1, -1, 0], np.int32)
    got = jaxort.jit(lambda x: x ** -1)(base)
    assert got.dtype == np.int32
    np.testing.assert_array_equal(got, [0, 0, 1, -1, 0])


def test_eval_shape_dtypes():
    spec = jaxort.ShapeDtypeStruct((2,), np.int32)
    got = jaxort.eval_shape(lambda x: {"same": x, "float": x / 2, "mask": x > 0, "constant": jnp.zeros(3)}, spec)
    expected = jax.eval_shape(lambda x: {"same": x, "float": x / 2, "mask": x > 0, "constant": jax.numpy.zeros(3)},
                              jax.ShapeDtypeStruct((2,), np.int32))
    for name, value in expected.items():
        assert (got[name].shape, got[name].dtype) == (value.shape, value.dtype), name
