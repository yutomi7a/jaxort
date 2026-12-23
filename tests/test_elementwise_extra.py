"""arctan2, hypot, copysign, signbit, fmod, fmax, fmin, trunc, rint, heaviside, sinc and the small helpers, against JAX."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")

# Zeros of both signs, infinities, nan, tiny and huge values: every pair is tested.
VALUES = np.array([-np.inf, -1e30, -3.0, -1.0, -1e-30, -0.0, 0.0, 1e-30, 0.5, 1.0, 3.0, 1e30, np.inf, np.nan], dtype=np.float32)
FIRST, SECOND = (array.ravel() for array in np.meshgrid(VALUES, VALUES))
BINARY = ["arctan2", "hypot", "copysign", "fmod", "fmax", "fmin", "heaviside"]
UNARY = ["signbit", "trunc", "rint", "fabs", "deg2rad", "rad2deg", "radians", "degrees", "isposinf", "isneginf", "sinc"]


def same(got, expected):
    """Equal values, nan where JAX has nan, and the same sign for zeros."""
    got, expected = np.asarray(got), np.asarray(expected)
    assert got.shape == expected.shape and got.dtype == expected.dtype, (got.dtype, expected.dtype)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    keep = ~np.isnan(expected)
    if got.dtype.kind == "f":
        np.testing.assert_allclose(got[keep], expected[keep], rtol=3e-6, atol=0)
        np.testing.assert_array_equal(np.signbit(got[keep & (expected == 0)]), np.signbit(expected[keep & (expected == 0)]))
    else:
        np.testing.assert_array_equal(got[keep], expected[keep])


def ulps(got, expected):
    got, expected = np.asarray(got, np.float64), np.asarray(expected, np.float64)
    finite = np.isfinite(got) & np.isfinite(expected) & (expected != 0)
    return np.max(np.abs(got[finite] - expected[finite]) / np.spacing(np.abs(expected[finite]).astype(np.float32)).astype(np.float64))


@pytest.mark.parametrize("name", BINARY)
def test_binary(name):
    function, reference = getattr(jnp, name), getattr(jax.numpy, name)
    with np.errstate(all="ignore"):
        expected = reference(FIRST, SECOND)
        same(jaxort.jit(function)(FIRST, SECOND), expected)
        same(function(FIRST, SECOND), expected)  # constants
        same(jaxort.jit(lambda x: function(x, SECOND))(FIRST), expected)  # one constant operand
        same(jaxort.jit(lambda x: function(x[:, None], x[None, :]))(VALUES), reference(VALUES[:, None], VALUES[None, :]))  # broadcasting
        batch = (FIRST[:182].reshape(2, 91), SECOND[:182].reshape(2, 91))
        same(jaxort.vmap(function)(*batch), jax.vmap(reference)(*batch))
        if name in ("arctan2", "hypot"):  # one rounding of the float64 result
            assert ulps(jaxort.jit(function)(FIRST, SECOND), getattr(np, name)(FIRST.astype(np.float64), SECOND.astype(np.float64))) < 0.6


@pytest.mark.parametrize("name", UNARY)
def test_unary(name):
    function, reference = getattr(jnp, name), getattr(jax.numpy, name)
    values = np.concatenate([VALUES, np.linspace(-6, 6, 241), [2.0, -2.0, 1e6, 0.1, 0.01]]).astype(np.float32)
    with np.errstate(all="ignore"):
        expected = reference(values)
        if name == "signbit":  # the sign of a nan cannot be seen here
            expected = np.where(np.isnan(values), False, expected)
        same(jaxort.jit(function)(values), expected)
        if name != "signbit":
            same(function(values), expected)
    if name == "sinc":
        # NumPy's own sinc is not exact at the integers (4e-17 at 3), so compare away from them
        with np.errstate(all="ignore"):
            away = np.abs(values - np.rint(values)) > 1e-3
            assert ulps(np.asarray(jaxort.jit(function)(values))[away], np.sinc(values.astype(np.float64))[away]) < 2.0
        assert np.all(np.asarray(jaxort.jit(function)(np.array([-3, -2, 2, 3, 1000], dtype=np.float32))) == 0)  # exact zeros


def test_integer_inputs():
    ints = np.array([-7, -1, 0, 3, 9], dtype=np.int32)
    divisors = np.array([2, -3, 0, 2, 4], dtype=np.int32)
    for name in ("fmod", "fmax", "fmin", "copysign", "arctan2", "hypot", "heaviside"):
        same(jaxort.jit(getattr(jnp, name))(ints, divisors), getattr(jax.numpy, name)(ints, divisors))
    for name in ("signbit", "trunc", "rint", "fabs", "sinc", "isposinf", "deg2rad"):
        same(jaxort.jit(getattr(jnp, name))(ints), getattr(jax.numpy, name)(ints))
    same(jaxort.jit(jnp.signbit)(np.array([True, False])), jax.numpy.signbit(np.array([True, False])))


GRAD_FIRST = np.array([0.5, -2.0, 3.0, 1e-3, -1e-3, 4.0, 1e20, 0.0, 2.0, -1.0], dtype=np.float32)
GRAD_SECOND = np.array([1.5, 0.7, -3.0, 2.0, -2.0, 0.0, 1e-20, 1.0, 2.0, np.inf], dtype=np.float32)


@pytest.mark.parametrize("name", ["arctan2", "hypot", "copysign", "fmod", "fmax", "fmin"])
def test_binary_gradients(name):
    function, reference = getattr(jnp, name), getattr(jax.numpy, name)
    with np.errstate(all="ignore"):
        got = jaxort.vmap(jaxort.grad(function, argnums=(0, 1)))(GRAD_FIRST, GRAD_SECOND)
        expected = jax.vmap(jax.grad(reference, argnums=(0, 1)))(GRAD_FIRST, GRAD_SECOND)
        assert_tree_close(got, expected, tol=1e-5)
    if name in ("arctan2", "hypot"):  # also the second derivatives, away from the infinite and the extreme values
        finite = slice(0, 5)
        got = jaxort.vmap(jaxort.hessian(function, argnums=(0, 1)))(GRAD_FIRST[finite], GRAD_SECOND[finite])
        expected = jax.vmap(jax.hessian(reference, argnums=(0, 1)))(GRAD_FIRST[finite], GRAD_SECOND[finite])
        assert_tree_close(got, expected, tol=1e-4)


def test_sinc_derivatives():
    points = np.array([0.0, 1e-4, 0.01, 0.05, 0.1, 0.11, 0.5, 1.0, 1.5, 2.0, -0.7, -3.3, 25.5], dtype=np.float32)
    got = jaxort.vmap(jaxort.grad(jnp.sinc))(points)
    assert_tree_close(got, jax.vmap(jax.grad(jax.numpy.sinc))(points), tol=1e-4)
    # at 0 (JAX: -pi^2 / 3) and around it, where the closed form would lose its digits
    got = jaxort.vmap(jaxort.grad(jaxort.grad(jnp.sinc)))(points[:7])
    assert_tree_close(got, jax.vmap(jax.grad(jax.grad(jax.numpy.sinc)))(points[:7]), tol=1e-4)
    assert abs(float(jaxort.grad(jaxort.grad(jnp.sinc))(np.float32(0.0))) + np.pi ** 2 / 3) < 1e-5



# sinc'(x) against float64 with the same exact range reduction x = n + r. cos(pi x) rounded pi x in float32 first:
# sinc'(100.5) was off by 0.3%, sinc'(1e10) had the wrong sign (-1.0e-10 for 1e-10) and sinc'(3e38) was nan. The error
# is measured against the size of the terms of (-1)^n (cos(pi r) - sin(pi r) / (pi x)) / x, since sinc' crosses zero.
SINC_POINTS = np.concatenate([np.linspace(-6, 6, 2401), np.linspace(-300, 300, 1201),
                              [0.1, 0.25, 0.2500001, 100.5, 1e5 + 0.5, 1e10, -1e10, 1e20, 1e30, 3e38, -3e38]]).astype(np.float32)


def test_sinc_derivative_accuracy():
    got = np.asarray(jaxort.jit(jaxort.vmap(jaxort.grad(jnp.sinc)))(SINC_POINTS), np.float64)
    wide = SINC_POINTS.astype(np.float64)
    nearest = np.rint(wide)
    remainder = wide - nearest
    sign = np.where(np.fmod(nearest, 2) == 0, 1.0, -1.0)
    with np.errstate(invalid="ignore"):  # 0 / 0 at x = 0, which is not checked below
        expected = sign * (np.cos(np.pi * remainder) - np.sin(np.pi * remainder) / (np.pi * wide)) / wide
        term_size = (np.abs(np.cos(np.pi * remainder)) + np.abs(np.sin(np.pi * remainder) / (np.pi * wide))) / np.abs(wide)
    checked = np.abs(wide) >= 0.1  # below, the series is used (covered by test_sinc_derivatives)
    assert np.max(np.abs(got - expected)[checked] / term_size[checked]) < 1e-6
    np.testing.assert_allclose(got[SINC_POINTS == np.float32(100.5)], -1 / (np.pi * 100.5 ** 2), rtol=1e-6)
    assert got[SINC_POINTS == np.float32(1e10)][0] > 0
    # infinities give 0 and both zeros +0, as in JAX; the second derivative still goes through the series at 0
    edges = np.array([np.inf, -np.inf, 0.0, -0.0, np.nan], np.float32)
    edge_grads = np.asarray(jaxort.vmap(jaxort.grad(jnp.sinc))(edges))
    expected_edges = np.asarray(jax.vmap(jax.grad(jax.numpy.sinc))(edges))
    np.testing.assert_array_equal(edge_grads, expected_edges)
    np.testing.assert_array_equal(np.signbit(edge_grads), np.signbit(expected_edges))
    small = SINC_POINTS[np.abs(SINC_POINTS) <= 6]
    assert_tree_close(jaxort.vmap(jaxort.grad(jaxort.grad(jnp.sinc)))(small), jax.vmap(jax.grad(jax.grad(jax.numpy.sinc)))(small), tol=1e-4)


def test_arctan2_gradient_conventions():
    # the origin gives nan (0 / 0) as in JAX; the angle does not depend on the scale
    for first, second in ((0.0, 0.0), (1e30, 1e30), (1e-30, 1e-30), (1.0, 0.0), (0.0, -1.0)):
        got = jaxort.grad(jnp.arctan2, argnums=(0, 1))(np.float32(first), np.float32(second))
        expected = jax.grad(jax.numpy.arctan2, argnums=(0, 1))(np.float32(first), np.float32(second))
        assert_tree_close(got, expected, tol=1e-5)
