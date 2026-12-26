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


# The gradient of hypot is (a / r, b / r). r itself overflows for legs above 2.4e38, so it was 0 at (3e38, 3e38), where
# JAX gives 0.707; the directions are now computed from legs scaled by max(|a|, |b|). Their own derivatives (the
# hessian of hypot) are the closed forms, since a / r differentiated as a quotient cancels for |b| << |a|
# (d^2 hypot / da^2 at (-3, 1e-3) was 6e-8 instead of 3.7e-8).
HYPOT_LEGS = np.array([0.0, -0.0, 1e-30, -1e-30, 1e-20, 0.5, -3.0, 1e19, 1e20, 1e30, 2e38, 3e38, -3e38, np.inf, -np.inf, np.nan], np.float32)


@pytest.mark.parametrize("name", ["hypot", "arctan2"])
def test_hypot_gradient_for_huge_legs(name):
    first, second = (array.ravel() for array in np.meshgrid(HYPOT_LEGS, HYPOT_LEGS, indexing="ij"))
    with np.errstate(all="ignore"):
        got = jaxort.jit(jaxort.vmap(jaxort.grad(getattr(jnp, name), argnums=(0, 1))))(first, second)
        expected = jax.jit(jax.vmap(jax.grad(getattr(jax.numpy, name), argnums=(0, 1))))(first, second)
    for got_leaf, expected_leaf in zip(got, expected):
        np.testing.assert_allclose(np.asarray(got_leaf), np.asarray(expected_leaf), rtol=2e-7, atol=1.2e-38, equal_nan=True)
    if name == "hypot":
        legs = np.array([[3e38, 3e38], [2e38, -3e38], [-3e38, 1e30]], np.float32)
        wide = legs.astype(np.float64)
        directions = wide / np.hypot(wide[:, :1], wide[:, 1:])
        got_directions = np.stack([np.asarray(leaf) for leaf in jaxort.vmap(jaxort.grad(jnp.hypot, argnums=(0, 1)))(legs[:, 0], legs[:, 1])], axis=1)
        np.testing.assert_allclose(got_directions, directions, rtol=2e-7)
    # second derivatives against float64 closed forms, where the quotient form loses its digits
    points = np.array([[0.5, 2.0], [-3.0, 1e-3], [1e-3, 7.0], [1e30, 2e30], [1.0, 0.0]], np.float32)
    got_hessian = jaxort.vmap(jaxort.hessian(getattr(jnp, name), argnums=(0, 1)))(points[:, 0], points[:, 1])
    assert_tree_close(got_hessian, jax.vmap(jax.hessian(getattr(jax.numpy, name), argnums=(0, 1)))(points[:, 0], points[:, 1]), tol=1e-5)
    if name == "hypot":
        a, b = points[:, 0].astype(np.float64), points[:, 1].astype(np.float64)
        r = np.hypot(a, b)
        np.testing.assert_allclose(np.asarray(got_hessian[0][0]), b * b / r ** 3, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(got_hessian[1][1]), a * a / r ** 3, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(got_hessian[0][1]), -a * b / r ** 3, rtol=1e-6)


# The gradient of maximum and minimum goes to the operand equal to the result, half to each for a tie (also +0 and
# -0), and none for a nan result, as in JAX. The operands used to be compared instead: max(nan, 1) gave its whole
# gradient to the 1, and so did max(1, nan). fmax / fmin and clip, which build on them, are checked too.
@pytest.mark.parametrize("name", ["maximum", "minimum", "fmax", "fmin"])
def test_extremum_gradients(name):
    function, reference = getattr(jnp, name), getattr(jax.numpy, name)
    with np.errstate(all="ignore"):
        got = jaxort.vmap(jaxort.grad(function, argnums=(0, 1)))(FIRST, SECOND)
        expected = jax.vmap(jax.grad(reference, argnums=(0, 1)))(FIRST, SECOND)
        for got_part, expected_part in zip(got, expected):
            same(got_part, expected_part)
        # a broadcast operand receives the sum of its gradients
        got = jaxort.grad(lambda x, y: jnp.sum(function(x, y)), argnums=(0, 1))(np.float32(1.0), VALUES)
        expected = jax.grad(lambda x, y: jax.numpy.sum(reference(x, y)), argnums=(0, 1))(np.float32(1.0), VALUES)
        for got_part, expected_part in zip(got, expected):
            same(got_part, expected_part)


def test_clip_gradient():
    with np.errstate(all="ignore"):
        got = jaxort.vmap(jaxort.grad(lambda x: jnp.clip(x, -1.0, 3.0)))(VALUES)
        same(got, jax.vmap(jax.grad(lambda x: jax.numpy.clip(x, -1.0, 3.0)))(VALUES))


# d/db of the remainders is -trunc(a / b), as in JAX: -inf for 5 mod 0 and for inf mod 3, +inf for -5 mod 0. The rule
# used to compute the quotient as (a - fmod(a, b)) / b, which is nan wherever the remainder is nan (40 of the pairs).
@pytest.mark.parametrize("name", ["mod", "remainder", "fmod", "lax.rem"])
def test_remainder_gradients(name):
    function = jaxort.lax.rem if name == "lax.rem" else getattr(jnp, name)
    reference = jax.lax.rem if name == "lax.rem" else getattr(jax.numpy, name)
    with np.errstate(all="ignore"):
        got = jaxort.vmap(jaxort.grad(function, argnums=(0, 1)))(FIRST, SECOND)
        expected = jax.vmap(jax.grad(reference, argnums=(0, 1)))(FIRST, SECOND)
        for got_part, expected_part in zip(got, expected):
            same(got_part, expected_part)
    first = np.array([5.0, -5.0, 7.5, 1e6, -2.5, 0.3], dtype=np.float32)
    second = np.array([3.0, 3.0, -2.0, 7.0, 0.7, -0.1], dtype=np.float32)
    assert_tree_close(jaxort.vmap(jaxort.hessian(function, argnums=(0, 1)))(first, second),
                      jax.vmap(jax.hessian(reference, argnums=(0, 1)))(first, second))


# d/db a^b = a^b log a, with log 1 in place of log 0 as in JAX: 0 for 0^b with b > 0, nan for b < 0 (0 * inf) and for
# a nan exponent. It used to be 0 for every exponent at a = 0. A traced exponent goes through ONNX Pow.
@pytest.mark.parametrize("name", ["power", "float_power", "operator"])
def test_power_gradients(name):
    function = (lambda a, b: a ** b) if name == "operator" else getattr(jnp, name)
    reference = (lambda a, b: a ** b) if name == "operator" else getattr(jax.numpy, name)
    values = np.concatenate([VALUES, np.array([-0.5, 2.0], dtype=np.float32)])
    first, second = (array.ravel() for array in np.meshgrid(values, values))
    with np.errstate(all="ignore"):
        got = jaxort.vmap(jaxort.grad(function, argnums=(0, 1)))(first, second)
        expected = jax.vmap(jax.grad(reference, argnums=(0, 1)))(first, second)
        for got_part, expected_part in zip(got, expected):
            same(got_part, expected_part)
    base = np.array([0.5, 2.0, 3.0, 1.5, 0.1], dtype=np.float32)
    exponent = np.array([1.5, -0.5, 2.5, -2.0, 0.3], dtype=np.float32)
    assert_tree_close(jaxort.vmap(jaxort.hessian(function, argnums=(0, 1)))(base, exponent),
                      jax.vmap(jax.hessian(reference, argnums=(0, 1)))(base, exponent), tol=2e-6)


# jnp.divmod and divmod() of traced values (they raised NotImplementedError and TypeError) are floor_divide and mod,
# as in JAX, with the same values and gradients. Constants come from NumPy, whose zeros can have the other sign, so
# they are compared without it. (INT_MIN // -1 is tested in test_dtypes.py, in a child process.)
def test_divmod():
    with np.errstate(all="ignore"):
        expected = jax.numpy.divmod(FIRST, SECOND)
        for got in (jaxort.jit(jnp.divmod)(FIRST, SECOND), jaxort.jit(lambda a, b: divmod(a, b))(FIRST, SECOND),
                    jaxort.vmap(jnp.divmod)(FIRST, SECOND)):
            assert isinstance(got, tuple) and len(got) == 2
            same(got[0], expected[0])
            same(got[1], expected[1])
        for got_part, expected_part in zip(jnp.divmod(FIRST, SECOND), expected):  # constants
            np.testing.assert_array_equal(np.asarray(got_part), np.asarray(expected_part))
        got = jaxort.jit(lambda b: divmod(np.float32(5.0), b))(SECOND)  # __rdivmod__
        expected = jax.numpy.divmod(np.float32(5.0), SECOND)
        same(got[0], expected[0])
        same(got[1], expected[1])
        for index in (0, 1):
            got = jaxort.vmap(jaxort.grad(lambda a, b: jnp.divmod(a, b)[index], argnums=(0, 1)))(FIRST, SECOND)
            expected = jax.vmap(jax.grad(lambda a, b: jax.numpy.divmod(a, b)[index], argnums=(0, 1)))(FIRST, SECOND)
            for got_part, expected_part in zip(got, expected):
                same(got_part, expected_part)
    ints = np.array([-7, -1, 0, 3, 9, 2**31 - 1, -2**31 + 1], dtype=np.int32)
    divisors = np.array([2, -3, 0, 1, -1, 4, 7], dtype=np.int32)
    first, second = (array.ravel() for array in np.meshgrid(ints, divisors))
    for operands in ((first, second), (first.astype(np.uint32), np.abs(second).astype(np.uint32)), (first > 0, second > 0)):
        expected = jax.numpy.divmod(*operands)
        for got in (jaxort.jit(jnp.divmod)(*operands), jnp.divmod(*operands)):
            for got_part, expected_part in zip(got, expected):
                same(got_part, expected_part)
