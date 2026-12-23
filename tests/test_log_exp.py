"""log2, log10, exp2, cbrt, logaddexp and logaddexp2 against real JAX (values, gradients) and float64 NumPy (accuracy)."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp
import jaxort.scipy.special

jax = pytest.importorskip("jax")

SPECIAL = [0.0, -0.0, np.inf, -np.inf, np.nan]
# name -> (inputs, float64 reference). Powers of two and ten must be exact; the grids cross 1, tiny and huge values.
UNARY = {
    "log2": (np.concatenate([2.0 ** np.arange(-126, 128), 10.0 ** np.arange(-30, 30), np.linspace(0.01, 100, 400), [1e-45, 3e38, -1.0], SPECIAL]), np.log2),
    "log10": (np.concatenate([10.0 ** np.arange(-37, 38), 2.0 ** np.arange(-126, 128), np.linspace(0.01, 100, 400), [1e-45, 3e38, -1.0], SPECIAL]), np.log10),
    "exp2": (np.concatenate([np.arange(-150, 130, dtype=np.float64), np.linspace(-20, 20, 400), [1e-9, -1e-9, 127.99999, 128.0], SPECIAL]), np.exp2),
    "cbrt": (np.concatenate([np.arange(-30, 31, dtype=np.float64) ** 3, np.linspace(-1000, 1000, 401), [1e-45, 3e38, -3e38, 1e-30], SPECIAL]), np.cbrt),
}
ALL_PAIRS = np.array([-np.inf, -50.0, -1.0, -0.0, 0.0, 1e-8, 0.5, 1.0, 30.0, 100.0, 1000.0, np.inf, np.nan], dtype=np.float32)
FIRST, SECOND = (array.ravel() for array in np.meshgrid(ALL_PAIRS, ALL_PAIRS))


def ulps(got, expected):
    got, expected = np.asarray(got, np.float64), np.asarray(expected, np.float64)
    finite = np.isfinite(got) & np.isfinite(expected)
    spacing = np.spacing(np.abs(expected[finite]).astype(np.float32)).astype(np.float64)
    return np.max(np.abs(got[finite] - expected[finite]) / spacing)


@pytest.mark.parametrize("name", sorted(UNARY))
def test_unary_values(name):
    values, numpy_function = UNARY[name]
    values = values.astype(np.float32)
    got = np.asarray(jaxort.jit(getattr(jnp, name))(values))
    with np.errstate(all="ignore"):
        expected = numpy_function(values.astype(np.float64))
        jax_result = np.asarray(getattr(jax.numpy, name)(values))
        constants = getattr(jnp, name)(values)
    assert ulps(got, expected) <= 0.51, ulps(got, expected)  # one rounding of the float64 result
    # JAX (XLA on CPU) flushes subnormal inputs and results to zero, which is wrong for log10(1e-45) = -44.85 (it gives -inf),
    # so compare with it only where neither the input nor the exact result is subnormal.
    smallest_normal = np.finfo(np.float32).tiny
    normal = ~(((np.abs(values) > 0) & (np.abs(values) < smallest_normal)) | ((np.abs(expected) > 0) & (np.abs(expected) < smallest_normal)))
    np.testing.assert_array_equal(np.isnan(got)[normal], np.isnan(jax_result)[normal])
    assert_tree_close(got[normal], jax_result[normal], tol=1e-6)
    assert_tree_close(constants, got, tol=1e-6)
    np.testing.assert_array_equal(np.signbit(got[values == 0]), np.signbit(jax_result[values == 0]))  # -0
    batch = values[:300].reshape(3, 100)
    assert_tree_close(jaxort.vmap(getattr(jnp, name))(batch), got[:300].reshape(3, 100), tol=1e-6)


@pytest.mark.parametrize("name", ["log2", "log10"])
def test_exact_results(name):
    base = 2.0 if name == "log2" else 10.0
    exponents = np.arange(-30 if name == "log2" else -37, 38, dtype=np.float32)
    values = (base ** exponents.astype(np.float64)).astype(np.float32)
    np.testing.assert_array_equal(jaxort.jit(getattr(jnp, name))(values), exponents)
    np.testing.assert_array_equal(jaxort.jit(jnp.exp2)(np.arange(-20, 20, dtype=np.float32)), 2.0 ** np.arange(-20, 20, dtype=np.float32))
    np.testing.assert_array_equal(jaxort.jit(jnp.cbrt)(np.array([-27.0, 8.0, 1000.0], dtype=np.float32)), [-3.0, 2.0, 10.0])


@pytest.mark.parametrize("name", ["logaddexp", "logaddexp2"])
def test_logaddexp_values(name):
    with np.errstate(all="ignore"):
        expected = getattr(jax.numpy, name)(FIRST, SECOND)
        got = jaxort.jit(getattr(jnp, name))(FIRST, SECOND)
        assert_tree_close(got, expected, tol=1e-6)
        assert_tree_close(getattr(jnp, name)(FIRST, SECOND), expected, tol=1e-6)  # constants
        assert_tree_close(jaxort.jit(lambda x: getattr(jnp, name)(x, SECOND))(FIRST), expected, tol=1e-6)  # one constant operand
        assert_tree_close(jaxort.jit(lambda x: getattr(jnp, name)(x[:, None], x[None, :]))(ALL_PAIRS),
                          getattr(jax.numpy, name)(ALL_PAIRS[:, None], ALL_PAIRS[None, :]), tol=1e-6)  # broadcasting
        assert_tree_close(jaxort.vmap(getattr(jnp, name))(FIRST[:156].reshape(2, 78), SECOND[:156].reshape(2, 78)),
                          jax.vmap(getattr(jax.numpy, name))(FIRST[:156].reshape(2, 78), SECOND[:156].reshape(2, 78)), tol=1e-6)


# float32 error of the sum 1000 + log1p(e^-|d|): no overflow where exp(1000) is inf, and tiny differences keep their digits.
def test_logaddexp_accuracy():
    big = np.array([1000.0, 1000.0, -1000.0, 0.0, 88.0, 1e-10], dtype=np.float32)
    other = np.array([1000.0, 990.0, -1000.0, -30.0, 88.0, 2e-10], dtype=np.float32)
    got = np.asarray(jaxort.jit(jnp.logaddexp)(big, other))
    expected = np.logaddexp(big.astype(np.float64), other.astype(np.float64))
    assert ulps(got, expected) <= 1.0


def test_integer_and_python_operands():
    ints = np.array([1, 2, 3], dtype=np.int32)
    assert_tree_close(jaxort.jit(lambda x: (jnp.log2(x), jnp.exp2(x), jnp.logaddexp(x, 2), jnp.logaddexp2(3.0, x)))(ints),
                      (jax.numpy.log2(ints), jax.numpy.exp2(ints), jax.numpy.logaddexp(ints, 2), jax.numpy.logaddexp2(3.0, ints)), tol=1e-6)


GRAD_POINTS = np.array([0.125, 0.5, 1.0, 2.0, 7.5, 100.0, -3.0, -0.5, 1e-4], dtype=np.float32)


@pytest.mark.parametrize("name", sorted(UNARY))
def test_unary_derivatives(name):
    function, reference = getattr(jnp, name), getattr(jax.numpy, name)
    with np.errstate(all="ignore"):
        for order in (1, 2, 3):
            got, expected = function, reference
            for _ in range(order):
                got, expected = jaxort.grad(got), jax.grad(expected)
            assert_tree_close(jaxort.vmap(got)(GRAD_POINTS), jax.vmap(expected)(GRAD_POINTS), tol=2e-4)
        # at the singular point of cbrt and log the gradient is infinite in both
        assert_tree_close(jaxort.grad(function)(np.float32(0.0)), jax.grad(reference)(np.float32(0.0)))


@pytest.mark.parametrize("name", ["logaddexp", "logaddexp2"])
def test_logaddexp_derivatives(name):
    function, reference = getattr(jnp, name), getattr(jax.numpy, name)
    first = np.array([0.0, 1.0, 1.0, -2.0, 30.0, 1000.0, -np.inf, np.inf, np.inf, -np.inf, 0.5], dtype=np.float32)
    second = np.array([0.0, 2.0, 1.0, 3.0, -30.0, 1000.0, 1.0, 1.0, np.inf, -np.inf, np.nan], dtype=np.float32)  # includes a tie
    with np.errstate(all="ignore"):
        got = jaxort.vmap(jaxort.grad(function, argnums=(0, 1)))(first, second)
        expected = jax.vmap(jax.grad(reference, argnums=(0, 1)))(first, second)
        assert_tree_close(got, expected, tol=1e-5)
        finite = np.isfinite(first) & np.isfinite(second)
        got = jaxort.vmap(jaxort.hessian(function, argnums=(0, 1)))(first[finite], second[finite])
        expected = jax.vmap(jax.hessian(reference, argnums=(0, 1)))(first[finite], second[finite])
        assert_tree_close(got, expected, tol=1e-4)
    # a tie splits the gradient in half; a broadcast operand gets the sum
    assert_tree_close(jaxort.grad(function)(np.float32(3.0), np.float32(3.0)), np.float32(0.5))
    assert_tree_close(jaxort.grad(lambda x: jnp.sum(function(x, np.array([1.0, 2.0, 3.0], dtype=np.float32))))(np.float32(2.0)),
                      jax.grad(lambda x: jax.numpy.sum(reference(x, np.array([1.0, 2.0, 3.0], dtype=np.float32))))(np.float32(2.0)), tol=1e-5)


# sigmoid and the logaddexp gradients (logistic functions of a - b) in relative error against float64. onnxruntime's
# Sigmoid kernel is an approximation: sigmoid(-10) was off by 2e-4 relative, sigmoid(-15) by 17%, and from -18 on it
# was 0 (sigmoid(-50) = 1.9e-22), so the gradient of logaddexp(0, 20) for the smaller operand was 0 instead of 2.1e-9.
# The tolerances above (1e-5, also absolute) hide all of that.
SIGMOID_POINTS = np.concatenate([np.linspace(-87, 30, 2000), [-1e-30, -0.0, 0.0, 1e-30]]).astype(np.float32)


def relative_error(got, expected):
    got, expected = np.asarray(got, np.float64), np.asarray(expected, np.float64)
    normal = np.abs(expected) > 1.2e-38  # float32 subnormals left out: XLA flushes them, onnxruntime does not
    return np.max(np.abs(got - expected)[normal] / np.abs(expected[normal]))


SIGMOIDS = {"nn.sigmoid": jaxort.nn.sigmoid, "lax.logistic": jaxort.lax.logistic, "scipy.special.expit": jaxort.scipy.special.expit}


@pytest.mark.parametrize("name", sorted(SIGMOIDS))
def test_sigmoid_accuracy(name):
    function = SIGMOIDS[name]
    points = SIGMOID_POINTS.astype(np.float64)
    expected = 1 / (1 + np.exp(-points))
    assert relative_error(jaxort.jit(function)(SIGMOID_POINTS), expected) < 3e-7
    assert relative_error(function(SIGMOID_POINTS), expected) < 3e-7
    # sigma' = sigma (1 - sigma), JAX's rule; relative accuracy is lost only where 1 - sigma rounds (x > 0)
    negative = SIGMOID_POINTS[SIGMOID_POINTS < 0]
    expected_grad = np.exp(-np.abs(negative.astype(np.float64))) / (1 + np.exp(-np.abs(negative.astype(np.float64)))) ** 2
    assert relative_error(jaxort.jit(jaxort.vmap(jaxort.grad(function)))(negative), expected_grad) < 1e-6
    with np.errstate(all="ignore"):
        assert_tree_close(jaxort.vmap(jaxort.grad(function))(SIGMOID_POINTS), jax.vmap(jax.grad(jax.nn.sigmoid))(SIGMOID_POINTS), tol=1e-6)
        assert_tree_close(jaxort.vmap(jaxort.hessian(function))(SIGMOID_POINTS), jax.vmap(jax.hessian(jax.nn.sigmoid))(SIGMOID_POINTS), tol=1e-5)
    edges = np.array([np.inf, -np.inf, np.nan, -100.0, 100.0], np.float32)
    assert_tree_close(jaxort.jit(function)(edges), jax.nn.sigmoid(edges), exact=True)


@pytest.mark.parametrize("name", ["logaddexp", "logaddexp2"])
def test_logaddexp_gradient_accuracy(name):
    gaps = np.linspace(0.0, 60.0, 601).astype(np.float32)
    zeros = np.zeros_like(gaps)
    got_small, got_large = jaxort.jit(jaxort.vmap(jaxort.grad(getattr(jnp, name), argnums=(0, 1))))(zeros, gaps)
    scale = np.log(2.0) if name == "logaddexp2" else 1.0
    gap = gaps.astype(np.float64) * scale
    # d/da at a = 0, b = gap: sigma(-gap). In base 2 this is JAX's sigma(-gap ln 2), and rounding gap ln 2 to float32
    # costs up to 2e-6 relative at gap = 60 (JAX's own error is the same, 2.03e-6).
    assert relative_error(got_small, 1 / (1 + np.exp(gap))) < (3e-6 if name == "logaddexp2" else 3e-7)
    assert relative_error(got_large, 1 / (1 + np.exp(-gap))) < 3e-7
