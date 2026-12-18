"""tan, sinh, cosh and the inverse trigonometric and hyperbolic functions, against real JAX and float64 NumPy."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")

# name -> (inputs, float64 reference). The inputs hold the domain edges, 0, -0, tiny and huge values, inf and nan.
SPECIAL = [0.0, -0.0, 1e-8, -1e-8, np.inf, -np.inf, np.nan]
FUNCTIONS = {
    "tan": (np.concatenate([np.linspace(-6, 6, 241), [1.5707964, 1e4], SPECIAL]), np.tan),
    "sinh": (np.concatenate([np.linspace(-20, 20, 241), [88.0, 89.0], SPECIAL]), np.sinh),
    "cosh": (np.concatenate([np.linspace(-20, 20, 241), [88.0, 89.0], SPECIAL]), np.cosh),
    "arcsin": (np.concatenate([np.linspace(-1, 1, 241), [0.9999999, -0.9999999, 1.5, -2.0], SPECIAL]), np.arcsin),
    "arccos": (np.concatenate([np.linspace(-1, 1, 241), [0.9999999, -0.9999999, 1.5, -2.0], SPECIAL]), np.arccos),
    "arctan": (np.concatenate([np.linspace(-50, 50, 241), [1e8, -1e8], SPECIAL]), np.arctan),
    "arcsinh": (np.concatenate([np.linspace(-50, 50, 241), [1e-3, 1e18, -1e18, 1e30], SPECIAL]), np.arcsinh),
    "arccosh": (np.concatenate([np.linspace(0.5, 50, 241), [1.0, 1.0000001, 1.001, 1e18, -1.0], SPECIAL]), np.arccosh),
    "arctanh": (np.concatenate([np.linspace(-1.1, 1.1, 241), [1e-3, 0.9999999, -0.9999999, 1.0, -1.0], SPECIAL]), np.arctanh),
}
ALIASES = {"asin": "arcsin", "acos": "arccos", "atan": "arctan", "asinh": "arcsinh", "acosh": "arccosh", "atanh": "arctanh"}
# Domain edges where the derivative is infinite or nan: compare with JAX but not with a finite difference.
GRAD_POINTS = {name: np.asarray(values, np.float32)[np.isfinite(values) & (np.abs(values) < 80)][::3] for name, (values, _) in FUNCTIONS.items()}


def ulps(got, expected):
    """Largest error in float32 ulps over the entries where both values are finite."""
    got, expected = np.asarray(got, np.float64), np.asarray(expected, np.float64)
    finite = np.isfinite(got) & np.isfinite(expected)
    spacing = np.spacing(np.abs(expected[finite]).astype(np.float32)).astype(np.float64)
    return np.max(np.abs(got[finite] - expected[finite]) / spacing)


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_value(name):
    values, numpy_function = FUNCTIONS[name]
    values = values.astype(np.float32)
    got = np.asarray(jaxort.jit(getattr(jnp, name))(values))
    with np.errstate(all="ignore"):
        expected = numpy_function(values.astype(np.float64))
    # the same nan and inf pattern as JAX, and every finite value within 5 ulp of float64 (onnxruntime's inverse sin / cos
    # are about 4 ulp off, JAX's below 1)
    jax_result = np.asarray(getattr(jax.numpy, name)(values))
    np.testing.assert_array_equal(np.isnan(got), np.isnan(jax_result))
    np.testing.assert_array_equal(np.isinf(got), np.isinf(jax_result))
    assert ulps(got, expected) < 5, ulps(got, expected)
    assert_tree_close(got, jax_result, tol=1e-5)
    with np.errstate(all="ignore"):
        assert_tree_close(getattr(jnp, name)(values), jax_result, tol=1e-5)  # constants: NumPy
    batch = values[:240].reshape(2, 120)
    assert_tree_close(jaxort.vmap(getattr(jnp, name))(batch), jax.vmap(getattr(jax.numpy, name))(batch), tol=1e-5)


@pytest.mark.parametrize("alias, name", sorted(ALIASES.items()))
def test_aliases(alias, name):
    values = FUNCTIONS[name][0][:240].astype(np.float32)
    assert getattr(jnp, alias) is getattr(jnp, name)
    assert_tree_close(jaxort.jit(getattr(jaxort.lax, alias))(values), getattr(jax.lax, alias)(values), tol=1e-5)


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_grad_and_second_derivative(name):
    points = GRAD_POINTS[name]
    function, reference = getattr(jnp, name), getattr(jax.numpy, name)
    with np.errstate(all="ignore"):
        for order in (1, 2):
            got = jaxort.vmap(_nth_derivative(jaxort.grad, function, order))(points)
            expected = jax.vmap(_nth_derivative(jax.grad, reference, order))(points)
            assert_tree_close(got, expected, tol=2e-4)


def _nth_derivative(grad, function, order):
    for _ in range(order):
        function = grad(function)
    return function


# Integers are converted to float32, as in JAX.
def test_integer_input():
    values = np.array([-1, 0, 1, 2], dtype=np.int32)
    for name in ("sinh", "arctan", "arcsinh", "tan"):
        assert_tree_close(jaxort.jit(getattr(jnp, name))(values), getattr(jax.numpy, name)(values), tol=1e-5)
