"""jnp.cov on traced values, compared against real JAX (values, vmap, gradients) and float64 NumPy (accuracy)."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")

OBSERVATIONS = np.random.default_rng(0).normal(size=(3, 7)).astype(np.float32) * np.array([[1], [5], [0.2]], dtype=np.float32)
OTHER_ROWS = np.random.default_rng(1).normal(size=(2, 7)).astype(np.float32)
FREQUENCIES = np.array([1, 2, 1, 3, 1, 1, 2], dtype=np.int32)
WEIGHTS = np.array([0.5, 1.0, 2.0, 0.1, 1.5, 1.0, 0.7], dtype=np.float32)

# name -> function of (module, x) returning jnp.cov(...) with some arguments. `x` has variables in rows (3 x 7).
CASES = {
    "default": lambda module, x: module.cov(x),
    "columns_are_variables": lambda module, x: module.cov(x.T, rowvar=False),
    "one_variable": lambda module, x: module.cov(x[1]),
    "one_variable_column": lambda module, x: module.cov(x[1:2].T, rowvar=False),
    "bias": lambda module, x: module.cov(x, bias=True),
    "ddof": lambda module, x: (module.cov(x, ddof=0), module.cov(x, ddof=2), module.cov(x, bias=True, ddof=1)),
    "second_array": lambda module, x: (module.cov(x, OTHER_ROWS), module.cov(x[0], x[1]), module.cov(x.T, OTHER_ROWS.T, rowvar=False)),
    "frequency_weights": lambda module, x: (module.cov(x, fweights=FREQUENCIES), module.cov(x, fweights=FREQUENCIES, ddof=0)),
    "analytic_weights": lambda module, x: (module.cov(x, aweights=WEIGHTS), module.cov(x, aweights=WEIGHTS, ddof=0), module.cov(x, aweights=WEIGHTS, ddof=2)),
    "both_weights": lambda module, x: module.cov(x, fweights=FREQUENCIES, aweights=WEIGHTS),
    "integers": lambda module, x: module.cov((x * 3).astype(np.int32)),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_cov(name):
    function = CASES[name]
    expected = function(jax.numpy, OBSERVATIONS)
    assert_tree_close(jaxort.jit(lambda x: function(jnp, x))(OBSERVATIONS), expected, tol=1e-5)
    batch = np.stack([OBSERVATIONS, OBSERVATIONS[::-1] * 2])
    assert_tree_close(jaxort.vmap(lambda x: function(jnp, x))(batch), jax.vmap(lambda x: function(jax.numpy, x))(batch), tol=1e-5)
    assert_tree_close(function(jnp, OBSERVATIONS), expected, tol=1e-5)  # constants


@pytest.mark.parametrize("name", ["default", "columns_are_variables", "second_array", "analytic_weights", "one_variable"])
def test_cov_grad_and_hessian(name):
    function = CASES[name]
    scale = lambda module, x: sum(module.sum(leaf * leaf * (i + 1)) for i, leaf in enumerate(jax.tree_util.tree_leaves(function(module, x))))
    assert_tree_close(jaxort.grad(lambda x: scale(jnp, x))(OBSERVATIONS), jax.grad(lambda x: scale(jax.numpy, x))(OBSERVATIONS), tol=1e-4)
    assert_tree_close(jaxort.hessian(lambda x: scale(jnp, x))(OBSERVATIONS), jax.hessian(lambda x: scale(jax.numpy, x))(OBSERVATIONS), tol=1e-3)


# The mean is subtracted before the products, so a large offset costs no accuracy (E[x^2] - E[x]^2 would lose it all).
def test_cov_accuracy_with_a_large_offset():
    rng = np.random.default_rng(2)
    values = (1e4 + rng.normal(size=(2, 1000))).astype(np.float32)
    got = np.asarray(jaxort.jit(jnp.cov)(values))
    expected = np.cov(values.astype(np.float64))
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-6)


# Edge inputs follow JAX: one observation gives NaN, a constant variable gives 0, and nan or inf spreads to its row and column.
def test_cov_edge_values():
    cases = {
        "one_observation": np.array([[1.0], [2.0]], dtype=np.float32),
        "constant_row": np.array([[2.0, 2.0, 2.0], [1.0, 5.0, 3.0]], dtype=np.float32),
        "tiny": np.array([[1e-20, 2e-20, 3e-20], [1.0, 2.0, 4.0]], dtype=np.float32),
        "nan": np.array([[1.0, np.nan, 3.0], [1.0, 2.0, 4.0]], dtype=np.float32),
        "inf": np.array([[1.0, np.inf, 3.0], [1.0, 2.0, 4.0]], dtype=np.float32),
        "negative_zero": np.array([[-0.0, 0.0, -0.0], [1.0, 2.0, 4.0]], dtype=np.float32),
    }
    with np.errstate(all="ignore"):
        for name, values in cases.items():
            for ddof in (None, 0):
                got = jaxort.jit(lambda x: jnp.cov(x, ddof=ddof))(values)
                assert_tree_close(got, jax.numpy.cov(values, ddof=ddof), tol=1e-5)


def test_cov_errors():
    with pytest.raises(ValueError, match="more than 2 dimensions"):
        jaxort.jit(jnp.cov)(np.zeros((2, 3, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="fweights"):
        jaxort.jit(lambda x: jnp.cov(x, fweights=np.ones(3, dtype=np.int32)))(OBSERVATIONS)
    with pytest.raises(ValueError, match="aweights"):
        jaxort.jit(lambda x: jnp.cov(x, aweights=np.ones((7, 1), dtype=np.float32)))(OBSERVATIONS)
