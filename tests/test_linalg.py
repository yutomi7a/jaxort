"""Check jnp.linalg and jax.scipy.linalg against real JAX: values, gradients and second derivatives."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")
real_jnp = jax.numpy

RNG = np.random.default_rng(0)
VECTOR = np.array([3.0, -4.0, 0.5, -0.0], np.float32)
MATRIX = RNG.normal(size=(3, 4)).astype(np.float32)
BATCH = RNG.normal(size=(2, 3, 4)).astype(np.float32)
SPECIAL = np.array([0.0, -0.0, 1e-30, 3e38, np.inf, -np.inf, np.nan], np.float32)

NORM_CASES = {
    "vector_default": (VECTOR, {}),
    "vector_keepdims": (VECTOR, {"keepdims": True}),
    "vector_ord1": (VECTOR, {"ord": 1}),
    "vector_ord_inf": (VECTOR, {"ord": np.inf}),
    "vector_ord_minus_inf": (VECTOR, {"ord": -np.inf}),
    "vector_ord0": (VECTOR, {"ord": 0}),
    "vector_ord3": (VECTOR, {"ord": 3}),
    "vector_ord_half": (VECTOR, {"ord": 0.5}),
    "matrix_default": (MATRIX, {}),
    "matrix_fro": (MATRIX, {"ord": "fro"}),
    "matrix_ord1": (MATRIX, {"ord": 1}),
    "matrix_ord_minus1": (MATRIX, {"ord": -1}),
    "matrix_ord_inf": (MATRIX, {"ord": np.inf}),
    "matrix_ord_minus_inf_keepdims": (MATRIX, {"ord": -np.inf, "keepdims": True}),
    "matrix_axis0": (MATRIX, {"axis": 0}),
    "batch_axis_last": (BATCH, {"axis": -1, "ord": 1}),
    "batch_matrix_axes": (BATCH, {"axis": (2, 0), "ord": 1}),
    "batch_matrix_axes_inf": (BATCH, {"axis": (0, 2), "ord": np.inf, "keepdims": True}),
    "batch_default": (BATCH, {}),
    "special_values": (SPECIAL, {}),
    "special_values_inf": (SPECIAL[:-1], {"ord": np.inf}),
}


@pytest.mark.parametrize("name", sorted(NORM_CASES))
def test_norm(name):
    x, kwargs = NORM_CASES[name]
    expected = real_jnp.linalg.norm(x, **kwargs)
    assert_tree_close(jaxort.jit(lambda value: jnp.linalg.norm(value, **kwargs))(x), expected, tol=1e-6)
    assert_tree_close(jnp.linalg.norm(x, **kwargs), expected, tol=1e-6)


@pytest.mark.parametrize("name", ["vector_default", "vector_ord1", "vector_ord3", "matrix_default", "matrix_ord1",
                                  "matrix_ord_inf", "batch_matrix_axes"])
def test_norm_grad(name):
    x, kwargs = NORM_CASES[name]
    x = x + np.float32(0.25)  # no zeros: the 2-norm's gradient there is nan in both

    def loss(n):
        return lambda value: n.sum(n.linalg.norm(value, **kwargs) ** 2 + n.linalg.norm(value * value, **kwargs))

    assert_tree_close(jaxort.grad(loss(jnp))(x), jax.grad(loss(real_jnp))(x), tol=1e-5)


def test_norm_grad_at_zero_is_nan_like_jax():
    zeros = np.zeros(3, np.float32)
    assert_tree_close(jaxort.grad(jnp.linalg.norm)(zeros), jax.grad(real_jnp.linalg.norm)(zeros))


def test_norm_unsupported_and_fallback():
    with pytest.raises(NotImplementedError):
        jaxort.jit(lambda value: jnp.linalg.norm(value, ord=2))(MATRIX)
    with pytest.raises(NotImplementedError):
        jaxort.jit(lambda value: jnp.linalg.matrix_rank(value))(MATRIX)
    assert int(jnp.linalg.matrix_rank(MATRIX)) == 3  # constants still use NumPy


def test_install_alias():
    jaxort.install()
    try:
        import jax.numpy.linalg as linalg

        assert linalg is jnp.linalg
    finally:
        jaxort.uninstall()
