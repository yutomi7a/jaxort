"""float32 sum and mean of many elements stay accurate, compared against a float64 NumPy reference."""
import numpy as np
import pytest

import jaxort
import jaxort.numpy as jnp

SIZE = 10**7
# One vector for axis=None, and two long rows / columns for reductions along an axis.
VALUES = np.full(SIZE, 0.1, dtype=np.float32)
ROWS = VALUES.reshape(2, -1)


def assert_accurate(got, expected):
    got = np.asarray(got)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize("name", ["sum", "mean"])
@pytest.mark.parametrize(("values", "axis"), [(VALUES, None), (ROWS, None), (ROWS, 1), (ROWS.T, 0)])
def test_large_reduction(name, values, axis):
    got = jaxort.jit(lambda x: getattr(jnp, name)(x, axis=axis))(values)
    assert_accurate(got, getattr(np, name)(values.astype(np.float64), axis=axis))


# The backward pass sums the cotangents over the broadcast axis.
def test_large_reduction_in_gradient():
    got = jaxort.jit(jaxort.grad(lambda scale: jnp.sum(scale * VALUES)))(np.float32(1.0))
    assert_accurate(got, VALUES.astype(np.float64).sum())


# The gradient of mean(x)**2 is 2 * mean(x) / n, so it carries the error of the forward mean.
def test_gradient_of_large_mean():
    got = jaxort.jit(jaxort.grad(lambda x: jnp.mean(x) ** 2))(VALUES)
    assert_accurate(got, np.full(SIZE, 2 * VALUES.astype(np.float64).mean() / SIZE))


def test_large_reduction_in_vmap():
    got = jaxort.jit(jaxort.vmap(jnp.sum))(ROWS)
    assert_accurate(got, ROWS.astype(np.float64).sum(axis=1))


def test_large_reduction_in_scan():
    def step(total, scale):
        return total, jnp.sum(scale * VALUES)

    scales = np.array([1.0, 2.0], dtype=np.float32)
    _, got = jaxort.jit(lambda xs: jaxort.lax.scan(step, 0.0, xs))(scales)
    assert_accurate(got, scales * VALUES.astype(np.float64).sum())


# A cumulative sum of 10^6 values of 0.1 was off by up to 0.96% when it was added in float32.
CUMULATIVE_ROWS = VALUES[:10**6].reshape(2, -1)


@pytest.mark.parametrize(("values", "axis"), [(CUMULATIVE_ROWS, None), (CUMULATIVE_ROWS, 1), (CUMULATIVE_ROWS.T, 0)])
def test_large_cumulative_sum(values, axis):
    got = jaxort.jit(lambda x: jnp.cumsum(x, axis=axis))(values)
    assert_accurate(got, np.cumsum(values.astype(np.float64), axis=axis))
    got = jaxort.jit(jaxort.vmap(jnp.cumsum))(values)
    assert_accurate(got, np.cumsum(values.astype(np.float64), axis=1))
