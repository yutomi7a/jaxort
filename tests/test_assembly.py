"""Stacking, splitting, rotating, grids, select and take_along_axis against real JAX (values and gradients)."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")

MATRIX = np.array([[1.0, -2.0, 3.0, 0.5], [4.0, 0.0, -1.0, 2.0], [2.0, 7.0, -3.0, 1.5]], dtype=np.float32)
VECTOR = np.array([3.0, -1.0, 2.0, 0.5, 4.0], dtype=np.float32)
CUBE = np.arange(24, dtype=np.float32).reshape(2, 3, 4) - 10


def compare(function, argument, exact=True):
    """Concrete, jit and vmap results of `function(module, argument)` against JAX."""
    expected = function(jax.numpy, argument)
    assert_tree_close(jaxort.jit(lambda value: function(jnp, value))(argument), expected, exact=exact, tol=1e-5)
    assert_tree_close(function(jnp, argument), expected, exact=exact, tol=1e-5)
    batch = np.stack([argument, argument[::-1] * 2])
    assert_tree_close(jaxort.vmap(lambda value: function(jnp, value))(batch), jax.vmap(lambda value: function(jax.numpy, value))(batch), exact=exact, tol=1e-5)


# Every function takes (module, x) where x is an array that is traced under jit; np.asarray(...) constants are mixed in.
CASES = {
    "atleast": (lambda m, x: (m.atleast_1d(x[0, 0]), m.atleast_2d(x[0, 0]), m.atleast_2d(x[0]), m.atleast_3d(x[0, 0]), m.atleast_3d(x[0]),
                              m.atleast_3d(x), m.atleast_1d(x[0], x[1, 0]), m.atleast_2d(x)), MATRIX),
    "vstack": (lambda m, x: (m.vstack([x, x * 2]), m.vstack([x[0], x[1]]), m.vstack((x[0, 0], x[1, 1]))), MATRIX),
    "hstack": (lambda m, x: (m.hstack([x, x * 2]), m.hstack([x[0], x[1], x[2]]), m.hstack((x[0, 0], x[1, 1]))), MATRIX),
    "dstack": (lambda m, x: (m.dstack([x, x * 2]), m.dstack([x[0], x[1]])), MATRIX),
    "column_stack": (lambda m, x: (m.column_stack([x[0], x[1]]), m.column_stack([x, x[:, :1]]), m.column_stack((x[0, 0], x[1, 1]))), MATRIX),
    "concat": (lambda m, x: (m.concat([x, x]), m.concat([x, x], axis=1), m.concat([x, x], axis=None)), MATRIX),
    "flips": (lambda m, x: (m.fliplr(x), m.flipud(x), m.fliplr(m.asarray(CUBE) + x[0, 0])), MATRIX),
    "rot90": (lambda m, x: tuple(m.rot90(x, k) for k in (-1, 0, 1, 2, 3, 5)) + (m.rot90(m.asarray(CUBE) + x[0, 0], 1, (1, 2)), m.rot90(x, 3, (1, 0))), MATRIX),
    "matrix_transpose": (lambda m, x: (m.matrix_transpose(x), m.matrix_transpose(m.asarray(CUBE) + x[0, 0]), m.copy(x)), MATRIX),
    "trace": (lambda m, x: (m.trace(x), m.trace(x, offset=1), m.trace(x, offset=-1), m.trace(m.asarray(CUBE) + x[0, 0], axis1=1, axis2=2)), MATRIX),
    "diagflat": (lambda m, x: (m.diagflat(x[0]), m.diagflat(x[:2], 1), m.diagflat(x[:2], -2)), MATRIX),
    "append": (lambda m, x: (m.append(x, x), m.append(x, x, axis=0), m.append(x, x[:, :2] * 3, axis=1), m.append(x[0], 5.0)), MATRIX),
    "ediff1d": (lambda m, x: (m.ediff1d(x), m.ediff1d(x[0], to_end=np.array([9.0, 8.0], dtype=np.float32), to_begin=-1.0)), MATRIX),
    "meshgrid": (lambda m, x: (m.meshgrid(x[0], x[1, :3]), m.meshgrid(x[0], x[1, :3], indexing="ij"), m.meshgrid(x[0], x[1, :3], sparse=True),
                               m.meshgrid(x[0, :2], x[1, :3], x[2], indexing="ij"), m.meshgrid(x[0, :2], x[1, :3], x[2]), m.meshgrid(x[0])), MATRIX),
    "select": (lambda m, x: (m.select([x > 2, x < -1], [x * 10, x - 100]), m.select([x > 2, x < -1], [x * 10, x - 100], default=-7.0),
                             m.select([x[0] > 0], [x[0]], 0.5), m.select([x > 100], [x])), MATRIX),
    "array_split": (lambda m, x: (m.array_split(x, 3, axis=1), m.array_split(x, 2, axis=0), m.array_split(x, [1, 3], axis=1), m.array_split(x[0], 5), m.array_split(x, [3, 9], axis=1)), MATRIX),
    "splits": (lambda m, x: (m.vsplit(x, 3), m.hsplit(x, 2), m.hsplit(x[0], [1]), m.dsplit(m.asarray(CUBE) + x[0, 0], 2)), MATRIX),
    "unstack": (lambda m, x: (m.unstack(x), m.unstack(x, axis=1), m.unstack(x, axis=-1)[0]), MATRIX),
    "vander": (lambda m, x: (m.vander(x[0]), m.vander(x[0], 3), m.vander(x[0], 6, increasing=True), m.vander(x[0], 1), m.vander(x[1, :2])), MATRIX),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_assembly(name):
    function, argument = CASES[name]
    compare(function, argument)


def test_vander_of_zero_and_negative():
    values = np.array([0.0, -2.0, 1.0, -0.0], dtype=np.float32)
    assert_tree_close(jaxort.jit(jnp.vander)(values), jax.numpy.vander(values), exact=True)  # 0^0 = 1


# take_along_axis: what argsort gives. Indices may be negative or out of range (nan for floats in the default mode).
def test_take_along_axis():
    indices = np.array([[3, 0, 2, 1], [-1, 1, 1, 0], [0, 0, 0, 0]], dtype=np.int32)
    function = lambda m, x: (m.take_along_axis(x, m.asarray(indices), axis=1), m.take_along_axis(x, m.asarray(indices[:, :2]), axis=1),
                             m.take_along_axis(x, m.asarray(indices[:2, :]) % 3, axis=0), m.take_along_axis(x, m.asarray(indices[:, :1]), axis=1),
                             m.take_along_axis(x, m.asarray(indices) - 1, axis=1, mode="clip"),
                             m.take_along_axis(x, m.asarray(indices) + 2, axis=-1), m.take_along_axis(x, m.asarray([5, 0, 11]), axis=None))
    compare(function, MATRIX)
    # the indices differ per batch element, and are traced
    stacked = np.stack([indices, indices[::-1]])
    values = np.stack([MATRIX, MATRIX * 3])
    got = jaxort.vmap(lambda x, i: jnp.take_along_axis(x, i, axis=1))(values, stacked)
    assert_tree_close(got, jax.vmap(lambda x, i: jax.numpy.take_along_axis(x, i, axis=1))(values, stacked), exact=True)
    assert_tree_close(jaxort.jit(lambda x, i: jnp.take_along_axis(x, i, axis=0))(MATRIX, indices[:2] % 3), jax.numpy.take_along_axis(MATRIX, indices[:2] % 3, axis=0), exact=True)
    # with argsort-like indices the result is a permutation, and the other axes broadcast
    order = np.argsort(MATRIX, axis=1).astype(np.int32)
    assert_tree_close(jaxort.jit(lambda x: jnp.take_along_axis(x, order, axis=1))(MATRIX), np.sort(MATRIX, axis=1), exact=True)


GRAD_CASES = ["vstack", "hstack", "column_stack", "flips", "rot90", "trace", "diagflat", "append", "ediff1d", "meshgrid", "select", "array_split", "splits", "unstack", "vander"]


@pytest.mark.parametrize("name", GRAD_CASES)
def test_gradients(name):
    function, argument = CASES[name]
    if name == "vander":
        argument = MATRIX + 0.3  # JAX's gradient is nan at 0 (see test_vander_gradient_at_zero)

    def loss(module, x):
        total = 0.0
        for index, leaf in enumerate(jax.tree_util.tree_leaves(function(module, x))):
            weights = module.asarray(np.arange(1, np.size(leaf) + 1, dtype=np.float32).reshape(np.shape(leaf)) / 10)
            total = total + module.sum(leaf * leaf * weights)
        return total
    assert_tree_close(jaxort.grad(lambda x: loss(jnp, x))(argument), jax.grad(lambda x: loss(jax.numpy, x))(argument), tol=1e-4)


def test_take_along_axis_gradient():
    indices = np.array([[3, 0, 2, 1], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=np.int32)  # repeated indices add up
    loss = lambda module, x: module.sum(module.take_along_axis(x, indices, axis=1) ** 2 * module.arange(1, 5, dtype=np.float32))
    assert_tree_close(jaxort.grad(lambda x: loss(jnp, x))(MATRIX), jax.grad(lambda x: loss(jax.numpy, x))(MATRIX), tol=1e-5)


def test_errors():
    with pytest.raises(ValueError, match=">= 2-d"):
        jaxort.jit(jnp.fliplr)(VECTOR)
    with pytest.raises(ValueError, match="at least two-dimensional"):
        jaxort.jit(jnp.matrix_transpose)(VECTOR)
    with pytest.raises(ValueError, match="same length"):
        jaxort.jit(lambda x: jnp.select([x > 0], [x, x]))(VECTOR)
    with pytest.raises(ValueError, match="2 or more"):
        jaxort.jit(lambda x: jnp.vsplit(x, 1))(VECTOR)
    with pytest.raises(ValueError, match="1D if axis=None"):
        jaxort.jit(lambda x: jnp.take_along_axis(x, np.zeros((1, 3), dtype=np.int32), axis=None))(MATRIX)
    with pytest.raises(ValueError, match="same number of dimensions"):
        jaxort.jit(lambda x: jnp.take_along_axis(x, np.zeros(3, dtype=np.int32), axis=0))(MATRIX)


# JAX's vander has a nan gradient at x = 0 (0 * 0^-1 in the power rule); d/dx [x^3, x^2, x, 1] = [0, 0, 1, 0] there.
def test_vander_gradient_at_zero():
    got = jaxort.grad(lambda x: jnp.sum(jnp.vander(x, 4)))(np.array([0.0, 2.0], dtype=np.float32))
    np.testing.assert_allclose(got, [1.0, 3 * 4 + 2 * 2 + 1], rtol=1e-6)
