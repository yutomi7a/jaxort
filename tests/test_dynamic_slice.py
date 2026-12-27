"""lax.dynamic_slice against real JAX: known, traced and mixed starts, negative and out-of-range ones, vmap, gradients."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort

jax = pytest.importorskip("jax")

MATRIX = np.arange(20, dtype=np.float32).reshape(4, 5)
# Negative starts count from the end once, then every start is clamped so that the block fits (2^31 - 1 and -2^31 too).
STARTS = [(0, 0), (1, 2), (3, 4), (-1, -1), (-3, 0), (-9, 9), (2**31 - 1, -2**31)]
SIZES = [(2, 3), (4, 5), (0, 2), (1, 1)]


@pytest.mark.parametrize("negatives", [True, False, (True, False)], ids=["negative", "no_negative", "mixed_negative"])
@pytest.mark.parametrize("sizes", SIZES, ids=str)
def test_traced_starts(sizes, negatives):
    def slicer(module):
        return lambda x, i, j: module.lax.dynamic_slice(x, (i, j), sizes, allow_negative_indices=negatives)
    for row, column in STARTS:
        arguments = (MATRIX, np.int32(row), np.int32(column))
        assert_tree_close(jaxort.jit(slicer(jaxort))(*arguments), jax.jit(slicer(jax))(*arguments), exact=True)


# A known start is clamped in Python; a negative one raises where negative starts are not allowed, as in JAX.
@pytest.mark.parametrize("negatives", [True, False])
@pytest.mark.parametrize("sizes", SIZES, ids=str)
def test_known_starts(sizes, negatives):
    for row, column in STARTS:
        if min(row, column) < 0 and not negatives:
            with pytest.raises(ValueError):
                jax.lax.dynamic_slice(MATRIX, (row, column), sizes, allow_negative_indices=negatives)
            with pytest.raises(ValueError, match="allow_negative_indices=False"):
                jaxort.lax.dynamic_slice(MATRIX, (row, column), sizes, allow_negative_indices=negatives)
        else:
            expected = jax.lax.dynamic_slice(MATRIX, (row, column), sizes, allow_negative_indices=negatives)
            assert_tree_close(jaxort.lax.dynamic_slice(MATRIX, (row, column), sizes, allow_negative_indices=negatives),
                              expected, exact=True)
        if column < 0 and not negatives:
            continue

        def slicer(module, column=column):  # the row traced, the column known
            return lambda x, i: module.lax.dynamic_slice(x, (i, column), sizes, allow_negative_indices=negatives)
        arguments = (MATRIX, np.int32(row))
        assert_tree_close(jaxort.jit(slicer(jaxort))(*arguments), jax.jit(slicer(jax))(*arguments), exact=True)

def test_other_operands_and_starts():
    starts = np.array([1, -1], np.int32)
    assert_tree_close(jaxort.jit(lambda s: jaxort.lax.dynamic_slice(MATRIX, s, (2, 2)))(starts),  # constant operand
                      jax.jit(lambda s: jax.lax.dynamic_slice(MATRIX, s, (2, 2)))(starts), exact=True)
    integers = np.arange(5, dtype=np.int32)
    assert_tree_close(jaxort.jit(lambda v, i: jaxort.lax.dynamic_slice(v, (i,), (2,)))(integers, np.int32(4)),
                      jax.jit(lambda v, i: jax.lax.dynamic_slice(v, (i,), (2,)))(integers, np.int32(4)), exact=True)
    scalar = np.array(3.0, np.float32)
    assert_tree_close(jaxort.lax.dynamic_slice(scalar, (), ()), jax.lax.dynamic_slice(scalar, (), ()), exact=True)
    for start in (0, 3, 2**31, 2**32 - 1):  # uint32 starts from 2^31 on, negative as int32, are clamped to the end
        arguments = (MATRIX, np.uint32(start))
        assert_tree_close(jaxort.jit(lambda x, i: jaxort.lax.dynamic_slice(x, (i, i), (2, 2)))(*arguments),
                          jax.jit(lambda x, i: jax.lax.dynamic_slice(x, (i, i), (2, 2)))(*arguments), exact=True)


def test_vmap():
    starts = np.array([[0, 1], [3, -1], [-2, 9]], np.int32)
    assert_tree_close(jaxort.vmap(lambda x, s: jaxort.lax.dynamic_slice(x, (s[0], s[1]), (2, 3)))(np.stack([MATRIX] * 3), starts),
                      jax.vmap(lambda x, s: jax.lax.dynamic_slice(x, (s[0], s[1]), (2, 3)))(np.stack([MATRIX] * 3), starts), exact=True)
    assert_tree_close(jaxort.vmap(lambda s: jaxort.lax.dynamic_slice(MATRIX, (s[0], s[1]), (2, 3)))(starts),
                      jax.vmap(lambda s: jax.lax.dynamic_slice(MATRIX, (s[0], s[1]), (2, 3)))(starts), exact=True)


# The gradient goes to the elements of the block; second derivatives too.
def test_gradients():
    weights = np.arange(6, dtype=np.float32).reshape(2, 3)
    for row, column in STARTS:
        def loss(module):
            return lambda x, i, j: (module.lax.dynamic_slice(x, (i, j), (2, 3)) ** 3 * weights).sum()
        arguments = (MATRIX / 10, np.int32(row), np.int32(column))
        assert_tree_close(jaxort.grad(loss(jaxort))(*arguments), jax.grad(loss(jax))(*arguments), tol=1e-6)
        assert_tree_close(jaxort.hessian(loss(jaxort))(*arguments), jax.hessian(loss(jax))(*arguments), tol=1e-6)


@pytest.mark.parametrize(("starts", "sizes", "error"), [
    ((0,), (2, 2), ValueError), ((0, 0), (2,), ValueError), ((0, 0), (5, 2), TypeError), ((0.5, 0), (2, 2), TypeError)])
def test_errors_like_jax(starts, sizes, error):
    with pytest.raises(error):
        jax.lax.dynamic_slice(MATRIX, starts, sizes)
    with pytest.raises(error):
        jaxort.lax.dynamic_slice(MATRIX, starts, sizes)
