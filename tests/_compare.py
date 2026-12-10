"""Small helpers for comparing against real JAX (tests are skipped when JAX is not installed)."""
import numpy as np


# Compare two pytrees leaf by leaf: shapes must be equal, and values equal (exact=True) or
# within `tol`, used as both the relative and the absolute tolerance.
def assert_tree_close(got, expected, tol=1e-5, exact=False):
    import jax

    got_leaves, expected_leaves = jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(expected)
    assert len(got_leaves) == len(expected_leaves), (len(got_leaves), len(expected_leaves))
    for actual, wanted in zip(got_leaves, expected_leaves):
        actual, wanted = np.asarray(actual), np.asarray(wanted)
        assert actual.shape == wanted.shape, (actual.shape, wanted.shape)
        if exact:
            np.testing.assert_array_equal(actual, wanted)
        else:
            np.testing.assert_allclose(actual.astype(float), wanted.astype(float), rtol=tol, atol=tol)
