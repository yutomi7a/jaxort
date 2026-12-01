"""Small helpers for comparing against real JAX (tests are skipped when JAX is not installed)."""
import numpy as np


def assert_tree_close(got, expected, tol=1e-5, exact=False):
    import jax

    lg, le = jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(expected)
    assert len(lg) == len(le), (len(lg), len(le))
    for a, b in zip(lg, le):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape, (a.shape, b.shape)
        if exact:
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a.astype(float), b.astype(float), rtol=tol, atol=tol)
