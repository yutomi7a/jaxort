"""Check that jaxort.random produces the same random numbers as real JAX (jax.random)."""
import numpy as np
import pytest

import jaxort
import jaxort.random as jr

from _compare import assert_tree_close

jax = pytest.importorskip("jax")
R = jax.random

LOGITS = np.log(np.array([0.1, 0.2, 0.7], np.float32))
LOGITS2 = np.random.default_rng(0).normal(size=(4, 6)).astype(np.float32)
P = np.array([0.1, 0.6, 0.3], np.float32)
COV = np.array([[2.0, 0.5], [0.5, 1.0]], np.float32)
MU = np.array([1.0, -1.0], np.float32)

# name: (call with the same signature in jaxort and JAX, whether it matches bit for bit)
CASES = {
    "split": (lambda r, k: r.split(k), True),
    "split5": (lambda r, k: r.split(k, 5), True),
    "split_shape": (lambda r, k: r.split(k, (2, 3)), True),
    "fold_in": (lambda r, k: r.fold_in(k, 3), True),
    "bits": (lambda r, k: r.bits(k, (5,)), True),
    "uniform": (lambda r, k: r.uniform(k, (1000,)), True),
    "uniform_scalar": (lambda r, k: r.uniform(k), True),
    "uniform_range": (lambda r, k: r.uniform(k, (3, 4), minval=-2.0, maxval=5.0), True),
    "normal": (lambda r, k: r.normal(k, (2000,)), False),
    "normal_2d": (lambda r, k: r.normal(k, (3, 5)), False),
    "bernoulli": (lambda r, k: r.bernoulli(k, 0.3, (1000,)), True),
    "categorical": (lambda r, k: r.categorical(k, LOGITS, shape=(1000,)), True),
    "categorical_2d": (lambda r, k: r.categorical(k, LOGITS2), True),
    "categorical_axis0": (lambda r, k: r.categorical(k, LOGITS2, axis=0), True),
    "gumbel": (lambda r, k: r.gumbel(k, (100,)), False),
    "randint": (lambda r, k: r.randint(k, (1000,), 0, 10), True),
    "randint_neg": (lambda r, k: r.randint(k, (100,), -5, 7), True),
    "exponential": (lambda r, k: r.exponential(k, (100,)), False),
    "choice": (lambda r, k: r.choice(k, 10, (20,)), True),
    "choice_p": (lambda r, k: r.choice(k, 3, (200,), p=P), True),
    "choice_array": (lambda r, k: r.choice(k, np.array([5.0, 6.0, 7.0], np.float32), (20,)), True),
    "laplace": (lambda r, k: r.laplace(k, (100,)), False),
    "logistic": (lambda r, k: r.logistic(k, (100,)), False),
    "cauchy": (lambda r, k: r.cauchy(k, (100,)), False),
    "rademacher": (lambda r, k: r.rademacher(k, (100,)), True),
    "truncated_normal": (lambda r, k: r.truncated_normal(k, -1.0, 2.0, (100,)), False),
    "multivariate_normal": (lambda r, k: r.multivariate_normal(k, MU, COV, (50,)), False),
    "split_then_normal": (lambda r, k: r.normal(r.split(k)[1], (10,)), False),
}


@pytest.mark.parametrize("seed", [0, 42, 2 ** 31 - 1, -1, 123456789])
def test_prngkey(seed):
    np.testing.assert_array_equal(jr.PRNGKey(seed), R.PRNGKey(seed))


@pytest.mark.parametrize("name", sorted(CASES))
def test_eager(name):
    f, exact = CASES[name]
    assert_tree_close(f(jr, jr.PRNGKey(7)), f(R, R.PRNGKey(7)), tol=2e-5, exact=exact)


@pytest.mark.parametrize("name", sorted(CASES))
def test_jit(name):
    f, exact = CASES[name]
    if name == "multivariate_normal":
        pytest.skip("cov must be concrete (recording is supported)")
    got = jaxort.jit(lambda k: f(jr, k))(jr.PRNGKey(7))
    assert_tree_close(got, jax.jit(lambda k: f(R, k))(R.PRNGKey(7)), tol=2e-5, exact=exact)


def test_vmap_over_keys():
    ks = R.split(R.PRNGKey(3), 4)
    got = jaxort.vmap(lambda k: jr.normal(k, (3,)))(np.asarray(ks))
    assert_tree_close(got, jax.vmap(lambda k: R.normal(k, (3,)))(ks), tol=2e-5)


def test_traced_seed_and_params():
    got = jaxort.jit(lambda s: jr.normal(jr.PRNGKey(s), (4,)))(np.int32(5))
    assert_tree_close(got, jax.jit(lambda s: R.normal(R.PRNGKey(s), (4,)))(5), tol=2e-5)
    f = lambda r, k, a: r.uniform(k, (5,), minval=a, maxval=a + 1)  # noqa: E731
    got = jaxort.jit(lambda k, a: f(jr, k, a))(jr.PRNGKey(7), np.float32(2.0))
    assert_tree_close(got, jax.jit(lambda k, a: f(R, k, a))(R.PRNGKey(7), 2.0), exact=True)


def test_known_bits_without_jax_semantics_change():
    # Values computed with JAX 0.12 (jax_threefry_partitionable=True), so we notice if JAX changes this layout
    np.testing.assert_array_equal(jr.split(jr.PRNGKey(0)), [[1797259609, 2579123966], [928981903, 3453687069]])


def test_key_must_be_single():
    with pytest.raises(TypeError):
        jr.normal(jr.split(jr.PRNGKey(0), 3))
