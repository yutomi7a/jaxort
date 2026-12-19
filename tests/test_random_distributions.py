"""Basic sampling and traced execution checks for random distributions."""

import numpy as np

import jaxort
import jaxort.random as random


def test_gamma_beta_and_dirichlet_samples():
    key = random.key(17)
    gamma_samples = np.asarray(random.gamma(key, 2.0, (4000,)))
    beta_samples = np.asarray(random.beta(key, 2.0, 3.0, (4000,)))
    dirichlet_samples = np.asarray(random.dirichlet(key, np.array([1.0, 2.0, 3.0], np.float32), (1000,)))

    assert gamma_samples.dtype == beta_samples.dtype == dirichlet_samples.dtype == np.float32
    np.testing.assert_allclose(gamma_samples.mean(), 2.0, atol=0.12)
    np.testing.assert_allclose(beta_samples.mean(), 0.4, atol=0.025)
    np.testing.assert_allclose(dirichlet_samples.sum(axis=-1), 1.0, atol=2e-6)
    np.testing.assert_allclose(dirichlet_samples.mean(axis=0), [1 / 6, 2 / 6, 3 / 6], atol=0.025)

    batched_alpha = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
    assert np.asarray(random.dirichlet(key, batched_alpha, (5, 2))).shape == (5, 2, 2)


def test_poisson_sampling_inversion_and_large_rate():
    key = random.key(23)
    small = np.asarray(random.poisson(key, 3.5, (5000,)))
    large = np.asarray(random.poisson(key, 1000.0, (5000,)))

    assert small.dtype == large.dtype == np.int32
    np.testing.assert_allclose(small.mean(), 3.5, atol=0.12)
    np.testing.assert_allclose(large.mean(), 1000.0, atol=2.0)
    np.testing.assert_allclose(large.var(), 1000.0, rtol=0.12)


def test_weighted_choice_without_replacement():
    key = random.key(31)
    probabilities = np.array([0.0, 0.1, 0.3, 0.6], np.float32)
    selected = np.asarray(random.choice(key, 4, (3,), replace=False, p=probabilities))
    assert len(np.unique(selected)) == 3
    assert 0 not in selected

    traced = jaxort.jit(lambda draw_key, weights: random.choice(draw_key, 4, (3,), replace=False, p=weights))
    traced_selected = np.asarray(traced(key, probabilities))
    assert len(np.unique(traced_selected)) == 3
    assert 0 not in traced_selected


def test_new_distributions_trace():
    key = random.key(47)
    gamma_samples = jaxort.jit(lambda draw_key: random.gamma(draw_key, 2.0, (3,)))(key)
    beta_samples = jaxort.jit(lambda draw_key: random.beta(draw_key, 2.0, 3.0, (3,)))(key)
    dirichlet_samples = jaxort.jit(lambda draw_key: random.dirichlet(draw_key, np.array([1.0, 2.0], np.float32), (3,)))(key)
    poisson_samples = jaxort.jit(lambda draw_key: random.poisson(draw_key, 4.0, (3,)))(key)

    assert np.asarray(gamma_samples).shape == (3,)
    assert np.asarray(beta_samples).shape == (3,)
    np.testing.assert_allclose(np.asarray(dirichlet_samples).sum(axis=-1), 1.0, atol=2e-6)
    assert np.asarray(poisson_samples).shape == (3,)
