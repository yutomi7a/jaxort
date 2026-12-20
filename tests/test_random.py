"""Check that jaxort.random produces the same random numbers as real JAX (jax.random)."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.random as jaxort_random

jax = pytest.importorskip("jax")
real_random = jax.random

LOGITS = np.log(np.array([0.1, 0.2, 0.7], np.float32))
LOGITS2 = np.random.default_rng(0).normal(size=(4, 6)).astype(np.float32)
PROBABILITIES = np.array([0.1, 0.6, 0.3], np.float32)
GAMMA_SHAPES = np.array([0.05, 0.3, 0.7, 1.0, 3.0, 25.0, 1e4], np.float32)
DIRICHLET_ALPHA = np.array([[1.0, 2.0, 3.0], [0.5, 0.5, 4.0]], np.float32)
POISSON_RATES = np.array([0.0, 0.5, 3.0, 9.5, 10.0, 25.0, 100.0], np.float32)
WEIGHTS = np.array([0.0, 0.1, 0.3, 0.6, 0.05], np.float32)
# Values that differ from their positions, so that returning indices instead of values shows.
POPULATION = np.array([10.0, -0.0, 30.0, np.inf, 50.0], np.float32)
POPULATION_ROWS = np.arange(100, 110, dtype=np.int32).reshape(5, 2)
COVARIANCE = np.array([[2.0, 0.5], [0.5, 1.0]], np.float32)
MEAN = np.array([1.0, -1.0], np.float32)

# name: (call with the same signature in jaxort and JAX, whether it matches bit for bit)
# Cases marked False go through floating-point functions, so they are compared with a
# tolerance instead of bit for bit.
CASES = {
    "split": (lambda random_impl, key: random_impl.split(key), True),
    "split5": (lambda random_impl, key: random_impl.split(key, 5), True),
    "split_shape": (lambda random_impl, key: random_impl.split(key, (2, 3)), True),
    "fold_in": (lambda random_impl, key: random_impl.fold_in(key, 3), True),
    "bits": (lambda random_impl, key: random_impl.bits(key, (5,)), True),
    "uniform": (lambda random_impl, key: random_impl.uniform(key, (1000,)), True),
    "uniform_scalar": (lambda random_impl, key: random_impl.uniform(key), True),
    "normal": (lambda random_impl, key: random_impl.normal(key, (2000,)), False),
    "normal_2d": (lambda random_impl, key: random_impl.normal(key, (3, 5)), False),
    "bernoulli": (lambda random_impl, key: random_impl.bernoulli(key, 0.3, (1000,)), True),
    "categorical": (lambda random_impl, key: random_impl.categorical(key, LOGITS, shape=(1000,)), True),
    "categorical_2d": (lambda random_impl, key: random_impl.categorical(key, LOGITS2), True),
    "categorical_axis0": (lambda random_impl, key: random_impl.categorical(key, LOGITS2, axis=0), True),
    "gumbel": (lambda random_impl, key: random_impl.gumbel(key, (100,)), False),
    "randint": (lambda random_impl, key: random_impl.randint(key, (1000,), 0, 10), True),
    "randint_neg": (lambda random_impl, key: random_impl.randint(key, (100,), -5, 7), True),
    "exponential": (lambda random_impl, key: random_impl.exponential(key, (100,)), False),
    "choice": (lambda random_impl, key: random_impl.choice(key, 10, (20,)), True),
    "choice_p": (lambda random_impl, key: random_impl.choice(key, 3, (200,), p=PROBABILITIES), True),
    "choice_array": (lambda random_impl, key: random_impl.choice(key, np.array([5.0, 6.0, 7.0], np.float32), (20,)), True),
    "laplace": (lambda random_impl, key: random_impl.laplace(key, (100,)), False),
    "logistic": (lambda random_impl, key: random_impl.logistic(key, (100,)), False),
    "cauchy": (lambda random_impl, key: random_impl.cauchy(key, (100,)), False),
    "rademacher": (lambda random_impl, key: random_impl.rademacher(key, (100,)), True),
    "truncated_normal": (lambda random_impl, key: random_impl.truncated_normal(key, -1.0, 2.0, (100,)), False),
    "multivariate_normal": (lambda random_impl, key: random_impl.multivariate_normal(key, MEAN, COVARIANCE, (50,)), False),
    "permutation": (lambda random_impl, key: random_impl.permutation(key, 50), True),
    "permutation_large": (lambda random_impl, key: random_impl.permutation(key, 5000), True),
    "permutation_array": (lambda random_impl, key: random_impl.permutation(key, np.arange(12, dtype=np.float32).reshape(6, 2)), True),
    "choice_no_replace": (lambda random_impl, key: random_impl.choice(key, 10, (2, 3), replace=False), True),
    "choice_no_replace_array": (lambda random_impl, key: random_impl.choice(key, np.arange(8, dtype=np.float32), (3,), replace=False), True),
    "gamma": (lambda random_impl, key: random_impl.gamma(key, 2.0, (200,)), False),
    "gamma_small": (lambda random_impl, key: random_impl.gamma(key, 0.3, (200,)), False),
    "gamma_shapes": (lambda random_impl, key: random_impl.gamma(key, GAMMA_SHAPES), False),
    "gamma_broadcast": (lambda random_impl, key: random_impl.gamma(key, GAMMA_SHAPES, (3, 7)), False),
    "gamma_scalar": (lambda random_impl, key: random_impl.gamma(key, 4.5), False),
    "loggamma": (lambda random_impl, key: random_impl.loggamma(key, GAMMA_SHAPES, (50, 7)), False),
    "loggamma_tiny": (lambda random_impl, key: random_impl.loggamma(key, 0.01, (100,)), False),
    "beta": (lambda random_impl, key: random_impl.beta(key, 2.0, 3.0, (200,)), False),
    "beta_shapes": (lambda random_impl, key: random_impl.beta(key, GAMMA_SHAPES, GAMMA_SHAPES[::-1].copy()), False),
    "beta_tiny": (lambda random_impl, key: random_impl.beta(key, 0.01, 0.02, (200,)), False),
    "dirichlet": (lambda random_impl, key: random_impl.dirichlet(key, DIRICHLET_ALPHA), False),
    "dirichlet_shape": (lambda random_impl, key: random_impl.dirichlet(key, DIRICHLET_ALPHA[0], (6,)), False),
    "dirichlet_batch": (lambda random_impl, key: random_impl.dirichlet(key, DIRICHLET_ALPHA, (4, 2)), False),
    "poisson_small": (lambda random_impl, key: random_impl.poisson(key, 3.5, (500,)), True),
    "poisson_below_ten": (lambda random_impl, key: random_impl.poisson(key, 9.99, (500,)), True),
    "poisson_ten": (lambda random_impl, key: random_impl.poisson(key, 10.0, (500,)), True),
    "poisson_rejection": (lambda random_impl, key: random_impl.poisson(key, 40.0, (500,)), True),
    "poisson_100": (lambda random_impl, key: random_impl.poisson(key, 100.0, (500,)), True),
    "poisson_rates": (lambda random_impl, key: random_impl.poisson(key, POISSON_RATES), True),
    "poisson_broadcast": (lambda random_impl, key: random_impl.poisson(key, POISSON_RATES, (30, 7)), True),
    "poisson_scalar": (lambda random_impl, key: random_impl.poisson(key, 12.5), True),
    "choice_no_replace_p": (lambda random_impl, key: random_impl.choice(key, 5, (3,), replace=False, p=WEIGHTS), True),
    "choice_no_replace_p_array": (lambda random_impl, key: random_impl.choice(key, POPULATION, (4,), replace=False, p=WEIGHTS), True),
    "choice_no_replace_p_rows": (lambda random_impl, key: random_impl.choice(key, POPULATION_ROWS, (2, 2), replace=False, p=WEIGHTS), True),
    "split_then_normal": (lambda random_impl, key: random_impl.normal(random_impl.split(key)[1], (10,)), False),
}


# Seeds include a negative one and the largest int32.
@pytest.mark.parametrize("seed", [0, 42, 2 ** 31 - 1, -1, 123456789])
def test_prngkey(seed):
    np.testing.assert_array_equal(jaxort_random.PRNGKey(seed), real_random.PRNGKey(seed))


# Concrete key: computed with NumPy.
@pytest.mark.parametrize("name", sorted(CASES))
def test_eager(name):
    func, exact = CASES[name]
    assert_tree_close(func(jaxort_random, jaxort_random.PRNGKey(7)), func(real_random, real_random.PRNGKey(7)), tol=2e-5, exact=exact)


# Traced key: recorded as ONNX uint32 operations.
@pytest.mark.parametrize("name", sorted(CASES))
def test_jit(name):
    func, exact = CASES[name]
    got = jaxort.jit(lambda key: func(jaxort_random, key))(jaxort_random.PRNGKey(7))
    assert_tree_close(got, jax.jit(lambda key: func(real_random, key))(real_random.PRNGKey(7)), tol=2e-5, exact=exact)


def test_vmap_over_keys():
    keys = real_random.split(real_random.PRNGKey(3), 4)
    got = jaxort.vmap(lambda key: jaxort_random.normal(key, (3,)))(np.asarray(keys))
    assert_tree_close(got, jax.vmap(lambda key: real_random.normal(key, (3,)))(keys), tol=2e-5)


# A traced population and traced weights; the gradient goes to the chosen elements.
@pytest.mark.parametrize("population", [np.array([1.5, -2.0, 3.0, 4.0, 0.5], np.float32), np.arange(10, dtype=np.float32).reshape(5, 2) + 20])
def test_weighted_choice_without_replacement_from_traced_population(population):
    def draw(impl):
        return lambda values, weights: impl.choice(impl.PRNGKey(7), values, (3,), replace=False, p=weights)

    def loss(impl):
        return lambda values, weights: (draw(impl)(values, weights) ** 2).sum()

    assert_tree_close(jaxort.jit(draw(jaxort_random))(population, WEIGHTS), jax.jit(draw(real_random))(population, WEIGHTS), exact=True)
    assert_tree_close(jaxort.grad(loss(jaxort_random))(population, WEIGHTS), jax.grad(loss(real_random))(population, WEIGHTS), exact=True)


# Parameters outside the domain: JAX gives 0 for a = 0, and NaN for a < 0 or NaN.
GAMMA_EDGES = np.array([0.0, -1.0, np.nan, np.inf, 1e-30, 1e30, -0.0, 1.0], np.float32)


@pytest.mark.parametrize("name", ["gamma", "loggamma"])
def test_gamma_edge_parameters(name):
    sample = lambda impl: lambda key, a: getattr(impl, name)(key, a)
    key = np.asarray(real_random.PRNGKey(5))
    expected = np.asarray(sample(real_random)(key, GAMMA_EDGES))
    for got in (sample(jaxort_random)(key, GAMMA_EDGES), jaxort.jit(sample(jaxort_random))(key, GAMMA_EDGES)):
        np.testing.assert_allclose(np.asarray(got), expected, rtol=2e-5, atol=1e-5, equal_nan=True)


def test_gamma_vmap_over_keys_and_shapes():
    keys = real_random.split(real_random.PRNGKey(3), 5)
    shapes = GAMMA_SHAPES[:5]
    got = jaxort.vmap(lambda key, a: jaxort_random.gamma(key, a, (4,)))(np.asarray(keys), shapes)
    assert_tree_close(got, jax.vmap(lambda key, a: real_random.gamma(key, a, (4,)))(keys, shapes), tol=2e-5)


# Parameters outside the domain: JAX gives 0 for 0 and -1 for negative, NaN and infinite rates.
@pytest.mark.parametrize("rates", [np.array([0.0, -1.0, np.nan, np.inf, -np.inf, 1e-30, -0.0, 1.0], np.float32)])
def test_poisson_edge_rates(rates):
    key = np.asarray(real_random.PRNGKey(5))
    expected = np.asarray(real_random.poisson(key, rates))
    np.testing.assert_array_equal(np.asarray(jaxort_random.poisson(key, rates)), expected)
    np.testing.assert_array_equal(np.asarray(jaxort.jit(jaxort_random.poisson)(key, rates)), expected)


def test_poisson_vmap_over_keys_and_rates():
    keys = real_random.split(real_random.PRNGKey(3), 4)
    rates = np.array([1.0, 5.0, 12.0, 80.0], np.float32)
    got = jaxort.vmap(lambda key, rate: jaxort_random.poisson(key, rate, (6,)))(np.asarray(keys), rates)
    assert_tree_close(got, jax.vmap(lambda key, rate: real_random.poisson(key, rate, (6,)))(keys, rates), exact=True)


# For large rates float32 rounding in the acceptance test (the terms of log pmf are about 1e6 at 1e5) can flip a
# draw, which then differs from JAX's; the distribution is unchanged.
@pytest.mark.parametrize("rate, tolerated", [(1000.0, 0.005), (3000.0, 0.01), (1e5, 0.15)])
def test_poisson_large_rate_mostly_matches(rate, tolerated):
    key = np.asarray(real_random.PRNGKey(2))
    expected = np.asarray(real_random.poisson(key, np.float32(rate), (4000,)))
    got = np.asarray(jaxort_random.poisson(key, np.float32(rate), (4000,)))
    assert np.mean(got != expected) < tolerated
    assert abs(got.mean() - rate) < 5 * np.sqrt(rate / 4000)


def test_poisson_shape_must_broadcast():
    key = np.asarray(real_random.PRNGKey(0))
    with pytest.raises(ValueError, match="broadcastable"):
        jaxort_random.poisson(key, np.ones(3, np.float32), (2,))
    with pytest.raises(TypeError):
        jaxort_random.poisson(key, 1.0, dtype=np.float32)


# d sample / d a, the implicit reparameterization gradient JAX defines for gamma and everything built on it.
GRADIENT_SHAPES = np.array([0.05, 0.3, 0.7, 1.0, 2.5, 10.0, 100.0, 1e3], np.float32)
GRADIENT_WEIGHTS = np.arange(48, dtype=np.float32).reshape(6, 8) / 10


@pytest.mark.parametrize("name", ["gamma", "loggamma"])
@pytest.mark.parametrize("compile_it", [False, True])
def test_gamma_gradient(name, compile_it):
    loss = lambda impl, key, a: (getattr(impl, name)(key, a, (6, 8)) * GRADIENT_WEIGHTS).sum()
    key = np.asarray(real_random.PRNGKey(4))
    ours = jax.grad(lambda a: loss(real_random, key, a))(GRADIENT_SHAPES)
    got = jaxort.grad(lambda a: loss(jaxort_random, key, a))
    got = (jaxort.jit(got) if compile_it else got)(GRADIENT_SHAPES)
    assert_tree_close(got, ours, tol=2e-4)


def test_gamma_gradient_scalar_shape_and_vmap():
    key = np.asarray(real_random.PRNGKey(4))
    assert_tree_close(jaxort.grad(lambda a: jaxort_random.gamma(key, a, (500,)).sum())(np.float32(3.0)),
                      jax.grad(lambda a: real_random.gamma(key, a, (500,)).sum())(np.float32(3.0)), tol=2e-4)
    keys = real_random.split(real_random.PRNGKey(4), 3)
    got = jaxort.vmap(jaxort.grad(lambda k, a: jaxort_random.gamma(k, a), argnums=1), in_axes=(0, None))(np.asarray(keys), np.float32(2.0))
    want = jax.vmap(jax.grad(lambda k, a: real_random.gamma(k, a), argnums=1), in_axes=(0, None))(keys, np.float32(2.0))
    assert_tree_close(got, want, tol=2e-4)


# The derivative d x / d a has no derivative of its own: differentiating it again must raise, not treat it as a constant.
SAMPLERS_OF_SHAPE = {
    "gamma": lambda random_impl, key, a: random_impl.gamma(key, a),
    "loggamma": lambda random_impl, key, a: random_impl.loggamma(key, a),
    "beta": lambda random_impl, key, a: random_impl.beta(key, a, 2.0),
    "dirichlet": lambda random_impl, key, a: random_impl.dirichlet(key, a * np.ones(3, np.float32))[0],
}


@pytest.mark.parametrize("compile_it", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("name", list(SAMPLERS_OF_SHAPE))
def test_gamma_second_derivative_raises(name, compile_it):
    key, sampler = np.asarray(real_random.PRNGKey(3)), SAMPLERS_OF_SHAPE[name]
    with pytest.raises(ValueError, match="Reverse-mode differentiation"):
        jax.grad(jax.grad(lambda a: sampler(real_random, key, a)))(np.float32(2.0))

    def square(a):
        return sampler(jaxort_random, key, a) ** 2

    def scanned(a):
        return jaxort.lax.scan(lambda total, _: (total + square(a), None), np.float32(0.0), None, length=2)[0]

    for second in (jaxort.grad(jaxort.grad(lambda a: sampler(jaxort_random, key, a))), jaxort.hessian(square),
                   jaxort.grad(jaxort.grad(scanned))):
        with pytest.raises(NotImplementedError, match="second derivatives of gamma samples"):
            (jaxort.jit(second) if compile_it else second)(np.float32(2.0))


# Second derivatives that do not differentiate d x / d a still work.
def test_gamma_second_derivatives_in_other_arguments():
    key = np.asarray(real_random.PRNGKey(3))

    def scaled(random_impl):
        return lambda a, scale: random_impl.gamma(key, a) * scale ** 3

    point = (np.float32(2.0), np.float32(1.5))
    assert_tree_close(jaxort.hessian(scaled(jaxort_random), 1)(*point), jax.hessian(scaled(real_random), 1)(*point), tol=2e-4)
    assert_tree_close(jaxort.grad(jaxort.grad(scaled(jaxort_random), 0), 1)(*point),
                      jax.grad(jax.grad(scaled(real_random), 0), 1)(*point), tol=2e-4)


def test_beta_and_dirichlet_gradients():
    key = np.asarray(real_random.PRNGKey(4))
    beta = lambda impl: lambda a, b: impl.beta(key, a, b, (200,)).sum()
    assert_tree_close(jaxort.grad(beta(jaxort_random), argnums=(0, 1))(np.float32(2.0), np.float32(3.0)),
                      jax.grad(beta(real_random), argnums=(0, 1))(np.float32(2.0), np.float32(3.0)), tol=2e-4)
    weights = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    dirichlet = lambda impl: lambda a: (impl.dirichlet(key, a) * weights).sum()
    assert_tree_close(jaxort.grad(dirichlet(jaxort_random))(DIRICHLET_ALPHA), jax.grad(dirichlet(real_random))(DIRICHLET_ALPHA), tol=2e-4)


# random_gamma_grad (a, x) over a grid with the edge values: NaN where JAX gives NaN, 0 at x = 0. Where x is far below
# a (never a sample) and at a = 1e6, XLA's float32 evaluation loses digits (as does ours, the other way round), so the
# values are only compared elsewhere; the reference test below checks against float64.
def test_random_gamma_grad_edges():
    from jaxort import _gamma_grad

    values = np.array([0.0, -1.0, np.nan, np.inf, 1e-30, 1e-5, 0.01, 0.5, 1.0, 2.0, 10.0, 100.0, 1e4, 1e6], np.float32)
    a, x = (array.ravel() for array in np.meshgrid(values, values, indexing="ij"))
    expected = np.asarray(jax.lax.random_gamma_grad(a, x))
    got = np.asarray(jaxort.jit(_gamma_grad.random_gamma_grad)(a, x))
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    comparable = ~np.isnan(expected) & ((a < 100) | ((x >= 0.2 * a) & (a < 1e6)))
    np.testing.assert_allclose(got[comparable], expected[comparable], rtol=2e-4, atol=0)


def test_random_gamma_grad_against_float64():
    from scipy import special

    from jaxort import _gamma_grad

    # scipy's gammainc is not accurate enough to differentiate for large a; those are compared with JAX above
    shapes = np.array([0.02, 0.3, 1.0, 2.5, 20.0, 60.0], np.float32)
    quantiles = np.array([0.001, 0.05, 0.3, 0.5, 0.8, 0.99], np.float64)
    a = np.repeat(shapes, len(quantiles))
    x = special.gammaincinv(a.astype(np.float64), np.tile(quantiles, len(shapes))).astype(np.float32).astype(np.float64)
    keep = x > 1e-30  # float32 underflows below that
    a, x = a[keep], x[keep]
    # d x / d a = -(dP / da) / (dP / dx), P regularized lower incomplete gamma, by a central difference in float64
    step = 1e-6 * a.astype(np.float64)
    dp_da = (special.gammainc(a + step, x) - special.gammainc(a - step, x)) / (2 * step)
    density = np.exp((a - 1) * np.log(x) - x - special.gammaln(a))
    want = -dp_da / density
    got = np.asarray(jaxort.jit(_gamma_grad.random_gamma_grad)(a, x.astype(np.float32)))
    assert keep.sum() > 30
    np.testing.assert_allclose(got, want, rtol=5e-4)


def test_gamma_shape_must_match_parameters():
    key = np.asarray(real_random.PRNGKey(0))
    with pytest.raises(ValueError, match="broadcast-compatible with shape"):
        jaxort_random.gamma(key, np.ones(3, np.float32), (2,))
    with pytest.raises(ValueError, match="broadcast-compatible with shape"):
        jaxort_random.dirichlet(key, DIRICHLET_ALPHA, (5,))


# jax.random.shuffle no longer exists; it was _shuffle, which is permutation(independent=True).
@pytest.mark.parametrize("shape, axis", [((12,), 0), ((12,), -1), ((3, 4), 0), ((3, 4), 1), ((3, 4), -1),
                                         ((2, 3, 4), 0), ((2, 3, 4), 1), ((2, 3, 4), 2), ((1, 5), 1), ((0, 4), 1)])
def test_shuffle(shape, axis):
    value = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    key = np.asarray(real_random.PRNGKey(7))
    shuffle = lambda k, x: jaxort_random.shuffle(k, x, axis=axis)
    expected = lambda k, x: real_random.permutation(k, x, axis=axis, independent=True)
    assert_tree_close(shuffle(key, value), expected(key, value), exact=True)
    assert_tree_close(jaxort.jit(shuffle)(key, value), jax.jit(expected)(key, value), exact=True)


def test_shuffle_is_independent_per_lane():
    value = np.tile(np.arange(8, dtype=np.int32)[:, None], (1, 6))
    result = np.asarray(jaxort_random.shuffle(np.asarray(real_random.PRNGKey(3)), value))
    assert len({tuple(column) for column in result.T}) > 1  # not one permutation shared by every column


@pytest.mark.parametrize("shape, axis", [((3, 4), 1), ((3, 4), -2), ((2, 3, 4), 1), ((2, 3, 4), 2)])
@pytest.mark.parametrize("independent", [False, True])
def test_permutation_axis(shape, axis, independent):
    value = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    key = np.asarray(real_random.PRNGKey(11))
    permutation = lambda impl: lambda k, x: impl.permutation(k, x, axis=axis, independent=independent)
    assert_tree_close(permutation(jaxort_random)(key, value), permutation(real_random)(key, value), exact=True)
    assert_tree_close(jaxort.jit(permutation(jaxort_random))(key, value), jax.jit(permutation(real_random))(key, value), exact=True)


def test_shuffle_errors():
    key = np.asarray(real_random.PRNGKey(0))
    with pytest.raises(ValueError, match="at least one dimension"):
        jaxort_random.shuffle(key, np.float32(1))
    with pytest.raises(ValueError, match="out of bounds"):
        jaxort_random.shuffle(key, np.zeros((2, 3), np.float32), axis=2)


# The seed and the distribution parameters can themselves be arguments of a jitted function.
def test_traced_seed_and_params():
    got = jaxort.jit(lambda seed_value: jaxort_random.normal(jaxort_random.PRNGKey(seed_value), (4,)))(np.int32(5))
    assert_tree_close(got, jax.jit(lambda seed_value: real_random.normal(real_random.PRNGKey(seed_value), (4,)))(5), tol=2e-5)
    func = lambda random_impl, key, offset: random_impl.uniform(key, (5,), minval=offset, maxval=offset + 1)
    got = jaxort.jit(lambda key, offset: func(jaxort_random, key, offset))(jaxort_random.PRNGKey(7), np.float32(2.0))
    assert_tree_close(got, jax.jit(lambda key, offset: func(real_random, key, offset))(real_random.PRNGKey(7), 2.0), exact=True)


def test_known_bits_without_jax_semantics_change():
    # Values computed with JAX 0.12 (jax_threefry_partitionable=True), so we notice if JAX changes this layout
    np.testing.assert_array_equal(jaxort_random.split(jaxort_random.PRNGKey(0)), [[1797259609, 2579123966], [928981903, 3453687069]])


# An array of keys has to be mapped with vmap.
def test_key_must_be_single():
    with pytest.raises(TypeError):
        jaxort_random.normal(jaxort_random.split(jaxort_random.PRNGKey(0), 3))


# uniform with a range ends in minval + f * (maxval - minval). XLA fuses this into one FMA on some CPUs
# (x86 Linux) and rounds twice on others (macOS arm64), so JAX itself differs by a few ulp between
# platforms. jaxort uses the fused form; allow one float32 epsilon of the range. The random bits and
# the [0, 1) floats are still checked bit for bit by "bits" and "uniform".
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("minval, maxval", [(-2.0, 5.0), (0.0, 1e-30), (-1e30, 1e30), (1e6, 1e6 + 1.0), (-0.0, 0.0)])
def test_uniform_range(minval, maxval, jit):
    def func(random_impl, key):
        return random_impl.uniform(key, (1000,), minval=minval, maxval=maxval)

    ours = jaxort.jit(lambda key: func(jaxort_random, key)) if jit else (lambda key: func(jaxort_random, key))
    theirs = jax.jit(lambda key: func(real_random, key)) if jit else (lambda key: func(real_random, key))
    got, expected = np.asarray(ours(jaxort_random.PRNGKey(7))), np.asarray(theirs(real_random.PRNGKey(7)))
    assert got.dtype == expected.dtype == np.float32
    # Rounding can reach maxval itself (JAX does the same, e.g. for [1e6, 1e6 + 1)).
    assert np.all(np.isfinite(got)) and np.all(got >= np.float32(minval)) and np.all(got <= np.float32(maxval))
    width = np.float64(np.float32(maxval)) - np.float64(np.float32(minval))
    atol = np.finfo(np.float32).eps * max(width, np.spacing(np.float32(abs(maxval))))
    np.testing.assert_allclose(got.astype(np.float64), expected.astype(np.float64), rtol=0, atol=atol)


# When maxval - minval is infinite or NaN (overflow or an infinite bound), jaxort returns NaN everywhere.
# JAX's result depends on how XLA compiles max(minval, minval + (x - 1) * width) with x in [1, 2): as
# fma(x, width, -width) + minval (jaxlib 0.12 on macOS arm64) it is inf - inf = NaN everywhere; computed as
# written it is e.g. inf for [-3e38, 3e38) and minval for [3e38, -3e38). JAX must give one of the two.
def _uniform_as_written(key, shape, minval, maxval):
    floats = np.asarray(real_random.uniform(key, shape))  # JAX's own [0, 1) samples: f * 1 + 0 is exact
    with np.errstate(all="ignore"):
        low, high = np.float32(minval), np.float32(maxval)
        return np.maximum(low, floats * (high - low) + low)


def _assert_jax_fused_or_as_written(expected, as_written):
    same = (expected == as_written) | (np.isnan(expected) & np.isnan(as_written))
    assert np.all(np.isnan(expected)) or np.all(same), (expected[:4], as_written[:4])


NONFINITE_RANGES = [(-3e38, 3e38), (3e38, -3e38), (0.0, np.inf), (-np.inf, 0.0), (-np.inf, np.inf), (np.inf, np.inf),
                    (1.0, np.nan), (np.nan, 1.0)]


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("minval, maxval", NONFINITE_RANGES)
def test_uniform_nonfinite_width(minval, maxval, jit):
    def func(random_impl, key):
        return random_impl.uniform(key, (100,), minval=minval, maxval=maxval)

    ours = jaxort.jit(lambda key: func(jaxort_random, key)) if jit else (lambda key: func(jaxort_random, key))
    got, expected = np.asarray(ours(jaxort_random.PRNGKey(7))), np.asarray(func(real_random, real_random.PRNGKey(7)))
    _assert_jax_fused_or_as_written(expected, _uniform_as_written(real_random.PRNGKey(7), (100,), minval, maxval))
    assert got.dtype == np.float32 and np.all(np.isnan(got))


# Bounds passed as traced arguments, as scalars under jit and per row under vmap (where XLA fuses differently
# and JAX gives inf for [0, inf) even on macOS arm64). jaxort gives NaN for every non-finite width; JAX may
# give either form (see test_uniform_nonfinite_width).
def test_uniform_traced_nonfinite_bounds():
    def func(random_impl, low, high):
        return random_impl.uniform(random_impl.PRNGKey(7), (3,), minval=low, maxval=high)

    for low, high in [(-3e38, 3e38), (0.0, np.inf)]:
        got = np.asarray(jaxort.jit(lambda lo, hi: func(jaxort_random, lo, hi))(np.float32(low), np.float32(high)))
        expected = np.asarray(jax.jit(lambda lo, hi: func(real_random, lo, hi))(np.float32(low), np.float32(high)))
        _assert_jax_fused_or_as_written(expected, _uniform_as_written(real_random.PRNGKey(7), (3,), low, high))
        assert np.all(np.isnan(got))

    minvals = np.array([0.0, 0.0, -3e38, -np.inf], np.float32)
    maxvals = np.array([1.0, np.inf, 3e38, 5.0], np.float32)
    got = np.asarray(jaxort.jit(jaxort.vmap(lambda lo, hi: func(jaxort_random, lo, hi)))(minvals, maxvals))
    expected = np.asarray(jax.jit(jax.vmap(lambda lo, hi: func(real_random, lo, hi)))(minvals, maxvals))
    np.testing.assert_allclose(got[0], expected[0], rtol=0, atol=np.finfo(np.float32).eps)
    assert np.all(np.isnan(got[1:]))
    for row in range(1, len(minvals)):
        _assert_jax_fused_or_as_written(expected[row], _uniform_as_written(real_random.PRNGKey(7), (3,), minvals[row], maxvals[row]))


# The covariance (and mean) may be traced, batched, and differentiated (the reparameterization trick).
def test_multivariate_normal_traced_covariance():
    key = np.asarray(real_random.PRNGKey(11))
    batch = np.stack([COVARIANCE, 2 * COVARIANCE])

    def draw(random_impl):
        return lambda mean, cov: random_impl.multivariate_normal(key, mean, cov, (4, 2))

    assert_tree_close(jaxort.jit(draw(jaxort_random))(MEAN, batch), jax.jit(draw(real_random))(MEAN, batch), tol=2e-5)

    def loss(random_impl, numpy_impl):
        return lambda mean, cov: numpy_impl.sum(draw(random_impl)(mean, cov) ** 2)

    got = jaxort.grad(loss(jaxort_random, jaxort.numpy), (0, 1))(MEAN, batch)
    assert_tree_close(got, jax.grad(loss(real_random, jax.numpy), (0, 1))(MEAN, batch), tol=2e-5)
    # Not positive definite: NaN samples, as in JAX.
    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]], np.float32)
    assert_tree_close(jaxort_random.multivariate_normal(key, MEAN, indefinite), real_random.multivariate_normal(key, MEAN, indefinite))
