"""Check the jax.scipy.stats distributions against real JAX: values (including edge inputs), gradients, hessians."""
import importlib

import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort

jax = pytest.importorskip("jax")

EDGE = [0.0, -0.0, 1e-30, 1e-6, 0.3, 0.5, 1.0, 1.5, 2.0, 7.0, 3e38, np.inf, -np.inf, np.nan, -0.5, -2.0]
X = np.array(EDGE, np.float32)
INTEGERS = np.array([-1.0, 0.0, -0.0, 1.0, 2.0, 2.5, 5.0, 40.0, np.inf, np.nan], np.float32)
PROBABILITIES = np.array([0.0, -0.0, 1e-30, 0.25, 0.5, 1.0, 1.5, -0.5, np.nan], np.float32)

# (distribution, function, arguments): the first argument is the evaluation point, the rest parameters.
CASES = [
    ("bernoulli", "logpmf", (INTEGERS, np.float32(0.3))),
    ("bernoulli", "logpmf", (INTEGERS, np.float32(0.0))),
    ("bernoulli", "logpmf", (INTEGERS, np.float32(1.0), np.float32(1.0))),
    ("bernoulli", "pmf", (INTEGERS, PROBABILITIES[:, None])),
    ("bernoulli", "cdf", (X, np.float32(0.3))),
    ("bernoulli", "cdf", (np.float32(0.5), PROBABILITIES)),
    ("bernoulli", "ppf", (PROBABILITIES, np.float32(0.3))),
    ("poisson", "logpmf", (INTEGERS, np.float32(3.5))),
    ("poisson", "logpmf", (INTEGERS, np.float32(0.0))),
    ("poisson", "logpmf", (INTEGERS, np.float32(1e3), np.float32(2.0))),
    ("poisson", "pmf", (INTEGERS, np.float32(2.0))),
    ("gamma", "logpdf", (X, np.float32(2.5))),
    ("gamma", "logpdf", (X, np.float32(1.0))),
    ("gamma", "logpdf", (X, np.float32(0.5), np.float32(-1.0), np.float32(2.0))),
    ("gamma", "pdf", (X, np.float32(3.0), np.float32(0.0), np.float32(0.5))),
    ("beta", "logpdf", (X, np.float32(2.0), np.float32(3.0))),
    ("beta", "logpdf", (X, np.float32(0.5), np.float32(0.5))),
    ("beta", "logpdf", (X, np.float32(1.0), np.float32(1.0))),
    ("beta", "logpdf", (X, np.float32(30.0), np.float32(200.0), np.float32(-1.0), np.float32(4.0))),
    ("beta", "logpdf", (X, np.float32(-1.0), np.float32(2.0))),
    ("beta", "pdf", (X, np.float32(2.0), np.float32(5.0))),
    ("expon", "logpdf", (X, np.float32(0.0), np.float32(2.0))),
    ("expon", "pdf", (X, np.float32(1.0), np.float32(0.5))),
    ("expon", "cdf", (X, np.float32(0.0), np.float32(2.0))),
    ("expon", "logcdf", (X, np.float32(-1.0), np.float32(0.5))),
    ("expon", "sf", (X,)),
    ("expon", "logsf", (X, np.float32(1.0))),
    ("expon", "ppf", (PROBABILITIES, np.float32(1.0), np.float32(3.0))),
    ("uniform", "logpdf", (X,)),
    ("uniform", "logpdf", (X, np.float32(-1.0), np.float32(3.0))),
    ("uniform", "pdf", (X, np.float32(0.5), np.float32(0.25))),
    ("uniform", "cdf", (X, np.float32(-1.0), np.float32(3.0))),
    ("uniform", "ppf", (PROBABILITIES, np.float32(-1.0), np.float32(3.0))),
    ("t", "logpdf", (X, np.float32(3.0))),
    ("t", "logpdf", (X, np.float32(1.0), np.float32(1.0), np.float32(2.0))),
    ("t", "logpdf", (X, np.float32(0.5))),
    ("t", "logpdf", (X, np.float32(40.0))),
    ("t", "logpdf", (X, np.float32(1e5))),
    ("t", "pdf", (X, np.float32(4.0))),
    ("norm", "cdf", (X,)),
    ("norm", "cdf", (-X, np.float32(1.0), np.float32(2.0))),
    ("norm", "logcdf", (X,)),
    ("norm", "logcdf", (-X, np.float32(-1.0), np.float32(0.5))),
]


def call(module_root, distribution, function, args):
    module = importlib.import_module(f"{module_root}.scipy.stats.{distribution}")
    return getattr(module, function)(*args)


@pytest.mark.parametrize("case", range(len(CASES)), ids=[f"{d}.{f}.{i}" for i, (d, f, _) in enumerate(CASES)])
def test_values(case):
    distribution, function, args = CASES[case]
    expected = call("jax", distribution, function, args)
    jitted = jaxort.jit(lambda *inner: call("jaxort", distribution, function, inner))(*args)
    with np.errstate(all="ignore"):
        eager = call("jaxort", distribution, function, args)
    assert_tree_close(jitted, expected, tol=1e-5)
    assert_tree_close(eager, expected, tol=1e-5)


# Gradients w.r.t. every argument at interior points, compared with JAX.
GRADIENT_CASES = [
    ("bernoulli", "logpmf", (np.float32(1.0), np.float32(0.3))),
    ("bernoulli", "logpmf", (np.float32(0.0), np.float32(0.3))),
    ("poisson", "logpmf", (np.float32(3.0), np.float32(2.5))),
    ("poisson", "logpmf", (np.float32(0.0), np.float32(2.5))),
    ("gamma", "logpdf", (np.float32(1.7), np.float32(2.5), np.float32(0.2), np.float32(1.5))),
    ("gamma", "logpdf", (np.float32(1.7), np.float32(1.0))),  # (a - 1) = 0: xlogy's derivative is log(y)
    ("beta", "logpdf", (np.float32(0.3), np.float32(2.0), np.float32(3.0))),
    ("beta", "logpdf", (np.float32(0.3), np.float32(1.0), np.float32(1.0))),
    ("beta", "logpdf", (np.float32(0.3), np.float32(20.0), np.float32(9.0))),
    ("expon", "logpdf", (np.float32(1.7), np.float32(0.2), np.float32(1.5))),
    ("expon", "cdf", (np.float32(1.7), np.float32(0.2), np.float32(1.5))),
    ("expon", "logcdf", (np.float32(0.4), np.float32(0.2), np.float32(1.5))),
    ("expon", "logcdf", (np.float32(4.0), np.float32(0.2), np.float32(1.5))),
    ("uniform", "logpdf", (np.float32(0.7), np.float32(0.2), np.float32(1.5))),
    ("uniform", "cdf", (np.float32(0.7), np.float32(0.2), np.float32(1.5))),
    ("t", "logpdf", (np.float32(0.7), np.float32(3.0), np.float32(0.2), np.float32(1.5))),
    ("t", "logpdf", (np.float32(0.7), np.float32(30.0))),
    ("norm", "cdf", (np.float32(-1.7), np.float32(0.2), np.float32(1.5))),
    ("norm", "cdf", (np.float32(-8.0),)),
    ("norm", "logcdf", (np.float32(0.4), np.float32(0.2), np.float32(1.5))),
    ("norm", "logcdf", (np.float32(-8.0),)),
    ("norm", "logcdf", (np.float32(-30.0), np.float32(1.0), np.float32(2.0))),
    ("norm", "logcdf", (np.float32(4.0),)),
]


@pytest.mark.parametrize("case", range(len(GRADIENT_CASES)), ids=[f"{d}.{f}.{i}" for i, (d, f, _) in enumerate(GRADIENT_CASES)])
def test_gradients(case):
    distribution, function, args = GRADIENT_CASES[case]
    argnums = tuple(range(len(args)))
    expected = jax.grad(lambda *inner: call("jax", distribution, function, inner), argnums)(*args)
    got = jaxort.grad(lambda *inner: call("jaxort", distribution, function, inner), argnums)(*args)
    assert_tree_close(got, expected, tol=2e-5)
    expected_hessian = jax.hessian(lambda *inner: call("jax", distribution, function, inner), argnums)(*args)
    got_hessian = jaxort.hessian(lambda *inner: call("jaxort", distribution, function, inner), argnums)(*args)
    assert_tree_close(got_hessian, expected_hessian, tol=1e-4)



# The normal CDF in its tails, against float64. 0.5 (1 + erf(x / sqrt 2)) was 0 at x = -6 (the CDF is 9.9e-10), its
# log -inf (-20.7), and off by 2.6e-4 relative at x = -4; log(cdf) rounded the CDF to 1 for x >= 5.3. The comparisons
# above use 1e-5 as an absolute tolerance too, which hides all of that. The errors here are at most 7 ulp (4e-7).
NORM_POINTS = np.concatenate([-np.logspace(-3, 3, 400), np.logspace(-3, 1.6, 200), np.linspace(-14, 8, 500)]).astype(np.float32)


def test_norm_cdf_tails_against_float64():
    import scipy.special

    points = NORM_POINTS.astype(np.float64)
    expected = {"cdf": scipy.special.ndtr(points), "logcdf": scipy.special.log_ndtr(points)}
    # d/dx log ndtr(x) = pdf / cdf, written with logs so that it stays finite far into the left tail
    expected_grad = np.exp(-0.5 * points ** 2 - 0.5 * np.log(2 * np.pi) - expected["logcdf"])
    norm = jaxort.scipy.stats.norm
    for name in ("cdf", "logcdf"):
        normal = np.abs(expected[name]) > 1.2e-38  # float32 subnormals (cdf below x = -13) are left out
        for got in (jaxort.jit(getattr(norm, name))(NORM_POINTS), getattr(norm, name)(NORM_POINTS)):
            relative = np.abs(np.asarray(got, np.float64) - expected[name])[normal] / np.abs(expected[name][normal])
            assert relative.max() < 1e-6, (name, NORM_POINTS[normal][relative.argmax()], relative.max())
    got_grad = np.asarray(jaxort.jit(jaxort.vmap(jaxort.grad(norm.logcdf)))(NORM_POINTS), np.float64)
    normal = expected_grad > 1.2e-38
    assert (np.abs(got_grad - expected_grad)[normal] / expected_grad[normal]).max() < 1e-6


DIRICHLET_ALPHA = np.array([0.5, 2.0, 3.0], np.float32)
DIRICHLET_POINTS = {
    "inside": np.array([0.2, 0.3, 0.5], np.float32),
    "leave_last_out": np.array([0.2, 0.3], np.float32),
    "batch": np.array([[0.2, 0.1, 0.6], [0.3, 0.8, 0.0], [0.5, 0.1, 0.4]], np.float32),  # columns are points
    "off_simplex": np.array([0.2, 0.3, 0.6], np.float32),
    "zero": np.array([0.0, 0.5, 0.5], np.float32),
    "nan": np.array([np.nan, 0.5, 0.5], np.float32),
}


@pytest.mark.parametrize("name", sorted(DIRICHLET_POINTS))
def test_dirichlet(name):
    x = DIRICHLET_POINTS[name]
    for function in ("logpdf", "pdf"):
        expected = call("jax", "dirichlet", function, (x, DIRICHLET_ALPHA))
        assert_tree_close(jaxort.jit(lambda *inner: call("jaxort", "dirichlet", function, inner))(x, DIRICHLET_ALPHA), expected, tol=1e-5)
        assert_tree_close(call("jaxort", "dirichlet", function, (x, DIRICHLET_ALPHA)), expected, tol=1e-5)


def test_dirichlet_gradients():
    x = DIRICHLET_POINTS["inside"]

    def loss(root):
        return lambda point, alpha: call(root, "dirichlet", "logpdf", (point, alpha))

    assert_tree_close(jaxort.grad(loss("jaxort"), (0, 1))(x, DIRICHLET_ALPHA), jax.grad(loss("jax"), (0, 1))(x, DIRICHLET_ALPHA), tol=1e-5)
    with pytest.raises(ValueError):
        jaxort.scipy.stats.dirichlet.logpdf(x, DIRICHLET_ALPHA[:, None])


BETALN_VALUES = np.array([1e-3, 0.1, 0.5, 1.0, 2.0, 3.5, 7.9, 8.0, 8.1, 20.0, 100.0, 1e3, 1e4, 1e6], np.float32)


def test_betaln_against_float64():
    import scipy.special

    a, b = (values.ravel() for values in np.meshgrid(BETALN_VALUES, BETALN_VALUES))
    expected = scipy.special.betaln(a.astype(np.float64), b.astype(np.float64))
    got = np.asarray(jaxort.jit(jaxort.scipy.special.betaln)(a, b), np.float64)
    # Relative error (absolute below 1). gammaln(a) + gammaln(b) - gammaln(a + b) alone gives 1.3 at (1e6, 1).
    assert (np.abs(got - expected) / np.maximum(1.0, np.abs(expected))).max() < 2e-6
    assert_tree_close(jaxort.scipy.special.betaln(a, b), expected, tol=1e-6)  # constants: float64 lgamma
    digamma = scipy.special.digamma
    expected_grad = digamma(a.astype(np.float64)) - digamma((a + b).astype(np.float64))
    got_grad = np.asarray(jaxort.jit(jaxort.vmap(jaxort.grad(jaxort.scipy.special.betaln)))(a, b), np.float64)
    assert (np.abs(got_grad - expected_grad) / np.maximum(1.0, np.abs(expected_grad))).max() < 1e-5


def test_under_vmap():
    points = np.array([0.1, 0.7, 2.0], np.float32)
    shapes = np.array([0.5, 2.0, 9.0], np.float32)
    got = jaxort.vmap(jaxort.scipy.stats.gamma.logpdf)(points, shapes)
    assert_tree_close(got, jax.vmap(jax.scipy.stats.gamma.logpdf)(points, shapes), tol=1e-5)


def test_install_aliases():
    jaxort.install()
    try:
        for name in ("bernoulli", "beta", "dirichlet", "expon", "gamma", "multivariate_normal", "poisson", "t", "uniform"):
            module = importlib.import_module(f"jax.scipy.stats.{name}")
            assert module is getattr(jaxort.scipy.stats, name)
    finally:
        jaxort.uninstall()


# ---------------------------------------------------------------- multivariate_normal

def covariance(size, batch=(), seed=3):
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=batch + (size, size))
    return (factor @ np.swapaxes(factor, -1, -2) + size * np.eye(size)).astype(np.float32)


MVN_CASES = {
    "one_point": (np.array([0.5, -1.0, 2.0], np.float32), np.array([0.1, 0.2, -0.3], np.float32), covariance(3)),
    "points": (np.random.default_rng(4).normal(size=(5, 3)).astype(np.float32), np.zeros(3, np.float32), covariance(3)),
    "batch_of_covariances": (np.random.default_rng(5).normal(size=(2, 3)).astype(np.float32), np.ones(3, np.float32), covariance(3, (2,))),
    "1d": (np.array([0.3], np.float32), np.array([0.0], np.float32), np.array([[2.0]], np.float32)),
    "scalar_mean": (np.array([0.3, -1.0], np.float32), np.float32(0.5), np.float32(2.0)),
    "scalar_cov": (np.array([[0.3, -1.0], [2.0, 0.0]], np.float32), np.array([0.5, 0.0], np.float32), np.float32(1.5)),
    "not_positive_definite": (np.zeros(2, np.float32), np.zeros(2, np.float32), np.array([[1.0, 2.0], [2.0, 1.0]], np.float32)),
    "inf_point": (np.array([np.inf, 0.0], np.float32), np.zeros(2, np.float32), covariance(2)),
    "nan_point": (np.array([np.nan, 0.0], np.float32), np.zeros(2, np.float32), covariance(2)),
    "tiny_covariance": (np.array([1e-20, -1e-20], np.float32), np.zeros(2, np.float32), covariance(2) * 1e-30),
}


@pytest.mark.parametrize("name", sorted(MVN_CASES))
def test_multivariate_normal(name):
    args = MVN_CASES[name]
    for function in ("logpdf", "pdf"):
        expected = call("jax", "multivariate_normal", function, args)
        jitted = jaxort.jit(lambda *inner: call("jaxort", "multivariate_normal", function, inner))(*args)
        assert_tree_close(jitted, expected, tol=1e-5)
        assert_tree_close(call("jaxort", "multivariate_normal", function, args), expected, tol=1e-5)


@pytest.mark.parametrize("name", ["one_point", "points", "batch_of_covariances", "1d", "scalar_cov"])
def test_multivariate_normal_gradients(name):
    args = MVN_CASES[name]

    def loss(root):
        return lambda *inner: call(root, "multivariate_normal", "logpdf", inner).sum()

    assert_tree_close(jaxort.grad(loss("jaxort"), (0, 1, 2))(*args), jax.grad(loss("jax"), (0, 1, 2))(*args), tol=1e-5)


def test_multivariate_normal_hessian_and_traced_covariance_only():
    x, mean, cov = MVN_CASES["one_point"]

    def loss(root):
        return lambda scale: call(root, "multivariate_normal", "logpdf", (x, mean, cov * scale))

    assert_tree_close(jaxort.hessian(loss("jaxort"))(np.float32(1.3)), jax.hessian(loss("jax"))(np.float32(1.3)), tol=1e-5)
    with pytest.raises(NotImplementedError):
        jaxort.scipy.stats.multivariate_normal.logpdf(x, mean, cov, allow_singular=True)
