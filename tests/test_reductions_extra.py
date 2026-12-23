"""average, cumprod, the nan reductions, ptp and count_nonzero against real JAX (values and gradients)."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")

# NumPy warns about the slices of only nans that the constant calls below are meant to handle.
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

NAN = np.nan
# Rows with nans, a row without, a row of only nans, infinities, zeros and repeated maxima.
WITH_NANS = np.array([[1.0, NAN, 3.0, -2.0], [NAN, NAN, NAN, NAN], [0.5, 2.0, 2.0, -1.0], [np.inf, 1.0, NAN, -np.inf], [0.0, -0.0, 4.0, NAN]], dtype=np.float32)
PLAIN = np.array([[1.0, -2.0, 3.0, 0.5], [4.0, 0.0, -1.0, 2.0], [2.0, 2.0, 2.0, 2.0]], dtype=np.float32)
INTEGERS = np.array([[3, -1, 2], [0, 5, -4]], dtype=np.int32)


def compare(function, *arguments, tol=1e-5):
    """Concrete, jit and vmap (over a batch of two) results of `function(module, *arguments)` against JAX."""
    with np.errstate(all="ignore"):
        expected = function(jax.numpy, *arguments)
        assert_tree_close(jaxort.jit(lambda *values: function(jnp, *values))(*arguments), expected, tol=tol)
        assert_tree_close(function(jnp, *arguments), expected, tol=tol)
        batch = [np.stack([argument, argument[::-1]]) if np.ndim(argument) else np.stack([argument, argument]) for argument in arguments]
        assert_tree_close(jaxort.vmap(lambda *values: function(jnp, *values))(*batch), jax.vmap(lambda *values: function(jax.numpy, *values))(*batch), tol=tol)


REDUCTIONS = {
    "nansum": lambda m, x: (m.nansum(x), m.nansum(x, axis=1), m.nansum(x, axis=0, keepdims=True)),
    "nanprod": lambda m, x: (m.nanprod(x), m.nanprod(x, axis=1), m.nanprod(x, axis=0, keepdims=True)),
    "nanmean": lambda m, x: (m.nanmean(x), m.nanmean(x, axis=1), m.nanmean(x, axis=0, keepdims=True)),
    "nanvar": lambda m, x: (m.nanvar(x), m.nanvar(x, axis=1), m.nanvar(x, axis=1, ddof=1), m.nanvar(x, axis=0, keepdims=True)),
    "nanstd": lambda m, x: (m.nanstd(x), m.nanstd(x, axis=1), m.nanstd(x, axis=0, ddof=1)),
    "nanmax": lambda m, x: (m.nanmax(x), m.nanmax(x, axis=1), m.nanmax(x, axis=0, keepdims=True)),
    "nanmin": lambda m, x: (m.nanmin(x), m.nanmin(x, axis=1), m.nanmin(x, axis=0, keepdims=True)),
    "nanargmax": lambda m, x: (m.nanargmax(x), m.nanargmax(x, axis=1), m.nanargmax(x, axis=0)),
    "nanargmin": lambda m, x: (m.nanargmin(x), m.nanargmin(x, axis=1), m.nanargmin(x, axis=0)),
    "nancumsum": lambda m, x: (m.nancumsum(x), m.nancumsum(x, axis=1), m.nancumsum(x, axis=0)),
    "nancumprod": lambda m, x: (m.nancumprod(x), m.nancumprod(x, axis=1), m.nancumprod(x, axis=0)),
}


@pytest.mark.parametrize("name", sorted(REDUCTIONS))
def test_nan_reductions(name):
    compare(REDUCTIONS[name], WITH_NANS)
    compare(REDUCTIONS[name], PLAIN)


@pytest.mark.parametrize("name", ["nansum", "nanmean", "nanmax", "nanargmax", "nancumsum"])
def test_nan_reductions_of_integers(name):
    compare(REDUCTIONS[name], INTEGERS)


OTHERS = {
    "ptp": lambda m, x: (m.ptp(x), m.ptp(x, axis=0), m.ptp(x, axis=1, keepdims=True)),
    "amax_amin": lambda m, x: (m.amax(x), m.amin(x, axis=1), m.amax(x, axis=0, keepdims=True)),
    "count_nonzero": lambda m, x: (m.count_nonzero(x), m.count_nonzero(x, axis=1), m.count_nonzero(x, axis=0, keepdims=True)),
    "cumprod": lambda m, x: (m.cumprod(x), m.cumprod(x, axis=0), m.cumprod(x, axis=1), m.cumprod(x, axis=-1)),
    "cumulative": lambda m, x: (m.cumulative_sum(x, axis=1), m.cumulative_prod(x, axis=0), m.cumulative_sum(x, axis=1, include_initial=True),
                                m.cumulative_prod(x, axis=0, include_initial=True)),
    "average": lambda m, x: (m.average(x), m.average(x, axis=0), m.average(x, axis=1, keepdims=True), m.average(x, axis=1, returned=True)),
    "weighted_average": lambda m, x: (m.average(x, weights=x * x + 1), m.average(x, axis=1, weights=x * x + 1, returned=True),
                                      m.average(x, axis=1, weights=m.array([1.0, 2.0, 0.5, 3.0], dtype=np.float32)),
                                      m.average(x, axis=0, weights=m.array([1.0, 0.0, 2.0], dtype=np.float32), returned=True, keepdims=True)),
}


@pytest.mark.parametrize("name", sorted(OTHERS))
def test_other_reductions(name):
    compare(OTHERS[name], PLAIN)


def test_integer_and_boolean_inputs():
    compare(lambda m, x: (m.ptp(x), m.count_nonzero(x, axis=0), m.cumprod(x, axis=1), m.average(x, axis=0)), INTEGERS)
    compare(lambda m, x: (m.cumprod(x > 0, axis=1), m.count_nonzero(x > 0)), PLAIN)


# Products in log2(n) rounds, in float32: the zeros and signs are exact and the products agree with the sequential ones.
# (Not covered: a partial product that overflows after a zero gives nan, where the sequential product stays 0.)
def test_cumprod_is_exact_where_it_should_be():
    values = np.array([2.0, -3.0, 0.0, 5.0, -7.0, 0.5, 1e-3, 1e10, 1e10, -1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32)
    got = np.asarray(jaxort.jit(jnp.cumprod)(values))
    with np.errstate(all="ignore"):
        expected = np.cumprod(values.astype(np.float64)).astype(np.float32)
    np.testing.assert_array_equal(np.isinf(got), np.isinf(expected))
    np.testing.assert_array_equal(got == 0, expected == 0)
    finite = np.isfinite(expected) & (expected != 0)
    np.testing.assert_allclose(got[finite], expected[finite], rtol=1e-6)
    ints = np.array([2, 3, 5, 7, 11, 13, 17], dtype=np.int32)
    np.testing.assert_array_equal(jaxort.jit(jnp.cumprod)(ints), np.cumprod(ints))
    np.testing.assert_array_equal(jaxort.jit(jnp.cumprod)(np.arange(1, 34, dtype=np.int32)), jax.numpy.cumprod(np.arange(1, 34, dtype=np.int32)))  # wraps like JAX


@pytest.mark.parametrize("name", ["nansum", "nanprod", "nanmean", "nanvar", "nanstd", "nanmax", "nanmin", "nancumsum", "nancumprod"])
def test_nan_reduction_gradients(name):
    function = REDUCTIONS[name]
    data = WITH_NANS[[0, 2, 4]]  # rows with nan or zero, but none made only of nans: nanmean and nanvar of those are nan
    loss = lambda module, x: sum(module.sum(jnp.where(jnp.isnan(leaf), 0.0, leaf) * (index + 1)) if module is jnp else
                                 module.sum(jax.numpy.where(jax.numpy.isnan(leaf), 0.0, leaf) * (index + 1))
                                 for index, leaf in enumerate(jax.tree_util.tree_leaves(function(module, x))))
    with np.errstate(all="ignore"):
        assert_tree_close(jaxort.grad(lambda x: loss(jnp, x))(data), jax.grad(lambda x: loss(jax.numpy, x))(data), tol=1e-4)


@pytest.mark.parametrize("name", ["cumprod", "average", "weighted_average", "ptp", "cumulative"])
def test_other_gradients(name):
    function = OTHERS[name]
    def loss(module, x):
        leaves = jax.tree_util.tree_leaves(function(module, x))
        return sum(module.sum(leaf.astype(np.float32) * (index + 1)) for index, leaf in enumerate(leaves))
    assert_tree_close(jaxort.grad(lambda x: loss(jnp, x))(PLAIN), jax.grad(lambda x: loss(jax.numpy, x))(PLAIN), tol=1e-4)
    # second derivative of a cumulative product, which has repeated factors
    if name == "cumprod":
        value = np.array([1.5, -2.0, 0.5, 3.0, 2.0], dtype=np.float32)
        assert_tree_close(jaxort.hessian(lambda x: jnp.sum(jnp.cumprod(x) ** 2))(value), jax.hessian(lambda x: jax.numpy.sum(jax.numpy.cumprod(x) ** 2))(value), tol=1e-3)
    # a zero factor: the gradient of the product is the product of the others, not nan
    zeros = np.array([2.0, 0.0, 3.0, 4.0], dtype=np.float32)
    assert_tree_close(jaxort.grad(lambda x: jnp.sum(jnp.cumprod(x)))(zeros), jax.grad(lambda x: jax.numpy.sum(jax.numpy.cumprod(x)))(zeros))


def test_average_errors():
    ones = np.ones(3, dtype=np.float32)
    with pytest.raises(ValueError, match="Axis must be specified"):
        jaxort.jit(lambda x: jnp.average(x, weights=ones))(PLAIN)
    with pytest.raises(ValueError, match="1D weights expected"):
        jaxort.jit(lambda x: jnp.average(x, axis=1, weights=np.ones((3, 3), dtype=np.float32)))(PLAIN)
    with pytest.raises(ValueError, match="not compatible"):
        jaxort.jit(lambda x: jnp.average(x, axis=1, weights=np.ones(3, dtype=np.float32)))(PLAIN[:, :2])
    with pytest.raises(ValueError, match="axis must be specified"):
        jaxort.jit(lambda x: jnp.cumulative_sum(x))(PLAIN)


# dtype, initial and where of sum / max / min / mean. On traced values they were dropped without an error, so
# jnp.sum(x, where=x > 0) summed every element (0.26 instead of 3.53 on a 3 x 4 normal sample).
COLUMNS = np.array([True, False, True, True])
OPTIONS = {
    "sum_where": lambda m, x: (m.sum(x, where=x > 0), m.sum(x, axis=0, where=x > 0), m.sum(x, axis=1, keepdims=True, where=COLUMNS)),
    "sum_initial": lambda m, x: (m.sum(x, initial=10.0), m.sum(x, axis=1, initial=-1.0, where=x < 2)),
    "sum_dtype": lambda m, x: (m.sum(x, dtype=np.int32), m.sum(x > 0, axis=0, dtype=np.float32), m.sum(x, axis=1, dtype=np.float32)),
    "max_initial": lambda m, x: (m.max(x, initial=5.0), m.max(x, axis=1, initial=2.5), m.amax(x, axis=0, initial=-10.0, keepdims=True)),
    "max_where": lambda m, x: (m.max(x, axis=0, where=x < 2, initial=-5.0), m.max(x, where=x > 100, initial=-1.0)),
    "min_where": lambda m, x: (m.min(x, axis=1, where=x > 0, initial=50.0), m.amin(x, initial=1.0, where=COLUMNS)),
    "mean_where": lambda m, x: (m.mean(x, where=x > 0), m.mean(x, axis=0, keepdims=True, where=x > 0), m.mean(x, axis=1, where=x > 5)),
    "mean_dtype": lambda m, x: (m.mean(x, dtype=np.float32), m.mean(x, axis=0, dtype=np.float32, where=x != 0)),
}


@pytest.mark.parametrize("name", sorted(OPTIONS))
def test_reduction_options(name):
    compare(OPTIONS[name], PLAIN)
    if name not in ("sum_where", "min_where"):  # COLUMNS has 4 entries; INTEGERS has 3 columns
        compare(OPTIONS[name], INTEGERS)


# The elements left out by `where` get no gradient; `initial` takes the gradient where it is the maximum.
@pytest.mark.parametrize("name", ["sum_where", "sum_initial", "max_initial", "max_where", "min_where", "mean_where"])
def test_reduction_option_gradients(name):
    function = OPTIONS[name]
    def loss(module, x):
        return sum(module.sum(leaf * (index + 1)) for index, leaf in enumerate(jax.tree_util.tree_leaves(function(module, x * x))))
    with np.errstate(all="ignore"):
        assert_tree_close(jaxort.grad(lambda x: loss(jnp, x))(PLAIN), jax.grad(lambda x: loss(jax.numpy, x))(PLAIN), tol=1e-5)


def test_reduction_option_errors():
    for module, run in ((jnp, jaxort.jit), (jax.numpy, jax.jit)):
        with pytest.raises(ValueError, match="to use a where mask one has to specify 'initial'"):
            run(lambda x: module.max(x, where=x > 0))(PLAIN)
        with pytest.raises(NotImplementedError, match="The 'out' argument to jnp.sum is not supported"):
            run(lambda x: module.sum(x, out=x))(PLAIN)


# A nan is the maximum and the minimum, as in JAX, and argmax / argmin give the index of the first nan. onnxruntime's
# ReduceMax and ArgMax skip nans, so jnp.max([1, nan, 3]) was 3 and jnp.argmax of it 2 (JAX: nan and 1).
EXTREMA = {
    "max_min": lambda m, x: (m.max(x), m.max(x, axis=1), m.min(x, axis=0, keepdims=True), m.min(x, axis=-1)),
    "amax_amin_ptp": lambda m, x: (m.amax(x, axis=0), m.amin(x), m.ptp(x, axis=1), m.ptp(x)),
    "methods": lambda m, x: (m.asarray(x).max(axis=1), m.asarray(x).min()),
    "argmax_argmin": lambda m, x: (m.argmax(x), m.argmax(x, axis=1), m.argmin(x, axis=0), m.argmin(x, axis=1, keepdims=True)),
    "with_where": lambda m, x: (m.max(x, axis=1, where=~m.isnan(x), initial=-100.0), m.min(x, initial=0.0)),
}


@pytest.mark.parametrize("name", sorted(EXTREMA))
def test_nan_is_the_extremum(name):
    compare(EXTREMA[name], WITH_NANS)
    compare(EXTREMA[name], PLAIN)  # without a nan, nothing changes (ties, -0.0 and infinities included)
    compare(EXTREMA[name], np.array([[np.inf, -0.0, 0.0], [-np.inf, -np.inf, 1.0]], dtype=np.float32))


# The gradient of a maximum that is nan is nan, as in JAX; rows without a nan keep theirs (ties split in half).
def test_nan_extremum_gradients():
    rows = WITH_NANS[[0, 2]]
    for reducer in ("max", "min"):
        got = jaxort.grad(lambda x: jnp.sum(getattr(jnp, reducer)(x, axis=1) * np.array([1.0, 2.0], np.float32)))(rows)
        expected = jax.grad(lambda x: jax.numpy.sum(getattr(jax.numpy, reducer)(x, axis=1) * np.array([1.0, 2.0], np.float32)))(rows)
        np.testing.assert_array_equal(got, expected)
