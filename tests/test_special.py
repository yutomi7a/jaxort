"""Check gammaln, factorial, binom and `.at[...].set` against real JAX."""
import importlib
import sys

import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp
from jaxort.scipy import special
from jaxort.scipy.stats import binom

jax = pytest.importorskip("jax")
from jax.scipy import special as real_special
from jax.scipy.stats import binom as real_binom

# Includes the reflection branch (< 0.5), the poles and large values.
GAMMALN_INPUTS = np.array([-2.5, -1.0, -0.5, 0.0, 0.1, 0.5, 1.0, 2.0, 3.5, 10.0, 100.0, np.inf], dtype=np.float32)


def test_gammaln():
    expected = real_special.gammaln(GAMMALN_INPUTS)
    assert_tree_close(jaxort.jit(special.gammaln)(GAMMALN_INPUTS), expected, tol=2e-6)
    assert_tree_close(special.gammaln(GAMMALN_INPUTS), expected, tol=2e-6)


# Both sides of the reflection, including positive integers (where its unused branch has log(0)).
@pytest.mark.parametrize("x", [-2.5, -0.5, 0.1, 0.5, 1.0, 2.0, 3.5, 10.0, 100.0])
def test_gammaln_grad(x):
    x = np.float32(x)
    assert_tree_close(jaxort.grad(special.gammaln)(x), jax.grad(real_special.gammaln)(x))
    assert_tree_close(jaxort.grad(jaxort.grad(special.gammaln))(x), jax.grad(jax.grad(real_special.gammaln))(x))



# The derivative of gammaln is digamma and the second is trigamma, as in JAX: -inf at +0 and inf at -0, nan at the
# negative integers and at -inf, inf at inf, then inf at all the poles and at -inf, 0 at inf. Differentiating the
# Lanczos formula gave -inf at -0, -1 and -2 and nan at inf, and nan for every second derivative there.
POLES = np.array([0.0, -0.0, -1.0, -2.0, -30.0, np.inf, -np.inf, np.nan, 1e-30, -1e-30, -0.9999999, -1.0000001], dtype=np.float32)


def test_gammaln_derivatives_at_the_poles():
    first = jaxort.vmap(jaxort.grad(special.gammaln))(POLES)
    np.testing.assert_array_equal(np.asarray(first), np.asarray(jax.vmap(jax.grad(real_special.gammaln))(POLES)))
    second = jaxort.vmap(jaxort.grad(jaxort.grad(special.gammaln)))(POLES)
    expected = jax.vmap(jax.grad(jax.grad(real_special.gammaln)))(POLES)
    np.testing.assert_allclose(np.asarray(second), np.asarray(expected), rtol=1e-6)


# Against float64, with the error scaled by max(1, |digamma|) since digamma has roots (1.46, and one between each two
# negative poles). In float32 the formula cancelled to 1.2e-6; digamma is now computed in float64 and rounded once,
# like XLA's (5.9e-8 here). trigamma has only positive terms, and stays within 4e-7 relative in float32.
def test_gammaln_derivative_accuracy():
    scipy_special = pytest.importorskip("scipy.special")
    values = np.concatenate([np.linspace(-20, 30, 20001), np.geomspace(1e-20, 1e10, 2000), -np.geomspace(1e-20, 1e7, 2000)])
    values = values.astype(np.float32)
    values = values[(values > 0) | (values != np.floor(values))]
    wide = values.astype(np.float64)
    first = np.asarray(jaxort.vmap(jaxort.grad(special.gammaln))(values), np.float64)
    reference = scipy_special.digamma(wide)
    assert np.max(np.abs(first - reference) / np.maximum(1, np.abs(reference))) < 1e-7
    with np.errstate(over="ignore"):
        second = np.asarray(jaxort.vmap(jaxort.grad(jaxort.grad(special.gammaln)))(values), np.float64)
        reference = scipy_special.polygamma(1, wide)
    finite = reference < 3e38
    assert np.max(np.abs(second - reference)[finite] / reference[finite]) < 5e-7
    np.testing.assert_array_equal(second[reference > 3.5e38], np.inf)  # above the largest float32


@pytest.mark.parametrize("values", [np.arange(-2, 21, dtype=np.int32), np.array([-0.5, 0.5, 2.5], dtype=np.float32)])
def test_factorial(values):
    expected = real_special.factorial(values)
    assert_tree_close(jaxort.jit(special.factorial)(values), expected, tol=1e-5)
    assert_tree_close(special.factorial(values), expected, tol=1e-5)


@pytest.mark.parametrize("p", [0.0, 0.3, 0.62, 1.0])
def test_binom(p):
    k = np.array([-1.0, 0.0, 1.0, 2.5, 3.0, 10.0, 11.0], dtype=np.float32)
    for name in ("pmf", "logpmf"):
        function, expected = getattr(binom, name), getattr(real_binom, name)(k, 10, p)
        assert_tree_close(jaxort.jit(function)(k, 10, np.float32(p)), expected, tol=1e-5)
        assert_tree_close(function(k, 10, p), expected, tol=1e-5)


def test_binom_under_vmap():
    successes = np.arange(5, dtype=np.int32)
    got = jaxort.vmap(jaxort.jit(binom.pmf), (0, None, None))(successes, 4, 0.62)
    assert_tree_close(got, real_binom.pmf(successes, 4, 0.62))


def test_at_set():
    values = np.array([[0.999999, 0.5], [1e-9, 2.0]], dtype=np.float32)
    got = jnp.array(values).at[jnp.isclose(jnp.array(values), 1.0, atol=1e-5)].set(1)
    assert_tree_close(got, jax.numpy.array(values).at[jax.numpy.isclose(values, 1.0, atol=1e-5)].set(1), exact=True)
    original = jnp.zeros(3)
    assert_tree_close(original.at[1].set(5), np.array([0, 5, 0], dtype=np.float32), exact=True)
    assert_tree_close(original, np.zeros(3, dtype=np.float32), exact=True)  # not modified in place


def test_at_on_traced_values():
    assert_tree_close(jaxort.jit(lambda x: x.at[0].set(1.0))(jnp.zeros(2)), np.array([1, 0], dtype=np.float32), exact=True)
    assert_tree_close(jaxort.jit(lambda x: jnp.zeros(2).at[0].set(x))(1.0), np.array([1, 0], dtype=np.float32), exact=True)


# A traced mask has a length known only at run time; a float index is not an index.
def test_at_set_rejects_traced_masks_and_float_indices():
    with pytest.raises(NotImplementedError, match="boolean mask"):
        jaxort.jit(lambda x: x.at[x > 0].set(1.0))(jnp.zeros(2))
    with pytest.raises(TypeError, match="integers"):
        jaxort.jit(lambda x, i: x.at[i].set(1.0))(jnp.zeros(2), np.float32(1))


# JAX returns a 0-d array for a single element; code such as memo's print_table relies on `.item()`.
@pytest.mark.parametrize("values", [[0.5, 1.5], [1, 2]])
def test_single_element_is_an_array(values):
    element = jnp.array(values)[1]
    assert isinstance(element, jnp.ndarray) and element.shape == ()
    assert element.dtype == jax.numpy.array(values)[1].dtype
    assert type(element.item()) is type(values[1])


# The ways third-party code reaches these functions after install().
def test_installed_imports(installed):
    from jax.scipy.special import factorial
    from jax.scipy.stats.binom import pmf

    assert factorial is special.factorial
    assert pmf is binom.pmf


COIN_MODEL = '''
from enum import IntEnum
from memo import memo

class Side(IntEnum):
    HEADS = 0
    TAILS = 1

@memo
def coin[_x: Side]():
    observer: knows(_x)
    observer: chooses(y in Side, wpp=1)
    return Pr[observer.y == _x]
'''


# memo's print_table rounds values with `.at[...].set`.
def test_print_table(installed, tmp_path, monkeypatch, capsys):
    pytest.importorskip("memo")
    # memo reads the model source, so write it to a file and import it
    (tmp_path / "coin_model.py").write_text(COIN_MODEL)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "coin_model", raising=False)
    importlib.import_module("coin_model").coin(print_table=True)
    assert "0.5" in capsys.readouterr().out


# x == 0 gives 0 unless y is NaN; the gradient is that of the plain product (log(y) for x), also at x == 0.
XLOG_X = np.array([0.0, -0.0, 0.0, 0.0, 0.0, 2.0, -1.5, 1e-30, 3e38, 1.0, np.inf, np.nan], np.float32)
XLOG_Y = np.array([0.0, 2.0, np.nan, np.inf, -1.0, 0.5, 3.0, 1e-30, 2.0, -1.0, 4.0, 1.0], np.float32)


@pytest.mark.parametrize("name", ["xlogy", "xlog1py"])
def test_xlogy_xlog1py(name):
    function, expected_function = getattr(special, name), getattr(real_special, name)
    expected = expected_function(XLOG_X, XLOG_Y)
    with np.errstate(all="ignore"):
        assert_tree_close(jaxort.jit(function)(XLOG_X, XLOG_Y), expected, tol=1e-6)
        assert_tree_close(function(XLOG_X, XLOG_Y), expected, tol=1e-6)
    # Gradients and second derivatives, including x == 0 (where JAX's rule gives log(y), not 0).
    for x, y in ((0.0, 2.0), (0.0, 0.5), (1.5, 0.25), (-2.0, 3.0)):
        x, y = np.float32(x), np.float32(y)
        assert_tree_close(jaxort.grad(function, argnums=(0, 1))(x, y), jax.grad(expected_function, argnums=(0, 1))(x, y), tol=1e-6)
        assert_tree_close(jaxort.hessian(function, argnums=(0, 1))(x, y), jax.hessian(expected_function, argnums=(0, 1))(x, y), tol=1e-6)


def test_xlogy_broadcasts_with_constant_operand():
    x = np.array([0.0, 1.0, 2.0], np.float32)

    def loss(f):
        return lambda value: (f.xlogy(value, np.float32(3.0)) + f.xlogy(np.float32(2.0), value + 1)).sum()

    assert_tree_close(jaxort.grad(loss(special))(x), jax.grad(loss(real_special))(x), tol=1e-6)
