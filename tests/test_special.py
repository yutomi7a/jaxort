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
