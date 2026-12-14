"""Check that where keeps -0.0 (and every other float bit pattern) like JAX.

onnxruntime's Where fills the unpicked places of each operand with 0 and merges with x != 0 ? x : y, so
-0.0 picked from its first operand became +0.0, and with broadcasting a -0.0 from either operand could.
"""
import numpy as np
import pytest

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")
real_jnp = jax.numpy

SPECIALS = np.array([-0.0, 0.0, 1e-45, -1e-45, np.inf, -np.inf, np.nan, 1.5, -1.5], np.float32)
FIRST, SECOND = (grid.ravel() for grid in np.meshgrid(SPECIALS, SPECIALS))
CONDITIONS = {"all_true": np.ones(FIRST.shape, bool), "all_false": np.zeros(FIRST.shape, bool), "mixed": np.arange(FIRST.size) % 3 == 0}

# Each layout is called as layout(numpy_module, condition, first, second).
LAYOUTS = {
    "both_traced": lambda n, c, a, b: n.where(c, a, b),
    "second_negative_zero": lambda n, c, a, b: n.where(c, a, -0.0),
    "first_negative_zero": lambda n, c, a, b: n.where(c, -0.0, b),
    "second_positive_zero": lambda n, c, a, b: n.where(c, a, 0.0),
    "first_constant": lambda n, c, a, b: n.where(c, 1.0, b),
    "constant_condition": lambda n, c, a, b: n.where(np.arange(FIRST.size) % 2 == 0, a, b),
    "broadcast": lambda n, c, a, b: n.where(c[:, None], a[:, None], b[None, :3]),
    "broadcast_constant": lambda n, c, a, b: n.where(c[:, None], a[:, None], np.array([-0.0, 2.0, 0.0], np.float32)),
    "int_first": lambda n, c, a, b: n.where(c, np.int32(0), b),
}


def assert_same_bits(got, expected):
    got, expected = np.asarray(got), np.asarray(expected)
    assert got.dtype == expected.dtype and got.shape == expected.shape
    same = (got.view(np.uint32) == expected.view(np.uint32)) | (np.isnan(got) & np.isnan(expected))
    assert same.all(), (got[~same][:5], expected[~same][:5])


# The case that was reported: where(c, -0.0, x) gave +0.0.
def test_negative_zero_constant():
    condition, values = np.array([True, False]), np.array([1.0, 2.0], np.float32)
    got = jaxort.jit(lambda c, x: jnp.where(c, -0.0, x))(condition, values)
    assert_same_bits(got, np.array([-0.0, 2.0], np.float32))


@pytest.mark.parametrize("condition", sorted(CONDITIONS))
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("mode", ["eager", "jit", "vmap"])
def test_matches_jax_bitwise(layout, condition, mode):
    func, mask = LAYOUTS[layout], CONDITIONS[condition]
    expected = jax.jit(lambda c, a, b: func(real_jnp, c, a, b))(mask, FIRST, SECOND)
    if mode == "eager":
        got = func(jnp, jnp.asarray(mask), jnp.asarray(FIRST), jnp.asarray(SECOND))
    elif mode == "jit":
        got = jaxort.jit(lambda c, a, b: func(jnp, c, a, b))(mask, FIRST, SECOND)
    else:  # the same call for 3 batch elements at once
        batched = jaxort.jit(jaxort.vmap(lambda c, a, b: func(jnp, c, a, b)))(np.stack([mask] * 3), np.stack([FIRST] * 3), np.stack([SECOND] * 3))
        for row in np.asarray(batched):
            assert_same_bits(row, expected)
        return
    assert_same_bits(got, expected)


# Gradients and second derivatives are those of where (the -0.0 handling must not leak into them),
# including at 0 and -0, where the picked value is zero.
@pytest.mark.parametrize("name", ["both_traced", "constant_zero", "negative_zero", "relu_square"])
def test_derivatives_match_jax(name):
    funcs = {
        "both_traced": lambda n: lambda value: n.where(value > 0, value * value, -value * 3),
        "constant_zero": lambda n: lambda value: n.where(value > 0, value ** 3, 0.0),
        "negative_zero": lambda n: lambda value: n.where(value < 1, -0.0, value ** 3),
        "relu_square": lambda n: lambda value: n.where(value > 0, value, 0.0) ** 2,
    }
    values = np.array([-0.0, 0.0, 1e-30, -1e-30, 1.5, -2.0, 0.3, 2.5, 1.0], np.float32)
    ours, theirs = funcs[name](jnp), funcs[name](real_jnp)
    for _ in range(2):
        ours, theirs = jaxort.grad(ours), jax.grad(theirs)
        assert_same_bits(jaxort.jit(jaxort.vmap(ours))(values), jax.jit(jax.vmap(theirs))(values))
