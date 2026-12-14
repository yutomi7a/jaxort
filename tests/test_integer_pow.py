"""Check that float powers with a known integer exponent (lax.integer_pow in JAX) match JAX bit for bit.

They used to be recorded as ONNX Pow, which onnxruntime evaluates with the C library's powf for one-element
inputs: x**2 for x = -2.0115857 was 1 ulp off on onnxruntime-web, so an HMC chain drifted by 5e-5 between
the backends. JAX multiplies instead, and differentiates with n * x**(n - 1).
"""
import numpy as np
import pytest

import jaxort
import jaxort.lax as jaxort_lax
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")

EXPONENTS = [-5, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7, 12]
EDGES = np.array([-2.0115857, 0.0, -0.0, 1e-30, -1e-30, 1e-45, 3e10, -3e10, 1.7, np.inf, -np.inf, np.nan], np.float32)
INPUTS = np.concatenate([EDGES, np.random.default_rng(0).uniform(-4, 4, 200).astype(np.float32)])
TINY = np.finfo(np.float32).tiny


def _derivatives(grad, func, order):
    for _ in range(order):
        func = grad(func)
    return func


def assert_bitwise_equal(got, expected, inputs):
    """Bit-for-bit equality (any NaN equals any NaN). XLA on CPU flushes subnormals to zero and onnxruntime
    does not, so places where an input or a result is subnormal are skipped."""
    got, expected = np.asarray(got, np.float32), np.asarray(expected, np.float32)
    subnormal = lambda value: (np.abs(value) < TINY) & (value != 0)
    compared = ~(subnormal(got) | subnormal(expected) | subnormal(np.asarray(inputs, np.float32)))
    same = (got.view(np.uint32) == expected.view(np.uint32)) | (np.isnan(got) & np.isnan(expected))
    mismatched = compared & ~same
    assert not mismatched.any(), (inputs[mismatched][:5], got[mismatched][:5], expected[mismatched][:5])


# Values, gradients and second derivatives; one element per call (batch size 1, where powf was used)
# and all inputs at once under vmap.
@pytest.mark.parametrize("order", [0, 1, 2], ids=["value", "grad", "hessian"])
@pytest.mark.parametrize("exponent", EXPONENTS)
def test_matches_jax_bitwise(exponent, order):
    ours = _derivatives(jaxort.grad, lambda value: value ** exponent, order)
    theirs = _derivatives(jax.grad, lambda value: value ** exponent, order)
    expected = np.asarray(jax.jit(jax.vmap(theirs))(INPUTS))
    with np.errstate(all="ignore"):
        single = jaxort.jit(ours)
        assert_bitwise_equal([single(value) for value in EDGES], expected[:len(EDGES)], EDGES)
        assert_bitwise_equal(jaxort.jit(jaxort.vmap(ours))(INPUTS), expected, INPUTS)


# Every exponent that jnp.power treats as a known integer (operator.index succeeds), eagerly and under jit.
@pytest.mark.parametrize("make_exponent", [int, np.int32, np.int64, lambda count: np.array(count, np.int32), np.uint8],
                         ids=["int", "int32", "int64", "array0d", "uint8"])
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_exponent_kinds(make_exponent, jit):
    for count in (2, 3, 5):
        exponent = make_exponent(count)

        def ours(value, exponent=exponent):
            value = jnp.asarray(value)  # a plain NumPy array would use NumPy's ** eagerly
            return jnp.power(value, exponent), value ** exponent

        def theirs(value, exponent=exponent):
            value = jax.numpy.asarray(value)
            return jax.numpy.power(value, exponent), value ** exponent

        got = (jaxort.jit(ours) if jit else ours)(INPUTS[len(EDGES):])
        expected = (jax.jit(theirs) if jit else theirs)(INPUTS[len(EDGES):])
        for got_part, expected_part in zip(got, expected):
            assert np.asarray(got_part).dtype == np.float32
            assert_bitwise_equal(got_part, expected_part, INPUTS[len(EDGES):])


# The model has no Pow node, also in the gradient; negative exponents divide a runtime 1, because
# onnxruntime's DivMulFusion turns c * Div(1, y) with a constant 1 into Div(c, y) (1 ulp off in grad of x**-3).
def test_no_pow_node():
    onnx = pytest.importorskip("onnx")
    func = jaxort.jit(jaxort.grad(jaxort.grad(lambda value: value ** 3 + value ** -3 + value ** 2)))
    model = onnx.load_from_string(func.export_onnx(np.float32(1.5)))
    assert "Pow" not in {node.op_type for node in model.graph.node}
    value = np.float32(-2.0115857)
    np.testing.assert_array_equal(jaxort.jit(jaxort.grad(lambda x: x ** -3))(value), jax.jit(jax.grad(lambda x: x ** -3))(value))


# Float exponents still use Pow, as in JAX (lax.pow).
def test_float_exponent_unchanged():
    values = np.abs(INPUTS[len(EDGES):])
    np.testing.assert_allclose(jaxort.jit(lambda value: value ** 1.5)(values), values.astype(np.float64) ** 1.5, rtol=2e-7)


# The gradient rule is attached to the recorded value, so it also works inside a loop body that grad re-traces.
def test_grad_through_scan():
    def make(lax_impl):
        def total(factor):
            def step(carry, value):
                carry = carry * factor + value
                return carry, carry ** 3 - carry ** -2
            return lax_impl.scan(step, np.float32(1.0), np.linspace(0.5, 1.5, 6).astype(np.float32))[1].sum()
        return total

    for order in (0, 1, 2):
        got = _derivatives(jaxort.grad, make(jaxort_lax), order)(np.float32(0.9))
        expected = _derivatives(jax.grad, make(jax.lax), order)(np.float32(0.9))
        np.testing.assert_allclose(got, expected, rtol=1e-6)
