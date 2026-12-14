"""Check that results recorded with jaxort.jit / jaxort.vmap and computed with ONNX match NumPy."""
import numpy as np
import pytest

import jaxort
import jaxort.numpy as jnp
import jaxort.scipy.special as jsp

MATRIX = np.array([[0.2, 1.5, -0.3], [2.0, -1.0, 0.7]], dtype=np.float32)

# name -> (jaxort function, NumPy reference). The argument is a traced scalar.
CASES = {
    "arith": (lambda value: (value + MATRIX) * 2 - MATRIX / (value + 3) + value ** 2, lambda value: (value + MATRIX) * 2 - MATRIX / (value + 3) + value ** 2),
    "exp_log": (lambda value: jnp.log(jnp.exp(MATRIX * value) + 1), lambda value: np.log(np.exp(MATRIX * value) + 1)),
    "sum_axis": (lambda value: (MATRIX * value).sum(axis=1), lambda value: (MATRIX * value).sum(axis=1)),
    "max_keep": (lambda value: jnp.max(MATRIX * value, axis=0, keepdims=True), lambda value: np.max(MATRIX * value, axis=0, keepdims=True)),
    "where": (lambda value: jnp.where(MATRIX > value, MATRIX, -value), lambda value: np.where(MATRIX > value, MATRIX, -value)),
    "transpose": (lambda value: jnp.transpose(MATRIX * value), lambda value: (MATRIX * value).T),
    "reshape": (lambda value: jnp.reshape(MATRIX * value, (3, 2)), lambda value: (MATRIX * value).reshape(3, 2)),
    "bincount": (lambda value: jnp.bincount(jnp.array(MATRIX * value > 0, dtype=jnp.int32).ravel(), length=3), lambda value: np.bincount((MATRIX * value > 0).astype(np.int32).ravel(), minlength=3)[:3]),
    "one_hot": (lambda value: jaxort.nn.one_hot(jnp.array(MATRIX * value > 0, dtype=jnp.int32), 3), lambda value: np.eye(3, dtype=np.float32)[(MATRIX * value > 0).astype(np.int32)]),
    "stack": (lambda value: jnp.stack([value, value * 2, MATRIX[0, 0]]), lambda value: np.stack([value, value * 2, MATRIX[0, 0]])),
    "index": (lambda value: (MATRIX * value)[1], lambda value: (MATRIX * value)[1]),
    "argmax": (lambda value: jnp.argmax(MATRIX * value, axis=1), lambda value: np.argmax(MATRIX * value, axis=1)),
    "clip": (lambda value: jnp.clip(MATRIX * value, -0.5, 0.5), lambda value: np.clip(MATRIX * value, -0.5, 0.5)),
    "logsumexp": (lambda value: jsp.logsumexp(MATRIX * value, axis=1),
                  lambda value: np.log(np.exp(MATRIX * value).sum(axis=1))),
    "sigmoid": (lambda value: jaxort.nn.sigmoid(MATRIX * value), lambda value: 1 / (1 + np.exp(-MATRIX * value))),
    "nan_to_num": (lambda value: jnp.nan_to_num(jnp.log(MATRIX * value)), lambda value: np.nan_to_num(np.log(MATRIX * value).astype(np.float32))),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_jit(name):
    func, numpy_func = CASES[name]
    with np.errstate(all="ignore"):
        for value in (0.5, 2.0):
            np.testing.assert_allclose(jaxort.jit(func)(np.float32(value)), numpy_func(np.float32(value)), rtol=1e-5, atol=1e-6)


# The same cases mapped over a batch of arguments.
@pytest.mark.parametrize("name", sorted(CASES))
def test_vmap(name):
    func, numpy_func = CASES[name]
    values = np.array([0.5, 1.0, 2.0], dtype=np.float32)
    with np.errstate(all="ignore"):
        got = jaxort.vmap(jaxort.jit(func))(values)
        np.testing.assert_allclose(got, np.stack([numpy_func(value) for value in values]), rtol=1e-5, atol=1e-6)


# Indexing a constant table with argument-dependent indices.
def test_traced_gather_from_constant():
    table = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=np.int32)
    func = jaxort.jit(lambda utterance, obj: jnp.array(table)[utterance, obj])
    for utterance in range(3):
        for obj in range(3):
            assert int(func(np.int32(utterance), np.int32(obj))) == table[utterance, obj]


# Python scalars must not widen int32, and `/` must produce float32.
def test_int_dtype_and_python_scalars():
    func = jaxort.jit(lambda number: (number + 1) * 2)
    result = func(np.int32(3))
    assert result.dtype == np.int32 and int(result) == 8
    halve = jaxort.jit(lambda number: number / 2)
    assert halve(np.int32(3)).dtype == np.float32


# Identical graphs share one onnxruntime session.
def test_session_cache():
    func = lambda value: jnp.exp(value) + MATRIX
    before = jaxort.STATS["sessions"]
    for _ in range(3):
        jaxort.vmap(func)(np.array([1.0, 2.0], dtype=np.float32))
    assert jaxort.STATS["sessions"] - before <= 1


# log1p / expm1 on traced values must not lose digits for |x| << 1 (log(1 + x) gives 1.19e-7 for x = 1e-7).
@pytest.mark.parametrize("name", ["log1p", "expm1"])
def test_log1p_expm1_accuracy(name):
    values = np.array([1e-30, 1e-10, 1e-8, -1e-8, 1e-7, -1e-7, 3e-6, 1e-4, -1e-4, 1e-2, 0.3, -0.7, 5.0], np.float32)
    got = np.asarray(jaxort.jit(getattr(jnp, name))(values), np.float64)
    expected = getattr(np, name)(values.astype(np.float64))
    # within 2 ulp of the float32-rounded exact value
    np.testing.assert_array_less(np.abs(got - expected), 2 * np.spacing(np.abs(expected).astype(np.float32)))


# Special values: domain edges, overflow, underflow, inf and nan behave like NumPy.
@pytest.mark.parametrize("name", ["log1p", "expm1"])
def test_log1p_expm1_special_values(name):
    values = np.array([0.0, -1.0, -2.0, 89.0, -104.0, np.inf, -np.inf, np.nan], np.float32)
    with np.errstate(all="ignore"):
        expected = getattr(np, name)(values)
        got = jaxort.jit(getattr(jnp, name))(values)
    np.testing.assert_array_equal(got, expected)
