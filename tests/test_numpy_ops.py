"""Check that results recorded with jaxort.jit / jaxort.vmap and computed with ONNX match NumPy."""
import numpy as np
import pytest

import jaxort
import jaxort.numpy as jnp
import jaxort.scipy.special as jsp

A = np.array([[0.2, 1.5, -0.3], [2.0, -1.0, 0.7]], dtype=np.float32)

CASES = {
    "arith": (lambda x: (x + A) * 2 - A / (x + 3) + x ** 2, lambda x: (x + A) * 2 - A / (x + 3) + x ** 2),
    "exp_log": (lambda x: jnp.log(jnp.exp(A * x) + 1), lambda x: np.log(np.exp(A * x) + 1)),
    "sum_axis": (lambda x: (A * x).sum(axis=1), lambda x: (A * x).sum(axis=1)),
    "max_keep": (lambda x: jnp.max(A * x, axis=0, keepdims=True), lambda x: np.max(A * x, axis=0, keepdims=True)),
    "where": (lambda x: jnp.where(A > x, A, -x), lambda x: np.where(A > x, A, -x)),
    "transpose": (lambda x: jnp.transpose(A * x), lambda x: (A * x).T),
    "reshape": (lambda x: jnp.reshape(A * x, (3, 2)), lambda x: (A * x).reshape(3, 2)),
    "stack": (lambda x: jnp.stack([x, x * 2, A[0, 0]]), lambda x: np.stack([x, x * 2, A[0, 0]])),
    "index": (lambda x: (A * x)[1], lambda x: (A * x)[1]),
    "argmax": (lambda x: jnp.argmax(A * x, axis=1), lambda x: np.argmax(A * x, axis=1)),
    "clip": (lambda x: jnp.clip(A * x, -0.5, 0.5), lambda x: np.clip(A * x, -0.5, 0.5)),
    "logsumexp": (lambda x: jsp.logsumexp(A * x, axis=1),
                  lambda x: np.log(np.exp(A * x).sum(axis=1))),
    "sigmoid": (lambda x: jaxort.nn.sigmoid(A * x), lambda x: 1 / (1 + np.exp(-A * x))),
    "nan_to_num": (lambda x: jnp.nan_to_num(jnp.log(A * x)), lambda x: np.nan_to_num(np.log(A * x).astype(np.float32))),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_jit(name):
    f, ref = CASES[name]
    with np.errstate(all="ignore"):
        for x in (0.5, 2.0):
            np.testing.assert_allclose(jaxort.jit(f)(np.float32(x)), ref(np.float32(x)), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", sorted(CASES))
def test_vmap(name):
    f, ref = CASES[name]
    xs = np.array([0.5, 1.0, 2.0], dtype=np.float32)
    with np.errstate(all="ignore"):
        got = jaxort.vmap(jaxort.jit(f))(xs)
        np.testing.assert_allclose(got, np.stack([ref(x) for x in xs]), rtol=1e-5, atol=1e-6)


def test_traced_gather_from_constant():
    table = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=np.int32)
    f = jaxort.jit(lambda u, o: jnp.array(table)[u, o])
    for u in range(3):
        for o in range(3):
            assert int(f(np.int32(u), np.int32(o))) == table[u, o]


def test_int_dtype_and_python_scalars():
    f = jaxort.jit(lambda i: (i + 1) * 2)
    out = f(np.int32(3))
    assert out.dtype == np.int32 and int(out) == 8
    g = jaxort.jit(lambda i: i / 2)
    assert g(np.int32(3)).dtype == np.float32


def test_session_cache():
    f = lambda x: jnp.exp(x) + A  # noqa: E731
    before = jaxort.STATS["sessions"]
    for _ in range(3):
        jaxort.vmap(f)(np.array([1.0, 2.0], dtype=np.float32))
    assert jaxort.STATS["sessions"] - before <= 1
