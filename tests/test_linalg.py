"""Check jnp.linalg and jax.scipy.linalg against real JAX: values, gradients and second derivatives."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")
real_jnp = jax.numpy

RNG = np.random.default_rng(0)
VECTOR = np.array([3.0, -4.0, 0.5, -0.0], np.float32)
MATRIX = RNG.normal(size=(3, 4)).astype(np.float32)
BATCH = RNG.normal(size=(2, 3, 4)).astype(np.float32)
SPECIAL = np.array([0.0, -0.0, 1e-30, 3e38, np.inf, -np.inf, np.nan], np.float32)

NORM_CASES = {
    "vector_default": (VECTOR, {}),
    "vector_keepdims": (VECTOR, {"keepdims": True}),
    "vector_ord1": (VECTOR, {"ord": 1}),
    "vector_ord_inf": (VECTOR, {"ord": np.inf}),
    "vector_ord_minus_inf": (VECTOR, {"ord": -np.inf}),
    "vector_ord0": (VECTOR, {"ord": 0}),
    "vector_ord3": (VECTOR, {"ord": 3}),
    "vector_ord_half": (VECTOR, {"ord": 0.5}),
    "matrix_default": (MATRIX, {}),
    "matrix_fro": (MATRIX, {"ord": "fro"}),
    "matrix_ord1": (MATRIX, {"ord": 1}),
    "matrix_ord_minus1": (MATRIX, {"ord": -1}),
    "matrix_ord_inf": (MATRIX, {"ord": np.inf}),
    "matrix_ord_minus_inf_keepdims": (MATRIX, {"ord": -np.inf, "keepdims": True}),
    "matrix_axis0": (MATRIX, {"axis": 0}),
    "batch_axis_last": (BATCH, {"axis": -1, "ord": 1}),
    "batch_matrix_axes": (BATCH, {"axis": (2, 0), "ord": 1}),
    "batch_matrix_axes_inf": (BATCH, {"axis": (0, 2), "ord": np.inf, "keepdims": True}),
    "batch_default": (BATCH, {}),
    "special_values": (SPECIAL, {}),
    "special_values_inf": (SPECIAL[:-1], {"ord": np.inf}),
}


@pytest.mark.parametrize("name", sorted(NORM_CASES))
def test_norm(name):
    x, kwargs = NORM_CASES[name]
    expected = real_jnp.linalg.norm(x, **kwargs)
    assert_tree_close(jaxort.jit(lambda value: jnp.linalg.norm(value, **kwargs))(x), expected, tol=1e-6)
    assert_tree_close(jnp.linalg.norm(x, **kwargs), expected, tol=1e-6)


@pytest.mark.parametrize("name", ["vector_default", "vector_ord1", "vector_ord3", "matrix_default", "matrix_ord1",
                                  "matrix_ord_inf", "batch_matrix_axes"])
def test_norm_grad(name):
    x, kwargs = NORM_CASES[name]
    x = x + np.float32(0.25)  # no zeros: the 2-norm's gradient there is nan in both

    def loss(n):
        return lambda value: n.sum(n.linalg.norm(value, **kwargs) ** 2 + n.linalg.norm(value * value, **kwargs))

    assert_tree_close(jaxort.grad(loss(jnp))(x), jax.grad(loss(real_jnp))(x), tol=1e-5)


def test_norm_grad_at_zero_is_nan_like_jax():
    zeros = np.zeros(3, np.float32)
    assert_tree_close(jaxort.grad(jnp.linalg.norm)(zeros), jax.grad(real_jnp.linalg.norm)(zeros))


def test_norm_unsupported_and_fallback():
    with pytest.raises(NotImplementedError):
        jaxort.jit(lambda value: jnp.linalg.norm(value, ord=2))(MATRIX)
    with pytest.raises(NotImplementedError):
        jaxort.jit(lambda value: jnp.linalg.matrix_rank(value))(MATRIX)
    assert int(jnp.linalg.matrix_rank(MATRIX)) == 3  # constants still use NumPy


def test_install_alias():
    jaxort.install()
    try:
        import jax.numpy.linalg as linalg
        import jax.scipy.linalg as scipy_linalg

        assert linalg is jnp.linalg
        assert scipy_linalg is jaxort.scipy.linalg
    finally:
        jaxort.uninstall()


# ---------------------------------------------------------------- Cholesky and triangular solves

def spd(size, batch=(), seed=1):
    """A well-conditioned symmetric positive definite matrix (or batch of them)."""
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=batch + (size, size))
    return (factor @ np.swapaxes(factor, -1, -2) + size * np.eye(size)).astype(np.float32)


SPD = spd(4)
RHS = np.random.default_rng(2).normal(size=(4, 3)).astype(np.float32)
WEIGHTS = np.arange(16, dtype=np.float32).reshape(4, 4) / 8


@pytest.mark.parametrize("a", [spd(1), spd(3), SPD, spd(5), spd(3, (2,)), spd(2, (2, 3))], ids=lambda a: str(a.shape))
def test_cholesky(a):
    expected = real_jnp.linalg.cholesky(a)
    assert_tree_close(jaxort.jit(jnp.linalg.cholesky)(a), expected, tol=1e-5)
    assert_tree_close(jnp.linalg.cholesky(a), expected, tol=1e-5)
    assert_tree_close(jnp.linalg.cholesky(a, upper=True), real_jnp.linalg.cholesky(a, upper=True), tol=1e-5)


# Not positive definite (indefinite, zero, NaN): JAX fills the lower triangle with NaN. Asymmetric input is
# symmetrized by default; without that only the lower triangle is read. Scaled inputs check the range.
@pytest.mark.parametrize("a", [
    np.array([[1.0, 2.0], [2.0, 1.0]]), np.zeros((3, 3)), np.array([[4.0, np.nan], [np.nan, 4.0]]),
    np.array([[4.0, 1.0], [-3.0, 5.0]]), np.array([[4.0, np.inf], [1.0, 5.0]]), SPD * 1e-30, SPD * 1e18,
    np.stack([SPD[:2, :2], -SPD[:2, :2]]),
], ids=["indefinite", "zero", "nan", "asymmetric", "inf_upper", "tiny", "huge", "batch_one_fails"])
@pytest.mark.parametrize("symmetrize", [True, False])
def test_cholesky_edge_cases(a, symmetrize):
    a = np.asarray(a, np.float32)
    expected = real_jnp.linalg.cholesky(a, symmetrize_input=symmetrize)
    assert_tree_close(jaxort.jit(lambda x: jnp.linalg.cholesky(x, symmetrize_input=symmetrize))(a), expected, tol=1e-5)


def test_cholesky_under_vmap():
    batch = spd(3, (5,))
    assert_tree_close(jaxort.vmap(jnp.linalg.cholesky)(batch), real_jnp.linalg.cholesky(batch), tol=1e-5)
    assert_tree_close(jaxort.jit(jaxort.vmap(jnp.linalg.cholesky))(batch), real_jnp.linalg.cholesky(batch), tol=1e-5)


def test_cholesky_of_traced_constant_mix():
    # The matrix depends on the argument only through a scale; the constant part is in the model.
    def f(n):
        return lambda scale: n.linalg.cholesky(SPD * scale + n.eye(4))
    assert_tree_close(jaxort.jit(f(jnp))(np.float32(2.0)), f(real_jnp)(np.float32(2.0)), tol=1e-5)


@pytest.mark.parametrize("symmetrize", [True, False])
def test_cholesky_grad_and_hessian(symmetrize):
    def loss(n):
        return lambda x: n.sum(n.sin(n.linalg.cholesky(x, symmetrize_input=symmetrize)) * WEIGHTS)

    assert_tree_close(jaxort.grad(loss(jnp))(SPD), jax.grad(loss(real_jnp))(SPD), tol=1e-5)
    small = spd(3)

    def small_loss(n):
        return lambda x: n.sum(n.linalg.cholesky(x, symmetrize_input=symmetrize) ** 3)

    assert_tree_close(jaxort.hessian(small_loss(jnp))(small), jax.hessian(small_loss(real_jnp))(small), tol=1e-4)


def test_cholesky_grad_batched():
    batch = spd(3, (2,))

    def loss(n):
        return lambda x: n.sum(n.log(n.diagonal(n.linalg.cholesky(x), axis1=-2, axis2=-1)))

    assert_tree_close(jaxort.grad(loss(jnp))(batch), jax.grad(loss(real_jnp))(batch), tol=1e-5)
    assert_tree_close(jaxort.vmap(jaxort.grad(loss(jnp)))(spd(3, (4, 2))), jax.vmap(jax.grad(loss(real_jnp)))(spd(3, (4, 2))), tol=1e-5)


@pytest.mark.parametrize("lower", [True, False])
def test_scipy_cholesky(lower):
    asymmetric = SPD + np.triu(np.ones((4, 4), np.float32), 1)  # only the requested triangle is read
    expected = jax.scipy.linalg.cholesky(asymmetric, lower=lower)
    assert_tree_close(jaxort.jit(lambda x: jaxort.scipy.linalg.cholesky(x, lower=lower))(asymmetric), expected, tol=1e-5)
    factor, flag = jaxort.scipy.linalg.cho_factor(asymmetric, lower=lower)
    assert flag == lower
    assert_tree_close(factor, expected, tol=1e-5)

    def loss(lib):
        return lambda x: lib.numpy.sum(lib.scipy.linalg.cholesky(x, lower=lower) * WEIGHTS)

    assert_tree_close(jaxort.grad(loss(jaxort))(asymmetric), jax.grad(loss(jax))(asymmetric), tol=1e-5)


TRIANGULAR_OPTIONS = [(lower, trans, unit) for lower in (True, False) for trans in (0, 1, "C") for unit in (False, True)]


@pytest.mark.parametrize("lower,trans,unit", TRIANGULAR_OPTIONS)
@pytest.mark.parametrize("rhs", [RHS, RHS[:, 0], np.broadcast_to(RHS, (2, 4, 3))], ids=["matrix", "vector", "batch"])
def test_solve_triangular(lower, trans, unit, rhs):
    rhs = np.ascontiguousarray(rhs)

    def solve(lib):
        return lambda a, b: lib.scipy.linalg.solve_triangular(a, b, trans=trans, lower=lower, unit_diagonal=unit)

    expected = solve(jax)(SPD, rhs)
    assert_tree_close(jaxort.jit(solve(jaxort))(SPD, rhs), expected, tol=1e-5)
    assert_tree_close(solve(jaxort)(SPD, rhs), expected, tol=1e-5)

    def loss(lib):
        return lambda a, b: lib.numpy.sum(lib.numpy.sin(solve(lib)(a, b)))

    assert_tree_close(jaxort.grad(loss(jaxort), argnums=(0, 1))(SPD, rhs), jax.grad(loss(jax), argnums=(0, 1))(SPD, rhs), tol=1e-5)


def test_solve_triangular_edge_cases():
    # A zero on the diagonal gives inf / nan; inf and nan in the unread triangle are ignored.
    a = np.array([[2.0, np.nan, np.inf], [1.0, 0.0, np.nan], [0.5, -1.0, 4.0]], np.float32)
    b = np.array([1.0, 1.0, -0.0], np.float32)
    for lower_a in (a, a.T.copy()):
        lower = lower_a is a
        expected = jax.scipy.linalg.solve_triangular(lower_a, b, lower=lower)
        assert_tree_close(jaxort.jit(lambda x, y: jaxort.scipy.linalg.solve_triangular(x, y, lower=lower))(lower_a, b), expected)


def test_solve_triangular_hessian():
    a, b = spd(3), RHS[:3, 0].copy()

    def loss(lib):
        return lambda x: lib.numpy.sum(lib.scipy.linalg.solve_triangular(x, b, lower=True, trans=1) ** 3)

    assert_tree_close(jaxort.hessian(loss(jaxort))(a), jax.hessian(loss(jax))(a), tol=1e-4)


@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("rhs", [RHS, RHS[:, 0]], ids=["matrix", "vector"])
def test_cho_solve(lower, rhs):
    rhs = np.ascontiguousarray(rhs)

    def loss(lib):
        return lambda a, b: lib.numpy.sum(lib.scipy.linalg.cho_solve(lib.scipy.linalg.cho_factor(a, lower=lower), b) ** 2)

    def solve(lib):
        return lambda a, b: lib.scipy.linalg.cho_solve(lib.scipy.linalg.cho_factor(a, lower=lower), b)

    assert_tree_close(jaxort.jit(solve(jaxort))(SPD, rhs), solve(jax)(SPD, rhs), tol=1e-5)
    assert_tree_close(jaxort.grad(loss(jaxort), argnums=(0, 1))(SPD, rhs), jax.grad(loss(jax), argnums=(0, 1))(SPD, rhs), tol=1e-5)


def test_cho_solve_batched_vector_warns_like_jax():
    batch, rhs = spd(3, (2,)), RHS[:3, :2].T.copy()  # (2, 3): JAX treats it as a batch of vectors (deprecated)
    with pytest.warns(FutureWarning):
        expected = jax.scipy.linalg.cho_solve((real_jnp.linalg.cholesky(batch), True), rhs)
    with pytest.warns(FutureWarning):
        got = jaxort.scipy.linalg.cho_solve((jnp.linalg.cholesky(batch), True), rhs)
    assert_tree_close(got, expected, tol=1e-5)


def gp_negative_log_likelihood(lib):
    """Exact GP marginal likelihood with an RBF kernel (the GAPS.md example): cholesky, cho_solve, log det."""
    n = lib.numpy
    inputs = np.linspace(-2, 2, 7, dtype=np.float32)
    targets = np.sin(2 * inputs).astype(np.float32)

    def loss(log_params):
        length, amplitude, noise = n.exp(log_params[0]), n.exp(log_params[1]), n.exp(log_params[2])
        distances = (inputs[:, None] - inputs[None, :]) ** 2
        kernel = amplitude * n.exp(-0.5 * distances / length ** 2) + noise * n.eye(7)
        factor = lib.scipy.linalg.cholesky(kernel, lower=True)
        alpha = lib.scipy.linalg.cho_solve((factor, True), targets)
        return 0.5 * n.dot(targets, alpha) + n.sum(n.log(n.diagonal(factor))) + 3.5 * np.log(2 * np.pi)

    return loss


def test_gaussian_process_marginal_likelihood():
    log_params = np.array([-0.3, 0.2, -2.0], np.float32)
    got = jaxort.jit(jaxort.value_and_grad(gp_negative_log_likelihood(jaxort)))(log_params)
    expected = jax.value_and_grad(gp_negative_log_likelihood(jax))(log_params)
    assert_tree_close(got, expected, tol=1e-4)
    assert_tree_close(jaxort.hessian(gp_negative_log_likelihood(jaxort))(log_params),
                      jax.hessian(gp_negative_log_likelihood(jax))(log_params), tol=1e-3)


def test_matmul_vjp_with_constant_and_broadcast_operands():
    from jaxort import _trace as core

    left = RNG.normal(size=(2, 3, 4)).astype(np.float32)

    def loss(x):
        return jnp.sum(jnp.sin(core._batched_matmul(x, SPD) + core._batched_matmul(SPD[:3, :3], x)))

    expected = jax.grad(lambda x: real_jnp.sum(real_jnp.sin(x @ SPD + SPD[:3, :3] @ x)))(left)
    assert_tree_close(jaxort.grad(loss)(left), expected, tol=1e-5)
