"""Check jnp.linalg and jax.scipy.linalg against real JAX: values, gradients and second derivatives."""
from typing import Any

import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp
from jaxort import _linalg

jax = pytest.importorskip("jax")
real_jnp = jax.numpy

RNG = np.random.default_rng(0)
VECTOR = np.array([3.0, -4.0, 0.5, -0.0], np.float32)
MATRIX = RNG.normal(size=(3, 4)).astype(np.float32)
BATCH = RNG.normal(size=(2, 3, 4)).astype(np.float32)
SPECIAL = np.array([0.0, -0.0, 1e-30, 3e38, np.inf, -np.inf, np.nan], np.float32)

NORM_CASES: dict[str, tuple[np.ndarray, dict[str, Any]]] = {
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


# Not positive definite (indefinite, zero): JAX fills the lower triangle with NaN. Asymmetric input is
# symmetrized by default; without that only the lower triangle is read. Scaled inputs check the range.
@pytest.mark.parametrize("a", [
    np.array([[1.0, 2.0], [2.0, 1.0]]), np.zeros((3, 3)),
    np.array([[4.0, 1.0], [-3.0, 5.0]]), np.array([[4.0, np.inf], [1.0, 5.0]]), SPD * 1e-30, SPD * 1e18,
    np.stack([SPD[:2, :2], -SPD[:2, :2]]),
], ids=["indefinite", "zero", "asymmetric", "inf_upper", "tiny", "huge", "batch_one_fails"])
@pytest.mark.parametrize("symmetrize", [True, False])
def test_cholesky_edge_cases(a, symmetrize):
    a = np.asarray(a, np.float32)
    expected = real_jnp.linalg.cholesky(a, symmetrize_input=symmetrize)
    assert_tree_close(jaxort.jit(lambda x: jnp.linalg.cholesky(x, symmetrize_input=symmetrize))(a), expected, tol=1e-5)


# A NaN entry is not compared against JAX: its result depends on the LAPACK it was built with. JAX 0.12.1 gives
# [[nan, 0], [nan, nan]] for the first input on macOS but [[2, 0], [nan, nan]] on Linux, where potrf does not flag
# a NaN pivot. jaxort does the latter everywhere: a NaN pivot is not a failure, so what was computed before it is kept.
@pytest.mark.parametrize("a, expected", [
    ([[4.0, np.nan], [np.nan, 4.0]], [[2.0, 0.0], [np.nan, np.nan]]),
    ([[4.0, 0.0], [0.0, np.nan]], [[2.0, 0.0], [0.0, np.nan]]),
    ([[4.0, 0.0, 0.0], [np.nan, 4.0, 0.0], [0.0, 0.0, 4.0]],
     [[2.0, 0.0, 0.0], [np.nan, np.nan, 0.0], [0.0, np.nan, np.nan]]),
], ids=["nan_off_diagonal", "nan_last_pivot", "nan_below_diagonal"])
@pytest.mark.parametrize("symmetrize", [True, False])
def test_cholesky_nan_input(a, expected, symmetrize):
    a = np.asarray(a, np.float32)
    result = np.asarray(jaxort.jit(lambda x: jnp.linalg.cholesky(x, symmetrize_input=symmetrize))(a))
    np.testing.assert_array_equal(result, expected)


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


# ---------------------------------------------------------------- LU: solve, inv, slogdet, det

GENERAL = RNG.normal(size=(4, 4)).astype(np.float32)
SQUARE_CASES = {
    "1x1": RNG.normal(size=(1, 1)),
    "2x2": RNG.normal(size=(2, 2)),
    "3x3": RNG.normal(size=(3, 3)),
    "4x4": GENERAL,
    "6x6": RNG.normal(size=(6, 6)),
    "batch": RNG.normal(size=(2, 3, 3)),
    "zero_top_left": np.array([[0.0, 2.0, 1.0], [3.0, 1.0, 0.0], [1.0, 1.0, 1.0]]),  # needs a row swap
    "tie_pivot": np.array([[1.0, 2.0], [-1.0, 3.0]]),  # equal |values|: the first one is the pivot
    "singular": np.array([[1.0, 2.0], [2.0, 4.0]]),
    "singular_4x4": np.outer(np.arange(1.0, 5.0), np.arange(1.0, 5.0)),
    "zero": np.zeros((3, 3)),
    "negative_zero": -np.zeros((2, 2)),
    "nan": np.array([[1.0, np.nan], [0.5, 2.0]]),
    "tiny": GENERAL * 1e-12,
    "huge": GENERAL * 1e9,
}


@pytest.mark.parametrize("name", sorted(SQUARE_CASES))
def test_slogdet_and_det(name):
    a = np.asarray(SQUARE_CASES[name], np.float32)
    expected_sign, expected_log = real_jnp.linalg.slogdet(a)
    sign, log_abs_det = jaxort.jit(jnp.linalg.slogdet)(a)
    assert_tree_close(sign, expected_sign, exact=True)
    assert_tree_close(log_abs_det, expected_log, tol=2e-6)
    # Relative tolerance: the 4x4 and larger determinants are exp(log |det|), which is rounded in float32.
    expected_det = np.asarray(real_jnp.linalg.det(a))
    got_det = np.asarray(jaxort.jit(jnp.linalg.det)(a))
    np.testing.assert_allclose(got_det, expected_det, rtol=1e-5, atol=1e-30)
    assert_tree_close(jnp.linalg.slogdet(a), real_jnp.linalg.slogdet(a), tol=2e-6)  # constants outside jit


@pytest.mark.parametrize("name", ["1x1", "2x2", "3x3", "4x4", "6x6", "batch", "zero_top_left", "tie_pivot", "tiny", "huge"])
def test_solve_and_inv(name):
    a = np.asarray(SQUARE_CASES[name], np.float32)
    size = a.shape[-1]
    for b in (np.arange(1.0, size + 1, dtype=np.float32), np.arange(2.0 * size, dtype=np.float32).reshape(size, 2) - 3):
        expected = real_jnp.linalg.solve(a, b)
        assert_tree_close(jaxort.jit(jnp.linalg.solve)(a, b), expected, tol=1e-4)
        assert_tree_close(jnp.linalg.solve(a, b), expected, tol=1e-4)
    scale = np.abs(np.asarray(real_jnp.linalg.inv(a))).max()
    assert_tree_close(jaxort.jit(jnp.linalg.inv)(a) / scale, real_jnp.linalg.inv(a) / scale, tol=1e-5)


def test_solve_singular_and_nan_like_jax():
    for a in (SQUARE_CASES["singular"], SQUARE_CASES["nan"]):
        a, b = np.asarray(a, np.float32), np.array([1.0, 1.0], np.float32)
        assert_tree_close(jaxort.jit(jnp.linalg.solve)(a, b), real_jnp.linalg.solve(a, b))


def test_solve_broadcasts_batches_and_vmaps():
    batch, rhs = np.asarray(SQUARE_CASES["batch"], np.float32), RHS[:3, :2].copy()
    assert_tree_close(jaxort.jit(jnp.linalg.solve)(batch, rhs), real_jnp.linalg.solve(batch, rhs), tol=1e-4)
    assert_tree_close(jaxort.vmap(jnp.linalg.solve, (0, None))(batch, rhs[:, 0]),
                      jax.vmap(real_jnp.linalg.solve, (0, None))(batch, rhs[:, 0]), tol=1e-4)
    with pytest.raises(ValueError):
        jnp.linalg.solve(batch, RHS[:2, :3])  # an old-style batched vector solve, rejected like JAX


def loss_through_lu(n):
    return lambda a, b: (n.sum(n.sin(n.linalg.solve(a, b))) + n.sum(n.linalg.slogdet(a)[1]) + n.sum(n.linalg.det(a))
                         + n.sum(n.linalg.inv(a) ** 2))


@pytest.mark.parametrize("name", ["2x2", "3x3", "4x4", "batch", "zero_top_left"])
def test_lu_gradients(name):
    a = np.asarray(SQUARE_CASES[name], np.float32)
    b = np.linspace(-1, 1, a.shape[-1] * 2, dtype=np.float32).reshape(a.shape[-1], 2)
    got = jaxort.grad(loss_through_lu(jnp), argnums=(0, 1))(a, b)
    expected = jax.grad(loss_through_lu(real_jnp), argnums=(0, 1))(a, b)
    scale = max(np.abs(np.asarray(leaf)).max() for leaf in expected)
    assert_tree_close([leaf / scale for leaf in got], [leaf / scale for leaf in expected], tol=1e-5)


def test_lu_hessians():
    a, b = np.asarray(SQUARE_CASES["3x3"], np.float32), np.array([0.5, -1.0, 2.0], np.float32)
    for function in (lambda n: lambda x: n.linalg.slogdet(x)[1], lambda n: lambda x: n.linalg.det(x),
                     lambda n: lambda x: n.sum(n.linalg.solve(x, b) ** 3), lambda n: lambda x: n.sum(n.linalg.inv(x) ** 2)):
        expected = jax.hessian(function(real_jnp))(a)
        scale = np.abs(np.asarray(expected)).max()
        assert_tree_close(jaxort.hessian(function(jnp))(a) / scale, expected / scale, tol=1e-5)


@pytest.mark.parametrize("assume_a", ["gen", "sym", "pos"])
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("rhs", [RHS, RHS[:, 0]], ids=["matrix", "vector"])
def test_scipy_solve(assume_a, lower, rhs):
    rhs = np.ascontiguousarray(rhs)

    def solve(lib):
        return lambda a, b: lib.scipy.linalg.solve(a, b, lower=lower, assume_a=assume_a)

    def loss(lib):
        return lambda a, b: lib.numpy.sum(solve(lib)(a, b) ** 2)

    assert_tree_close(jaxort.jit(solve(jaxort))(SPD, rhs), solve(jax)(SPD, rhs), tol=1e-5)
    assert_tree_close(jaxort.grad(loss(jaxort), argnums=(0, 1))(SPD, rhs), jax.grad(loss(jax), argnums=(0, 1))(SPD, rhs), tol=1e-5)


def test_scipy_inv_det():
    assert_tree_close(jaxort.jit(jaxort.scipy.linalg.inv)(GENERAL), jax.scipy.linalg.inv(GENERAL), tol=1e-5)
    assert_tree_close(jaxort.jit(jaxort.scipy.linalg.det)(GENERAL), jax.scipy.linalg.det(GENERAL), tol=1e-5)
    with pytest.raises(ValueError):
        jaxort.scipy.linalg.solve(SPD, RHS, assume_a="banded")


# ---------------------------------------------------------------- large matrices (factorized by blocks)

@pytest.fixture(params=[1, 2, 3], ids=lambda size: f"block{size}")
def small_blocks(request, monkeypatch):
    """Split matrices down to blocks of a few rows, so that small matrices go through the recursion."""
    monkeypatch.setattr(_linalg, "_BLOCK", request.param)


@pytest.mark.parametrize("a", [spd(7), spd(8), spd(5, (2,))], ids=lambda a: str(a.shape))
def test_blocked_cholesky(small_blocks, a):
    assert_tree_close(jaxort.jit(jnp.linalg.cholesky)(a), real_jnp.linalg.cholesky(a), tol=1e-5)

    def loss(n):
        return lambda x: n.sum(n.sin(n.linalg.cholesky(x)))

    assert_tree_close(jaxort.grad(loss(jnp))(a), jax.grad(loss(real_jnp))(a), tol=1e-5)


# Only the lower triangle is read, and a failed pivot in any block makes the whole lower triangle NaN.
@pytest.mark.parametrize("case", ["nan_above_diagonal", "fails_in_first_block", "fails_in_last_block", "batch_one_fails"])
def test_blocked_cholesky_edge_cases(small_blocks, case):
    a = spd(7)
    if case == "nan_above_diagonal":
        a[np.triu_indices(7, 1)] = np.nan
    elif case == "fails_in_first_block":
        a[0, 0] = -1
    elif case == "fails_in_last_block":
        a[6, 6] = -1
    else:
        a = np.stack([a, a])
        a[1, 4, 4] = -1
    expected = real_jnp.linalg.cholesky(a, symmetrize_input=False)
    assert_tree_close(jaxort.jit(lambda x: jnp.linalg.cholesky(x, symmetrize_input=False))(a), expected, tol=1e-5)


# A NaN pivot only propagates, wherever the blocks are cut (see test_cholesky_nan_input).
def test_blocked_cholesky_nan_pivot(small_blocks):
    a = np.array([[4.0, 0.0, 0.0], [np.nan, 4.0, 0.0], [0.0, 0.0, 4.0]], np.float32)
    result = np.asarray(jaxort.jit(lambda x: jnp.linalg.cholesky(x, symmetrize_input=False))(a))
    np.testing.assert_array_equal(result, [[2.0, 0.0, 0.0], [np.nan, np.nan, 0.0], [0.0, np.nan, np.nan]])


@pytest.mark.parametrize("lower,trans,unit", TRIANGULAR_OPTIONS)
def test_blocked_solve_triangular(small_blocks, lower, trans, unit):
    # Scaled so that the system stays well conditioned with a unit diagonal too.
    a, b = spd(7) / 7, np.random.default_rng(3).normal(size=(2, 7, 3)).astype(np.float32)

    def solve(lib):
        return lambda a, b: lib.scipy.linalg.solve_triangular(a, b, trans=trans, lower=lower, unit_diagonal=unit)

    def loss(lib):
        return lambda a, b: lib.numpy.sum(lib.numpy.sin(solve(lib)(a, b)))

    assert_tree_close(jaxort.jit(solve(jaxort))(a, b), solve(jax)(a, b), tol=1e-5)
    assert_tree_close(jaxort.grad(loss(jaxort), argnums=(0, 1))(a, b), jax.grad(loss(jax), argnums=(0, 1))(a, b), tol=1e-5)


# Row swaps within and across blocks, ties (entries of -1, 0 and 1) and batches: the same pivots as LAPACK.
@pytest.mark.parametrize("a", [
    np.random.default_rng(4).normal(size=(7, 7)), np.random.default_rng(5).normal(size=(2, 3, 8, 8)),
    np.random.default_rng(1).integers(-1, 2, size=(6, 6)), np.eye(7)[::-1], np.zeros((5, 5)),
], ids=["general", "batch", "ties", "reversed", "zero"])
def test_blocked_lu(small_blocks, a):
    a = np.asarray(a, np.float32)
    lu, permutation, _ = jaxort.jit(_linalg._lu_value)(a)
    expected_lu, _, expected_permutation = jax.lax.linalg.lu(a)
    np.testing.assert_array_equal(np.asarray(permutation), np.asarray(expected_permutation))
    assert_tree_close(lu, expected_lu, tol=1e-5)


def test_blocked_lu_functions(small_blocks):
    a = np.random.default_rng(6).normal(size=(2, 7, 7)).astype(np.float32)
    b = np.random.default_rng(7).normal(size=(7, 2)).astype(np.float32)
    for function in (lambda n: lambda x: n.linalg.solve(x, b), lambda n: n.linalg.inv, lambda n: n.linalg.det,
                     lambda n: lambda x: n.linalg.slogdet(x)[1]):
        assert_tree_close(jaxort.jit(function(jnp))(a), function(real_jnp)(a), tol=1e-4)
    got = jaxort.grad(loss_through_lu(jnp), argnums=(0, 1))(a, b)
    expected = jax.grad(loss_through_lu(real_jnp), argnums=(0, 1))(a, b)
    scale = max(np.abs(np.asarray(leaf)).max() for leaf in expected)
    assert_tree_close([leaf / scale for leaf in got], [leaf / scale for leaf in expected], tol=1e-4)


def test_blocked_hessians(small_blocks):
    a, b = spd(5), np.arange(1.0, 6.0, dtype=np.float32)
    for function in (lambda n: lambda x: n.sum(n.linalg.cholesky(x) ** 3),
                     lambda n: lambda x: n.sum(n.linalg.solve(x, b) ** 3)):
        expected = jax.hessian(function(real_jnp))(a)
        scale = np.abs(np.asarray(expected)).max()
        assert_tree_close(jaxort.hessian(function(jnp))(a) / scale, expected / scale, tol=1e-5)


def relative_error(got, expected):
    return np.linalg.norm(np.asarray(got, np.float64) - expected) / np.linalg.norm(expected)


# Larger than a block: compared with float64 NumPy.
@pytest.mark.parametrize("size", [65, 200])
def test_large_matrices(size):
    rng = np.random.default_rng(size)
    # Well conditioned, but the large entries are off the diagonal, so partial pivoting swaps rows across blocks.
    general = (rng.normal(size=(size, size)) + size * np.eye(size))[rng.permutation(size)].astype(np.float32)
    positive = spd(size)
    b = rng.normal(size=(size, 3)).astype(np.float32)
    general64, positive64 = general.astype(np.float64), positive.astype(np.float64)

    assert relative_error(jaxort.jit(jnp.linalg.cholesky)(positive), np.linalg.cholesky(positive64)) < 1e-6
    lower_solve = jaxort.jit(lambda x, y: jaxort.scipy.linalg.solve_triangular(x, y, lower=True))
    assert relative_error(lower_solve(positive, b), np.linalg.solve(np.tril(positive64), b)) < 1e-6
    assert relative_error(jaxort.jit(jnp.linalg.solve)(general, b), np.linalg.solve(general64, b)) < 1e-6
    assert relative_error(jaxort.jit(jnp.linalg.inv)(general), np.linalg.inv(general64)) < 1e-6
    assert relative_error(jaxort.jit(jnp.linalg.slogdet)(general)[1], np.linalg.slogdet(general64)[1]) < 1e-6

    # d log|a| = a^-T, through both factorizations.
    log_det_cholesky = jaxort.grad(lambda x: 2 * jnp.sum(jnp.log(jnp.diagonal(jnp.linalg.cholesky(x)))))
    assert relative_error(log_det_cholesky(positive), np.linalg.inv(positive64)) < 1e-6
    log_det_lu = jaxort.grad(lambda x: jnp.linalg.slogdet(x)[1])
    assert relative_error(log_det_lu(general), np.linalg.inv(general64).T) < 1e-6


# Backward stable on a random matrix too, however badly conditioned: a small residual.
def test_large_solve_residual():
    rng = np.random.default_rng(8)
    a, b = rng.normal(size=(200, 200)).astype(np.float32), rng.normal(size=200).astype(np.float32)
    x = np.asarray(jaxort.jit(jnp.linalg.solve)(a, b), np.float64)
    assert np.linalg.norm(a @ x - b) / (np.linalg.norm(a) * np.linalg.norm(x)) < 1e-6


def test_empty_matrix_inverse():
    empty = np.zeros((0, 0), np.float32)
    assert jaxort.jit(jnp.linalg.inv)(empty).shape == (0, 0)


# The model holds no constant as large as the matrix.
@pytest.mark.parametrize("function", [
    jnp.linalg.cholesky, lambda a: jaxort.scipy.linalg.solve_triangular(a, a, lower=True),
    lambda a: jnp.linalg.solve(a, a), jnp.linalg.inv,
], ids=["cholesky", "solve_triangular", "solve", "inv"])
def test_large_matrix_model(function):
    size = 300
    before = jaxort._runtime.STATS["bytes"]
    jaxort.jit(function)(spd(size))
    assert jaxort._runtime.STATS["bytes"] - before < 4 * size * size


# A right-hand side with no columns has an empty solution, and the matrix a zero gradient.
def test_solve_with_no_columns():
    a = spd(3)
    b = np.zeros((3, 0), np.float32)

    def solves(lib):
        linalg, scipy_linalg = lib.numpy.linalg, lib.scipy.linalg
        return (linalg.solve, lambda a, b: scipy_linalg.solve_triangular(a, b, lower=True),
                lambda a, b: scipy_linalg.cho_solve((a, True), b))

    for solve, expected_solve in zip(solves(jaxort), solves(jax)):
        expected = expected_solve(a, b)
        assert_tree_close(jaxort.jit(solve)(a, b), expected)
        assert_tree_close(solve(a, b), expected)  # constants outside jit
        assert_tree_close(jaxort.jit(jaxort.vmap(solve, (0, None)))(np.stack([a, a]), b), np.zeros((2, 3, 0)))
    total = lambda lib: lambda a, b: lib.numpy.sum(lib.numpy.linalg.solve(a, b))
    assert_tree_close(jaxort.grad(total(jaxort), argnums=(0, 1))(a, b), jax.grad(total(jax), argnums=(0, 1))(a, b))
