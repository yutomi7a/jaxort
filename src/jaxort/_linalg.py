"""Stand-in for `jax.numpy.linalg` (`jnp.linalg`), and the linear algebra behind `jax.scipy.linalg`.
Functions not defined here fall back to NumPy (but cannot be used on traced values).

ONNX has no Cholesky or triangular solve, so each is recorded as an ONNX Loop over the n rows or
columns (n is static), whose body works on whole rows and columns. The matrices may have leading
batch axes. Each of these primitives computes its value from stop_gradient copies and has its own
VJP rule (core._with_vjp) written with the primitives themselves, so gradients do not go through the
loops and can be differentiated again (hessian).
"""
import functools

import numpy as np

from . import _trace as core
from ._trace import BOOL, F32, Traced


def _inexact(x):
    """x as float32 (constants stay constants), as JAX promotes integer and boolean inputs."""
    return core.array(x).astype(F32)


# ---------------------------------------------------------------- building blocks

def _transpose(x):
    """Swap the last two axes (JAX's x.mT)."""
    return core.swapaxes(x, -1, -2)


def _select(condition, on_true, on_false):
    """A single ONNX Where in float32, with broadcasting.

    Unlike jnp.where it does not keep -0.0 picked from a traced operand, which costs three more nodes;
    the factorizations below do not need it.
    """
    if core._first_traced(condition, on_true, on_false) is None:
        return core._as_constant(np.where(condition, on_true, on_false).astype(np.float32))
    graph = core._graph
    shape = np.broadcast_shapes(*(core.shape(operand) for operand in (condition, on_true, on_false)))

    def as_input(operand, dtype):
        if isinstance(operand, Traced):
            return core._pad(core._cast(operand, dtype), len(shape)).name
        return graph.const(np.asarray(operand), dtype)

    output = graph.op("Where", [as_input(condition, BOOL), as_input(on_true, F32), as_input(on_false, F32)])
    return Traced(output, shape, F32)


def _pick(value, index, axis):
    """value[..., index, ...] along `axis`, for a traced scalar index that is the same for every matrix
    of the batch (a loop counter). The axis is removed."""
    return core.squeeze(core._take_traced(value, core.reshape(index, (1,)), axis), axis)


def _triangle(size, lower, unit_diagonal=False):
    """Boolean mask of the triangle a triangular solve reads (without the diagonal if it is a unit diagonal)."""
    ones = np.ones((size, size), bool)
    if lower:
        return np.tril(ones, -1 if unit_diagonal else 0)
    return np.triu(ones, 1 if unit_diagonal else 0)


def _as_traced(value, batch_ref):
    return value if isinstance(value, Traced) else core._batch_const(np.asarray(value, np.float32), batch_ref)


# Functions run outside a trace are compiled once per function and static options.
_EAGER = {}


def _apply(function, *operands, **options):
    """Call `function`, written for traced float32 operands, on operands that may all be constants.

    Outside a trace the constants are computed through jit (so they give the same results, including NaN
    for a failed factorization); inside a trace they are given the batch axis and computed at run time.
    """
    operands = [_inexact(operand) for operand in operands]
    if core._first_traced(*operands) is not None:
        return function(*operands, **options)
    graph = core._graph
    if graph is None:
        key = (function, tuple(sorted(options.items())))
        if key not in _EAGER:
            _EAGER[key] = core.jit(functools.partial(function, **options))
        return _EAGER[key](*operands)
    if graph.batch_ref is None:
        raise NotImplementedError("linear algebra on constants inside a function without traced arguments")
    return function(*[_as_traced(operand, graph.batch_ref) for operand in operands], **options)


def _check_square(a, name):
    if core.ndim(a) < 2 or core.shape(a)[-1] != core.shape(a)[-2]:
        raise ValueError(f"{name}: expected a square matrix (or a batch of them), got shape {core.shape(a)}")


# ---------------------------------------------------------------- Cholesky

def _cholesky_value(a):
    """Lower Cholesky factor of `a` (..., n, n), reading only its lower triangle.

    Left-looking, one column per Loop iteration: column j is a[:, j] minus the products of the columns
    before it, divided by its diagonal element. As with LAPACK (and so JAX), a pivot that is not positive
    makes the whole lower triangle NaN.
    """
    size = a.shape[-1]
    if size == 0:
        return a
    positions = np.arange(size, dtype=np.int32)

    def body(column_index, carries):
        (factor,) = carries
        row = _pick(factor, column_index, -2)  # row j of the factor: zero from column j on
        products = core.squeeze(core._batched_matmul(factor, core.expand_dims(row, -1)), -1)
        remainder = _pick(a, column_index, -1) - products
        pivot = core.sqrt(core.expand_dims(_pick(remainder, column_index, -1), -1))
        on_diagonal = core.equal(positions, column_index)
        column = _select(core.greater(positions, column_index), remainder / pivot, _select(on_diagonal, pivot, 0.0))
        return [_select(on_diagonal, core.expand_dims(column, -1), factor)], []

    zeros = core._batch_const(np.zeros(a.shape, np.float32), a)
    (factor,), _ = core._loop(size, [zeros], body)
    succeeded = core.all(core.diagonal(factor, 0, -2, -1) > 0, axis=-1)
    failed = np.where(np.tril(np.ones((size, size), bool)), np.float32(np.nan), np.float32(0.0))
    return _select(core.expand_dims(succeeded, (-1, -2)), factor, failed)


def _cholesky(a):
    """Lower Cholesky factor from the lower triangle of `a` (JAX's lax.linalg.cholesky with symmetrize_input=False)."""
    value = _cholesky_value(core._stop_gradient(a))

    # Murray (2016), as in JAX: the perturbation of the factor is L phi(L^-1 dA L^-T), with phi taking the
    # lower triangle and half the diagonal. Its transpose gives X = L^-T phi(L^T G) L^-1; as the factor
    # depends on the lower triangle only, the upper part of X is folded onto it.
    def vjp(cotangent):
        size = a.shape[-1]
        lower, diagonal = np.tril(np.ones((size, size), bool)), np.eye(size, dtype=bool)
        middle = _select(lower, core._batched_matmul(_transpose(factor), cotangent), 0.0) * np.where(diagonal, 0.5, 1.0).astype(np.float32)
        left = _triangular_solve(factor, middle, lower=True, transpose=True)
        full = _transpose(_triangular_solve(factor, _transpose(left), lower=True, transpose=True))
        return [_select(np.tril(np.ones((size, size), bool), -1), full + _transpose(full), _select(diagonal, full, 0.0))]

    factor = core._with_vjp(value, [a], vjp)
    return factor


# ---------------------------------------------------------------- triangular solves

def _lower_solve_value(a, b, unit_diagonal):
    """x with tril(a) x = b for a (..., n, n) and b (..., n, k): forward substitution, one row per Loop iteration."""
    size, columns = b.shape[-2], b.shape[-1]
    if size == 0:
        return b
    batch_ref = core._first_traced(a, b)
    a, b = _as_traced(a, batch_ref), _as_traced(b, batch_ref)
    positions = np.arange(size, dtype=np.int32)
    # Only the solved rows (above the current one) are nonzero, so a row of the strict lower triangle
    # times the solution so far is the sum of the known terms.
    strictly_lower = _select(np.tril(np.ones((size, size), bool), -1), a, 0.0)
    diagonal = core.diagonal(a, 0, -2, -1)

    def body(row_index, carries):
        (solution,) = carries
        row = core.expand_dims(_pick(strictly_lower, row_index, -2), -2)
        residual = _pick(b, row_index, -2) - core.squeeze(core._batched_matmul(row, solution), -2)
        if not unit_diagonal:
            residual = residual / core.expand_dims(_pick(diagonal, row_index, -1), -1)
        is_row = core.expand_dims(core.equal(positions, row_index), -1)
        return [_select(is_row, core.expand_dims(residual, -2), solution)], []

    batch_shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    zeros = core._batch_const(np.zeros(batch_shape + (size, columns), np.float32), batch_ref)
    (solution,), _ = core._loop(size, [zeros], body)
    return solution


def _triangular_solve_value(a, b, lower, transpose, unit_diagonal):
    if transpose:
        a, lower = _transpose(a), not lower
    if lower:
        return _lower_solve_value(a, b, unit_diagonal)
    # An upper triangular system is a lower triangular one with the order of the unknowns and equations reversed.
    reversed_solution = _lower_solve_value(core.flip(a, (-2, -1)), core.flip(b, -2), unit_diagonal)
    return core.flip(reversed_solution, -2)


def _triangular_solve(a, b, lower, transpose=False, unit_diagonal=False):
    """x with op(a) x = b, op(a) = a or a^T, reading only the lower or upper triangle of `a` (..., n, n);
    b is (..., n, k). Like JAX's lax.linalg.triangular_solve with left_side=True."""
    from ._ad import _sum_to

    value = _triangular_solve_value(core._stop_gradient(a), core._stop_gradient(b), lower, transpose, unit_diagonal)
    primals = [operand for operand in (a, b) if isinstance(operand, Traced)]

    # x = op(a)^-1 b: the gradient for b solves the transposed system, and the one for op(a) is
    # -b_grad x^T, kept on the triangle that is read.
    def vjp(cotangent):
        b_grad = _triangular_solve(a, cotangent, lower, not transpose, unit_diagonal)
        grads = []
        if isinstance(a, Traced):
            outer = core._batched_matmul(solution, _transpose(b_grad)) if transpose else core._batched_matmul(b_grad, _transpose(solution))
            grads.append(_sum_to(_select(_triangle(a.shape[-1], lower, unit_diagonal), -outer, 0.0), a.shape))
        if isinstance(b, Traced):
            grads.append(_sum_to(b_grad, b.shape))
        return grads

    solution = core._with_vjp(value, primals, vjp)
    return solution


# ---------------------------------------------------------------- jnp.linalg

def cholesky(a, *, upper=False, symmetrize_input=True):
    """Cholesky factor (lower, or upper with upper=True). As in JAX, a matrix that is not positive definite
    gives NaN, and by default the input is symmetrized first ((a + a^T) / 2)."""
    a = _inexact(a)
    _check_square(a, "cholesky")
    if symmetrize_input:
        a = (a + _transpose(a)) / 2
    factor = _apply(_cholesky, a)
    return _transpose(factor) if upper else factor


def _axes_tuple(axis, ndim):
    return tuple(int(dim) % ndim for dim in (axis if isinstance(axis, (tuple, list)) else (axis,)))


def _sum_of_squares(x, axis, keepdims):
    return core.sqrt(core.sum(x * x, axis=axis, keepdims=keepdims))


def _vector_norm(x, ord, axis, keepdims):
    if ord is None or ord == 2:
        return _sum_of_squares(x, axis, keepdims)
    if ord == np.inf:
        return core.max(core.abs(x), axis=axis, keepdims=keepdims)
    if ord == -np.inf:
        return core.min(core.abs(x), axis=axis, keepdims=keepdims)
    if ord == 0:
        return core.sum(core.not_equal(x, 0).astype(F32), axis=axis, keepdims=keepdims)
    if ord == 1:
        return core.sum(core.abs(x), axis=axis, keepdims=keepdims)
    if isinstance(ord, str):
        raise ValueError(f"Invalid order '{ord}' for vector norm.")
    # As in JAX, a float32 exponent (ONNX Pow), not repeated multiplication.
    total = core.sum(core.power(core.abs(x), np.float32(ord)), axis=axis, keepdims=keepdims)
    return core.power(total, np.float32(1.0 / ord))


def _matrix_norm(x, ord, axes, keepdims):
    row_axis, col_axis = axes
    if ord is None or ord in ("f", "fro"):
        return _sum_of_squares(x, axes, keepdims)
    if ord in (1, -1, np.inf, -np.inf):
        # 1 / -1: largest / smallest column sum; inf / -inf: largest / smallest row sum.
        summed_axis, other_axis = (row_axis, col_axis) if ord in (1, -1) else (col_axis, row_axis)
        if not keepdims and other_axis > summed_axis:
            other_axis -= 1
        sums = core.sum(core.abs(x), axis=summed_axis, keepdims=keepdims)
        reduce = core.max if ord in (1, np.inf) else core.min
        return reduce(sums, axis=other_axis, keepdims=keepdims)
    if ord in ("nuc", 2, -2):
        raise NotImplementedError(f"jnp.linalg.norm with ord={ord!r} needs singular values, which are not supported yet")
    raise ValueError(f"Invalid order '{ord}' for matrix norm.")


def norm(x, ord=None, axis=None, keepdims=False):
    """Vector or matrix norm, with JAX's rules for `ord` and `axis` (ord 2, -2 and 'nuc' of matrices are not supported)."""
    if not isinstance(x, Traced):
        return core._as_constant(np.linalg.norm(np.asarray(x, np.float32), ord, axis, keepdims))
    x = _inexact(x)
    if axis is None:
        if ord is None:
            return _sum_of_squares(x, None, keepdims)
        axis = tuple(range(x.ndim))
    axes = _axes_tuple(axis, x.ndim)
    if len(axes) == 1:
        return _vector_norm(x, ord, axes, keepdims)
    if len(axes) == 2:
        return _matrix_norm(x, ord, axes, keepdims)
    raise ValueError(f"Improper number of axes for norm: {axis=}. Pass one axis to compute a vector-norm, "
                     "or two axes to compute a matrix-norm.")


# Any other name comes from numpy.linalg, wrapped so that it rejects traced values.
def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    numpy_func = getattr(np.linalg, name)
    if not callable(numpy_func) or isinstance(numpy_func, type):
        return numpy_func

    def wrapper(*args, **kwargs):
        if core._first_traced(*args, *kwargs.values()) is not None:
            raise NotImplementedError(f"jnp.linalg.{name} on a traced value is not supported yet")
        result = numpy_func(*args, **kwargs)
        return core._as_constant(result) if isinstance(result, (np.ndarray, np.generic)) else result

    wrapper.__name__ = name
    return wrapper
