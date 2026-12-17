"""Stand-in for `jax.numpy.linalg` (`jnp.linalg`), and the linear algebra behind `jax.scipy.linalg`.
Functions not defined here fall back to NumPy (but cannot be used on traced values).

ONNX has no Cholesky or triangular solve, so they are built from ONNX ops. n is static, so a large
matrix is split in halves at trace time, recursively, down to blocks of _BLOCK rows: the blocks are
factorized by ONNX Loops over their rows or columns, and the rest of the work is large MatMuls. The
matrices may have leading batch axes. Each of these primitives computes its value from stop_gradient
copies and has its own VJP rule (core._with_vjp) written with the primitives themselves, so gradients
do not go through the loops and can be differentiated again (hessian).
"""
from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, cast

import numpy as np

from . import _trace as core
from ._trace import BOOL, F32, Array, ArrayLike, Axis, Traced


def _inexact(x: ArrayLike) -> Array:
    """x as float32 (constants stay constants), as JAX promotes integer and boolean inputs."""
    return core.array(x).astype(F32)


# ---------------------------------------------------------------- building blocks

def _transpose(x: ArrayLike) -> Array:
    """Swap the last two axes (JAX's x.mT)."""
    return core.swapaxes(x, -1, -2)


def _select(condition: ArrayLike, on_true: ArrayLike, on_false: ArrayLike) -> Array:
    """A single ONNX Where in float32, with broadcasting.

    Unlike jnp.where it does not keep -0.0 picked from a traced operand, which costs three more nodes;
    the factorizations below do not need it.
    """
    if core._first_traced(condition, on_true, on_false) is None:
        constants = (cast("core.ConstantLike", operand) for operand in (condition, on_true, on_false))
        return core._as_constant(np.where(*constants).astype(np.float32))
    graph = core._graph.current
    shape = np.broadcast_shapes(*(core.shape(operand) for operand in (condition, on_true, on_false)))

    def as_input(operand: ArrayLike, dtype: np.dtype) -> str:
        if isinstance(operand, Traced):
            return core._add_leading_axes(core._cast(operand, dtype), len(shape)).name
        return graph.const(np.asarray(operand), dtype)

    output = graph.op("Where", [as_input(condition, BOOL), as_input(on_true, F32), as_input(on_false, F32)])
    return Traced(output, shape, F32)


def _pick(value: Array, index: Traced, axis: int) -> Array:
    """value[..., index, ...] along `axis`, for a traced scalar index that is the same for every matrix
    of the batch (a loop counter). The axis is removed."""
    return core.squeeze(core._take_traced(cast(Traced, value), cast(Traced, core.reshape(index, (1,))), axis), axis)


# The row loops take one iteration per row, and each iteration rewrites the whole block: matrices larger
# than this are split first.
_BLOCK = 64


def _slice(value: Array, start: int, stop: int, axis: int) -> Traced:
    """value[..., start:stop, ...] along the (negative) `axis` of a traced value, as one ONNX Slice
    (indexing with a slice records an index per element)."""
    traced = cast(Traced, value)
    graph = core._graph.current
    bounds = [graph.const([bound], core.I64) for bound in (start, stop, traced.ndim + axis + 1)]  # + 1: batch axis
    shape = list(traced.shape)
    shape[axis] = stop - start
    return Traced(graph.op("Slice", [traced.name, *bounds]), tuple(shape), traced.dtype)


def _split(value: Array, at: int, axis: int) -> tuple[Traced, Traced]:
    """The parts of a traced value before and from index `at` of the (negative) `axis`."""
    return _slice(value, 0, at, axis), _slice(value, at, core.shape(value)[axis], axis)


def _gather(value: Array, indices: Array, axis: int) -> Traced:
    """jnp.take_along_axis for traced values of the same shape with indices in range, along the (negative)
    `axis`, as one ONNX GatherElements."""
    traced = cast(Traced, value)
    positions = core._cast(cast(Traced, indices), core.I64)
    output = core._graph.current.op("GatherElements", [traced.name, positions.name], axis=traced.ndim + axis + 1)
    return Traced(output, traced.shape, traced.dtype)


def _keep_triangle(value: Array, lower: bool, offset: int = 0) -> Traced:
    """jnp.tril (lower) or jnp.triu of traced matrices, as one ONNX Trilu (jnp.tril and jnp.triu put an
    n x n mask into the model)."""
    traced = cast(Traced, value)
    graph = core._graph.current
    output = graph.op("Trilu", [traced.name, graph.const([offset], core.I64)], upper=int(not lower))
    return Traced(output, traced.shape, traced.dtype)


def _filled(shape: tuple[int, ...], value: float, batch_ref: Traced) -> Array:
    """A traced array of `shape` filled with `value`, expanded at run time from a scalar."""
    return core.broadcast_to(core._batch_const(np.float32(value), batch_ref), shape)


def _as_traced(value: ArrayLike, batch_ref: Traced) -> Traced:
    return value if isinstance(value, Traced) else core._batch_const(np.asarray(value, np.float32), batch_ref)


# Functions run outside a trace are compiled once per function and static options.
_EAGER = {}


def _apply(function: Callable[..., Any], *operands: ArrayLike, **options: Any) -> Any:
    """Call `function`, written for traced float32 operands, on operands that may all be constants.

    Outside a trace the constants are computed through jit (so they give the same results, including NaN
    for a failed factorization); inside a trace they are given the batch axis and computed at run time.
    """
    arrays = [_inexact(operand) for operand in operands]
    if core._first_traced(*arrays) is not None:
        return function(*arrays, **options)
    graph = core._graph.current
    if graph is None:
        key = (function, tuple(sorted(options.items())))
        if key not in _EAGER:
            _EAGER[key] = core.jit(functools.partial(function, **options))
        return _EAGER[key](*arrays)
    if graph.batch_ref is None:
        raise NotImplementedError("linear algebra on constants inside a function without traced arguments")
    return function(*[_as_traced(array, graph.batch_ref) for array in arrays], **options)


def _check_square(a: ArrayLike, name: str) -> None:
    if core.ndim(a) < 2 or core.shape(a)[-1] != core.shape(a)[-2]:
        raise ValueError(f"{name}: expected a square matrix (or a batch of them), got shape {core.shape(a)}")


# ---------------------------------------------------------------- Cholesky

def _cholesky_columns(a: Traced) -> tuple[Array, Array]:
    """(factor, failures) of `a` (..., n, n): left-looking, one column per Loop iteration. Column j is a[:, j]
    minus the products of the columns before it, divided by its diagonal element. failures (..., 1) is 1.0
    where a pivot <= 0 was met."""
    size = a.shape[-1]
    positions = np.arange(size, dtype=np.int32)

    def body(column_index: Traced, carries: list[Traced]) -> tuple[list[Array], list[Array]]:
        factor, failed_so_far = carries
        row = _pick(factor, column_index, -2)  # row j of the factor: zero from column j on
        products = core.squeeze(core._batched_matmul(factor, core.expand_dims(row, -1)), -1)
        remainder = _pick(a, column_index, -1) - products
        radicand = core.expand_dims(_pick(remainder, column_index, -1), -1)
        pivot = core.sqrt(radicand)
        on_diagonal = core.equal(positions, column_index)
        column = _select(core.greater(positions, column_index), remainder / pivot, _select(on_diagonal, pivot, 0.0))
        # NaN <= 0 is False: as in LAPACK's optimized potrf, a NaN pivot is not a failure and only propagates.
        return [_select(on_diagonal, core.expand_dims(column, -1), factor), _select(radicand <= 0, 1.0, failed_so_far)], []

    zeros = core._batch_const(np.zeros(a.shape, np.float32), a)
    no_failure = core._batch_const(np.zeros(a.shape[:-2] + (1,), np.float32), a)
    (factor, failures), _ = core._loop(size, [zeros, no_failure], body)
    return factor, failures


def _cholesky_blocks(a: Traced) -> tuple[Array, Array]:
    """_cholesky_columns for any size. With a = [[A, .], [B, C]] split in halves, the factor is
    [[L, 0], [M, N]] where L = chol(A), M = B L^-T and N = chol(C - M M^T). Only the lower triangle is read."""
    size = a.shape[-1]
    if size <= _BLOCK:
        return _cholesky_columns(a)
    half = size // 2
    top, bottom = _split(a, half, -2)
    top_left = _slice(top, 0, half, -1)
    bottom_left, bottom_right = _split(bottom, half, -1)
    factor_top, failures_top = _cholesky_blocks(top_left)
    below = _transpose(_lower_solve_blocks(cast(Traced, factor_top), cast(Traced, _transpose(bottom_left)), False))
    rest = bottom_right - core._batched_matmul(below, _transpose(below))
    factor_bottom, failures_bottom = _cholesky_blocks(rest)
    zeros = _filled(a.shape[:-2] + (half, size - half), 0.0, a)
    factor = core.concatenate([core.concatenate([factor_top, zeros], -1),
                               core.concatenate([below, factor_bottom], -1)], -2)
    return factor, core.maximum(failures_top, failures_bottom)


def _cholesky_value(a: Traced) -> Array:
    """Lower Cholesky factor of `a` (..., n, n), reading only its lower triangle.

    As with LAPACK (and so JAX), a pivot <= 0 makes the whole lower triangle NaN. A NaN pivot is not reported
    as a failure: it only propagates through the arithmetic.
    """
    if a.shape[-1] == 0:
        return a
    factor, failures = _cholesky_blocks(a)
    succeeded = core.squeeze(failures, -1) == 0
    return _keep_triangle(_select(core.expand_dims(succeeded, (-1, -2)), factor, np.nan), lower=True)


def _cholesky(a: Traced) -> Traced:
    """Lower Cholesky factor from the lower triangle of `a` (JAX's lax.linalg.cholesky with symmetrize_input=False)."""
    value = _cholesky_value(core._stop_gradient(a))

    # Murray (2016), as in JAX: the perturbation of the factor is L phi(L^-1 dA L^-T), with phi taking the
    # lower triangle and half the diagonal. Its transpose gives X = L^-T phi(L^T G) L^-1; as the factor
    # depends on the lower triangle only, the upper part of X is folded onto it.
    def vjp(cotangent: Traced) -> list[Array]:
        product = core._batched_matmul(_transpose(factor), cotangent)
        middle = _keep_triangle(product, True, -1) + 0.5 * _keep_triangle(_keep_triangle(product, True), False)
        left = _triangular_solve(factor, middle, lower=True, transpose=True)
        full = _transpose(_triangular_solve(factor, _transpose(left), lower=True, transpose=True))
        return [_keep_triangle(full, True) + _keep_triangle(_transpose(full), True, -1)]

    factor = core._with_vjp(value, [a], vjp)
    return factor


# ---------------------------------------------------------------- triangular solves

def _lower_solve_rows(a: Traced, b: Traced, unit_diagonal: bool) -> Array:
    """Forward substitution, one row per Loop iteration."""
    size, columns = b.shape[-2], b.shape[-1]
    positions = np.arange(size, dtype=np.int32)
    # Only the solved rows (above the current one) are nonzero, so a row of the strict lower triangle
    # times the solution so far is the sum of the known terms.
    strictly_lower = _select(np.tril(np.ones((size, size), bool), -1), a, 0.0)
    diagonal = core.diagonal(a, 0, -2, -1)

    def body(row_index: Traced, carries: list[Traced]) -> tuple[list[Array], list[Array]]:
        (solution,) = carries
        row = core.expand_dims(_pick(strictly_lower, row_index, -2), -2)
        residual = _pick(b, row_index, -2) - core.squeeze(core._batched_matmul(row, solution), -2)
        if not unit_diagonal:
            residual = residual / core.expand_dims(_pick(diagonal, row_index, -1), -1)
        is_row = core.expand_dims(core.equal(positions, row_index), -1)
        return [_select(is_row, core.expand_dims(residual, -2), solution)], []

    batch_shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    zeros = cast(Traced, _filled(batch_shape + (size, columns), 0.0, a))
    (solution,), _ = core._loop(size, [zeros], body)
    return solution


def _lower_solve_blocks(a: Traced, b: Traced, unit_diagonal: bool) -> Array:
    """_lower_solve_rows for any size. With a = [[A, .], [B, C]] split in halves, solve with A for the first
    half of the unknowns, move their terms B x to the right-hand side and solve with C for the rest."""
    size = a.shape[-1]
    if size <= _BLOCK:
        return _lower_solve_rows(a, b, unit_diagonal)
    half = size // 2
    top, bottom = _split(a, half, -2)
    bottom_left, bottom_right = _split(bottom, half, -1)
    b_top, b_bottom = _split(b, half, -2)
    x_top = _lower_solve_blocks(_slice(top, 0, half, -1), b_top, unit_diagonal)
    rest = b_bottom - core._batched_matmul(bottom_left, x_top)
    x_bottom = _lower_solve_blocks(bottom_right, rest, unit_diagonal)
    return core.concatenate([x_top, x_bottom], -2)


def _lower_solve_value(a: Array, b: Array, unit_diagonal: bool) -> Array:
    """x with tril(a) x = b for a (..., n, n) and b (..., n, k)."""
    if b.shape[-2] == 0:
        return b
    batch_ref = cast(Traced, core._first_traced(a, b))  # the solves are recorded with at least one traced operand
    return _lower_solve_blocks(_as_traced(a, batch_ref), _as_traced(b, batch_ref), unit_diagonal)


def _triangular_solve_value(a: Array, b: Array, lower: bool, transpose: bool, unit_diagonal: bool) -> Array:
    if transpose:
        a, lower = _transpose(a), not lower
    if lower:
        return _lower_solve_value(a, b, unit_diagonal)
    # An upper triangular system is a lower triangular one with the order of the unknowns and equations reversed.
    reversed_solution = _lower_solve_value(core.flip(a, (-2, -1)), core.flip(b, -2), unit_diagonal)
    return core.flip(reversed_solution, -2)


def _triangular_solve(a: Array, b: Array, lower: bool, transpose: bool = False, unit_diagonal: bool = False) -> Traced:
    """x with op(a) x = b, op(a) = a or a^T, reading only the lower or upper triangle of `a` (..., n, n);
    b is (..., n, k). Like JAX's lax.linalg.triangular_solve with left_side=True."""
    from ._ad import _sum_to

    value = _triangular_solve_value(core._stop_gradient(a), core._stop_gradient(b), lower, transpose, unit_diagonal)
    primals = [operand for operand in (a, b) if isinstance(operand, Traced)]

    # x = op(a)^-1 b: the gradient for b solves the transposed system, and the one for op(a) is
    # -b_grad x^T, kept on the triangle that is read.
    def vjp(cotangent: Traced) -> list[Array]:
        b_grad = _triangular_solve(a, cotangent, lower, not transpose, unit_diagonal)
        grads = []
        if isinstance(a, Traced):
            outer = core._batched_matmul(solution, _transpose(b_grad)) if transpose else core._batched_matmul(b_grad, _transpose(solution))
            offset = 0 if not unit_diagonal else -1 if lower else 1  # a unit diagonal is not read
            grads.append(_sum_to(_keep_triangle(-outer, lower, offset), a.shape))
        if isinstance(b, Traced):
            grads.append(_sum_to(b_grad, b.shape))
        return grads

    solution = core._with_vjp(value, primals, vjp)
    return solution


# ---------------------------------------------------------------- LU with partial pivoting

def _lu_columns(a: Traced) -> tuple[Traced, Traced, Traced]:
    """_lu_value for a narrow `a` (..., m, n) with m >= n: one column per Loop iteration (as LAPACK's getf2)."""
    rows, columns = a.shape[-2:]
    positions = np.arange(rows, dtype=np.int32)
    column_positions = np.arange(columns, dtype=np.int32)
    float_positions = positions.astype(np.float32)

    def body(step: Traced, carries: list[Traced]) -> tuple[list[Array], list[Array]]:
        matrix, permutation, permutation_sign = carries
        is_step = core.equal(positions, step)
        candidates = _select(core.greater_equal(positions, step), core.abs(_pick(matrix, step, -1)), -1.0)
        pivot_index = core.argmax(candidates, axis=-1)
        is_pivot = core.equal(core.expand_dims(pivot_index, -1), positions)
        # Swap rows `step` and `pivot_index` (the same row when they are equal).
        step_row, pivot_row = _pick(matrix, step, -2), _pick_rows(matrix, is_pivot)
        matrix = _select(core.expand_dims(is_step, -1), core.expand_dims(pivot_row, -2),
                         _select(core.expand_dims(is_pivot, -1), core.expand_dims(step_row, -2), matrix))
        step_entry = core.expand_dims(_pick(permutation, step, -1), -1)
        pivot_entry = core.sum(_select(is_pivot, permutation, 0.0), axis=-1, keepdims=True)
        permutation = _select(is_step, pivot_entry, _select(is_pivot, step_entry, permutation))
        permutation_sign = _select(core.not_equal(pivot_index, step), -permutation_sign, permutation_sign)
        # Eliminate below the pivot, keeping the multipliers in the column.
        column, pivot_row = _pick(matrix, step, -1), _pick(matrix, step, -2)
        pivot = core.expand_dims(_pick(column, step, -1), -1)
        below = core.greater(positions, step)
        multipliers = _select(below, column / _select(core.equal(pivot, 0.0), 1.0, pivot), 0.0)
        right = core.greater(column_positions, step)
        update = core.expand_dims(multipliers, -1) * core.expand_dims(pivot_row, -2)
        trailing = core.logical_and(core.expand_dims(below, -1), core.expand_dims(right, -2))
        matrix = _select(trailing, matrix - update, matrix)
        is_column = core.equal(column_positions, step)
        in_column = core.logical_and(core.expand_dims(below, -1), core.expand_dims(is_column, -2))
        matrix = _select(in_column, core.expand_dims(multipliers, -1), matrix)
        return [matrix, permutation, permutation_sign], []

    batch_shape = a.shape[:-2]
    permutation = core._batch_const(np.broadcast_to(float_positions, batch_shape + (rows,)), a)
    sign = core._batch_const(np.ones(batch_shape, np.float32), a)
    (lu, permutation, permutation_sign), _ = core._loop(columns, [a, permutation, sign], body)
    return lu, permutation, permutation_sign


def _pick_rows(matrix: Traced, is_row: ArrayLike) -> Array:
    """The row of `matrix` (..., m, n) marked by the one-hot boolean `is_row` (..., m)."""
    return core.sum(_select(core.expand_dims(is_row, -1), matrix, 0.0), axis=-2)


def _permute_rows(matrix: Array, permutation: Array) -> Traced:
    """matrix[permutation] for matrix (..., m, k) and permutation (..., m) of the same batch shape."""
    indices = core.broadcast_to(core.expand_dims(permutation, -1), core.shape(matrix))
    return _gather(matrix, indices, -2)


def _lu_value(a: Traced) -> tuple[Traced, Traced, Traced]:
    """LU factorization of `a` (..., m, n), m >= n, with partial pivoting.

    Returns (lu, permutation, permutation_sign): lu holds U and, below the diagonal, the multipliers of the
    unit lower triangular L, with a[permutation] = L U. The permutation is float32 (exact up to 2^24 rows).
    As in LAPACK, the first largest |value| is the pivot and a zero pivot column is left as it is.

    Recursive (as LAPACK's getrf2): factorize the left half of the columns, apply its row swaps to the right
    half, solve for the top of U there, subtract the product from the block below, factorize that block and
    apply its row swaps to the multipliers on its left. The pivots are those of the column loop.
    """
    rows, columns = a.shape[-2:]
    if columns <= _BLOCK:
        return _lu_columns(a)
    half = columns // 2
    left_columns, right_columns = _split(a, half, -1)
    left, permutation, sign = _lu_value(left_columns)
    top, bottom = _split(_permute_rows(right_columns, permutation), half, -2)
    left_top, left_bottom = _split(left, half, -2)
    upper = _lower_solve_blocks(left_top, top, unit_diagonal=True)
    rest = bottom - core._batched_matmul(left_bottom, upper)
    trailing, trailing_permutation, trailing_sign = _lu_value(rest)
    below = _permute_rows(left_bottom, trailing_permutation)
    lu = core.concatenate([core.concatenate([left_top, below], -2), core.concatenate([upper, trailing], -2)], -1)
    first, second = _split(permutation, half, -1)
    permutation = core.concatenate([first, _gather(second, trailing_permutation, -1)], -1)
    return cast(Traced, lu), cast(Traced, permutation), sign * trailing_sign


def _lu_solve_value(lu: Traced, permutation: Traced, b: Array | np.ndarray) -> Array:
    """x with a x = b from the LU factorization of a, for b (..., n, k)."""
    batch_shape = np.broadcast_shapes(lu.shape[:-2], core.shape(b)[:-2])
    b = core.broadcast_to(_as_traced(b, lu), batch_shape + core.shape(b)[-2:])
    # Reorder the equations like the rows of a.
    permuted = _permute_rows(b, core.broadcast_to(permutation, batch_shape + permutation.shape[-1:]))
    half = _lower_solve_value(lu, permuted, unit_diagonal=True)
    return _triangular_solve_value(lu, half, lower=False, transpose=False, unit_diagonal=False)


def _solve(a: Array, b: Array | np.ndarray) -> Array:
    """x with a x = b for a (..., n, n) and b (..., n, k) (JAX's lax.linalg._solve, through LU)."""
    from ._ad import _sum_to

    if a.shape[-1] == 0:
        return core.array(b)
    a_value = _as_traced(core._stop_gradient(a), cast(Traced, core._first_traced(a, b)))  # one of them is traced
    lu, permutation, _ = _lu_value(a_value)
    value = _lu_solve_value(lu, permutation, core._stop_gradient(b))
    primals = [operand for operand in (a, b) if isinstance(operand, Traced)]

    # The gradient for b solves the transposed system; the one for a is -b_grad x^T.
    def vjp(cotangent: Traced) -> list[Array]:
        b_grad = _solve(_transpose(a), cotangent)
        grads = []
        if isinstance(a, Traced):
            grads.append(_sum_to(-core._batched_matmul(b_grad, _transpose(solution)), a.shape))
        if isinstance(b, Traced):
            grads.append(_sum_to(b_grad, b.shape))
        return grads

    solution = core._with_vjp(value, primals, vjp)
    return solution


def _inverse(a: Traced) -> Array:
    if a.shape[-1] == 0:
        return a
    ones = _filled(a.shape, 1.0, a)
    return _solve(a, _keep_triangle(_keep_triangle(ones, True), False))


def _sign_and_log_abs_det(a: Traced) -> tuple[Array, Array, Array]:
    """Values of (sign, log |det a|) from the LU factorization, as JAX's _slogdet_lu (sign 0 and -inf for a
    zero pivot), and the determinant as JAX computes it: sign * exp(log |det|), or for n <= 3 (JAX's
    closed-form _det_2x2 / _det_3x3) the product of the pivots."""
    size = a.shape[-1]
    if size == 0:
        ones = core._batch_const(np.ones(a.shape[:-2], np.float32), a)
        return ones, ones * 0.0, ones
    lu, _, permutation_sign = _lu_value(a)
    diagonal = core.diagonal(lu, 0, -2, -1)
    is_zero = core.any(core.equal(diagonal, 0.0), axis=-1)
    sign = _select(is_zero, 0.0, permutation_sign * core.prod(core.sign(diagonal), axis=-1))
    log_abs_det = _select(is_zero, -np.inf, core.sum(core.log(core.abs(diagonal)), axis=-1))
    det = permutation_sign * core.prod(diagonal, axis=-1) if size <= 3 else sign * core.exp(log_abs_det)
    return sign, log_abs_det, det


# d log|det a| = trace(a^-1 da), so its gradient is the transposed inverse; det's is det times that.
# (JAX's det rule uses cofactors, which stay finite at singular matrices; here they give NaN.)
def _inverse_transpose_times(cotangent: Array, a: Traced) -> Array:
    return core.expand_dims(cotangent, (-1, -2)) * _transpose(_inverse(a))


def _slogdet(a: Traced) -> tuple[Array, Traced]:
    sign, log_abs_det, _ = _sign_and_log_abs_det(core._stop_gradient(a))
    return sign, core._with_vjp(log_abs_det, [a], lambda cotangent: [_inverse_transpose_times(cotangent, a)])


def _det(a: Traced) -> Traced:
    _, _, value = _sign_and_log_abs_det(core._stop_gradient(a))
    det = core._with_vjp(value, [a], lambda cotangent: [_inverse_transpose_times(cotangent * det, a)])
    return det


# ---------------------------------------------------------------- jnp.linalg

def cholesky(a: ArrayLike, *, upper: bool = False, symmetrize_input: bool = True) -> Array:
    """Cholesky factor (lower, or upper with upper=True). As in JAX, a matrix that is not positive definite
    gives NaN, and by default the input is symmetrized first ((a + a^T) / 2)."""
    a = _inexact(a)
    _check_square(a, "cholesky")
    if symmetrize_input:
        a = (a + _transpose(a)) / 2
    factor = _apply(_cholesky, a)
    return _transpose(factor) if upper else factor


class SlogdetResult(NamedTuple):
    """(sign, logabsdet) of jnp.linalg.slogdet."""

    sign: Array
    logabsdet: Array


def solve(a: ArrayLike, b: ArrayLike) -> Array:
    """x with a x = b, through LU with partial pivoting. b is a vector if it is 1-D, else (..., n, k)."""
    a, b = _inexact(a), _inexact(b)
    if a.ndim < 2:
        raise ValueError(f"left hand array must be at least two dimensional; got {a.shape=}")
    _check_square(a, "solve")
    if b.ndim > 1 and a.ndim == b.ndim + 1 and a.shape[-1] == b.shape[-1] and a.shape[-1] != b.shape[-2]:
        raise ValueError(f"Invalid shapes for solve: {a.shape}, {b.shape}. Use solve(a, b[..., None]).squeeze(-1) "
                         "for a batched 1-dimensional solve.")
    if b.ndim == 1:
        return core.squeeze(_apply(_solve, a, core.expand_dims(b, -1)), -1)
    return _apply(_solve, a, b)


def inv(a: ArrayLike) -> Array:
    a = _inexact(a)
    _check_square(a, "inv")
    return _apply(_inverse, a)


def slogdet(a: ArrayLike, *, method: str | None = None) -> SlogdetResult:
    """Sign and log of the absolute value of the determinant (sign 0 and -inf for a singular matrix)."""
    if method not in (None, "lu"):
        raise NotImplementedError(f"slogdet with method={method!r}")
    a = _inexact(a)
    _check_square(a, "slogdet")
    return SlogdetResult(*_apply(_slogdet, a))


def det(a: ArrayLike) -> Array:
    a = _inexact(a)
    _check_square(a, "det")
    return _apply(_det, a)


def _axes_tuple(axis: int | Sequence[int], ndim: int) -> tuple[int, ...]:
    return tuple(int(dim) % ndim for dim in core._int_list(axis))


def _sum_of_squares(x: Array, axis: Axis, keepdims: bool) -> Array:
    return core.sqrt(core.sum(x * x, axis=axis, keepdims=keepdims))


def _vector_norm(x: Array, ord: float | str | None, axis: Axis, keepdims: bool) -> Array:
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


def _matrix_norm(x: Array, ord: float | str | None, axes: tuple[int, ...], keepdims: bool) -> Array:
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


def norm(x: ArrayLike, ord: float | str | None = None, axis: Axis = None, keepdims: bool = False) -> Array:
    """Vector or matrix norm, with JAX's rules for `ord` and `axis` (ord 2, -2 and 'nuc' of matrices are not supported)."""
    if not isinstance(x, Traced):
        # NumPy's stubs only take tuples as axes and numbers as ord, but it accepts what jnp does.
        # Overflow to inf is the float32 result JAX gives too, so NumPy's warning would only be noise.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return core._as_constant(
                np.linalg.norm(np.asarray(x, np.float32), cast(Any, ord), cast(Any, axis), keepdims))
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
def __getattr__(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)
    numpy_func = getattr(np.linalg, name)
    if not callable(numpy_func) or isinstance(numpy_func, type):
        return numpy_func

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if core._first_traced(*args, *kwargs.values()) is not None:
            raise NotImplementedError(f"jnp.linalg.{name} on a traced value is not supported yet")
        result = numpy_func(*args, **kwargs)
        return core._as_constant(result) if isinstance(result, (np.ndarray, np.generic)) else result

    wrapper.__name__ = name
    return wrapper
