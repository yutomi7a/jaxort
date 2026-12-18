"""jnp matrix and vector products."""
from __future__ import annotations

from typing import cast

import numpy as np

from . import _graph
from ._array import Traced, _as_constant
from ._primitives import _add_leading_axes, _cast, _first_traced, _promote, ndim, shape
from ._reductions import mean, sum
from ._shaping import concatenate, expand_dims, permute_dims, reshape, squeeze
from ._types import Array, ArrayLike, ConstantLike, F32


def dot(a: ArrayLike, b: ArrayLike) -> Array:
    """Vector/matrix product (1-D and 2-D only). Written with multiply and sum, so it is differentiable as is."""
    if _first_traced(a, b) is None:
        return _as_constant(np.dot(a, b))
    dtype = _promote(a, b)
    return _cast(cast(Traced, _dot(a, b)), dtype)  # result in the promoted dtype of a and b


def _dot(a: ArrayLike, b: ArrayLike) -> Array:
    a, b = cast("Array", a), cast("Array", b)  # at least one is traced, and it handles the other operand
    a_ndim, b_ndim = ndim(a), ndim(b)
    if a_ndim == 0 or b_ndim == 0:  # scalar operand: dot is plain scaling
        return a * b
    if a_ndim == 1 and b_ndim == 1:
        return sum(a * b)  # 1-D . 1-D: sum_i a_i b_i
    if a_ndim == 2 and b_ndim == 1:
        return sum(a * expand_dims(b, 0), axis=1)  # 2-D . 1-D: (A b)_i = sum_j A_ij b_j, via (m, n) * (1, n)
    if a_ndim == 1 and b_ndim == 2:
        return sum(expand_dims(a, 1) * b, axis=0)  # 1-D . 2-D: (a B)_j = sum_i a_i B_ij, via (m, 1) * (m, n)
    if a_ndim == 2 and b_ndim == 2:
        # 2-D . 2-D: (A B)_ik = sum_j A_ij B_jk, via (m, n, 1) * (1, n, p)
        return sum(expand_dims(a, 2) * expand_dims(b, 0), axis=1)
    raise NotImplementedError("jnp.dot on traced values only supports 1-D and 2-D arrays")


def matmul(a: ArrayLike, b: ArrayLike) -> Array:
    if _first_traced(a, b) is None:
        return _as_constant(np.matmul(cast("ConstantLike", a), cast("ConstantLike", b)))
    return dot(a, b)


def _batched_matmul(a: ArrayLike, b: ArrayLike) -> Array:
    """a @ b in float32 for operands with at least two axes (the leading axes broadcast), as one ONNX MatMul.

    dot / matmul multiply and sum, which holds every product a[i, j] * b[j, k] in memory; this does not.
    Used by the linear algebra functions (differentiable through the MatMul rule in _ad).
    """
    if _first_traced(a, b) is None:
        return _as_constant(np.matmul(np.asarray(cast("ConstantLike", a), np.float32), np.asarray(cast("ConstantLike", b), np.float32)))
    a_shape, b_shape = shape(a), shape(b)
    # (..., m, n) @ (..., n, p) -> (..., m, p)
    output_shape = np.broadcast_shapes(a_shape[:-2], b_shape[:-2]) + (a_shape[-2], b_shape[-1])

    # Traced operands are padded to the output rank so that ONNX broadcasting lines up behind the batch axis.
    def as_input(operand: ArrayLike) -> str:
        if isinstance(operand, Traced):
            return _add_leading_axes(_cast(operand, F32), len(output_shape)).name
        return _graph.current.const(np.asarray(operand), F32)

    # C_ik = sum_j A_ij B_jk for every leading index
    return Traced(_graph.current.op("MatMul", [as_input(a), as_input(b)]), output_shape, F32)


# Dot product of the flattened inputs.
def vdot(a: ArrayLike, b: ArrayLike) -> Array:
    # sum_i a_i b_i over the flattened inputs (real only, no conjugation)
    return dot(reshape(a, (-1,)), reshape(b, (-1,)))


# Column of `a` times row of `b`, by broadcasting.
def outer(a: ArrayLike, b: ArrayLike) -> Array:
    if _first_traced(a, b) is None:
        return _as_constant(np.outer(a, b))
    # (a b^T)_ij = a_i b_j, via (m, 1) * (1, n)
    return expand_dims(reshape(a, (-1,)), 1) * expand_dims(reshape(b, (-1,)), 0)


def _variables_in_rows(values: ArrayLike, rowvar: bool) -> Array:
    """float32 array of shape (variables, observations) from a scalar, a vector (one variable) or a matrix."""
    values = _cast(values, F32) if isinstance(values, Traced) else _as_constant(np.asarray(values, np.float32))
    if ndim(values) > 2:
        raise ValueError("m has more than 2 dimensions")
    if ndim(values) < 2:
        return reshape(values, (1, -1))  # one variable
    return permute_dims(values) if not rowvar and shape(values)[0] != 1 else values


def _cov_weights(weights: ArrayLike, name: str, num_observations: int) -> Array:
    if ndim(weights) > 1:
        raise ValueError(f"{name} must be 1-dimensional")
    if shape(weights)[0:1] != (num_observations,):
        raise ValueError(f"incompatible numbers of samples and {name}")
    return _cast(weights, F32) if isinstance(weights, Traced) else _as_constant(np.asarray(weights, np.float32))


def cov(m: ArrayLike, y: ArrayLike | None = None, rowvar: bool = True, bias: bool = False, ddof: int | None = None,
        fweights: ArrayLike | None = None, aweights: ArrayLike | None = None) -> Array:
    """Covariance matrix of the variables in the rows of `m` (the columns with rowvar=False), as in JAX.

    The mean is subtracted first and the products are one MatMul, so it is accurate for data with a large offset."""
    if _first_traced(m, y, fweights, aweights) is None:
        return _as_constant(np.cov(cast("ConstantLike", m), None if y is None else cast("ConstantLike", y), rowvar, bias, ddof,
                                   None if fweights is None else np.asarray(fweights), None if aweights is None else np.asarray(aweights)))
    data = _variables_in_rows(m, rowvar)
    if y is not None:
        data = concatenate([data, _variables_in_rows(y, rowvar)], axis=0)  # (variables of m + variables of y, observations)
    num_observations = shape(data)[1]
    ddof = (0 if bias else 1) if ddof is None else ddof
    weights = None
    if fweights is not None:
        weights = _cov_weights(fweights, "fweights", num_observations)
    if aweights is not None:
        analytic = _cov_weights(aweights, "aweights", num_observations)
        weights = analytic if weights is None else weights * analytic
    if weights is None:
        average, divisor = mean(data, axis=1), num_observations - ddof  # divisor = N - ddof
    else:
        weight_sum = sum(weights)
        average = sum(data * weights, axis=1) / weight_sum  # weighted mean of each variable
        if ddof == 0:
            divisor = weight_sum
        elif aweights is None:
            divisor = weight_sum - ddof
        else:  # as NumPy: sum(w) - ddof * sum(w * aweights) / sum(w)
            divisor = weight_sum - ddof * sum(weights * analytic) / weight_sum
    centered = data - expand_dims(average, 1)  # X: (variables, observations)
    weighted = centered if weights is None else centered * weights
    # C = X (w X)^T / divisor; a single variable gives a scalar (squeeze), as in JAX
    return squeeze(_batched_matmul(centered, permute_dims(weighted)) / divisor)
