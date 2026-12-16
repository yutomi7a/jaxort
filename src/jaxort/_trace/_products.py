"""jnp matrix and vector products."""
from __future__ import annotations

from typing import cast

import numpy as np

from . import _graph
from ._array import Traced, _as_constant
from ._primitives import _add_leading_axes, _cast, _first_traced, _promote, ndim, shape
from ._reductions import sum
from ._shaping import expand_dims, reshape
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
