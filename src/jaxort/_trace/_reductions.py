"""jnp reductions and cumulative sums."""
from __future__ import annotations

import builtins
from collections.abc import Callable
from typing import Any, cast

import numpy as np

from . import _graph
from ._arithmetic import equal
from ._array import Traced, _as_constant
from ._elementwise import sqrt
from ._primitives import _binary, _cast, _normalize_axes
from ._select import where
from ._shaping import expand_dims, ravel, reshape
from ._types import Array, ArrayLike, Axis, BOOL, DTypeLike, F32, I32, I64, U32, _WIDENED


# For max / min / argmax / argmin, uint32 is shifted into the int32 range instead (which keeps the order),
# because int64 ReduceMax is wrong in some onnxruntime builds.
def _shift_to_int32(value: Traced) -> Traced:
    # u -> u - 2^31: an order-preserving bijection [0, 2^32) -> [-2^31, 2^31)
    return _cast(_binary("Sub", value, 2 ** 31, force=I64), I32)


def _shift_to_uint32(value: Traced) -> Traced:
    return _cast(_binary("Add", value, 2 ** 31, force=I64), U32)  # inverse: i -> i + 2^31


# Shared by sum / max / min / prod / logsumexp. As in JAX, sums and products of booleans are int32,
# while max and min stay boolean.
def _reduce(op_type: str, value: Traced, axis: Axis, keepdims: bool) -> Traced:
    axes = _normalize_axes(value, axis)  # the set A of logical axes to reduce
    result_dtype = I32 if value.dtype == BOOL and op_type not in ("ReduceMax", "ReduceMin") else value.dtype
    if not axes:  # A empty: nothing to reduce (identity)
        return _cast(value, result_dtype)
    shifted = value.dtype == U32 and op_type in ("ReduceMax", "ReduceMin")
    # onnxruntime's int32 ReduceSum saturates on overflow, but JAX wraps around: sum in int64 and cast back.
    # Its float32 ReduceSum adds almost sequentially, so the error grows with the element count: sum in float64.
    wide = {I32: I64, F32: np.dtype("float64")}.get(value.dtype) if op_type == "ReduceSum" else None
    wide = wide or _WIDENED.get(value.dtype, value.dtype)
    # max(u - c) = max(u) - c, so reduce the shifted values and shift back
    value = _shift_to_int32(value) if shifted else _cast(value, wide)
    # e.g. ReduceSum: y = sum_{i_a, a in A} x[i]; ONNX axis = logical axis + 1 (after B)
    output = _graph.current.op(op_type, [value.name, _graph.current.const([dim + 1 for dim in axes], I64)], keepdims=int(keepdims))
    # keepdims: reduced axes become size 1, otherwise they are dropped
    shape = tuple((1 if dim_index in axes else size) for dim_index, size in enumerate(value.shape) if keepdims or dim_index not in axes)
    result = Traced(output, shape, value.dtype)
    return _shift_to_uint32(result) if shifted else _cast(result, result_dtype)


def min(x: ArrayLike, axis: Axis = None, keepdims: bool = False, **kwargs: Any) -> Array:
    return x.min(axis, keepdims) if isinstance(x, Traced) else _as_constant(np.min(x, axis=axis, keepdims=keepdims, **kwargs))


# The element count comes from the static shape, so it is a constant in the graph.
def mean(x: ArrayLike, axis: Axis = None, keepdims: bool = False, **kwargs: Any) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.mean(x, axis=axis, keepdims=keepdims, **kwargs))
    count = int(np.prod([x.shape[dim] for dim in _normalize_axes(x, axis)]))
    return _cast(x, F32).sum(axis, keepdims) / count  # mean = (1 / N) sum x_i, N = product of the reduced sizes


# Mean of squared deviations; ddof lowers the divisor (sample variance for ddof=1).
def var(x: ArrayLike, axis: Axis = None, keepdims: bool = False, ddof: int = 0) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.var(x, axis=axis, keepdims=keepdims, ddof=ddof))
    count = int(np.prod([x.shape[dim] for dim in _normalize_axes(x, axis)]))
    deviation = x - mean(x, axis, keepdims=True)  # d_i = x_i - mean(x), two-pass (avoids E[x^2] - E[x]^2 cancellation)
    return (deviation * deviation).sum(axis, keepdims) / (count - ddof)  # var = sum d_i^2 / (N - ddof)


def std(x: ArrayLike, axis: Axis = None, keepdims: bool = False, ddof: int = 0) -> Array:
    return sqrt(var(x, axis, keepdims, ddof))  # std = sqrt(var)


def bincount(x: ArrayLike, weights: ArrayLike | None = None, minlength: int = 0, *, length: int | None = None) -> Array:
    """Count (or sum `weights` of) each non-negative int. Traced input needs a static `length`, as in JAX under jit.
    Values outside [0, length) are dropped, as in JAX."""
    if not isinstance(x, Traced) and not isinstance(weights, Traced):
        counts = np.bincount(np.asarray(x).ravel(), None if weights is None else np.asarray(weights).ravel(), minlength)
        if length is not None:
            counts = np.pad(counts, (0, builtins.max(0, length - counts.size)))[:length]
        return _as_constant(counts if weights is not None else counts.astype(np.int32))
    if length is None:
        raise NotImplementedError("jnp.bincount on a traced value needs length=")
    x = ravel(x)
    # one-hot: H[i, k] = [x_i = k], shape (n, length); x_i outside [0, length) hits nothing
    hits = equal(expand_dims(x, -1), np.arange(length, dtype=np.int32))
    if weights is None:
        return sum(_cast(cast(Traced, hits), I32), axis=0)  # count_k = sum_i [x_i = k]
    return sum(where(hits, expand_dims(ravel(weights), -1), 0.0), axis=0)  # count_k = sum_i w_i [x_i = k]


# With axis=None the input is flattened first, as in NumPy.
def cumsum(x: ArrayLike, axis: int | None = None) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.cumsum(x, axis=axis))
    if axis is None:
        x, axis = cast(Traced, reshape(x, (-1,))), 0
    dim = axis % x.ndim
    result_dtype = I32 if x.dtype == BOOL else x.dtype
    x = _cast(x, _WIDENED.get(x.dtype, x.dtype))
    # y_j = sum_{i <= j} x_i along `axis`
    return _cast(Traced(_graph.current.op("CumSum", [x.name, _graph.current.const(dim + 1, I64)]), x.shape, x.dtype), result_dtype)


def sum(x: ArrayLike, axis: Axis = None, keepdims: bool = False, **kwargs: Any) -> Array:
    return x.sum(axis, keepdims) if isinstance(x, Traced) else _as_constant(np.sum(x, axis=axis, keepdims=keepdims, **kwargs))


def max(x: ArrayLike, axis: Axis = None, keepdims: bool = False, **kwargs: Any) -> Array:
    return x.max(axis, keepdims) if isinstance(x, Traced) else _as_constant(np.max(x, axis=axis, keepdims=keepdims, **kwargs))


# all / any: reduce the truth values as int32 with min / max, then compare with zero.
def all(x: ArrayLike, axis: Axis = None, keepdims: bool = False) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.all(x, axis=axis, keepdims=keepdims))
    return _reduce("ReduceMin", _cast(_cast(x, BOOL), I32), axis, keepdims) > 0  # all = min_i [x_i != 0] = 1


def any(x: ArrayLike, axis: Axis = None, keepdims: bool = False) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.any(x, axis=axis, keepdims=keepdims))
    return _reduce("ReduceMax", _cast(_cast(x, BOOL), I32), axis, keepdims) > 0  # any = max_i [x_i != 0] = 1


def argmin(x: ArrayLike, axis: int | None = None, keepdims: bool = False) -> Array:
    return _arg_reduce("ArgMin", np.argmin, x, axis, keepdims)  # argmin_i x_i, first index on ties


def argmax(x: ArrayLike, axis: int | None = None, keepdims: bool = False) -> Array:
    return _arg_reduce("ArgMax", np.argmax, x, axis, keepdims)  # argmax_i x_i, first index on ties


# ONNX returns int64 indices; cast them to int32 like JAX with x64 disabled.
def _arg_reduce(op_type: str, numpy_func: Callable[..., Any], value: ArrayLike, axis: int | None, keepdims: bool) -> Array:
    if not isinstance(value, Traced):
        return _as_constant(numpy_func(value, axis=axis, keepdims=keepdims))
    if axis is None:
        value = cast(Traced, reshape(value, (-1,)))
        axis = 0
    dim = axis % value.ndim
    # argmax is unchanged by an order-preserving map
    value = _shift_to_int32(value) if value.dtype == U32 else _cast(value, _WIDENED.get(value.dtype, value.dtype))
    # index along logical axis `dim` (ONNX axis dim + 1, after B)
    output = _graph.current.op(op_type, [value.name], axis=dim + 1, keepdims=int(keepdims))
    shape = tuple((1 if dim_index == dim else size) for dim_index, size in enumerate(value.shape) if keepdims or dim_index != dim)
    return _cast(Traced(output, shape, I64), I32)


# `out` exists for signature compatibility and is ignored.
def prod(a: ArrayLike, axis: Axis = None, dtype: DTypeLike | None = None, out: None = None, keepdims: bool = False) -> Array:
    if not isinstance(a, Traced):
        return _as_constant(np.prod(a, axis=axis, dtype=dtype, keepdims=keepdims))
    if dtype is not None:
        a = a.astype(dtype)
    result = _reduce("ReduceProd", a, axis, keepdims)  # prod_i a_i over the reduced axes
    return result if dtype is None else result.astype(dtype)
