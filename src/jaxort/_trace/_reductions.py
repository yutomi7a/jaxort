"""jnp reductions and cumulative sums."""
from __future__ import annotations

import builtins
from collections.abc import Callable
from typing import Any, cast

import numpy as np

from . import _graph
from ._arithmetic import add, equal
from ._array import Traced, _as_constant
from ._elementwise import isnan, maximum, minimum, sqrt
from ._primitives import _binary, _cast, _normalize_axes, shape
from ._select import where
from ._shaping import array, broadcast_to, concatenate, expand_dims, moveaxis, ravel, reshape
from ._types import Array, ArrayLike, Axis, BOOL, DTypeLike, F32, I32, I64, U32, _ONNX_TYPE, _WIDENED, _canonical_dtype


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
    if op_type in ("ReduceMax", "ReduceMin") and value.dtype.kind == "f":
        result = _propagate_nan(result, value, axis, keepdims)
    return _shift_to_uint32(result) if shifted else _cast(result, result_dtype)


# onnxruntime's ReduceMax / ReduceMin skip nan (max([1, nan, 3]) = 3), but JAX's max is nan if any element is. So do
# jax-js's on WebGPU (reviewed on 2026-12-28, ADR 0002): max([1, nan, 3]) was 3 there, and max([nan, nan, nan]) -inf,
# as if the elements were not there. On WebAssembly jax-js's max is nan already, and the check changes nothing.
# check_edges.py ("max with nan", "min with nan") shows it on WebGPU (test_webgpu_edge_values).
# y * where(any(isnan(x)), nan, 1) is y exactly without a nan (-0 and inf included), and nan with one; its gradient is
# then nan everywhere, as JAX's (which divides by the number of elements equal to the nan maximum, 0).
# The flags are reduced as uint8, not int32: a max along one axis of 1000 x 1000 takes 1.3 ms with the check (0.9 ms
# without it, 2.0-2.3 ms with int32 flags).
def _propagate_nan(result: Traced, value: Traced, axis: Axis, keepdims: bool) -> Traced:
    graph = _graph.current
    flags = graph.op("Cast", [graph.op("IsNaN", [value.name])], to=_ONNX_TYPE[np.dtype("uint8")])  # 1 where x is nan
    axes = graph.const([dim + 1 for dim in _normalize_axes(value, axis)], I64)
    any_nan = graph.op("Cast", [graph.op("ReduceMax", [flags, axes], keepdims=int(keepdims))], to=_ONNX_TYPE[BOOL])
    return result * where(Traced(any_nan, result.shape, BOOL), np.float32(np.nan), np.float32(1.0))


def _reject_out(name: str, out: None) -> None:
    if out is not None:
        raise NotImplementedError(f"The 'out' argument to jnp.{name} is not supported.")  # JAX's message


# The value that leaves a reduction unchanged, given to the elements a `where` mask leaves out.
def _identity(op_type: str, dtype: np.dtype) -> float | int | bool:
    if op_type == "ReduceSum":
        return 0
    if dtype == BOOL:
        return op_type == "ReduceMin"  # max over nothing is False, min over nothing is True
    if dtype.kind == "f":
        return -np.inf if op_type == "ReduceMax" else np.inf
    limits = np.iinfo(dtype)
    return int(limits.min) if op_type == "ReduceMax" else int(limits.max)


# sum / max / min with JAX's dtype, initial and where. As in JAX, the input is cast to `dtype` first, the elements
# outside `where` count as the identity, and `initial` is combined with the result: x_1 + ... + x_n + initial,
# max(x_1, ..., x_n, initial).
def _masked_reduce(op_type: str, numpy_func: Callable[..., Any], x: ArrayLike, axis: Axis, dtype: DTypeLike | None,
                   keepdims: bool, initial: ArrayLike | None, where_mask: ArrayLike | None) -> Array:
    if not builtins.any(isinstance(value, Traced) for value in (x, initial, where_mask)):
        options: dict[str, Any] = {"dtype": dtype} if dtype is not None else {}
        options.update({"initial": initial} if initial is not None else {})
        options.update({"where": where_mask} if where_mask is not None else {})
        return _as_constant(numpy_func(x, axis=axis, keepdims=keepdims, **options))
    if where_mask is not None and initial is None and op_type != "ReduceSum":
        name = "max" if op_type == "ReduceMax" else "min"  # JAX's message
        raise ValueError(f"reduction operation {name} does not have an identity, so to use a where mask one has "
                         "to specify 'initial'")
    value = array(x) if not isinstance(x, Traced) else x
    if dtype is not None:
        value = value.astype(_canonical_dtype(dtype))
    if where_mask is not None:
        value = where(where_mask, value, _identity(op_type, np.dtype(value.dtype)))
    result = _reduce(op_type, value, axis, keepdims) if isinstance(value, Traced) else \
        _as_constant(numpy_func(value, axis=axis, keepdims=keepdims))
    if initial is not None:
        combine = {"ReduceSum": add, "ReduceMax": maximum, "ReduceMin": minimum}[op_type]
        result = combine(result, initial)
        result = result.astype(value.dtype)  # initial does not change the dtype, as in JAX
    return result


def min(a: ArrayLike, axis: Axis = None, out: None = None, keepdims: bool = False, initial: ArrayLike | None = None,
        where: ArrayLike | None = None) -> Array:
    _reject_out("min", out)
    return _masked_reduce("ReduceMin", np.min, a, axis, None, keepdims, initial, where)


# The element count comes from the static shape, so it is a constant in the graph; with `where` it is the number of
# selected elements.
def mean(a: ArrayLike, axis: Axis = None, dtype: DTypeLike | None = None, out: None = None, keepdims: bool = False, *,
         where: ArrayLike | None = None) -> Array:
    _reject_out("mean", out)
    if not isinstance(a, Traced) and not isinstance(where, Traced):
        options: dict[str, Any] = {"dtype": dtype} if dtype is not None else {}
        options.update({"where": where} if where is not None else {})
        return _as_constant(np.mean(a, axis=axis, keepdims=keepdims, **options))
    result_dtype = F32 if dtype is None else _canonical_dtype(dtype)
    if result_dtype.kind != "f":
        raise NotImplementedError("jnp.mean on traced values only supports a floating-point dtype")
    value = _cast(a, F32) if isinstance(a, Traced) else array(a).astype(F32)
    if where is None:  # then `a` is the traced value
        count: Array | int = int(np.prod([value.shape[dim] for dim in _normalize_axes(cast(Traced, value), axis)]))
    else:  # n = the number of selected elements along the reduced axes
        count = sum(broadcast_to(where, shape(value)), axis=axis, dtype=F32, keepdims=keepdims)
    return sum(value, axis=axis, keepdims=keepdims, where=where) / count  # mean = (1 / n) sum x_i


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
    # onnxruntime's float32 CumSum is a running float32 sum, whose error grows with the count (6.9e-4 of the value
    # after 100,000 values of 0.1): add in float64, as `sum` does, and round once.
    x = _cast(x, np.dtype("float64") if x.dtype == F32 else _WIDENED.get(x.dtype, x.dtype))
    # y_j = sum_{i <= j} x_i along `axis`
    return _cast(Traced(_graph.current.op("CumSum", [x.name, _graph.current.const(dim + 1, I64)]), x.shape, x.dtype), result_dtype)


# promote_integers changes nothing here: the only integer types are 32 bits wide, which JAX keeps.
def sum(a: ArrayLike, axis: Axis = None, dtype: DTypeLike | None = None, out: None = None, keepdims: bool = False,
        initial: ArrayLike | None = None, where: ArrayLike | None = None, promote_integers: bool = True) -> Array:
    _reject_out("sum", out)
    return _masked_reduce("ReduceSum", np.sum, a, axis, dtype, keepdims, initial, where)


def max(a: ArrayLike, axis: Axis = None, out: None = None, keepdims: bool = False, initial: ArrayLike | None = None,
        where: ArrayLike | None = None) -> Array:
    _reject_out("max", out)
    return _masked_reduce("ReduceMax", np.max, a, axis, None, keepdims, initial, where)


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
    result = _cast(Traced(output, shape, I64), I32)
    # As in JAX, a nan is the extremum: the index of the first nan. onnxruntime skips nan, and so does jax-js on WebGPU
    # (arbitrary indices); on WebAssembly jax-js gave the length of the axis, an index out of range (argmax([1, nan, 3])
    # was 3). Reviewed and kept on 2026-12-28 (ADR 0002); "argmax with nan" in check_edges.py shows it.
    if value.dtype.kind == "f":
        nans = _cast(cast(Traced, isnan(value)), I32)  # isnan of a traced value is traced
        first_nan = _arg_reduce("ArgMax", numpy_func, nans, dim, keepdims)
        result = cast(Traced, where(_reduce("ReduceMax", nans, dim, keepdims) > 0, first_nan, result))
    return result


# `out` exists for signature compatibility and is ignored.
def prod(a: ArrayLike, axis: Axis = None, dtype: DTypeLike | None = None, out: None = None, keepdims: bool = False) -> Array:
    if not isinstance(a, Traced):
        return _as_constant(np.prod(a, axis=axis, dtype=dtype, keepdims=keepdims))
    if dtype is not None:
        a = a.astype(dtype)
    result = _reduce("ReduceProd", a, axis, keepdims)  # prod_i a_i over the reduced axes
    return result if dtype is None else result.astype(dtype)


amax, amin = max, min  # aliases, as in JAX


def ptp(a: ArrayLike, axis: Axis = None, out: None = None, keepdims: bool = False) -> Array:
    """Range of the values, max - min."""
    if not isinstance(a, Traced):
        return _as_constant(np.ptp(a, axis=axis, keepdims=keepdims))
    return max(a, axis, keepdims=keepdims) - min(a, axis, keepdims=keepdims)


def count_nonzero(a: ArrayLike, axis: Axis = None, keepdims: bool = False) -> Array:
    if not isinstance(a, Traced):
        return _as_constant(np.count_nonzero(a, axis=axis, keepdims=keepdims).astype(np.int32))
    return sum(a != 0, axis, keepdims=keepdims)  # the number of True values, an int32


# Cumulative product. ONNX has no CumProd, so the products are formed in log2(n) rounds: in round k each element is
# multiplied by the one 2^k places before it (Hillis and Steele). Zeros, signs and gradients need no special case, but the
# order of the multiplications differs from the sequential one: if a partial product overflows to inf and a zero comes
# before it, the result is nan where JAX (which stays at 0 after the zero) gives 0.
def _cumulative_product(x: Traced, dim: int) -> Traced:
    from ._indexing import pad  # _indexing imports this module
    size = x.shape[dim]
    shift = 1
    while shift < size:
        kept = x[(slice(None),) * dim + (slice(0, size - shift),)]
        padding = [(0, 0)] * x.ndim
        padding[dim] = (shift, 0)
        x = x * pad(kept, padding, constant_values=1)  # y_i = x_i x_{i - shift}, and x_i alone for i < shift
        shift *= 2
    return x


def cumprod(a: ArrayLike, axis: int | None = None, dtype: DTypeLike | None = None, out: None = None) -> Array:
    if not isinstance(a, Traced):
        return _as_constant(np.cumprod(a, axis=axis, dtype=dtype))
    if dtype is not None:
        a = a.astype(dtype)
    if axis is None:
        a = cast(Traced, reshape(a, (-1,)))
        axis = 0
    return _cumulative_product(_cast(a, I32) if a.dtype == BOOL else a, axis % a.ndim)  # bool -> int32 as in JAX


def _nan_filled(a: Traced, fill: float) -> Traced:
    return a if a.dtype.kind != "f" else cast(Traced, where(isnan(a), fill, a))  # integers and booleans have no nan


def nancumsum(a: ArrayLike, axis: int | None = None, dtype: DTypeLike | None = None, out: None = None) -> Array:
    if not isinstance(a, Traced):
        return _as_constant(np.nancumsum(a, axis=axis, dtype=dtype))
    return cumsum(_nan_filled(a, 0.0), axis) if dtype is None else cumsum(_nan_filled(a, 0.0), axis).astype(dtype)


def nancumprod(a: ArrayLike, axis: int | None = None, dtype: DTypeLike | None = None, out: None = None) -> Array:
    if not isinstance(a, Traced):
        return _as_constant(np.nancumprod(a, axis=axis, dtype=dtype))
    return cumprod(_nan_filled(a, 1.0), axis, dtype)


# The array API forms: the axis is required for arrays with more than one axis, and the sum may start from zero.
def _cumulative(function: Callable[..., Array], identity: int, x: ArrayLike, axis: int | None, dtype: DTypeLike | None,
                include_initial: bool) -> Array:
    x = array(x)
    if axis is None:
        if x.ndim != 1:
            raise ValueError(f"axis must be specified for arrays with {x.ndim} dimensions")
        axis = 0
    result = function(x, axis=axis, dtype=dtype)
    if not include_initial:
        return result
    initial_shape = tuple(1 if index == axis % x.ndim else size for index, size in enumerate(x.shape))
    return concatenate([np.full(initial_shape, identity, dtype=result.dtype), result], axis=axis)


def cumulative_sum(x: ArrayLike, /, *, axis: int | None = None, dtype: DTypeLike | None = None, include_initial: bool = False) -> Array:
    return _cumulative(lambda value, axis, dtype: cumsum(value, axis) if dtype is None else cumsum(value, axis).astype(dtype), 0, x, axis, dtype, include_initial)


def cumulative_prod(x: ArrayLike, /, *, axis: int | None = None, dtype: DTypeLike | None = None, include_initial: bool = False) -> Array:
    return _cumulative(cumprod, 1, x, axis, dtype, include_initial)


def nansum(a: ArrayLike, axis: Axis = None, dtype: DTypeLike | None = None, out: None = None, keepdims: bool = False) -> Array:
    if not isinstance(a, Traced):
        return _as_constant(np.nansum(a, axis=axis, dtype=dtype, keepdims=keepdims))
    return sum(_nan_filled(a, 0.0), axis, keepdims=keepdims) if dtype is None else sum(_nan_filled(a, 0.0), axis, keepdims=keepdims).astype(dtype)


def nanprod(a: ArrayLike, axis: Axis = None, dtype: DTypeLike | None = None, out: None = None, keepdims: bool = False) -> Array:
    if not isinstance(a, Traced):
        return _as_constant(np.nanprod(a, axis=axis, dtype=dtype, keepdims=keepdims))
    return prod(_nan_filled(a, 1.0), axis, dtype, keepdims=keepdims)


def nanmean(a: ArrayLike, axis: Axis = None, dtype: DTypeLike | None = None, out: None = None, keepdims: bool = False) -> Array:
    """Mean of the values that are not nan; nan for a slice of nans."""
    if not isinstance(a, Traced):
        return _as_constant(np.nanmean(a, axis=axis, dtype=dtype, keepdims=keepdims))
    if a.dtype.kind != "f":
        return mean(a, axis, keepdims=keepdims)
    count = sum(~isnan(a), axis, keepdims=keepdims)  # n = number of values that are not nan
    return nansum(a, axis, keepdims=keepdims) / count


def nanvar(a: ArrayLike, axis: Axis = None, dtype: DTypeLike | None = None, out: None = None, ddof: int = 0, keepdims: bool = False) -> Array:
    if not isinstance(a, Traced):
        return _as_constant(np.nanvar(a, axis=axis, dtype=dtype, ddof=ddof, keepdims=keepdims))
    if a.dtype.kind != "f":
        return var(a, axis, keepdims, ddof)
    deviation = cast(Traced, where(isnan(a), 0.0, a - nanmean(a, axis, keepdims=True)))  # nan entries add nothing
    count = sum(~isnan(a), axis, keepdims=keepdims)
    return sum(deviation * deviation, axis, keepdims=keepdims) / maximum(count - ddof, 0)  # sum d_i^2 / (n - ddof)


def nanstd(a: ArrayLike, axis: Axis = None, dtype: DTypeLike | None = None, out: None = None, ddof: int = 0, keepdims: bool = False) -> Array:
    return sqrt(nanvar(a, axis, dtype, out, ddof, keepdims))


def _nan_extremum(numpy_func: Callable[..., Any], reducer: Callable[..., Array], fill: float, a: ArrayLike, axis: Axis, keepdims: bool) -> Array:
    if not isinstance(a, Traced):
        return _as_constant(numpy_func(a, axis=axis, keepdims=keepdims))
    if a.dtype.kind != "f":
        return reducer(a, axis, keepdims=keepdims)
    nans = isnan(a)
    # nans are replaced by -inf (for max) so they never win; a slice of only nans stays nan
    return where(all(nans, axis, keepdims), np.nan, reducer(where(nans, fill, a), axis, keepdims=keepdims))


def nanmax(a: ArrayLike, axis: Axis = None, out: None = None, keepdims: bool = False) -> Array:
    return _nan_extremum(np.nanmax, max, -np.inf, a, axis, keepdims)


def nanmin(a: ArrayLike, axis: Axis = None, out: None = None, keepdims: bool = False) -> Array:
    return _nan_extremum(np.nanmin, min, np.inf, a, axis, keepdims)


def _nan_arg_extremum(numpy_func: Callable[..., Any], reducer: Callable[..., Array], fill: float, a: ArrayLike, axis: int | None,
                      keepdims: bool) -> Array:
    if not isinstance(a, Traced):
        values = np.asarray(a)
        if values.dtype.kind != "f":
            return _as_constant(numpy_func(values, axis=axis, keepdims=keepdims))
        nans = np.isnan(values)  # NumPy raises for a slice of only nans; JAX gives -1
        result = numpy_func(np.where(nans, fill, values), axis=axis, keepdims=keepdims)
        return _as_constant(np.where(np.all(nans, axis=axis, keepdims=keepdims), -1, result))
    if a.dtype.kind != "f":
        return reducer(a, axis, keepdims)
    nans = isnan(a)
    # as JAX: -1 for a slice of only nans
    return where(all(nans, axis, keepdims), -1, reducer(where(nans, fill, a), axis, keepdims))


def nanargmax(a: ArrayLike, axis: int | None = None, out: None = None, keepdims: bool = False) -> Array:
    return _nan_arg_extremum(np.argmax, argmax, -np.inf, a, axis, keepdims)


def nanargmin(a: ArrayLike, axis: int | None = None, out: None = None, keepdims: bool = False) -> Array:
    return _nan_arg_extremum(np.argmin, argmin, np.inf, a, axis, keepdims)


def average(a: ArrayLike, axis: Axis = None, weights: ArrayLike | None = None, returned: bool = False, keepdims: bool = False) -> Array | tuple[Array, Array]:
    """Weighted mean. `weights` has the shape of `a`, or is a vector as long as `a` along `axis`."""
    if not isinstance(a, Traced) and not isinstance(weights, Traced):
        result = np.average(a, axis=axis, weights=weights, returned=returned, keepdims=keepdims)
        return cast("tuple[Array, Array]", tuple(_as_constant(part) for part in result)) if returned else _as_constant(result)
    a = array(a)
    if weights is None:
        average_value = mean(a, axis, keepdims=keepdims)
        if not returned:
            return average_value
        count = int(np.prod([a.shape[dim] for dim in _normalize_axes(a, axis)])) if isinstance(a, Traced) else a.size
        return average_value, broadcast_to(np.float32(count), np.shape(average_value) if not isinstance(average_value, Traced) else average_value.shape)
    weights = array(weights).astype(F32)
    if weights.shape != a.shape:
        if axis is None:
            raise ValueError("Axis must be specified when shapes of a and weights differ.")
        if not isinstance(axis, (int, np.integer)):
            raise ValueError("Tuple axis is not supported when shapes of a and weights differ.")
        if weights.ndim != 1:
            raise ValueError("1D weights expected when shapes of a and weights differ.")
        if weights.shape[0] != a.shape[int(axis)]:
            raise ValueError("Length of weights not compatible with specified axis.")
        weights = moveaxis(broadcast_to(weights, (a.ndim - 1) * (1,) + weights.shape), -1, int(axis))
    weights_sum = sum(weights, axis, keepdims=keepdims)
    average_value = sum(a * weights, axis, keepdims=keepdims) / weights_sum  # sum(w a) / sum(w)
    shape = average_value.shape if isinstance(average_value, Traced) else np.shape(average_value)
    return (average_value, broadcast_to(weights_sum, shape)) if returned else average_value
