"""jnp array construction and shape manipulation."""
from __future__ import annotations

import builtins
from collections.abc import Iterable, Sequence
from typing import Any, cast

import numpy as np

from . import _graph
from ._array import ConstArray, Traced, _as_constant
from ._primitives import (
    _add_leading_axes,
    _batch_const,
    _cast,
    _contains_traced,
    _dtype_of,
    _first_traced,
    _normalize_axes,
    _reshape_empty,
    ndim,
)
from ._types import (
    Array,
    ArrayLike,
    Axis,
    ConstantLike,
    DTypeLike,
    F32,
    I64,
    ShapeLike,
    _DTYPE_RANK,
    _canonical_dtype,
    _int_list,
)


# jnp.array: traced values pass through, nested lists holding traced values are stacked,
# and everything else becomes a constant.
def array(x: ArrayLike | Sequence[Any], dtype: DTypeLike | None = None, copy: bool | None = None) -> Array:
    if isinstance(x, Traced):
        return x.astype(dtype) if dtype is not None else x
    if isinstance(x, type):
        x = list(cast("Iterable[Any]", x))
    if isinstance(x, (list, tuple)) and _contains_traced(x):
        # nested list [x_0, ..., x_{n-1}] -> array of shape (n, *shape(x_i))
        return stack([array(element) for element in x])
    constant = _as_constant(cast("ConstantLike", x))
    return _as_constant(constant.astype(dtype)) if dtype is not None else constant


asarray = array


# ones / zeros and their *_like forms are always constants, even inside a trace.
def ones(shape: ShapeLike, dtype: DTypeLike = F32) -> ConstArray:
    return _as_constant(np.ones(shape, dtype))  # 1 everywhere


def zeros(shape: ShapeLike, dtype: DTypeLike = F32) -> ConstArray:
    return _as_constant(np.zeros(shape, dtype))  # 0 everywhere


def zeros_like(x: ArrayLike, dtype: DTypeLike | None = None) -> ConstArray:
    if isinstance(x, Traced):
        return _as_constant(np.zeros(x.shape, dtype or x.dtype))  # 0 with the logical shape of x
    return _as_constant(np.zeros_like(x, dtype=dtype))


def ones_like(x: ArrayLike, dtype: DTypeLike | None = None) -> ConstArray:
    if isinstance(x, Traced):
        return _as_constant(np.ones(x.shape, dtype or x.dtype))  # 1 with the logical shape of x
    return _as_constant(np.ones_like(x, dtype=dtype))


broadcast_shapes = np.broadcast_shapes


# Prepend axes up to the target rank, then Expand (the leading 1 keeps the batch axis as is).
def broadcast_to(x: ArrayLike, shape: Sequence[int]) -> Array:
    shape = tuple(int(size) for size in shape)
    if not isinstance(x, Traced):
        return _as_constant(np.broadcast_to(x, shape))
    if 0 in shape:
        # No value of x is in the result, so build it without Expand: onnxruntime's optimizer drops an Expand
        # that takes a size from 1 to 0, which leaves the 1.
        np.broadcast_to(np.empty(x.shape, np.int8), shape)  # raise as NumPy does on incompatible shapes
        return _batch_const(np.zeros(shape, x.dtype), x)
    padded = _add_leading_axes(x, len(shape))  # (B, *s) -> (B, 1, ..., 1, *s) of rank 1 + len(shape)
    # size-1 axes repeat to the target size; 1 for B keeps B
    output = _graph.current.op("Expand", [padded.name, _graph.current.const([1] + list(shape), I64)])
    return Traced(output, shape, x.dtype)


def broadcast_arrays(*xs: ArrayLike) -> list[Array]:
    # common right-aligned broadcast shape
    shape = np.broadcast_shapes(*[np.shape(item) if not isinstance(item, Traced) else item.shape for item in xs])
    return [broadcast_to(item, shape) for item in xs]


def reshape(x: ArrayLike, shape: ShapeLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.reshape(x, shape))
    # Let NumPy resolve -1 and validate the new shape; the 0 in the Reshape target keeps B.
    shape = list(np.empty(x.shape, dtype=np.int8).reshape(shape).shape)  # -1 = size / product of the other sizes
    # (B, *s) -> (B, *shape), row-major order kept, prod(s) = prod(shape)
    if 0 in shape:
        output = _reshape_empty(x.name, _graph.current.op("Shape", [x.name], start=0, end=1), shape)
    else:
        output = _graph.current.op("Reshape", [x.name, _graph.current.const([0] + shape, I64)])
    return Traced(output, shape, x.dtype)


# The Transpose permutation keeps axis 0 (batch) in place and shifts the logical axes by one.
def permute_dims(x: ArrayLike, axes: Sequence[int] | None = None) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.transpose(x, axes))
    # default: reverse all axes (matrix transpose for 2-D)
    axes = list(reversed(range(x.ndim))) if axes is None else [int(dim) % x.ndim for dim in axes]
    # y[b, i_{p(0)}, ..., i_{p(n-1)}] = x[b, i_0, ..., i_{n-1}]; out axis k is input axis p(k)
    output = _graph.current.op("Transpose", [x.name], perm=[0] + [dim + 1 for dim in axes])
    return Traced(output, tuple(x.shape[dim] for dim in axes), x.dtype)


transpose = permute_dims


def swapaxes(x: ArrayLike, a: int, b: int) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.swapaxes(x, a, b))
    perm = list(range(x.ndim))
    a, b = a % x.ndim, b % x.ndim
    perm[a], perm[b] = perm[b], perm[a]  # the transposition (a b)
    return permute_dims(x, perm)


# Build the permutation: moved axes go to their destinations, the others fill the remaining
# slots in their original order.
def moveaxis(x: ArrayLike, src: int | Sequence[int], dst: int | Sequence[int]) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.moveaxis(np.asarray(x), src, dst))
    all_axes = list(range(x.ndim))
    sources = [source % x.ndim for source in _int_list(src)]
    destinations = [destination % x.ndim for destination in _int_list(dst)]
    remaining = [dim for dim in all_axes if dim not in sources]
    moved: list[int | None] = [None] * x.ndim
    for source, destination in zip(sources, destinations):
        moved[destination] = source  # output axis `destination` takes input axis `source`
    remaining_iter = iter(remaining)
    # the rest keep their relative order
    return permute_dims(x, [entry if entry is not None else next(remaining_iter) for entry in moved])


# expand_dims and squeeze are Unsqueeze / Squeeze with every axis shifted past the batch axis.
def expand_dims(x: ArrayLike, axis: int | Sequence[int]) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.expand_dims(x, axis))
    new_ndim = x.ndim + (len(axis) if isinstance(axis, (tuple, list)) else 1)  # n + k for k new axes
    # positions in the output, negative ones counted from its end
    axes = sorted(dim % new_ndim for dim in _int_list(axis))
    # insert size-1 axes (ONNX positions shifted past B)
    output = _graph.current.op("Unsqueeze", [x.name, _graph.current.const([dim + 1 for dim in axes], I64)])
    shape = list(x.shape)
    for dim in axes:
        shape.insert(dim, 1)
    return Traced(output, shape, x.dtype)


def squeeze(x: ArrayLike, axis: Axis = None) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.squeeze(x, axis))
    # default: every size-1 axis
    axes = [dim_index for dim_index, size in enumerate(x.shape) if size == 1] if axis is None else _normalize_axes(x, axis)
    if not axes:
        return x
    # remove size-1 axes
    output = _graph.current.op("Squeeze", [x.name, _graph.current.const([dim + 1 for dim in axes], I64)])
    return Traced(output, [size for dim_index, size in enumerate(x.shape) if dim_index not in axes], x.dtype)


# Bring all inputs to one shape and dtype with a batch axis, add the new axis, and Concat.
def stack(xs: Sequence[ArrayLike], axis: int = 0) -> Array:
    batch_ref = _first_traced(*xs)
    if batch_ref is None:
        return _as_constant(np.stack([np.asarray(item) for item in xs], axis))
    xs = broadcast_arrays(*xs)
    dtype = builtins.max((_dtype_of(item) for item in xs), key=lambda candidate: _DTYPE_RANK[candidate])
    xs = [_cast(item if isinstance(item, Traced) else _batch_const(item, batch_ref), dtype) for item in xs]
    new_ndim = xs[0].ndim + 1  # the output has one more axis
    dim = axis % new_ndim
    unsqueezed_shape = list(xs[0].shape)
    unsqueezed_shape.insert(dim, 1)  # each input gets a size-1 axis at `dim`
    unsqueezed = [
        Traced(_graph.current.op("Unsqueeze", [item.name, _graph.current.const([dim + 1], I64)]), unsqueezed_shape, dtype).name for item in xs
    ]
    shape = list(xs[0].shape)
    shape.insert(dim, len(xs))  # y[..., k, ...] = xs[k]: (n, *s) with the new axis at `dim`
    # joining n size-1 slices along `dim`
    return Traced(_graph.current.op("Concat", unsqueezed, axis=dim + 1), shape, dtype)


# Promote to a common dtype, give constants a batch axis, and Concat along the shifted axis.
def concatenate(xs: Sequence[ArrayLike], axis: int = 0) -> Array:
    batch_ref = _first_traced(*xs)
    if batch_ref is None:
        return _as_constant(np.concatenate([np.asarray(item) for item in xs], axis))
    dtype = builtins.max((_dtype_of(item) for item in xs), key=lambda candidate: _DTYPE_RANK[candidate])
    xs = [_cast(item if isinstance(item, Traced) else _batch_const(item, batch_ref), dtype) for item in xs]
    dim = axis % xs[0].ndim
    shape = list(xs[0].shape)
    shape[dim] = builtins.sum(item.shape[dim] for item in xs)  # size along `dim` = sum of the input sizes
    # [x_0 | x_1 | ...] along `dim`
    return Traced(_graph.current.op("Concat", [item.name for item in xs], axis=dim + 1), shape, dtype)


# A traced fill value is broadcast at run time; otherwise the array is a plain constant.
def full(shape: ShapeLike, fill_value: ArrayLike, dtype: DTypeLike | None = None) -> Array:
    shape = tuple(shape) if np.iterable(shape) else (shape,)
    if not _contains_traced(fill_value):
        return array(np.full(shape, fill_value, dtype))
    return broadcast_to(array(fill_value, dtype), shape)  # every element = fill_value (per batch element)


def full_like(a: ArrayLike, fill_value: ArrayLike, dtype: DTypeLike | None = None, shape: ShapeLike | None = None) -> Array:
    template = a if isinstance(a, Traced) else _as_constant(a)
    return full(template.shape if shape is None else shape, fill_value, dtype or template.dtype)


def linspace(start: ArrayLike, stop: ArrayLike, num: int = 50, endpoint: bool = True, retstep: bool = False,
             dtype: DTypeLike | None = None, axis: int = 0) -> Array | tuple[Array, Array]:
    if not (_contains_traced(start) or _contains_traced(stop)):
        result = np.linspace(start, stop, num, endpoint=endpoint, retstep=retstep, dtype=dtype, axis=axis)
        return (_as_constant(result[0]), _as_constant(result[1])) if retstep else _as_constant(result)
    # Traced endpoints: interpolate as start * (1 - t) + stop * t with constant fractions t,
    # laid out along the new axis.
    start, stop = broadcast_arrays(array(start), array(stop))
    num = int(num)
    divisor = num - 1 if endpoint else num  # step = (stop - start) / divisor
    new_ndim = ndim(start) + 1
    fraction_shape = [1] * new_ndim
    fraction_shape[axis % new_ndim] = num
    # t_k = k / divisor, k = 0..num-1, laid out along `axis`
    fraction = (np.arange(num, dtype=np.float32) / np.float32(builtins.max(divisor, 1))).reshape(fraction_shape)
    # x_k = start (1 - t_k) + stop t_k: exact at both ends
    result = expand_dims(start, axis) * (1 - fraction) + expand_dims(stop, axis) * fraction
    if dtype is not None:
        if _canonical_dtype(dtype).kind != "f":
            from ._elementwise import floor  # built on this module

            result = floor(result)  # integer dtypes round toward -inf, as in JAX
        result = result.astype(dtype)
    if not retstep:
        return result
    return result, (stop - start) / divisor if divisor > 0 else _as_constant(np.nan)  # (samples, step)


# Flatten in row-major order.
def ravel(a: ArrayLike, order: str = "C") -> Array:
    if not isinstance(a, Traced):
        return _as_constant(np.ravel(a, order))
    if order != "C":
        raise NotImplementedError("jnp.ravel on a traced value only supports order='C'")
    return reshape(a, (-1,))  # (d_0, ..., d_{n-1}) -> (prod d_i,), row-major
