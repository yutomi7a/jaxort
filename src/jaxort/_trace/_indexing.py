"""Indexing and the jnp functions that rearrange elements (Gather)."""
from __future__ import annotations

import builtins
from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from . import _graph
from ._arithmetic import add, equal, greater_equal, less, logical_and, logical_or, mod, multiply, subtract
from ._array import Traced, _as_constant
from ._elementwise import clip, minimum
from ._primitives import _batch_const, _cast, _contains_traced, _first_traced, _normalize_axes, ndim, shape
from ._reductions import any as _any, argmax
from ._select import where
from ._shaping import array, broadcast_to, concatenate, ravel, reshape
from ._types import (
    Array,
    ArrayLike,
    Axis,
    BOOL,
    ConstantLike,
    I32,
    I64,
    ShapeLike,
    U32,
    _NamedFunction,
    _canonical_dtype,
    _int_list,
)


def _gather_positions(value: Traced, indices: np.ndarray) -> Traced:
    """Elements of a traced value at constant flat (row-major) positions, in the shape of `indices`."""
    # (B, *s) -> (B, prod s)
    flat = Traced(_graph.current.op("Reshape", [value.name, _graph.current.const([0, -1], I64)]), (value.size,), value.dtype).name
    # y[b, j] = flat[b, indices[j]]
    output = _graph.current.op("Gather", [flat, _graph.current.const(indices, I64)], axis=1)
    return Traced(output, indices.shape, value.dtype)


def _reject_traced_mask(key: Sequence[Any]) -> None:
    """Raise for a traced boolean index, as JAX does (its NonConcreteBooleanIndexError is an IndexError).

    The mask selects a number of elements that is only known at run time, which a traced value cannot have. Without
    this check the indexing below would read the mask as the integer indices 0 and 1 and return a wrong array."""
    for entry in key:
        if isinstance(entry, Traced) and entry.dtype == BOOL:
            raise IndexError(f"Array boolean indices must be concrete; got bool[{','.join(map(str, entry.shape))}]. "
                             "Use jnp.where(mask, x, fill) to keep the shape, or pass the mask as a constant.")


def _gather_const(table: ConstantLike, key: Sequence[Any]) -> Traced:
    """table[key] where some key entries are traced integer arrays (memo's array lookups)."""
    _reject_traced_mask(key)
    table = np.asarray(table)
    num_indexed = len(key)
    if num_indexed > table.ndim:
        raise IndexError("too many indices")
    # f = row-major position over the k indexed axes, stride = d_0 ... d_{k-1}
    flat_index, stride = _flat_index(table.shape, key)
    # (d_0, ..., d_{k-1}, *rest) -> (d_0 ... d_{k-1}, *rest)
    data = table.reshape((stride,) + table.shape[num_indexed:])
    flat_index = _cast(cast(Traced, flat_index), I64)  # some index is traced
    # y[b, ...] = data[f[b, ...], ...]
    output = _graph.current.op("Gather", [_graph.current.const(data, _canonical_dtype(table.dtype)), flat_index.name], axis=0)
    return Traced(output, flat_index.shape + table.shape[num_indexed:], _canonical_dtype(table.dtype))


# Combine the indices for the leading len(key) axes into one row-major flat index.
# Returns (flat_index, stride), where stride is the product of the indexed axis sizes.
# Negative indices count from the end of their axis. As in JAX, every index is then clamped into its axis, constant
# ones included: without the clamp, x[0, 5] on shape (2, 3) would read x[1, 2], one row further on.
def _signed_index(index: Array, size: int) -> Array:
    """A traced uint32 index as int32, so that it can be compared and clipped as a signed one. Above 2^31 it would be
    negative in int32 (as in the int32 that jax-js computes int64 in), so it is lowered to `size` first, which is out
    of range as the index was."""
    if isinstance(index, Traced) and index.dtype == U32:
        return _cast(cast(Traced, minimum(index, np.uint32(size))), I32)  # min(u, d) < 2^31
    return index


def _flat_index(shape: Sequence[int], key: Sequence[Any]) -> tuple[ArrayLike, int]:
    flat_index: ArrayLike | None = None
    stride = 1
    for dim in reversed(range(len(key))):
        index, size = key[dim], shape[dim]
        if isinstance(index, slice) or index is None or index is Ellipsis:
            raise NotImplementedError("mixing slices and traced indices")
        if isinstance(index, Traced):
            wide_index = _cast(cast(Traced, _signed_index(index, size)), I64)
            index = clip(where(wide_index < 0, wide_index + size, wide_index), 0, size - 1)  # i < 0 -> i + d, then clamp
        else:
            index = np.asarray(index, dtype=np.int64)
            index = np.clip(np.where(index < 0, index + size, index), 0, size - 1)
        term = index * stride  # i_dim * prod_{j > dim} d_j
        # f = sum_dim i_dim * prod_{j > dim} d_j (row-major)
        flat_index = term if flat_index is None else cast("Array", flat_index) + term
        stride *= size  # prod of the sizes from `dim` on
    return cast("ArrayLike", flat_index), stride


def _gather_traced(value: Traced, key: Sequence[Any]) -> Traced:
    """value[key] where value is traced and key holds integer indices (some traced) for the leading axes."""
    _reject_traced_mask(key)
    num_indexed = len(key)
    flat_index, flat_size = _flat_index(value.shape, key)
    # Flatten the indexed leading axes of `value` into one, then pick one position per batch
    # element with GatherND (batch_dims=1 keeps each batch element's data separate).
    flat_index = _cast(flat_index if isinstance(flat_index, Traced) else _batch_const(flat_index, value), I64)
    trailing_shape = list(value.shape[num_indexed:])
    # (B, d_0, ..., d_{k-1}, *rest) -> (B, d_0 ... d_{k-1}, *rest)
    data = Traced(_graph.current.op("Reshape", [value.name, _graph.current.const([0, flat_size] + trailing_shape, I64)]), [flat_size] + trailing_shape, value.dtype).name
    # (B, ...) -> (B, ..., 1): one coordinate per lookup
    indices = _graph.current.op("Unsqueeze", [flat_index.name, _graph.current.const([-1], I64)])
    output = _graph.current.op("GatherND", [data, indices], batch_dims=1)  # y[b, ...] = data[b, f[b, ...]]
    return Traced(output, flat_index.shape + tuple(trailing_shape), value.dtype)


def diagonal(x: ArrayLike, offset: int = 0, axis1: int = 0, axis2: int = 1) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.diagonal(x, offset, axis1, axis2))
    # Take the diagonal of the flat positions with NumPy, then Gather them from the flat value.
    # flat positions of x[..., i, i + offset, ...]
    indices = np.diagonal(np.arange(x.size).reshape(x.shape), offset, axis1, axis2)
    return _gather_positions(x, indices)


def _take_constant(value: Traced, indices: ConstantLike, axis: int) -> Traced:
    """Gather along a logical axis of a traced value with constant, in-range indices."""
    indices = np.asarray(indices)
    dim = axis % value.ndim
    # y[..., j, ...] = x[..., indices[j], ...] along `dim`
    output = _graph.current.op("Gather", [value.name, _graph.current.const(indices, I64)], axis=dim + 1)
    # axis `dim` is replaced by the shape of the indices
    return Traced(output, value.shape[:dim] + indices.shape + value.shape[dim + 1:], value.dtype)


def _take_traced(value: Traced, indices: Traced, axis: int) -> Array:
    """Like _take_constant, but the indices are traced (they differ between batch elements, hence GatherElements)."""
    dim = axis % value.ndim
    prefix, size, suffix = value.shape[:dim], value.shape[dim], value.shape[dim + 1:]
    # P = prod(prefix), N = prod(indices), S = prod(suffix)
    num_indices, num_before, num_after = (int(np.prod(dims)) for dims in (indices.shape, prefix, suffix))
    data = cast(Traced, reshape(value, (num_before, size, num_after)))  # (P, d, S)
    # (P, N, S) with idx[p, n, s] = indices[n]
    repeated = cast(Traced, broadcast_to(reshape(indices, (1, num_indices, 1)), (num_before, num_indices, num_after)))
    # y[b, p, n, s] = data[b, p, idx[b, p, n, s], s]
    output = _graph.current.op("GatherElements", [data.name, _cast(repeated, I64).name], axis=2)
    gathered = Traced(output, (num_before, num_indices, num_after), value.dtype)
    return reshape(gathered, prefix + indices.shape + suffix)  # (P, N, S) -> (*prefix, *indices.shape, *suffix)


# Value that JAX writes into out-of-bounds positions of `take` for each dtype.
def _default_fill(dtype: np.dtype) -> float | bool | int:
    if dtype.kind == "f":
        return np.nan
    if dtype.kind == "b":
        return True
    return np.iinfo(dtype).min if dtype.kind == "i" else np.iinfo(dtype).max  # int: -2^31; uint: 2^32 - 1


def take(a: ArrayLike, indices: ArrayLike, axis: int | None = None, out: None = None, mode: str | None = None,
         unique_indices: bool = False, indices_are_sorted: bool = False, fill_value: ArrayLike | None = None) -> Array:
    """As in JAX, the default mode fills out-of-bounds positions (NaN for floats) instead of raising."""
    mode = mode or "fill"
    if mode not in ("fill", "clip", "wrap"):
        raise ValueError(f"jnp.take: unknown mode {mode!r}")
    batch_ref = _first_traced(a, indices)
    a, indices = array(a), array(indices)
    if axis is None:
        a, axis = ravel(a), 0
    dim = axis % a.ndim
    size = a.shape[dim]
    invalid = None
    # "wrap" reduces the indices modulo the size and "clip" clamps them. "fill" counts negative
    # indices from the end once, remembers what is still out of range, and overwrites it below.
    if mode == "wrap":
        indices = mod(indices, size)  # i mod d in [0, d)
    else:
        indices = _signed_index(indices, size)
        if mode == "fill":
            indices = where(less(indices, 0), add(indices, size), indices)  # i < 0 -> i + d
            invalid = logical_or(less(indices, 0), greater_equal(indices, size))  # i outside [0, d)
        indices = clip(indices, 0, size - 1)  # min(max(i, 0), d - 1)
    if isinstance(indices, Traced):
        value = a if isinstance(a, Traced) else _batch_const(a, cast(Traced, batch_ref))
        result = _take_traced(value, indices, dim)
    elif isinstance(a, Traced):
        result = _take_constant(a, indices, dim)
    else:
        result = _as_constant(np.take(np.asarray(a), np.asarray(indices), axis=dim))
    if invalid is None or (not isinstance(invalid, Traced) and not np.any(invalid)):
        return result
    # Align the mask with the taken axes so it broadcasts against the result.
    # aligned with the result: (1,)*dim + idx shape + (1,)*rest
    invalid = reshape(invalid, (1,) * dim + shape(invalid) + (1,) * (a.ndim - dim - 1))
    fill = np.asarray(_default_fill(a.dtype) if fill_value is None else fill_value, a.dtype)
    return where(invalid, fill, result)  # out-of-range positions take `fill`


# Reversing an axis is a Gather with descending indices.
def flip(m: ArrayLike, axis: Axis = None) -> Array:
    if not isinstance(m, Traced):
        return _as_constant(np.flip(m, axis))
    flipped = m
    for dim in _normalize_axes(m, axis):
        flipped = _take_constant(flipped, np.arange(flipped.shape[dim])[::-1], dim)  # y[i] = x[d - 1 - i]
    return flipped


# A traced shift needs per-batch indices; a static one uses constant indices.
def roll(a: ArrayLike, shift: ArrayLike | Sequence[ArrayLike], axis: Axis = None) -> Array:
    if _first_traced(a) is None and not _contains_traced(shift):
        return _as_constant(np.roll(a, shift, axis))
    original_shape = shape(a)
    value = a if isinstance(a, Traced) else _batch_const(np.asarray(array(a)), cast(Traced, _first_traced(shift)))
    if axis is None:
        value, axis = cast(Traced, ravel(value)), 0
    shifts = list(shift) if isinstance(shift, (tuple, list)) else [shift]
    axes = _int_list(axis)
    count = builtins.max(len(shifts), len(axes))
    # Pair every shift with an axis, repeating whichever of the two has length one.
    shifts, axes = shifts * (count // len(shifts)), axes * (count // len(axes))
    for amount, dim in zip(shifts, axes):
        size = value.shape[dim]
        if size == 0:
            continue
        if isinstance(amount, Traced):
            # y[i] = x[(i - s) mod d]
            value = cast(Traced, _take_traced(value, cast(Traced, mod(subtract(np.arange(size), amount), size)), dim))
        else:
            value = _take_constant(value, np.roll(np.arange(size), cast("int", amount)), dim)  # y[i] = x[(i - s) mod d]
    return reshape(value, original_shape)


# Implemented as a Gather of repeated indices, so `repeats` must be known at trace time.
def repeat(a: ArrayLike, repeats: int | Sequence[int], axis: int | None = None, *, total_repeat_length: int | None = None) -> Array:
    if _contains_traced(repeats):
        raise NotImplementedError("jnp.repeat: traced repeats are not supported yet")
    a = array(a)
    if axis is None:
        a, axis = ravel(a), 0
    indices = np.repeat(np.arange(a.shape[axis]), repeats)  # [0]*r_0 + [1]*r_1 + ...
    if total_repeat_length is not None:  # truncate, or pad by repeating the last value
        indices = indices[:total_repeat_length]
        indices = np.pad(indices, (0, total_repeat_length - len(indices)), mode="edge")
    if not isinstance(a, Traced):
        return _as_constant(np.take(np.asarray(a), indices, axis=axis))
    return _take_constant(a, indices, axis)


# Give A and reps the same rank, then repeat one axis at a time with a Gather.
def tile(A: ArrayLike, reps: ShapeLike) -> Array:
    if not isinstance(A, Traced):
        return _as_constant(np.tile(A, reps))
    reps = tuple(reps) if np.iterable(reps) else (reps,)
    new_ndim = builtins.max(A.ndim, len(reps))
    reps = (1,) * (new_ndim - len(reps)) + reps  # pad reps on the left to rank n
    result = cast(Traced, reshape(A, (1,) * (new_ndim - A.ndim) + A.shape))  # pad A on the left with size-1 axes
    for dim, count in enumerate(reps):
        if count != 1:
            # indices [0..d-1] repeated `count` times: y[i] = x[i mod d]
            result = _take_constant(result, np.tile(np.arange(result.shape[dim]), count), dim)
    return result


# Split the indices with NumPy, then Gather each part.
def split(ary: ArrayLike, indices_or_sections: int | Sequence[int], axis: int = 0) -> list[Array]:
    if not isinstance(ary, Traced):
        return [_as_constant(part) for part in np.split(np.asarray(ary), indices_or_sections, axis)]
    parts = np.split(np.arange(ary.shape[axis]), indices_or_sections)  # consecutive index ranges [s_k, s_{k+1})
    return [_take_constant(ary, part, axis) for part in parts]


# Padding modes where every output element is a copy of an input element.
_PAD_INDEX_MODES = ("edge", "reflect", "symmetric", "wrap")


def pad(array: ArrayLike, pad_width: Any, mode: str = "constant", **kwargs: Any) -> Array:
    if not isinstance(array, Traced):
        return _as_constant(np.pad(np.asarray(array), pad_width, mode, **kwargs))
    allowed = {"constant_values"} if mode == "constant" else set()
    if mode not in ("constant",) + _PAD_INDEX_MODES or set(kwargs) - allowed:
        raise NotImplementedError(f"jnp.pad on a traced value does not support mode={mode!r} with {sorted(kwargs)}")
    widths = np.broadcast_to(pad_width, (array.ndim, 2))  # (before, after) per axis
    constant_values = kwargs.get("constant_values", 0)
    if _contains_traced(constant_values):
        raise NotImplementedError("jnp.pad: traced constant_values are not supported yet")
    fills = np.broadcast_to(constant_values, (array.ndim, 2))
    result = array
    # Pad one axis at a time: "constant" concatenates filled blocks, the index modes pad the
    # index range with NumPy and Gather.
    for dim, (before, after) in enumerate(widths):
        if before == 0 and after == 0:
            continue
        if mode == "constant":
            parts = [
                np.full(result.shape[:dim] + (int(width),) + result.shape[dim + 1:], fill).astype(result.dtype)
                for width, fill in zip((before, after), fills[dim])
            ]
            result = cast(Traced, concatenate([parts[0], result, parts[1]], axis=dim))  # [c]*before | x | [c]*after
        else:
            # pad the index range [0, d) with the same mode, then y[i] = x[idx[i]]
            result = _take_constant(result, np.pad(np.arange(result.shape[dim]), (before, after), mode), dim)
    return result


# 2-D input extracts a diagonal; 1-D input builds a matrix with the vector on diagonal k.
def diag(v: ArrayLike, k: int = 0) -> Array:
    if not isinstance(v, Traced):
        return _as_constant(np.diag(v, k))
    if v.ndim == 2:
        return diagonal(v, k)
    if v.ndim != 1:
        raise ValueError("jnp.diag requires a 1-D or 2-D array")
    length = v.shape[0]
    indices = np.diag(np.arange(1, length + 1), k) - 1  # M[i, i + k] = i (position in v), -1 elsewhere
    indices[indices < 0] = length  # off-diagonal positions read the appended zero
    return _take_constant(cast(Traced, concatenate([v, np.zeros(1, v.dtype)])), indices, 0)


# Keep the part selected by a constant boolean mask and zero out the rest.
def _triangle(m: ArrayLike, numpy_func: _NamedFunction, k: int) -> Array:
    if ndim(m) < 2:
        raise ValueError(f"jnp.{numpy_func.__name__} requires an array that is at least 2-D")
    if not isinstance(m, Traced):
        return _as_constant(numpy_func(m, k))
    mask = numpy_func(np.ones(m.shape[-2:], bool), k)  # tril: [j <= i + k]; triu: [j >= i + k]
    return where(mask, m, np.zeros((), m.dtype))  # m_ij * mask_ij


def tril(m: ArrayLike, k: int = 0) -> Array:
    return _triangle(m, np.tril, k)


def triu(m: ArrayLike, k: int = 0) -> Array:
    return _triangle(m, np.triu, k)


# n-th discrete difference: concatenate prepend / append (if given), then subtract
# neighbouring slices n times. For booleans the difference is "not equal".
def diff(a: ArrayLike, n: int = 1, axis: int = -1, prepend: ArrayLike | None = None, append: ArrayLike | None = None) -> Array:
    if n < 0:
        raise ValueError("jnp.diff: order must be non-negative")
    if n == 0:
        return array(a)
    a = array(a)
    dim = axis % a.ndim
    parts = []
    for part in (prepend, a, append):
        if part is None:
            continue
        part = array(part)
        if part.ndim == 0:
            # a scalar becomes one slice along `dim`
            part = broadcast_to(part, a.shape[:dim] + (1,) + a.shape[dim + 1:])
        parts.append(part)
    if len(parts) > 1:
        a = concatenate(parts, axis=dim)
    if not isinstance(a, Traced):
        return _as_constant(np.diff(np.asarray(a), n, dim))
    for _ in range(n):
        size = a.shape[dim]
        upper = _take_constant(a, np.arange(1, size), dim)  # x[1:]
        lower = _take_constant(a, np.arange(builtins.max(size - 1, 0)), dim)  # x[:-1]
        # (Delta x)_i = x_{i+1} - x_i; applied n times gives Delta^n x
        a = upper != lower if a.dtype == BOOL else upper - lower
    return a


def _traced_slots(keys: Sequence[Any], shape_of_x: Sequence[int], dropped: int) -> Array:
    """For a key of integer indices (some of them traced in `_at_set`), the slot that each update writes: the row-major position over the indexed
    axes, or `dropped` where an index is outside its axis (after counting a negative one from the end once)."""
    if len(keys) > len(shape_of_x):
        raise IndexError("too many indices")
    flat_index: ArrayLike | None = None
    valid: ArrayLike | None = None
    for entry, dim_size in zip(keys, shape_of_x):
        if isinstance(entry, slice) or entry is None or entry is Ellipsis:
            raise NotImplementedError("mixing slices and traced indices")
        if isinstance(entry, Traced) and entry.dtype == BOOL:
            raise NotImplementedError("a traced boolean mask as an index: its length is only known at run time, use jnp.where")
        if isinstance(entry, Traced) and entry.dtype.kind not in "iu":
            raise TypeError(f"indices must be integers, not {entry.dtype}")
        index = _cast(cast(Traced, _signed_index(entry, dim_size)), I64) if isinstance(entry, Traced) else np.asarray(entry).astype(np.int64)
        index = where(less(index, 0), add(index, dim_size), index)  # i < 0 -> i + d
        in_range = logical_and(greater_equal(index, 0), less(index, dim_size))
        valid = in_range if valid is None else logical_and(valid, in_range)
        # The position of an index out of range is replaced by `dropped` below. Clamped, the flat index is known to be
        # smaller than the array, which lets jax-js compute it in int32 (see _plan._integer_bounds).
        position = clip(index, 0, dim_size - 1)
        flat_index = position if flat_index is None else add(multiply(flat_index, dim_size), position)  # row-major over the indexed axes
    # the loop ran at least once: some key entry is traced
    return where(cast("ArrayLike", valid), cast("ArrayLike", flat_index), dropped)


def _at_set(x: ArrayLike, key: Any, values: ArrayLike) -> Array:
    """`x.at[key].set(values)` when `x`, an index or `values` is traced. The result is built from `where`, gathers and
    `take`, so vmap and gradients (with respect to `x` and `values`) come for free.

    A static key is resolved with NumPy. With a traced index, the key must hold only integers (as for `x[key]`), and an
    index outside the axis is dropped, as in JAX. If several updates hit one element, the last one wins."""
    x = array(x)
    keys = key if isinstance(key, tuple) else (key,)
    shape_of_x = tuple(x.shape)
    values = values.astype(x.dtype) if isinstance(values, Traced) else np.asarray(values).astype(x.dtype)  # JAX casts to x's dtype
    if not builtins.any(isinstance(entry, Traced) for entry in keys):
        # positions[i] = row-major position of the element that update i writes
        size = int(np.prod(shape_of_x))
        positions = np.asarray(np.arange(size).reshape(shape_of_x)[key])
        if positions.size == 0:
            return x
        flat_updates = ravel(broadcast_to(values, positions.shape))
        # source[p] = the update that writes position p (the last one for a repeated position); touched[p] = whether any does
        source = np.zeros(size, np.int64)
        source[positions.ravel()] = np.arange(positions.size)
        touched = np.zeros(size, np.bool_)
        touched[positions.ravel()] = True
        picked = _gather_positions(flat_updates, source) if isinstance(flat_updates, Traced) else flat_updates[source]
        return reshape(where(touched, picked, ravel(x)), shape_of_x)  # y = x except y[touched] = updates[source[touched]]
    sizes, rest = shape_of_x[:len(keys)], shape_of_x[len(keys):]
    num_slots = int(np.prod(sizes))  # S = d_0 ... d_{k-1}
    flat_index = _traced_slots(keys, shape_of_x, -1)  # an update with an index out of range matches no slot
    index_shape = shape(flat_index)
    num_updates = int(np.prod(index_shape))  # J
    updates = reshape(broadcast_to(values, index_shape + rest), (num_updates,) + rest)
    # match[j, s] = update j writes slot s
    match = cast(Traced, equal(reshape(flat_index, (num_updates, 1)), np.arange(num_slots, dtype=np.int64)[None]))
    if num_updates == 1:
        touched, picked = reshape(match, (num_slots,)), updates
    else:
        touched = _any(match, axis=0)
        # the last update that hits each slot: J - 1 - (first hit in the reversed order)
        last = (num_updates - 1) - argmax(_cast(cast(Traced, flip(match, 0)), I32), axis=0)
        picked = take(updates, last, axis=0, mode="clip")  # (S, *rest)
    touched = reshape(touched, (num_slots,) + (1,) * len(rest))
    return reshape(where(touched, picked, reshape(x, (num_slots,) + rest)), shape_of_x)


def _at_add(x: ArrayLike, key: Any, values: ArrayLike) -> Array:
    """`x.at[key].add(values)` when `x`, an index or `values` is traced: an ONNX ScatterElements that adds the updates
    one after another, as JAX's scatter-add does, so a repeated index adds every update.

    A key of integers and integer arrays, traced or not, may hold indices outside their axes: their updates are
    dropped, as in JAX (they go to one more slot after the last, which is cut off again). Any other key (slices, None,
    a boolean mask) is resolved with NumPy."""
    x = array(x)
    if x.dtype == BOOL:
        raise TypeError("x.at[...].add does not accept booleans")  # as JAX's scatter-add
    keys = key if isinstance(key, tuple) else (key,)
    shape_of_x = tuple(x.shape)
    values = values.astype(x.dtype) if isinstance(values, Traced) else np.asarray(values).astype(x.dtype)  # JAX casts to x's dtype
    reference = cast(Traced, _first_traced(x, values, *keys))
    def is_integer(entry: Any) -> bool:
        if isinstance(entry, Traced):
            return True  # _traced_slots rejects the other dtypes
        return not isinstance(entry, slice) and entry is not None and entry is not Ellipsis and np.asarray(entry).dtype.kind in "iu"

    if not builtins.all(is_integer(entry) for entry in keys):
        # the row-major position of the element that each update adds to, over all of x
        num_slots, rest = int(np.prod(shape_of_x)), ()
        flat_index: ArrayLike = np.asarray(np.arange(num_slots).reshape(shape_of_x)[key])
    else:
        sizes, rest = shape_of_x[:len(keys)], shape_of_x[len(keys):]
        num_slots = int(np.prod(sizes))  # S = d_0 ... d_{k-1}
        flat_index = _traced_slots(keys, shape_of_x, num_slots)  # slot S takes the dropped updates
    num_updates = int(np.prod(shape(flat_index)))  # J
    if num_updates == 0:
        return x
    updates = reshape(broadcast_to(values, shape(flat_index) + rest), (num_updates,) + rest)
    # ScatterElements wants indices shaped like the updates: index j repeated over the trailing axes
    indices = broadcast_to(reshape(flat_index, (num_updates,) + (1,) * len(rest)), (num_updates,) + rest)
    data = concatenate([reshape(x, (num_slots,) + rest), np.zeros((1,) + rest, x.dtype)])  # (S + 1, *rest)
    data, indices, updates = (value if isinstance(value, Traced) else _batch_const(np.asarray(value), reference)
                              for value in (data, indices, updates))
    # y[s] = x[s] + sum of the updates j with index_j = s (axis 1: after the batch axis)
    output = _graph.current.op("ScatterElements", [data.name, _cast(indices, I64).name, updates.name], axis=1, reduction="add")
    scattered = Traced(output, (num_slots + 1,) + rest, x.dtype)
    return reshape(_take_constant(scattered, np.arange(num_slots), 0), shape_of_x)
