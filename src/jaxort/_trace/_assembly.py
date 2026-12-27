"""jnp functions that assemble arrays from other arrays: stacking, splitting, rotating, grids and selecting."""
from __future__ import annotations

import builtins
from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from ._arithmetic import greater_equal, less, logical_or
from ._array import Traced, _as_constant
from ._elementwise import clip
from ._indexing import diag, diff, flip, split
from ._primitives import _batch_const, _cast, _first_traced, _normalize_axes, ndim, shape
from ._reductions import cumprod, sum
from ._select import where
from ._shaping import array, broadcast_arrays, broadcast_to, concatenate, expand_dims, ravel, reshape, squeeze, swapaxes
from ._types import Array, ArrayLike, Axis, BOOL, I64, ShapeLike, _canonical_dtype


def _atleast(target: int, arys: Sequence[ArrayLike]) -> Array | list[Array]:
    results = []
    for item in arys:
        value = array(item)
        if value.ndim == 0:
            value = reshape(value, (1,) * target)
        elif value.ndim == 1 and target == 2:
            value = reshape(value, (1, -1))  # (N,) -> (1, N)
        elif value.ndim == 1 and target == 3:
            value = reshape(value, (1, -1, 1))  # (N,) -> (1, N, 1)
        elif value.ndim == 2 and target == 3:
            value = reshape(value, value.shape + (1,))  # (M, N) -> (M, N, 1)
        results.append(value)
    return results[0] if len(results) == 1 else results


def atleast_1d(*arys: ArrayLike) -> Array | list[Array]:
    return _atleast(1, arys)


def atleast_2d(*arys: ArrayLike) -> Array | list[Array]:
    return _atleast(2, arys)


def atleast_3d(*arys: ArrayLike) -> Array | list[Array]:
    return _atleast(3, arys)


def _atleast_list(target: int, tup: Sequence[ArrayLike]) -> list[Array]:
    return [cast("Array", _atleast(target, [item])) for item in tup]


def vstack(tup: Sequence[ArrayLike], dtype: Any = None) -> Array:
    return concatenate(_atleast_list(2, tup), 0)  # rows on top of each other


def hstack(tup: Sequence[ArrayLike], dtype: Any = None) -> Array:
    arrays = _atleast_list(1, tup)
    return concatenate(arrays, 0 if arrays[0].ndim == 1 else 1)  # side by side


def dstack(tup: Sequence[ArrayLike], dtype: Any = None) -> Array:
    return concatenate(_atleast_list(3, tup), 2)  # along a third axis


def column_stack(tup: Sequence[ArrayLike]) -> Array:
    columns = [reshape(item, (-1, 1)) if ndim(item) < 2 else array(item) for item in tup]  # (N,) -> (N, 1)
    return concatenate(columns, 1)


def concat(arrays: Sequence[ArrayLike], /, *, axis: int | None = 0) -> Array:
    return concatenate([ravel(item) for item in arrays], 0) if axis is None else concatenate(arrays, axis)


def fliplr(m: ArrayLike) -> Array:
    if ndim(m) < 2:
        raise ValueError("Input must be >= 2-d.")
    return flip(m, 1)


def flipud(m: ArrayLike) -> Array:
    if ndim(m) < 1:
        raise ValueError("Input must be >= 1-d.")
    return flip(m, 0)


def rot90(m: ArrayLike, k: int = 1, axes: tuple[int, int] = (0, 1)) -> Array:
    """Rotate by 90 degrees k times in the plane of two axes, counterclockwise from the first axis to the second."""
    first, second = (axis % ndim(m) for axis in axes)
    if first == second:
        raise ValueError("Axes must be different")
    k %= 4
    if k == 0:
        return array(m)
    if k == 2:
        return flip(flip(m, first), second)
    if k == 1:
        return swapaxes(flip(m, second), first, second)
    return flip(swapaxes(m, first, second), second)


def matrix_transpose(x: ArrayLike, /) -> Array:
    if ndim(x) < 2:
        raise ValueError(f"x must be at least two-dimensional for matrix_transpose; got {ndim(x)=}")
    return swapaxes(x, -1, -2)


def copy(a: ArrayLike, order: str | None = None) -> Array:
    return array(a, copy=True)


def trace(a: ArrayLike, offset: int = 0, axis1: int = 0, axis2: int = 1, dtype: Any = None, out: None = None) -> Array:
    """Sum along a diagonal."""
    from ._indexing import diagonal
    result = sum(diagonal(a, offset, axis1, axis2), axis=-1)
    return result if dtype is None else array(result, dtype=dtype)


def diagflat(v: ArrayLike, k: int = 0) -> Array:
    return diag(ravel(v), k)


def append(arr: ArrayLike, values: ArrayLike, axis: int | None = None) -> Array:
    if axis is None:
        return concatenate([ravel(arr), ravel(values)], 0)
    return concatenate([arr, values], axis)


def ediff1d(ary: ArrayLike, to_end: ArrayLike | None = None, to_begin: ArrayLike | None = None) -> Array:
    """Differences of consecutive elements of the flattened array, with optional values before and after."""
    parts: list[Array] = []
    if to_begin is not None:
        parts.append(ravel(to_begin))
    parts.append(diff(ravel(ary)))
    if to_end is not None:
        parts.append(ravel(to_end))
    return concatenate(parts, 0) if len(parts) > 1 else parts[0]


def meshgrid(*xi: ArrayLike, copy: bool = True, sparse: bool = False, indexing: str = "xy") -> list[Array]:
    """Coordinate arrays of a grid; with indexing "xy" the first two axes are swapped, as in NumPy."""
    if indexing not in ("xy", "ij"):
        raise ValueError(f"Valid values for indexing are 'xy' and 'ij', got {indexing}")
    count = len(xi)
    ones = (1,) * count
    output = [reshape(item, ones[:index] + (-1,) + ones[index + 1:]) for index, item in enumerate(xi)]
    if indexing == "xy" and count > 1:
        output[0] = reshape(output[0], (1, -1) + ones[2:])
        output[1] = reshape(output[1], (-1, 1) + ones[2:])
    return output if sparse else broadcast_arrays(*output)


def select(condlist: Sequence[ArrayLike], choicelist: Sequence[ArrayLike], default: ArrayLike = 0) -> Array:
    """The choice whose condition is True first, else `default`."""
    if len(condlist) != len(choicelist):
        raise ValueError(f"condlist and choicelist must have the same length, got {len(condlist)} and {len(choicelist)}")
    if not condlist:
        raise ValueError("condlist must be non-empty")
    result = default
    for condition, choice in zip(reversed(condlist), reversed(choicelist)):
        result = where(condition, choice, result)  # the first true condition wins
    return result if isinstance(result, Traced) else array(result)


def array_split(ary: ArrayLike, indices_or_sections: int | Sequence[int], axis: int = 0) -> list[Array]:
    """Like split, but a number of sections that does not divide the length gives larger parts first."""
    if not isinstance(ary, Traced):
        return [_as_constant(part) for part in np.array_split(np.asarray(ary), indices_or_sections, axis)]
    size = ary.shape[axis]
    if isinstance(indices_or_sections, (int, np.integer)):
        sections = int(indices_or_sections)
        base, extra = divmod(size, sections)
        sizes = [base + 1] * extra + [base] * (sections - extra)  # the first `extra` parts have one more element
        edges = np.concatenate([[0], np.cumsum(sizes)])
    else:
        edges = np.concatenate([[0], np.clip(np.asarray(indices_or_sections, dtype=int), 0, size), [size]])
    parts = []
    for start, stop in zip(edges[:-1], np.maximum(edges[1:], edges[:-1])):
        parts.append(ary[(slice(None),) * (axis % ary.ndim) + (slice(int(start), int(stop)),)])
    return parts


def vsplit(ary: ArrayLike, indices_or_sections: int | Sequence[int]) -> list[Array]:
    if ndim(ary) < 2:
        raise ValueError("vsplit only works on arrays of 2 or more dimensions")
    return split(ary, indices_or_sections, 0)


def hsplit(ary: ArrayLike, indices_or_sections: int | Sequence[int]) -> list[Array]:
    if ndim(ary) < 1:
        raise ValueError("hsplit only works on arrays of 1 or more dimensions")
    return split(ary, indices_or_sections, 0 if ndim(ary) == 1 else 1)


def dsplit(ary: ArrayLike, indices_or_sections: int | Sequence[int]) -> list[Array]:
    if ndim(ary) < 3:
        raise ValueError("dsplit only works on arrays of 3 or more dimensions")
    return split(ary, indices_or_sections, 2)


def unstack(x: ArrayLike, /, *, axis: int = 0) -> tuple[Array, ...]:
    """The slices along an axis, without that axis."""
    value = array(x)
    dim = axis % value.ndim
    return tuple(value[(slice(None),) * dim + (index,)] for index in builtins.range(value.shape[dim]))


def vander(x: ArrayLike, N: int | None = None, increasing: bool = False) -> Array:
    """Matrix whose columns are powers of x: [x^(N-1), ..., x, 1], or the reverse with increasing=True."""
    if ndim(x) != 1:
        raise ValueError("x must be a one-dimensional array")
    size = shape(x)[0] if N is None else N
    if size == 0:
        return array(np.zeros((shape(x)[0], 0), dtype=np.float32))
    base = array(x)
    # each column is the previous one times x: cumprod of [1, x, x, ...] along the columns, so 0^0 = 1
    ones = broadcast_to(array(np.ones((1,), dtype=_canonical_dtype(base.dtype))), (shape(x)[0], 1))
    columns = concatenate([ones, broadcast_to(expand_dims(base, 1), (shape(x)[0], size - 1))], 1) if size > 1 else ones
    powers = cumprod(columns, axis=1)
    return powers if increasing else flip(powers, 1)


def take_along_axis(arr: ArrayLike, indices: ArrayLike, axis: int | None, mode: str | None = None, fill_value: ArrayLike | None = None) -> Array:
    """Pick, along `axis`, the elements that `indices` name, for every position of the other axes (what argsort gives)."""
    from ._indexing import _default_fill, _signed_index
    index = array(indices)
    if axis is None:
        if index.ndim != 1:
            raise ValueError(f"take_along_axis indices must be 1D if axis=None, got shape {index.shape}")
        arr, axis = ravel(arr), 0
    value = array(arr)
    if value.ndim != index.ndim:
        raise ValueError("indices and arr must have the same number of dimensions; "
                         f"{index.ndim} vs. {value.ndim}")
    dim = axis % value.ndim
    size = value.shape[dim]
    mode = mode or "fill"
    if mode not in ("fill", "clip"):
        raise ValueError(f"take_along_axis: unknown mode {mode!r}")
    # the other axes broadcast against each other
    target = list(np.broadcast_shapes(tuple(1 if i == dim else s for i, s in enumerate(value.shape)),
                                      tuple(1 if i == dim else s for i, s in enumerate(index.shape))))
    value = broadcast_to(value, tuple(size if i == dim else s for i, s in enumerate(target)))
    target[dim] = index.shape[dim]
    index = broadcast_to(index, tuple(target))
    index = _signed_index(index, size)
    index = where(less(index, 0), index + size, index)  # a negative index counts from the end once, in both modes
    invalid = logical_or(less(index, 0), greater_equal(index, size)) if mode == "fill" else None
    index = clip(index, 0, size - 1)
    if not isinstance(value, Traced) and not isinstance(index, Traced):
        result = _as_constant(np.take_along_axis(np.asarray(value), np.asarray(index), dim))
    else:
        reference = cast(Traced, _first_traced(value, index))
        data = value if isinstance(value, Traced) else _batch_const(value, reference)
        positions = index if isinstance(index, Traced) else _batch_const(index, reference)
        from . import _graph
        output = _graph.current.op("GatherElements", [data.name, _cast(positions, I64).name], axis=dim + 1)
        result = Traced(output, tuple(positions.shape), data.dtype)  # y[..., i, ...] = x[..., idx[..., i, ...], ...]
    if invalid is None or (not isinstance(invalid, Traced) and not np.any(invalid)):
        return result
    fill = np.asarray(_default_fill(array(arr).dtype) if fill_value is None else fill_value, array(arr).dtype)
    return where(invalid, fill, result)
