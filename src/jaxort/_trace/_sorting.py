"""jnp.sort and jnp.argsort: stable sorts built from ONNX TopK."""
from __future__ import annotations

from typing import cast

import numpy as np

from . import _graph
from ._array import Traced, _as_constant
from ._elementwise import isnan
from ._indexing import flip
from ._primitives import _cast
from ._select import where
from ._shaping import array, ravel
from ._types import Array, ArrayLike, BOOL, DTypeLike, F32, I32, I64, U32, _canonical_dtype


def _top_k(values: Traced, k: int, largest: bool, dim: int) -> Traced:
    """int64 indices of the k largest (or smallest) values along axis `dim`, best first. Equal values keep their order:
    ONNX's TopK puts the lower index first, and so do onnxruntime and the jax-js plans (see TopK in _jax_js.py)."""
    graph = _graph.current
    top_values, indices = graph.fresh(), graph.fresh()
    graph.nodes.append(("TopK", [values.name, graph.const([k], I64)], [top_values, indices],
                        {"axis": dim + 1, "largest": int(largest), "sorted": 1}))
    return Traced(indices, values.shape[:dim] + (k,) + values.shape[dim + 1:], I64)


def _top_k_indices(values: Traced, k: int, largest: bool) -> Traced:
    """int32 indices of the k largest (or smallest) values along the last axis, best first; ties keep their order."""
    return _cast(_top_k(values, k, largest, values.ndim - 1), I32)


def _gather(values: Traced, indices: Traced, dim: int) -> Traced:
    """values[..., indices[..., i, ...], ...] along `dim` (indices in range)."""
    output = _graph.current.op("GatherElements", [values.name, indices.name], axis=dim + 1)
    return Traced(output, indices.shape, values.dtype)


def _ascending_order(keys: Traced, dim: int) -> Traced:
    """int64 indices that sort `keys` along `dim` as JAX's stable sort does: equal keys keep their order, and floats
    go -inf < ... < -0 = 0 < ... < inf < nan, every nan equal.

    TopK compares floats with < and ==, under which nan is unordered, so nan becomes inf and -0 becomes 0 for the
    first sort, and a second sort of the nan flags then moves the nans behind the infinities, each group in its
    order. onnxruntime has no TopK for bool and uint32: bools sort as int32, and uint32 keys are shifted into int32 by
    u - 2^31, which keeps their order (jax-js computes int64 in int32, so they cannot be widened instead).
    """
    size = keys.shape[dim]
    if keys.dtype == F32:
        missing = cast(Traced, isnan(keys))  # of a traced value
        canonical = cast(Traced, where(missing, np.float32(np.inf), where(keys == 0, np.float32(0.0), keys)))
        order = _top_k(canonical, size, False, dim)
        return _gather(order, _top_k(_gather(_cast(missing, I32), order, dim), size, False, dim), dim)
    if keys.dtype == BOOL:
        keys = _cast(keys, I32)
    elif keys.dtype == U32:
        wide = _cast(keys, I64)
        keys = _cast(Traced(_graph.current.op("Sub", [wide.name, _graph.current.const(np.int64(2**31))]), keys.shape, I64), I32)
    return _top_k(keys, size, False, dim)


def _sort_axis(value: Array, axis: int | None, kind: object, order: object, name: str) -> tuple[Array, int]:
    """The array and the axis to sort along, with JAX's errors."""
    if kind is not None:
        raise TypeError(f"'kind' argument to {name} is not supported. Use stable=True or stable=False to specify sort stability.")
    if order is not None:
        raise TypeError(f"'order' argument to {name} is not supported.")
    if axis is None:
        return ravel(value), 0
    if not -value.ndim <= axis < value.ndim:
        raise ValueError(f"axis {axis} is out of bounds for array of dimension {value.ndim}")
    return value, axis % value.ndim


def sort(a: ArrayLike, axis: int | None = -1, *, kind: None = None, order: None = None, stable: bool = True,
         descending: bool = False) -> Array:
    """A sorted copy of `a` along `axis` (flattened for None), as JAX sorts: nan last, equal values (0 and -0
    included) in their order; `descending` reverses the result, so nan comes first. The sort is always stable."""
    value, dim = _sort_axis(array(a), axis, kind, order, "sort")
    if isinstance(value, Traced):
        result: Array = _gather(value, _ascending_order(value, dim), dim) if value.shape[dim] else value
    else:
        result = _as_constant(np.sort(np.asarray(value), axis=dim, kind="stable"))
    return flip(result, dim) if descending else result


def argsort(a: ArrayLike, axis: int | None = -1, *, kind: None = None, order: None = None, stable: bool = True,
            descending: bool = False, dtype: DTypeLike | None = None) -> Array:
    """The indices that sort `a` along `axis`, in the order of `sort`. With `descending`, equal values keep their
    order, as in JAX: the indices sorting the reversed array, counted from the end and reversed."""
    value, dim = _sort_axis(array(a), axis, kind, order, "argsort")
    size = value.shape[dim]
    index_dtype = I32 if dtype is None else _canonical_dtype(dtype)
    if descending:
        value = flip(value, dim)
    if isinstance(value, Traced):
        indices: Array = _ascending_order(value, dim) if size else _cast(value, I64)
    else:
        indices = _as_constant(np.argsort(np.asarray(value), axis=dim, kind="stable"))
    if descending:
        indices = flip((size - 1) - indices, dim)
    return _cast(indices, index_dtype) if isinstance(indices, Traced) else _as_constant(np.asarray(indices).astype(index_dtype))
