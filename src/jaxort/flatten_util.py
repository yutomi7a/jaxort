"""Stand-in for `jax.flatten_util`: `ravel_pytree`."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from . import _trace as core
from ._trace import Array
from ._trace._primitives import _dtype_of, _promote
from ._tree import tree_flatten

__all__ = ["ravel_pytree"]


def ravel_pytree(pytree: Any) -> tuple[Array, Callable[[Array], Any]]:
    """The leaves of `pytree`, raveled and concatenated into one 1-D array, and the function that rebuilds the tree.

    As in JAX, the array has the dtype that the leaves promote to (a Python scalar is weak), and the function gives
    each leaf its own shape and dtype back. An empty tree gives a float32 array of size 0.
    """
    leaves, treedef = tree_flatten(pytree)
    if not leaves:
        return core._as_constant(np.zeros(0, np.float32)), lambda flat: _unravel(flat, treedef, [], [], np.dtype(np.float32))
    representative = leaves[0]  # the promotion so far; a weak scalar stays weak only as the first leaf
    for leaf in leaves[1:]:
        representative = np.zeros((), _promote(representative, leaf))
    dtype = _dtype_of(representative)
    shapes, dtypes = [core.shape(leaf) for leaf in leaves], [_dtype_of(leaf) for leaf in leaves]
    flat = core.concatenate([core.ravel(core.array(leaf, dtype)) for leaf in leaves])
    return flat, lambda flat: _unravel(flat, treedef, shapes, dtypes, dtype)


def _unravel(flat: Array, treedef: Any, shapes: list[tuple[int, ...]], dtypes: list[np.dtype], dtype: np.dtype) -> Any:
    size = sum(int(np.prod(shape)) for shape in shapes)
    if core.shape(flat) != (size,):
        raise ValueError(f"The unravel function expected an array of shape ({size},), got shape {core.shape(flat)}")
    if _dtype_of(flat) != dtype:
        raise TypeError(f"unravel function given array of dtype {_dtype_of(flat)}, but expected dtype {dtype}")
    leaves, start = [], 0
    for shape, leaf_dtype in zip(shapes, dtypes):
        stop = start + int(np.prod(shape))
        leaves.append(core.array(core.reshape(flat[start:stop], shape), leaf_dtype))
        start = stop
    return treedef.unflatten(leaves)
