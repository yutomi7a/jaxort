"""Looking up recorded values, and the shape helpers shared by the differentiation rules."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .. import _trace as core
from .._trace import Array, ArrayLike, Traced


# Read through the module so that the graph currently being recorded is always seen.
def _current_graph() -> core.Graph:
    return core._graph.current


def _val(name: str) -> Array:
    """Look up a value by name: a traced value is a Traced, a constant is a ConstArray (without the batch axis)."""
    graph = _current_graph()
    if name in graph.value_specs:
        shape, dtype = graph.value_specs[name]
        return Traced(name, shape, dtype)
    if name in graph.constants:
        return core._as_constant(graph.constants[name])
    raise NotImplementedError(f"grad: differentiating through value {name} of unknown shape is not supported")


# Sets of names of the values involved in the current differentiation (a stack, for nested differentiation).
_ACTIVE: list[set[str]] = []


# Whether a value takes part in the current differentiation. Rules use this to skip gradients nobody needs.
def _needs_grad(name: str) -> bool:
    return name in _ACTIVE[-1]


# Only floating-point values of known shape can carry a gradient.
def _is_float(name: str) -> bool:
    info = _current_graph().value_specs.get(name)
    return info is not None and info[1].kind == "f"


def _sum_to(value: ArrayLike, shape: Sequence[int]) -> Array:
    """Sum over axes that were expanded by broadcasting, so the result has shape `shape` again.

    The adjoint of broadcasting `shape` to the shape of `value`. Constants are summed with NumPy, so no nodes
    are recorded for them.
    """
    shape = tuple(shape)
    if not isinstance(value, Traced):
        value = np.asarray(value)
    # First remove the leading axes that broadcasting added, then sum the axes of size 1 that were stretched.
    num_extra = value.ndim - len(shape)
    if num_extra > 0:
        value = value.sum(axis=tuple(range(num_extra)))
    axes = tuple(dim for dim, (have, want) in enumerate(zip(value.shape, shape)) if want == 1 and have != 1)
    if axes:
        value = value.sum(axis=axes, keepdims=True)
    if not isinstance(value, Traced):
        return core._as_constant(value)
    return value if value.shape == shape else core.broadcast_to(value, shape)


def _restore_axes(cotangent: Array, axes: Sequence[int], keepdims: int | bool) -> Array:
    """Reshape the gradient of a reduction output so that the reduced axes are kept (axes are logical axes)."""
    return cotangent if keepdims else core.expand_dims(cotangent, axes)


# Logical axes of a Reduce* node. The node stores them as a constant input that counts the
# batch axis, hence the -1. No axes input means all axes.
def _reduce_axes(inputs: list[str], operand: Array) -> list[int]:
    if len(inputs) > 1 and inputs[1]:
        return [int(dim) - 1 for dim in np.atleast_1d(_current_graph().constants[inputs[1]])]
    return list(range(operand.ndim))
