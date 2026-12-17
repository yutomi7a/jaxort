"""Building blocks that record ONNX nodes: casts, broadcasting elementwise ops, custom gradients."""
from __future__ import annotations

import builtins
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np

from . import _graph
from ._array import Traced
from ._types import (
    Array,
    ArrayLike,
    Axis,
    BOOL,
    ConstantLike,
    F32,
    I32,
    I64,
    Shape,
    U32,
    _DTYPE_RANK,
    _KIND_RANK,
    _ONNX_TYPE,
    _canonical_dtype,
    _int_list,
)


# Record a Cast node, unless the value already has the requested dtype.
def _cast(value: Traced, dtype: np.dtype) -> Traced:
    if value.dtype == dtype:
        return value
    # x -> dtype(x): round to nearest for float32, truncate toward 0 for float -> int
    return Traced(_graph.current.op("Cast", [value.name], to=_ONNX_TYPE[dtype]), value.shape, dtype)


def _add_leading_axes(value: Traced, rank: int) -> Traced:
    """Insert logical axes at the front (after the batch axis) to reach `rank`."""
    num_new_axes = rank - value.ndim  # k = r - n new size-1 axes
    if num_new_axes <= 0:
        return value
    # Axis 0 is the batch axis, so the new axes are inserted starting at position 1.
    # (B, *s) -> (B, 1, ..., 1, *s), k ones at positions 1..k
    output = _graph.current.op("Unsqueeze", [value.name, _graph.current.const(list(range(1, 1 + num_new_axes)), I64)])
    return Traced(output, (1,) * num_new_axes + value.shape, value.dtype)  # logical shape (1,)*k + s


def _dtype_of(value: ArrayLike) -> np.dtype:
    return value.dtype if isinstance(value, Traced) else _canonical_dtype(np.asarray(value).dtype)


# Only plain Python scalars are "weak" in JAX; NumPy scalars and arrays keep their dtype.
def _is_weak(value: object) -> bool:
    return isinstance(value, (bool, int, float)) and not isinstance(value, np.generic)


def _promote(lhs: ArrayLike, rhs: ArrayLike) -> np.dtype:
    """dtype of a binary operation, following JAX. uint32 with int32 gives int32: as in JAX, large uint32 values wrap."""
    lhs_dtype, rhs_dtype = _dtype_of(lhs), _dtype_of(rhs)
    # A weak scalar takes the other operand's dtype, unless its kind (bool < int < float) ranks higher.
    if _is_weak(lhs) and not _is_weak(rhs) and _KIND_RANK[rhs_dtype.kind] >= _KIND_RANK[lhs_dtype.kind]:
        lhs_dtype = rhs_dtype
    if _is_weak(rhs) and not _is_weak(lhs) and _KIND_RANK[lhs_dtype.kind] >= _KIND_RANK[rhs_dtype.kind]:
        rhs_dtype = lhs_dtype
    # join in the order bool < uint32 < int32 < int64 < float32
    return builtins.max(lhs_dtype, rhs_dtype, key=lambda candidate: _DTYPE_RANK[candidate])


# Name of an operand of an elementwise op: traced values are cast and padded to the output rank so that
# ONNX broadcasting lines up behind the batch axis; constants are stored in the model and broadcast from the right.
def _as_input(operand: ArrayLike, dtype: np.dtype, rank: int) -> str:
    if isinstance(operand, Traced):
        return _add_leading_axes(_cast(operand, dtype), rank).name
    return _graph.current.const(np.asarray(operand), dtype)


# Record an elementwise binary op with broadcasting and dtype promotion.
# force: compute in this dtype regardless of the operands (e.g. float32 for division).
# output_dtype: dtype of the result if it differs from the compute dtype (bool for comparisons).
def _binary(op_type: str, lhs: ArrayLike, rhs: ArrayLike, force: np.dtype | None = None, output_dtype: np.dtype | None = None,
            **attrs: Any) -> Traced:
    result_dtype = dtype = _promote(lhs, rhs) if force is None else force
    # ONNX has no arithmetic on booleans. As in JAX, + is "or", * is "and" and - is an error.
    if force is None and dtype == BOOL:
        if op_type == "Sub":
            raise TypeError("subtracting booleans is not supported (use ^ or logical_xor)")
        if op_type in ("Add", "Mul"):
            op_type = "Or" if op_type == "Add" else "And"  # over {0, 1}: a + b saturates to a or b, a * b = a and b
        elif op_type != "Equal":  # Max, Min and the order comparisons
            dtype = I32
    lhs_shape = lhs.shape if isinstance(lhs, Traced) else np.shape(lhs)
    rhs_shape = rhs.shape if isinstance(rhs, Traced) else np.shape(rhs)
    shape = np.broadcast_shapes(lhs_shape, rhs_shape)  # right-aligned: size_i = max(m_i, n_i), each 1 or equal
    # both padded to rank r = len(shape), so (B, ...) lines up
    lhs_name, rhs_name = _as_input(lhs, dtype, len(shape)), _as_input(rhs, dtype, len(shape))
    # z = lhs (op) rhs elementwise
    output = Traced(_graph.current.op(op_type, [lhs_name, rhs_name], **attrs), shape, output_dtype or dtype)
    # e.g. max of bools computed in int32, then back to {0, 1}
    return output if output_dtype else _cast(output, result_dtype)


def _bitwise(kind: str, lhs: ArrayLike, rhs: ArrayLike) -> Traced:
    """& | ^. Logical ops for booleans, bitwise ops for integers (same as JAX)."""
    if _dtype_of(lhs) == BOOL and _dtype_of(rhs) == BOOL:
        return _binary(kind, lhs, rhs, force=BOOL)  # and / or / xor of truth values
    return _binary("Bitwise" + kind, lhs, rhs)  # per bit of the two's complement representation


def _shift(lhs: ArrayLike, rhs: ArrayLike, direction: str) -> Traced:
    """<< and >>. ONNX BitShift only supports unsigned integers, so these work only on uint32 (PRNG keys)."""
    if _dtype_of(lhs) != U32:
        raise NotImplementedError("<< and >> on traced values only support uint32")
    # LEFT: x * 2^s mod 2^32, RIGHT: floor(x / 2^s)
    return _binary("BitShift", lhs, rhs, force=U32, direction=direction)


# Elementwise op that keeps shape and dtype. float_only casts integer / bool inputs to float32.
def _unary(op_type: str, value: Traced, float_only: bool = False) -> Traced:
    if float_only:
        value = _cast(value, F32)
    elif op_type in ("Floor", "Ceil") and value.dtype.kind != "f":
        return value  # already whole numbers; floor(n) = ceil(n) = n for n in Z
    elif op_type == "Not":
        value = _cast(value, BOOL)
    elif value.dtype == BOOL:
        if op_type == "Abs":  # |b| = b for b in {0, 1}
            return value
        if op_type in ("Neg", "Sign"):
            raise TypeError(f"{op_type} is not defined for booleans")
    elif value.dtype == U32 and op_type == "Neg":
        return _binary("Sub", 0, value)  # ONNX Neg has no uint32 kernel; -x = 0 - x = 2^32 - x mod 2^32
    # y = f(x) elementwise, same shape
    return Traced(_graph.current.op(op_type, [value.name]), value.shape, value.dtype)


# Turn `axis` (None, int or sequence, possibly negative) into a list of logical axes.
def _normalize_axes(value: Traced, axis: Axis) -> list[int]:
    if axis is None:
        return list(range(value.ndim))  # None: every axis 0..n-1
    return [int(dim) % value.ndim for dim in _int_list(axis)]  # negative axes count from the end: a -> a mod n


def _batch_const(constant: ConstantLike, batch_ref: Traced) -> Traced:
    """Turn an eager constant into a traced value with the batch axis of `batch_ref`."""
    constant = np.asarray(constant)
    # B is only known at run time: read it from `batch_ref` and Expand the constant to (B, *shape).
    batch_size = _graph.current.op("Shape", [batch_ref.name], start=0, end=1)  # [B]
    # [B, *shape]
    target_shape = _graph.current.op("Concat", [batch_size, _graph.current.const(list(constant.shape), I64)], axis=0)
    constant_name = _graph.current.const(constant[None], _canonical_dtype(constant.dtype))  # stored as (1, *shape)
    # (1, *shape) -> (B, *shape): the same constant in every batch row
    return Traced(_graph.current.op("Expand", [constant_name, target_shape]), constant.shape, _canonical_dtype(constant.dtype))


def _reshape_empty(name: str, batch_size: str, shape: Sequence[int]) -> str:
    """Reshape the value `name` of an array without elements to (B, *shape), batch_size naming the int64 tensor [B].

    The usual targets do not work there: ONNX reads a 0 as "copy this dimension" unless allowzero is set (which
    makes every 0 literal, the batch one too), and it cannot infer a -1 next to a 0.
    """
    target = _graph.current.op("Concat", [batch_size, _graph.current.const(list(shape), I64)], axis=0)
    return _graph.current.op("Reshape", [name, target], allowzero=1)


# Helpers used by the jnp functions to decide between computing eagerly and recording.
def _first_traced(*values: object) -> Traced | None:
    return next((value for value in values if isinstance(value, Traced)), None)


# Like isinstance(value, Traced), but also looks inside nested lists and tuples.
def _contains_traced(value: object) -> bool:
    if isinstance(value, Traced):
        return True
    return isinstance(value, (list, tuple)) and builtins.any(_contains_traced(element) for element in value)


def _with_vjp(value: Array, primals: Sequence[Traced], vjp: Callable[[Traced], Sequence[ArrayLike | None]]) -> Traced:
    """`value` (computed without a gradient path, e.g. from stop_gradient copies) whose gradient is given by a rule.

    vjp(cotangent) returns the cotangent of each of `primals`. The rule is written with jaxort ops, so its
    result can be differentiated again (hessian).
    """
    value = cast(Traced, value)  # computed from traced primals
    output = Traced(_graph.current.op("Identity", [value.name]), value.shape, value.dtype)
    # y = value; in reverse mode x_bar_i = vjp(y_bar)[i] instead of the chain rule through value
    _graph.current.custom_vjps[output.name] = ([primal.name for primal in primals], vjp)
    return output


# Shape queries work on traced values too, because shapes are static.
def isscalar(x: ArrayLike) -> bool:
    if isinstance(x, Traced):
        return x.ndim == 0
    return np.isscalar(x) or (isinstance(x, np.ndarray) and x.ndim == 0)


def ndim(x: ArrayLike) -> int:
    return x.ndim if isinstance(x, Traced) else np.ndim(x)


def shape(x: ArrayLike) -> Shape:
    return x.shape if isinstance(x, Traced) else np.shape(x)


# An Identity node whose output the autodiff pass is told to treat as constant.
def _stop_gradient[V: ArrayLike](value: V) -> V:
    if not isinstance(value, Traced):
        return value
    output = Traced(_graph.current.op("Identity", [value.name]), value.shape, value.dtype)
    _graph.current.no_grad.add(output.name)  # y = x with dy/dx := 0
    return cast("V", output)
