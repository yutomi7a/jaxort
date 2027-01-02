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


def result_type(*args: Any, return_weak_type_flag: bool = False) -> Any:
    """`jnp.result_type` and `jax.dtypes.result_type`: the dtype that `args` (values, dtypes, or the Python types
    float, int and bool) promote to, as the operators promote them. A dtype, or a dtype and whether it is weak: as in
    JAX, it is where every strong argument is of a lower kind (bool < int < float), and a Python bool is not weak."""
    if not args:
        raise ValueError("at least one array or dtype is required")
    operands = [_operand(arg) for arg in args]
    representative = operands[0]  # the promotion so far
    for operand in operands[1:]:
        representative = np.zeros((), _promote(representative, operand))
    dtype = _dtype_of(representative)
    if not return_weak_type_flag:
        return dtype
    strong = [_KIND_RANK[_dtype_of(operand).kind] for operand in operands
              if not _is_weak(operand) or isinstance(operand, bool)]
    return dtype, dtype.kind != "b" and (not strong or _KIND_RANK[dtype.kind] > builtins.max(strong))


def _operand(arg: Any) -> Any:
    """An argument of result_type as a value: a weak scalar for the Python types, a strong 0-d array for a dtype."""
    if builtins.any(arg is python_type for python_type in (bool, int, float)):  # by identity: arg may be an array
        return arg()  # False, 0 or 0.0
    if isinstance(arg, (Traced, np.ndarray, np.generic, bool, int, float)):
        return arg
    return np.zeros((), np.dtype(arg))  # np.float32, "uint32", np.dtype(...)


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


def _shift_amount(amount: ArrayLike) -> tuple[ArrayLike, ArrayLike | None]:
    """Split a shift amount s into (min(s, 31), 1 if s is out of range [0, 32) else 0), both uint32.

    BitShift is only defined for amounts below 32. Shifting by 31 and then by the second part gives the
    results of XLA for any amount: 0 when s >= 32 or s < 0 (a negative amount wraps to a huge uint32).
    The second part is None when it is known to be 0."""
    if isinstance(amount, Traced):
        unsigned = _cast(amount, U32)
        # min(s, 32) >> 5 is 1 for s >= 32 and 0 below, without a comparison (onnxruntime has none for uint32).
        # Reviewed and kept on 2026-12-28 (ADR 0002): a comparison and a Cast would be two nodes too, and jax-js runs
        # Min and BitShift of uint32 as they are (check_edges.py shifts by amounts outside [0, 32)).
        return _binary("Min", unsigned, 31, force=U32), _binary("BitShift", _binary("Min", unsigned, 32, force=U32), 5, force=U32, direction="RIGHT")
    values = np.asarray(amount).astype(np.int64)
    out_of_range = (values < 0) | (values >= 32)
    return np.where(out_of_range, 31, values).astype(np.uint32), (out_of_range.astype(np.uint32) if out_of_range.any() else None)


def _shift(lhs: ArrayLike, rhs: ArrayLike, direction: str) -> Traced:
    """<< and >> on int32 and uint32, as in JAX: `>>` on int32 copies the sign bit, and an amount outside [0, 32)
    gives 0 (or the sign bit for `>>` on int32). ONNX BitShift only supports unsigned integers, so the work is done on uint32."""
    dtype = _promote(lhs, rhs)
    if dtype not in (U32, I32):
        raise NotImplementedError("<< and >> on traced values only support int32 and uint32")
    amount, overflow = _shift_amount(rhs)

    def shift_unsigned(value: ArrayLike) -> Traced:
        # LEFT: x * 2^s mod 2^32, RIGHT: floor(x / 2^s)
        shifted = _binary("BitShift", value, amount, force=U32, direction=direction)
        return shifted if overflow is None else _binary("BitShift", shifted, overflow, force=U32, direction=direction)

    if dtype == U32:
        return shift_unsigned(lhs)
    if direction == "LEFT":
        return _cast(shift_unsigned(lhs), I32)  # the same bits, read as int32
    # Arithmetic right shift: for negative x, ~(~x >> s) = floor(x / 2^s). `mask` is all ones for negative x.
    if isinstance(lhs, Traced):
        mask = _binary("Sub", 0, _binary("BitShift", lhs, 31, force=U32, direction="RIGHT"), force=U32)
        flipped = _binary("BitwiseXor", lhs, mask, force=U32)
    else:  # a constant value: only the amount is traced, so the mask is computed now
        signed = np.asarray(lhs).astype(np.int32)
        mask = (signed >> 31).astype(np.uint32)
        flipped = signed.astype(np.uint32) ^ mask
    return _cast(_binary("BitwiseXor", shift_unsigned(flipped), mask, force=U32), I32)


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
    (output,) = _with_group_vjp([cast(Traced, value)], primals, lambda cotangents: vjp(cast(Traced, cotangents[0])))
    return output  # computed from traced primals; the rule gets its cotangent only when it has one


def _with_group_vjp(values: Sequence[Traced], primals: Sequence[Traced],
                    vjp: Callable[[list[Traced | None]], Sequence[ArrayLike | None]]) -> list[Traced]:
    """`values` whose gradients are given together by one rule (`custom_vjp`), which need not be linear in each.

    vjp(cotangents) gets the cotangent of each of `values` (None for one that has none) and returns the cotangent of
    each of `primals`.
    """
    outputs = [Traced(_graph.current.op("Identity", [value.name]), value.shape, value.dtype) for value in values]
    names, primal_names = [output.name for output in outputs], [primal.name for primal in primals]
    # y_j = value_j; in reverse mode x_bar_i = vjp([y_bar_j ...])[i] instead of the chain rule through the values. The
    # backward pass meets the last output first, once every consumer of the outputs has given its cotangent, and
    # applies the rule there; the other outputs give nothing to the primals (their cotangents went to the rule).
    for name in names[:-1]:
        _graph.current.custom_vjps[name] = (primal_names, lambda cotangents: [], [name])
    _graph.current.custom_vjps[names[-1]] = (primal_names, vjp, names)
    return outputs


# dtype queries work on traced values too, by the type rather than the values. jaxort has no complex dtypes, so no
# traced value is complex.
def iscomplexobj(x: Any) -> bool:
    if isinstance(x, (complex, np.complexfloating)):
        return True
    if x is None or isinstance(x, (bool, int, float, str, np.generic, Traced)):
        return False
    dtype = getattr(x, "dtype", None)
    return np.issubdtype(dtype.type if dtype is not None else np.asarray(x).dtype.type, np.complexfloating)


def isrealobj(x: Any) -> bool:
    return not iscomplexobj(x)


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
