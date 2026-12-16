"""`jnp.where` and the functions that only select values."""
from __future__ import annotations

from typing import cast

import numpy as np

from . import _graph
from ._array import Traced, _as_constant
from ._primitives import _add_leading_axes, _as_input, _cast, _first_traced, _promote, _stop_gradient, _with_vjp
from ._shaping import broadcast_to
from ._types import Array, ArrayLike, BOOL, F32, I32, I64, U32


# Elementwise selection: c ? a : b, with broadcasting and the same weak-scalar rule as _binary.
def where(c: ArrayLike, a: ArrayLike, b: ArrayLike) -> Array:
    if _first_traced(c, a, b) is None:
        return _as_constant(np.where(c, a, b))  # out_i = c_i ? a_i : b_i
    dtype = _promote(a, b)
    c_shape = c.shape if isinstance(c, Traced) else np.shape(c)
    a_shape = a.shape if isinstance(a, Traced) else np.shape(a)
    b_shape = b.shape if isinstance(b, Traced) else np.shape(b)
    shape = np.broadcast_shapes(c_shape, a_shape, b_shape)  # common broadcast shape of c, a, b

    select_dtype = {BOOL: I32, U32: I64}.get(dtype, dtype)  # onnxruntime has no Where kernel for bool or uint32
    # onnxruntime (CPU and web) fills the unpicked places of each operand with 0 and merges with
    # x != 0 ? x : y, so -0.0 picked from the first operand (X) becomes +0.0. The second operand (Y) is
    # copied exactly only when both selections are full vectors; when broadcasting makes one of them a
    # scalar along the last axis, a -0.0 scalar is lost from either side. JAX keeps -0.0.
    keep_negative_zero = dtype.kind == "f" and (_may_be_negative_zero(a) or _may_be_negative_zero(b))
    if keep_negative_zero and c_shape != shape:
        # A condition of the full output shape makes both selections full vectors.
        c = broadcast_to(_cast(c, BOOL), shape) if isinstance(c, Traced) else np.broadcast_to(np.asarray(c, bool), shape)
    condition = _as_input(c, BOOL, len(shape))
    if not keep_negative_zero or not _may_be_negative_zero(a):
        # out = c ? a : b (no -0.0 at stake)
        output = _graph.current.op("Where", [condition, _as_input(a, select_dtype, len(shape)), _as_input(b, select_dtype, len(shape))])
        return _cast(Traced(output, shape, select_dtype), dtype)
    if isinstance(c, Traced):
        traced_condition = _add_leading_axes(_cast(c, BOOL), len(shape))
        # not c = c xor True
        inverted = _graph.current.op("Xor", [traced_condition.name, _graph.current.const(np.bool_(True))])
        _graph.current.value_specs.setdefault(inverted, (traced_condition.shape, BOOL))
    else:
        inverted = _graph.current.const(np.logical_not(np.asarray(c, bool)), BOOL)  # not c
    # Xor rather than Not: onnxruntime's NotWhereFusion turns Where(Not(c), b, a) back into Where(c, a, b).
    if not _may_be_negative_zero(b):
        # Swap the operands so that the one that may be -0.0 is in the exact Y slot.
        # c ? a : b = (not c) ? b : a, with a in the exact Y slot
        return Traced(_graph.current.op("Where", [inverted, _as_input(b, dtype, len(shape)), _as_input(a, dtype, len(shape))]), shape, dtype)
    # Both may be -0.0. picked = Where(c, a, b) is wrong only for -0.0 from a, swapped = Where(!c, b, a) only
    # for -0.0 from b, so where picked is 0 the right sign is the sign of picked * swapped. The final Where
    # only puts nonzero values in X. The value is built from stop_gradient copies and the gradient is the
    # usual one of where (picked * swapped would give 0 at zeros).
    a_value, b_value = _as_input(_stop_gradient(a), dtype, len(shape)), _as_input(_stop_gradient(b), dtype, len(shape))
    picked = _graph.current.op("Where", [condition, a_value, b_value])  # p = c ? a : b, except that a = -0.0 gives +0.0
    # s = (not c) ? b : a, except that b = -0.0 gives +0.0
    swapped = _graph.current.op("Where", [inverted, b_value, a_value])
    is_zero = _graph.current.op("Equal", [picked, _graph.current.const(np.float32(0.0))])  # p = 0 (either sign)
    nonzero = _graph.current.op("Xor", [is_zero, _graph.current.const(np.bool_(True))])  # p != 0
    # p != 0 ? p : p * s; at zeros sign(p * s) = sign(p) * sign(s) = sign(the true pick)
    value = Traced(_graph.current.op("Where", [nonzero, picked, _graph.current.op("Mul", [picked, swapped])]), shape, dtype)
    primals = [operand for operand in (a, b) if isinstance(operand, Traced)]
    if not primals:
        return value

    def vjp(cotangent: Traced) -> list[Array]:
        from .._ad import _sum_to

        # a_bar = c ? y_bar : 0, b_bar = c ? 0 : y_bar
        grads = {id(a): where(c, cotangent, 0.0), id(b): where(c, 0.0, cotangent)}
        # sum over broadcast axes: the adjoint of broadcasting
        return [_sum_to(grads[id(primal)], primal.shape) for primal in primals]

    return _with_vjp(value, primals, vjp)


# Whether an operand of where can hold -0.0: any traced value, or a constant with a -0.0 element.
def _may_be_negative_zero(operand: ArrayLike) -> bool:
    if isinstance(operand, Traced):
        return True
    values = np.asarray(operand)
    # some element is 0 with sign bit 1, i.e. -0.0
    return values.dtype.kind == "f" and bool(np.any((values == 0) & np.signbit(values)))


# Replace NaN, then +inf, then -inf, one Where at a time. Integers cannot hold them.
def nan_to_num(x: ArrayLike, nan: float = 0.0, posinf: float | None = None, neginf: float | None = None) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.nan_to_num(np.asarray(x), nan=nan, posinf=posinf, neginf=neginf))
    if x.dtype != F32:
        return x
    float_max = float(np.finfo(np.float32).max)  # (2 - 2^-23) * 2^127 = 3.4028235e38
    nan_mask = Traced(_graph.current.op("IsNaN", [x.name]), x.shape, BOOL)  # x != x
    result = cast(Traced, where(nan_mask, nan, x))  # nan -> `nan` (default 0)
    posinf_mask = Traced(_graph.current.op("IsInf", [result.name], detect_negative=0), x.shape, BOOL)  # x = +inf
    # +inf -> `posinf` (default float32 max)
    result = cast(Traced, where(posinf_mask, float_max if posinf is None else posinf, result))
    neginf_mask = Traced(_graph.current.op("IsInf", [result.name], detect_positive=0), x.shape, BOOL)  # x = -inf
    # -inf -> `neginf` (default -float32 max)
    return where(neginf_mask, -float_max if neginf is None else neginf, result)
