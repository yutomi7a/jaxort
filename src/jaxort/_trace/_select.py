"""`jnp.where` and the functions that only select values."""
from __future__ import annotations

from typing import cast

import numpy as np

from . import _graph
from ._array import Traced, _as_constant
from ._primitives import _as_input, _cast, _first_traced, _promote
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
    # One Where: -0.0 is not kept where onnxruntime's Where turns it into +0.0, as jax-js does not keep it elsewhere
    # either. Keeping it took three Where nodes, an Equal, an Xor and a Mul, about 10% of memo's nodes (ADR 0002).
    condition = _as_input(c, BOOL, len(shape))
    output = _graph.current.op("Where", [condition, _as_input(a, select_dtype, len(shape)), _as_input(b, select_dtype, len(shape))])
    return _cast(Traced(output, shape, select_dtype), dtype)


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
