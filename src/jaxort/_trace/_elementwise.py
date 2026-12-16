"""jnp elementwise math functions."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np

from . import _graph
from ._array import Traced, _as_constant
from ._primitives import _binary, _cast, _first_traced, _promote, _stop_gradient, _unary
from ._select import where
from ._shaping import array
from ._types import Array, ArrayLike, BOOL, F32, I32, _NamedFunction


# Build a unary jnp function: NumPy for constants, one ONNX node for traced values.
# Ops other than Abs / Neg / Not / Floor / Ceil / Sign compute in float32.
def _ufunc(numpy_func: _NamedFunction, onnx_op: str) -> Callable[..., Array]:
    def ufunc(x: ArrayLike, *args: Any, **kwargs: Any) -> Array:
        if not isinstance(x, Traced):
            return _as_constant(numpy_func(x, *args, **kwargs))
        return _unary(onnx_op, x, float_only=onnx_op not in ("Abs", "Neg", "Not", "Floor", "Ceil", "Sign"))
    ufunc.__name__ = numpy_func.__name__
    return ufunc


exp, log, abs, sqrt, tanh, floor, ceil = (_ufunc(np.exp, "Exp"), _ufunc(np.log, "Log"), _ufunc(np.abs, "Abs"),
                                          _ufunc(np.sqrt, "Sqrt"), _ufunc(np.tanh, "Tanh"),
                                          _ufunc(np.floor, "Floor"), _ufunc(np.ceil, "Ceil"))
negative = _ufunc(np.negative, "Neg")
logical_not = _ufunc(np.logical_not, "Not")


# ONNX Round has no `decimals`, so scale up, round, and scale back down.
def round(x: ArrayLike, decimals: int = 0) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.round(x, decimals))
    if x.dtype == BOOL:
        raise TypeError("jnp.round is not defined for booleans")
    if x.dtype.kind in "iu" and decimals >= 0:
        return x
    if decimals:
        return _unary("Round", _cast(x, F32) * 10.0 ** decimals) / 10.0 ** decimals
    return _unary("Round", x, float_only=True)


# Functions without a dedicated ONNX op are written in terms of other operations.
#
# log1p and expm1 must stay accurate for |x| << 1, where log(1 + x) and exp(x) - 1 lose most digits:
# u = 1 + x (or exp(x)) is rounded to float32, so the small part of x is lost before log / subtraction.
# The values use the classic compensation (Goldberg 1991 for log1p, Kahan for expm1): log(u) and u - 1
# are computed from the same rounded u, so multiplying by x / (u - 1) (or x / log(u)) cancels that rounding.
# Gradients come from the plain formulas, whose derivatives 1 / (1 + x) and exp(x) are accurate
# (see _with_plain_gradient).
def _with_plain_gradient(accurate: ArrayLike, plain: Array) -> Array:
    """Value of `accurate` (built from stop_gradient(x)), gradient of `plain`.

    plain - stop_gradient(plain) is exactly 0 for finite values, so finite results are exactly `accurate`.
    Where `plain` is not finite (inf, nan: outside the domain or overflow), the plain value is returned.
    Both `where` branches pass their gradient to the same `plain` node, so no 0 * inf gradient appears.
    """
    plain_value = _stop_gradient(plain)
    return where(isfinite(plain_value), accurate + (plain - plain_value), plain)


def _compensated_log1p(x: Traced) -> Array:
    shifted = 1 + x
    rounded_x = shifted - 1
    exact = rounded_x == 0  # 1 + x rounded to 1: log1p(x) = x to float32 precision
    safe_denominator = where(exact, 1.0, rounded_x)
    return where(exact, x, log(shifted) * (x / safe_denominator))


def _compensated_expm1(x: Traced) -> Array:
    exp_x = exp(x)
    rounded = exp_x - 1
    tiny = rounded == 0          # exp(x) rounded to 1: expm1(x) = x
    saturated = rounded == -1    # exp(x) underflowed to 0: expm1(x) = -1
    # Above x = 1 the plain difference is already accurate (and log(exp(x)) would overflow first).
    plain_is_fine = tiny | saturated | (x > 1)
    safe_log = where(plain_is_fine, 1.0, log(exp_x))
    corrected = where(plain_is_fine, rounded, rounded * (x / safe_log))
    return where(tiny, x, where(saturated, -1.0, corrected))


def log1p(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.log1p(x))
    x = x if x.dtype.kind == "f" else _cast(x, F32)
    return _with_plain_gradient(_compensated_log1p(_stop_gradient(x)), log(1 + x))


def expm1(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.expm1(x))
    x = x if x.dtype.kind == "f" else _cast(x, F32)
    return _with_plain_gradient(_compensated_expm1(_stop_gradient(x)), exp(x) - 1)


sin, cos, sign = _ufunc(np.sin, "Sin"), _ufunc(np.cos, "Cos"), _ufunc(np.sign, "Sign")


def square(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.square(x))
    if x.dtype == BOOL:  # as in JAX, the square of a boolean is an int32
        x = _cast(x, I32)
    return x * x


def reciprocal(x: ArrayLike) -> Array:
    return 1.0 / x if isinstance(x, Traced) else _as_constant(np.reciprocal(np.asarray(x, dtype=F32)))


# Same criterion as NumPy: |a - b| <= atol + rtol * |b|.
def isclose(a: ArrayLike, b: ArrayLike, rtol: float = 1e-5, atol: float = 1e-8, equal_nan: bool = False) -> Array:
    if _first_traced(a, b) is None:
        return _as_constant(np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan))
    # Compare as floats, as JAX does: integers could wrap around and booleans cannot be subtracted.
    dtype = _promote(a, b)
    a, b = cast("Array", a), cast("Array", b)  # at least one is traced, and it handles the other operand
    if dtype.kind != "f":
        a, b = array(a).astype(F32), array(b).astype(F32)
    return abs(a - b) <= atol + rtol * abs(b)


def maximum(a: ArrayLike, b: ArrayLike) -> Array:
    return _as_constant(np.maximum(a, b)) if _first_traced(a, b) is None else _binary("Max", a, b)


def minimum(a: ArrayLike, b: ArrayLike) -> Array:
    return _as_constant(np.minimum(a, b)) if _first_traced(a, b) is None else _binary("Min", a, b)


# Both spellings of the bounds are accepted (a_min / a_max and min / max).
def clip(x: ArrayLike, a_min: ArrayLike | None = None, a_max: ArrayLike | None = None, min: ArrayLike | None = None,
         max: ArrayLike | None = None) -> Array:
    lower = a_min if a_min is not None else min
    upper = a_max if a_max is not None else max
    if not isinstance(x, Traced):
        return _as_constant(np.clip(x, lower, upper))
    if lower is not None:
        x = maximum(x, lower)
    if upper is not None:
        x = minimum(x, upper)
    return x


def errstate(**kwargs: Any) -> np.errstate:
    return np.errstate(**kwargs)


# IsNaN / IsInf are only defined on floating-point tensors, hence the cast.
def isnan(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.isnan(x))
    return Traced(_graph.current.op("IsNaN", [_cast(x, F32).name]), x.shape, BOOL)


def isinf(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.isinf(x))
    return Traced(_graph.current.op("IsInf", [_cast(x, F32).name]), x.shape, BOOL)


def isfinite(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.isfinite(x))
    return ~(isnan(x) | isinf(x))
