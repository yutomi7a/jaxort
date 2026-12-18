"""jnp elementwise math functions."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np

from . import _graph
from ._array import Traced, _as_constant
from ._primitives import _binary, _cast, _first_traced, _promote, _stop_gradient, _unary, _with_vjp
from ._select import where
from ._shaping import array
from ._types import Array, ArrayLike, BOOL, F32, I32, _NamedFunction


# Build a unary jnp function: NumPy for constants, one ONNX node for traced values.
# Ops other than Abs / Neg / Not / Floor / Ceil / Sign compute in float32.
def _ufunc(numpy_func: _NamedFunction, onnx_op: str) -> Callable[..., Array]:
    def ufunc(x: ArrayLike, *args: Any, **kwargs: Any) -> Array:
        if not isinstance(x, Traced):
            return _as_constant(numpy_func(x, *args, **kwargs))  # f(x) evaluated now
        # y = f(x) elementwise, one ONNX node
        return _unary(onnx_op, x, float_only=onnx_op not in ("Abs", "Neg", "Not", "Floor", "Ceil", "Sign"))
    ufunc.__name__ = numpy_func.__name__
    return ufunc


# e^x, ln x, |x|, sqrt(x), tanh x, floor x (largest integer <= x), ceil x (smallest integer >= x).
exp, log, abs, sqrt, tanh, floor, ceil = (_ufunc(np.exp, "Exp"), _ufunc(np.log, "Log"), _ufunc(np.abs, "Abs"),
                                          _ufunc(np.sqrt, "Sqrt"), _ufunc(np.tanh, "Tanh"),
                                          _ufunc(np.floor, "Floor"), _ufunc(np.ceil, "Ceil"))
negative = _ufunc(np.negative, "Neg")  # -x
logical_not = _ufunc(np.logical_not, "Not")  # not bool(x)


# ONNX Round has no `decimals`, so scale up, round, and scale back down.
def round(x: ArrayLike, decimals: int = 0) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.round(x, decimals))
    if x.dtype == BOOL:
        raise TypeError("jnp.round is not defined for booleans")
    if x.dtype.kind in "iu" and decimals >= 0:
        return x  # integers are already multiples of 10^-d
    if decimals:
        # round(x * 10^d) / 10^d, half to even
        return _unary("Round", _cast(x, F32) * 10.0 ** decimals) / 10.0 ** decimals
    return _unary("Round", x, float_only=True)  # nearest integer, ties to even (round(0.5) = 0, round(1.5) = 2)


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
    plain_value = _stop_gradient(plain)  # p0 = p with d(p0)/dx = 0
    # value: a + (p - p0) = a; derivative: 0 + dp/dx - 0 = dp/dx
    return where(isfinite(plain_value), accurate + (plain - plain_value), plain)


def _compensated_log1p(x: Traced) -> Array:
    shifted = 1 + x  # u = fl(1 + x)
    rounded_x = shifted - 1  # x' = u - 1 (exact for u in [1/2, 2], Sterbenz): the x that u actually represents
    # 1 + x rounded to 1: log1p(x) = x to float32 precision; then log(1 + x) = x - x^2/2 + ... = x to within ulp
    exact = rounded_x == 0
    safe_denominator = where(exact, 1.0, rounded_x)  # avoid 0 / 0 in the unused branch
    # log1p(x) = log(u) * x / x': log(u) / x' varies slowly, so the error of x' vs x cancels
    return where(exact, x, log(shifted) * (x / safe_denominator))


def _compensated_expm1(x: Traced) -> Array:
    exp_x = exp(x)  # u = fl(e^x)
    rounded = exp_x - 1  # u - 1, exact for u in [1/2, 2] (Sterbenz)
    tiny = rounded == 0          # exp(x) rounded to 1: expm1(x) = x; -2^-25 < x < 2^-24
    # exp(x) underflowed to 0: expm1(x) = -1; -1 + e^x rounds to -1 once e^x < 2^-25, i.e. x < about -17.3
    saturated = rounded == -1
    # Above x = 1 the plain difference is already accurate (and log(exp(x)) would overflow first).
    # x > 1: u / (u - 1) < e / (e - 1) = 1.58, so u - 1 is about as accurate as u
    plain_is_fine = tiny | saturated | (x > 1)
    # log(u): the x that u actually represents; 1.0 avoids 0 / 0 in the unused branch
    safe_log = where(plain_is_fine, 1.0, log(exp_x))
    corrected = where(plain_is_fine, rounded, rounded * (x / safe_log))  # expm1(x) = (u - 1) * x / log(u) (Kahan)
    # expm1(x) = x + O(x^2) when tiny; -1 + e^x = -1 when saturated
    return where(tiny, x, where(saturated, -1.0, corrected))


def log1p(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.log1p(x))
    x = x if x.dtype.kind == "f" else _cast(x, F32)  # Z -> R
    # value: compensated log1p; gradient: d/dx log(1 + x) = 1 / (1 + x)
    return _with_plain_gradient(_compensated_log1p(_stop_gradient(x)), log(1 + x))


def expm1(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.expm1(x))
    x = x if x.dtype.kind == "f" else _cast(x, F32)  # Z -> R
    # value: compensated expm1; gradient: d/dx (e^x - 1) = e^x
    return _with_plain_gradient(_compensated_expm1(_stop_gradient(x)), exp(x) - 1)


# sin x, cos x, sign x in {-1, 0, 1} (nan for nan)
sin, cos, sign = _ufunc(np.sin, "Sin"), _ufunc(np.cos, "Cos"), _ufunc(np.sign, "Sign")

# 1 / sqrt(x) for the derivatives of the inverse trigonometric functions. Its own derivative is JAX's -rsqrt(x) / (2 x), which
# is -inf at x = 0 (the second derivative of arcsin at 1), where the derivative of 1 / sqrt(x) by the chain rule is nan.
def _rsqrt(x: ArrayLike) -> Array:
    traced = cast(Traced, x)  # the derivative rules call it on traced values
    return _with_vjp(1.0 / sqrt(_stop_gradient(traced)), [traced], lambda cotangent: [cotangent * -0.5 * _rsqrt(traced) / traced])


# The other trigonometric and hyperbolic functions, one ONNX node each (the derivatives are in _ad/_rules.py).
tan, sinh, cosh = _ufunc(np.tan, "Tan"), _ufunc(np.sinh, "Sinh"), _ufunc(np.cosh, "Cosh")
arcsin = asin = _ufunc(np.arcsin, "Asin")  # in [-pi/2, pi/2]; nan outside [-1, 1]
arccos = acos = _ufunc(np.arccos, "Acos")  # in [0, pi]; nan outside [-1, 1]
arctan = atan = _ufunc(np.arctan, "Atan")  # in (-pi/2, pi/2)
arcsinh = asinh = _ufunc(np.arcsinh, "Asinh")
arccosh = acosh = _ufunc(np.arccosh, "Acosh")  # nan below 1
arctanh = atanh = _ufunc(np.arctanh, "Atanh")  # +-inf at +-1, nan outside


def square(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.square(x))
    if x.dtype == BOOL:  # as in JAX, the square of a boolean is an int32
        x = _cast(x, I32)
    return x * x  # x^2 = x * x (one rounding, like lax.integer_pow(x, 2))


def reciprocal(x: ArrayLike) -> Array:
    # 1 / x in float32
    return 1.0 / x if isinstance(x, Traced) else _as_constant(np.reciprocal(np.asarray(x, dtype=F32)))


# Same criterion as NumPy: |a - b| <= atol + rtol * |b|.
def isclose(a: ArrayLike, b: ArrayLike, rtol: float = 1e-5, atol: float = 1e-8, equal_nan: bool = False) -> Array:
    if _first_traced(a, b) is None:
        return _as_constant(np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan))
    # Compare as floats, as JAX does: integers could wrap around and booleans cannot be subtracted.
    dtype = _promote(a, b)
    a, b = cast("Array", a), cast("Array", b)  # at least one is traced, and it handles the other operand
    if dtype.kind != "f":
        a, b = array(a).astype(F32), array(b).astype(F32)  # Z -> R, so a - b cannot wrap around
    return abs(a - b) <= atol + rtol * abs(b)  # |a - b| <= atol + rtol |b| (not symmetric in a and b)


def maximum(a: ArrayLike, b: ArrayLike) -> Array:
    return _as_constant(np.maximum(a, b)) if _first_traced(a, b) is None else _binary("Max", a, b)  # max(a, b)


def minimum(a: ArrayLike, b: ArrayLike) -> Array:
    return _as_constant(np.minimum(a, b)) if _first_traced(a, b) is None else _binary("Min", a, b)  # min(a, b)


# Both spellings of the bounds are accepted (a_min / a_max and min / max).
def clip(x: ArrayLike, a_min: ArrayLike | None = None, a_max: ArrayLike | None = None, min: ArrayLike | None = None,
         max: ArrayLike | None = None) -> Array:
    lower = a_min if a_min is not None else min
    upper = a_max if a_max is not None else max
    if not isinstance(x, Traced):
        return _as_constant(np.clip(x, lower, upper))
    if lower is not None:
        x = maximum(x, lower)  # x <- max(x, lo)
    if upper is not None:
        x = minimum(x, upper)  # x <- min(x, hi), so clip(x) = min(max(x, lo), hi)
    return x


def errstate(**kwargs: Any) -> np.errstate:
    return np.errstate(**kwargs)


# IsNaN / IsInf are only defined on floating-point tensors, hence the cast.
def isnan(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.isnan(x))
    return Traced(_graph.current.op("IsNaN", [_cast(x, F32).name]), x.shape, BOOL)  # x != x


def isinf(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.isinf(x))
    return Traced(_graph.current.op("IsInf", [_cast(x, F32).name]), x.shape, BOOL)  # |x| = inf


def isfinite(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.isfinite(x))
    return ~(isnan(x) | isinf(x))  # x in R: not nan and not +-inf
