"""jnp elementwise math functions."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np

from . import _graph
from ._array import Traced, _as_constant
from ._primitives import _as_input, _batch_const, _binary, _cast, _first_traced, _promote, _stop_gradient, _unary, _with_vjp
from ._select import where
from ._shaping import array, broadcast_to
from ._types import Array, ArrayLike, BOOL, F32, I32, _NamedFunction

F64 = np.dtype("float64")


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


# Logarithms and powers with a base other than e. Each value is computed in float64 and rounded once to float32, so
# exact results stay exact: log2(8) = 3, log10(1000) = 3, exp2(10) = 1024, cbrt(27) = 3. log(x) / log(2) in float32 is
# 1 ulp off at many points. jax-js computes float64 on WebAssembly; on WebGPU, which has none, these are computed in
# float32. The gradients are the plain formulas of float32 values.
def _constant_in_float64(numpy_func: _NamedFunction, *operands: ArrayLike) -> Array:
    return _as_constant(numpy_func(*[np.asarray(operand, np.float64) for operand in operands]))


# Only tells the type checker that every ArrayLike supports the operators (Python scalars give Python results).
def _operand(x: ArrayLike) -> Array:
    return cast("Array", x)


def _float_traced(x: Traced) -> Traced:
    return x if x.dtype.kind == "f" else _cast(x, F32)  # Z -> R


def _scaled_in_float64(op_type: str, x: Traced, scale: float) -> Traced:
    """float32(scale * op(float64(x))) as one rounding."""
    result = _unary(op_type, _cast(_float_traced(x), F64))
    return _cast(_binary("Mul", result, np.float64(scale), force=F64), F32)


def log2(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _constant_in_float64(np.log2, x)
    # d/dx log2(x) = 1 / (x ln 2)
    return _with_vjp(_scaled_in_float64("Log", _stop_gradient(x), 1 / np.log(2)), [x], lambda cotangent: [cotangent / (x * np.log(2))])


def log10(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _constant_in_float64(np.log10, x)
    # d/dx log10(x) = 1 / (x ln 10)
    return _with_vjp(_scaled_in_float64("Log", _stop_gradient(x), 1 / np.log(10)), [x], lambda cotangent: [cotangent / (x * np.log(10))])


def exp2(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _constant_in_float64(np.exp2, x)
    # 2^x = e^(x ln 2) in float64: x ln 2 is not rounded to float32 first, which would give 2^10 = 1023.9999
    scaled = _binary("Mul", _cast(_float_traced(_stop_gradient(x)), F64), np.float64(np.log(2)), force=F64)
    value = _cast(_unary("Exp", scaled), F32)
    return _with_vjp(value, [x], lambda cotangent: [cotangent * exp2(x) * np.log(2)])  # d/dx 2^x = 2^x ln 2


def cbrt(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _constant_in_float64(np.cbrt, x)
    wide = _cast(_float_traced(_stop_gradient(x)), F64)
    root = _binary("Pow", _unary("Abs", wide), np.float64(1 / 3), force=F64)  # |x|^(1/3)
    signed = _binary("Mul", root, _unary("Sign", wide), force=F64)  # sign(x) |x|^(1/3), +0 for 0 and nan for nan
    value = where(_float_traced(_stop_gradient(x)) == 0, _float_traced(_stop_gradient(x)), _cast(signed, F32))  # keep -0
    # d/dx cbrt(x) = 1 / (3 cbrt(x)^2), infinite at 0
    return _with_vjp(value, [x], lambda cotangent: [cotangent / (3.0 * cbrt(x) * cbrt(x))])


def _traced_pair(x1: ArrayLike, x2: ArrayLike) -> tuple[Traced, Traced]:
    """Both operands as traced float32 arrays of their common shape (a constant gets the batch axis of the other)."""
    reference = cast(Traced, _first_traced(x1, x2))
    shape = np.broadcast_shapes(np.shape(x1) if not isinstance(x1, Traced) else x1.shape, np.shape(x2) if not isinstance(x2, Traced) else x2.shape)
    operands = [_float_traced(operand) if isinstance(operand, Traced) else _batch_const(np.asarray(operand, np.float32), reference)
                for operand in (x1, x2)]
    a, b = (cast(Traced, broadcast_to(operand, shape)) for operand in operands)
    return a, b


# log(e^a + e^b) without overflow: max(a, b) + log1p(e^-|a - b|). Both operands are made traced arrays of one shape so the
# derivative rule can return one cotangent for each. JAX's rule, which also holds at a = b (one half each): d/da is the
# logistic function of a - b, and d/db that of b - a (times ln 2 in base 2).
def _logaddexp(x1: ArrayLike, x2: ArrayLike, base2: bool) -> Array:
    a, b = _traced_pair(x1, x2)
    exponential = exp2 if base2 else exp
    a0, b0 = _stop_gradient(a), _stop_gradient(b)
    delta = a0 - b0
    tail = exponential(-abs(delta))
    # nan delta: both infinite with the same sign (the sum is that infinity) or a nan operand
    value = where(isnan(delta), a0 + b0, maximum(a0, b0) + (log1p(tail) / np.log(2) if base2 else log1p(tail)))

    def vjp(cotangent: Traced) -> list[Array]:
        from ._special import _sigmoid  # _special imports this module
        scale = np.log(2) if base2 else 1.0
        return [cotangent * _sigmoid((a - b) * scale), cotangent * _sigmoid((b - a) * scale)]
    return _with_vjp(value, [a, b], vjp)


def logaddexp(x1: ArrayLike, x2: ArrayLike) -> Array:
    if _first_traced(x1, x2) is None:
        return _constant_in_float64(np.logaddexp, x1, x2)
    return _logaddexp(x1, x2, base2=False)


def logaddexp2(x1: ArrayLike, x2: ArrayLike) -> Array:
    if _first_traced(x1, x2) is None:
        return _constant_in_float64(np.logaddexp2, x1, x2)
    return _logaddexp(x1, x2, base2=True)


# Sign, copysign, atan2 and hypot. Their results are computed in float64 and rounded once, where that makes them exact
# (float32 operands have no overflow, underflow or cancellation problem in float64).
def signbit(x: ArrayLike) -> Array:
    """True for negative numbers and for -0. Unlike JAX it cannot see the sign of a nan: that gives False."""
    if not isinstance(x, Traced):
        return _as_constant(np.signbit(x))
    if x.dtype == BOOL:
        return x & False
    if x.dtype.kind != "f":
        return x < 0
    return where(x == 0, 1.0 / where(x == 0, x, 1.0) < 0, x < 0)  # 1 / -0 = -inf


def copysign(x1: ArrayLike, x2: ArrayLike) -> Array:
    if _first_traced(x1, x2) is None:
        return _as_constant(np.copysign(x1, x2))
    magnitude = abs(_float_traced(x1) if isinstance(x1, Traced) else np.asarray(x1, np.float32))
    return where(signbit(x2), -magnitude, magnitude)  # as JAX: the gradient is that of |x1| or -|x1|


def _hypot_directions(a: Traced, b: Traced) -> tuple[Array, Array, Array]:
    """(r, a / r, b / r) for r = hypot(a, b), with JAX's value sign(a) for a / r when a is infinite and b finite.

    a / r is computed as (a / m) / hypot(a / m, b / m) with m = max(|a|, |b|): the same value, but its hypot lies in
    [1, sqrt 2]. With r itself, r overflowed for legs above 2.4e38, and a / r was 0 at (3e38, 3e38), where it is 0.707.
    The derivatives of the two directions (second derivatives of hypot) are given by their closed forms,
    d(a / r)/da = (b / r)^2 / r, d(a / r)/db = d(b / r)/da = -(a / r)(b / r) / r, d(b / r)/db = (a / r)^2 / r:
    differentiating a / r as a quotient gives 1 / r - a^2 / r^3, which cancels when |b| << |a| (d^2 hypot / da^2 at
    (-3, 1e-3) came out as 6e-8, not 3.7e-8)."""
    r = hypot(a, b)
    a_value, b_value = _stop_gradient(a), _stop_gradient(b)  # values only; the derivatives come from the rules below
    largest = maximum(abs(a_value), abs(b_value))
    # unscaled at the origin (a / r stays 0 / 0 = nan) and for an infinite leg (a finite a gets a / inf = 0, inf / inf
    # would be nan; the infinite one is set below)
    scale = where((largest == 0) | isinf(largest), 1.0, largest)
    scaled_a, scaled_b = a_value / scale, b_value / scale
    scaled_r = hypot(scaled_a, scaled_b)
    first_value, second_value = scaled_a / scaled_r, scaled_b / scaled_r
    first_value = where(isinf(a_value) & (abs(b_value) < np.inf), sign(a_value), first_value)
    second_value = where(isinf(b_value) & (abs(a_value) < np.inf), sign(b_value), second_value)
    first = _with_vjp(first_value, [a, b], lambda cotangent: [cotangent * (second * second / r), -cotangent * (first * second / r)])
    second = _with_vjp(second_value, [a, b], lambda cotangent: [-cotangent * (first * second / r), cotangent * (first * first / r)])
    return r, first, second


def hypot(x1: ArrayLike, x2: ArrayLike) -> Array:
    """sqrt(x1^2 + x2^2) without overflow: the squares are summed in float64 and the root rounded once. +-inf wins over nan."""
    if _first_traced(x1, x2) is None:
        return _constant_in_float64(np.hypot, x1, x2)
    a, b = _traced_pair(x1, x2)
    wide_a, wide_b = _cast(_stop_gradient(a), F64), _cast(_stop_gradient(b), F64)
    squares = _binary("Add", _binary("Mul", wide_a, wide_a, force=F64), _binary("Mul", wide_b, wide_b, force=F64), force=F64)
    root = _cast(_unary("Sqrt", squares), F32)
    value = where(isinf(a) | isinf(b), np.inf, root)

    def vjp(cotangent: Traced) -> list[Array]:
        _, first, second = _hypot_directions(a, b)  # d/da = a / r, d/db = b / r
        return [cotangent * first, cotangent * second]
    return _with_vjp(value, [a, b], vjp)


def _where64(condition: ArrayLike, if_true: ArrayLike, if_false: ArrayLike) -> Traced:
    """select(condition, a, b) for float64 values, which jnp.where does not take. The condition is traced."""
    mask = cast(Traced, condition)
    names = [_as_input(operand, F64, mask.ndim) for operand in (if_true, if_false)]
    return Traced(_graph.current.op("Where", [mask.name, *names]), mask.shape, F64)


def arctan2(x1: ArrayLike, x2: ArrayLike) -> Array:
    """Angle of the point (x2, x1) in [-pi, pi], with IEEE 754's results for zeros and infinities, rounded once from float64."""
    if _first_traced(x1, x2) is None:
        return _constant_in_float64(np.arctan2, x1, x2)
    y, x = _traced_pair(x1, x2)
    y0, x0 = _stop_gradient(y), _stop_gradient(x)
    ratio = _binary("Div", _cast(_unary("Abs", y0), F64), _cast(_unary("Abs", x0), F64), force=F64)  # |y| / |x|, inf for x = 0
    # onnxruntime has Atan for float32 only: take it of the rounded ratio, then one Newton step for tan(angle) = ratio in
    # float64, angle += (ratio cos - sin) / (cos + ratio sin), which squares the 1e-7 error of the first guess.
    # Reviewed and kept on 2026-12-28 (ADR 0002): a float64 Atan alone was 11 nodes fewer, but less accurate on jax-js
    # (1.9 ulp at most instead of 1.4 on WebAssembly; 346 ulp instead of 9 at the 99.9th percentile on WebGPU, which
    # has no float64)
    guess = _cast(_unary("Atan", _cast(ratio, F32)), F64)
    # cos = sin(pi/2 - guess), because onnxruntime-web has no float64 Cos (a Cos would save one node, with the same
    # results on jax-js; kept, ADR 0002)
    sine, cosine = _unary("Sin", guess), _unary("Sin", _binary("Sub", np.float64(np.pi / 2), guess, force=F64))
    numerator = _binary("Sub", _binary("Mul", ratio, cosine, force=F64), sine, force=F64)
    denominator = _binary("Add", cosine, _binary("Mul", ratio, sine, force=F64), force=F64)
    refined = _binary("Add", guess, _binary("Div", numerator, denominator, force=F64), force=F64)
    # angle of (|x|, |y|) in [0, pi/2]; 0 / 0 and inf / inf are the two points where the ratio is not defined, x = 0 gives pi / 2
    angle = _where64(isinf(_cast(ratio, F32)), np.float64(np.pi / 2), refined)
    angle = _where64((y0 == 0) & (x0 == 0), np.float64(0), _where64(isinf(y0) & isinf(x0), np.float64(np.pi / 4), angle))
    angle = _where64(signbit(x0), _binary("Sub", np.float64(np.pi), angle, force=F64), angle)  # x < 0, also -0: pi - angle
    # the sign of y, also -0, by a product: atan2(-0, +0) = -0
    direction = _binary("Sub", np.float64(1), _binary("Mul", _cast(cast(Traced, signbit(y0)), F64), np.float64(2), force=F64), force=F64)
    value = _cast(_binary("Mul", angle, direction, force=F64), F32)

    def vjp(cotangent: Traced) -> list[Array]:  # d/dy = x / r^2 and d/dx = -y / r^2, written with the unit vector as JAX does
        r, unit_y, unit_x = _hypot_directions(y, x)
        return [cotangent * (unit_x / r), -cotangent * (unit_y / r)]
    return _with_vjp(value, [y, x], vjp)


atan2 = arctan2


def fmod(x1: ArrayLike, x2: ArrayLike) -> Array:
    """Remainder with the sign of the dividend, like C's fmod (for floats nan when x2 = 0; for integers 0)."""
    if _first_traced(x1, x2) is None:
        with np.errstate(all="ignore"):
            return _as_constant(np.fmod(x1, x2))
    dtype = _promote(x1, x2)
    if dtype.kind in "iu":  # WebAssembly traps on a zero divisor, so divide by 1 there (JAX does too)
        divisor = where(x2 == 0, 1, x2)
        return _binary("Mod", x1, divisor, force=dtype, fmod=1)
    a, b = _traced_pair(x1, x2)
    # a - trunc(a / b) b. As in JAX, d/da = 1 and d/db = -trunc(a / b), which is -inf (not nan) for b = 0.
    value = _binary("Mod", _stop_gradient(a), _stop_gradient(b), force=F32, fmod=1)
    return _with_vjp(value, [a, b], lambda cotangent: [cotangent, -cotangent * trunc(a / b)])


def fmax(x1: ArrayLike, x2: ArrayLike) -> Array:
    """The larger of two numbers, ignoring a nan (nan only if both are nan)."""
    if _first_traced(x1, x2) is None:
        return _as_constant(np.fmax(x1, x2))
    return where((_operand(x1) > x2) | isnan(x2), x1, x2)


def fmin(x1: ArrayLike, x2: ArrayLike) -> Array:
    if _first_traced(x1, x2) is None:
        return _as_constant(np.fmin(x1, x2))
    return where((_operand(x1) < x2) | isnan(x2), x1, x2)


def trunc(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.trunc(x))
    return x if x.dtype.kind != "f" else where(x < 0, ceil(x), floor(x))  # toward zero


def rint(x: ArrayLike) -> Array:
    """Round to the nearest integer, ties to even; the result is a float32 also for integers."""
    if not isinstance(x, Traced):
        return _as_constant(np.rint(x))
    return round(_float_traced(x))


def fabs(x: ArrayLike) -> Array:
    return _as_constant(np.fabs(x)) if not isinstance(x, Traced) else abs(_float_traced(x))


def deg2rad(x: ArrayLike) -> Array:
    return _as_constant(np.deg2rad(x)) if not isinstance(x, Traced) else _float_traced(x) * (np.pi / 180)  # x * pi / 180


def rad2deg(x: ArrayLike) -> Array:
    return _as_constant(np.rad2deg(x)) if not isinstance(x, Traced) else _float_traced(x) * (180 / np.pi)


radians, degrees = deg2rad, rad2deg


def isposinf(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.isposinf(x))
    return x == np.inf if x.dtype.kind == "f" else x != x  # integers and booleans are never infinite


def isneginf(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.isneginf(x))
    return x == -np.inf if x.dtype.kind == "f" else x != x


def heaviside(x1: ArrayLike, x2: ArrayLike) -> Array:
    """0 for x1 < 0, x2 for x1 = 0, 1 for x1 > 0 and nan for nan."""
    if _first_traced(x1, x2) is None:
        return _as_constant(np.heaviside(x1, x2))
    return where(_operand(x1) < 0, 0.0, where(_operand(x1) > 0, 1.0, where(isnan(x1), x1, x2)))


# d/dx sinc(x) = (cos(pi x) - sinc(x)) / x. With x = n + r, n the nearest integer (a constant for the derivative) and
# r = x - n exact, cos(pi x) = (-1)^n cos(pi r) and sinc(x) = (-1)^n sin(pi r) / (pi x), so
# sinc'(x) = (-1)^n (cos(pi r) - sin(pi r) / (pi x)) / x. cos(pi x) in float32 rounded pi x first: sinc'(100.5) was off
# by 0.3%, sinc'(1e10) had the wrong sign and sinc'(3e38) was nan. cos(pi r) is taken as sin(pi (1/2 - |r|)) for
# |r| > 1/4, which keeps its relative accuracy near r = +-1/2 (0.5 - |r| is exact there). Dividing by x twice rather
# than by x^2 avoids overflow. Small x loses its digits to the subtraction: there the series of the derivative is used.
_SINC_SERIES = [(-1) ** k * 2 * k * np.pi ** (2 * k) / float(np.prod(np.arange(1.0, 2 * k + 2))) for k in range(1, 7)]


def _sinc_derivative(x: Traced) -> Array:
    small = abs(x) < 0.1
    squared, polynomial = x * x, _SINC_SERIES[-1]
    for coefficient in reversed(_SINC_SERIES[:-1]):
        polynomial = polynomial * squared + coefficient
    infinite = isinf(x)
    safe = where(small | infinite, 1.0, x)  # each branch on inputs where it is finite
    nearest = _stop_gradient(rint(safe))
    remainder = safe - nearest  # exact (Sterbenz), in [-1/2, 1/2]
    magnitude = abs(remainder)
    cos_pi_remainder = where(magnitude > 0.25, sin(np.pi * (0.5 - magnitude)), cos(np.pi * remainder))
    sign = where(fmod(nearest, 2.0) == 0, 1.0, -1.0)  # (-1)^n
    large = sign * (cos_pi_remainder - sin(np.pi * remainder) / (np.pi * safe)) / safe
    # the series: sum_k (-1)^k 2k pi^2k x^(2k-1) / (2k+1)!. At x = +0 it is -0, where JAX gives +0: until 2026-12-28
    # s - stop_gradient(s) made it +0 there, since onnxruntime's optimizer drops an Add of 0 (and so does jax-js);
    # agreement with JAX's signs of 0 is no longer a goal (ADR 0002).
    series = x * polynomial
    return where(small, series, where(infinite, 0.0, large))


def sinc(x: ArrayLike) -> Array:
    """sin(pi x) / (pi x), 1 at 0 and 0 at infinity. The value is sin(pi r) (-1)^n / (pi x) for x = n + r with n the nearest
    integer, computed in float64, so it is exactly 0 at the nonzero integers. The derivatives are exact at 0 as well."""
    if not isinstance(x, Traced):
        wide = np.asarray(x, np.float64)  # NumPy's own sinc(3) is 4e-17 and sinc(inf) is nan
        with np.errstate(all="ignore"):
            nearest = np.rint(wide)
            exact = (1 - 2 * np.abs(np.fmod(nearest, 2))) * np.sin(np.pi * (wide - nearest)) / (np.pi * wide)
        return _as_constant(np.where(wide == 0, 1.0, np.where(np.isinf(wide), 0.0, exact + 0.0)))
    x = _float_traced(x)
    wide = _cast(_stop_gradient(x), F64)
    nearest = _unary("Round", wide)  # ties to even
    remainder = _binary("Sub", wide, nearest, force=F64)  # exact, nan for an infinite x
    parity = _binary("Mod", nearest, np.float64(2), force=F64, fmod=1)  # -1, 0 or 1
    sign = _binary("Sub", np.float64(1), _binary("Mul", _unary("Abs", parity), np.float64(2), force=F64), force=F64)  # (-1)^n
    quotient = _binary("Div", _unary("Sin", _binary("Mul", remainder, np.float64(np.pi), force=F64)), _binary("Mul", wide, np.float64(np.pi), force=F64), force=F64)
    product = _binary("Mul", sign, quotient, force=F64)
    # a zero is +0 (JAX has no -0 here); nan at 0 (0 / 0) and at infinity
    product = _where64(_binary("Equal", product, np.float64(0), force=F64, output_dtype=BOOL), np.float64(0), product)
    value = _cast(product, F32)
    value = where(x == 0, 1.0, where(isinf(x), 0.0, value))
    return _with_vjp(value, [x], lambda cotangent: [cotangent * _sinc_derivative(x)])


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
