"""Implementations behind jax.nn and jax.scipy.special."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ._arithmetic import logical_or
from ._array import Traced, _as_constant
from ._elementwise import F64, _where64, abs, exp, floor, isinf, isnan, log, log1p, maximum, minimum, round, signbit, sin
from ._primitives import _binary, _cast, _first_traced, _stop_gradient, _unary, _with_vjp
from ._reductions import _reduce
from ._select import where
from ._shaping import array
from ._types import Array, ArrayLike, Axis, F32


# Implementations behind jax.nn and jax.scipy.special.
# sigma(x) = 1 / (1 + e^-x): one ONNX Sigmoid, which jax-js computes with its jax.nn.sigmoid, the same formula as JAX
# (within 2.1 ulp of float64 on WebAssembly). Its gradient is JAX's rule, sigma (1 - sigma), on the result (the VJP
# rule of Sigmoid). Until 2026-12-28 the formula was written out (five nodes and a rule of its own) because
# onnxruntime's Sigmoid kernel is a fast approximation, off by 17% at x = -15 and 0 from -18 on: in plain Python on
# onnxruntime it is that approximation now (ADR 0002).
def _sigmoid(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        with np.errstate(over="ignore"):  # e^-x = inf for x < -88.7 gives 0, as in JAX
            return _as_constant(1 / (1 + np.exp(-np.asarray(x, dtype=np.float32))))
    return _unary("Sigmoid", _cast(x, F32))


def _erf(x: ArrayLike) -> Array:
    if isinstance(x, Traced):
        return _unary("Erf", x, float_only=True)  # erf(x) = (2 / sqrt(pi)) int_0^x e^(-t^2) dt
    import math
    return _as_constant(np.vectorize(math.erf)(np.asarray(x, dtype=np.float64)))  # erf in float64, narrowed to float32


# erfcx(u) = e^(u^2) erfc(u) for u >= 1 as P(1 / u^2) / u, with XLA's float32 erfc coefficients (Cephes erfcf). Against
# float64 its relative error is below 4e-7 on [1, 2] and 1e-7 above; it tends to 1 / (sqrt(pi) u) and never underflows
# before u does. Below 1 it is not used (u is raised to 1 there to keep 1 / u finite).
_ERFCX_P = [2.326819970068386e-2, -1.387039388740657e-1, 3.687424674597105e-1, -5.824733027278666e-1,
            6.210004621745983e-1, -4.944515323274145e-1, 3.404879937665872e-1, -2.741127028184656e-1,
            5.638259427386472e-1]  # for 1 <= u < 2
_ERFCX_R = [-1.047766399936249e1, 1.297719955372516e1, -7.495518717768503e0, 2.921019019210786e0,
            -1.015265279202700e0, 4.218463358204948e-1, -2.820767439740514e-1, 5.641895067754075e-1]  # for u >= 2
_SQRT_HALF = np.float32(np.sqrt(0.5))
_SQRT_2 = np.float32(np.sqrt(2.0))
_INV_SQRT_2PI = np.float32(1 / np.sqrt(2 * np.pi))
_MINUS_TWO_OVER_SQRT_PI = np.float32(-2 / np.sqrt(np.pi))


def _polynomial(coefficients: list[float], value: Array) -> Array:
    result: Array = array(np.float32(coefficients[0]))
    for coefficient in coefficients[1:]:  # Horner: (c_0 y + c_1) y + ...
        result = result * value + np.float32(coefficient)
    return result


def _erfcx_large(u: Array) -> Array:
    u = maximum(u, 1.0)
    reciprocal = 1.0 / u
    reciprocal_squared = reciprocal * reciprocal
    return reciprocal * where(u < 2.0, _polynomial(_ERFCX_P, reciprocal_squared), _polynomial(_ERFCX_R, reciprocal_squared))


# e^(-s x^2) (s = 1/2 or 1) without rounding x^2 first: rounding it costs ~x^2 ulps (8e-6 relative for s = 1/2 at
# x = 12). x = hi + lo with hi holding the upper 12 bits (Veltkamp's split), so hi^2 is exact and x^2 = hi^2 + lo (2 hi
# + lo). From |x| = 16 on the result is 0 in float32, so |x| is capped there (which also keeps 4097 |x| finite).
def _exp_neg_scaled_square(x: Array, scale: float) -> Array:
    magnitude = minimum(abs(x), 16.0)
    scaled = magnitude * 4097.0
    high = scaled - (scaled - magnitude)
    low = magnitude - high
    return exp(-scale * (high * high)) * exp(-scale * (low * (high + magnitude)))


def _exp_neg_half_square(x: Array) -> Array:
    return _exp_neg_scaled_square(x, 0.5)


def _as_float32(x: ArrayLike) -> Array:
    return _cast(x, F32) if isinstance(x, Traced) else array(x).astype(F32)


# The standard normal CDF, as JAX's ndtr: 0.5 erfc(-x / sqrt 2), as 0.5 (1 - erf(u)) for |x| < sqrt 2 and from erfcx
# outside, e^(-x^2 / 2) erfcx(|x| / sqrt 2) / 2 (or 1 minus it for x > 0). 0.5 (1 + erf(x / sqrt 2)) alone has a
# relative error of 2.6e-4 at x = -4 and is 0 from x = -5.6 on, where the CDF is still 1e-8.
def _ndtr_value(value: Array) -> Array:
    magnitude = abs(value)
    small = 0.5 * (1.0 - _erf(minimum(maximum(-value * _SQRT_HALF, -1.0), 1.0)))
    tail = _exp_neg_half_square(value) * (0.5 * _erfcx_large(magnitude * _SQRT_HALF))  # ndtr(-|x|)
    result = where(magnitude < _SQRT_2, small, where(value < 0, tail, 1.0 - tail))
    return where(isnan(value), np.float32(np.nan), result)


def _ndtr(x: ArrayLike) -> Array:
    x = _as_float32(x)
    with np.errstate(all="ignore"):  # constants: NumPy evaluates the branches that `where` then drops
        result = _ndtr_value(_stop_gradient(x) if isinstance(x, Traced) else x)
    if not isinstance(x, Traced):
        return result
    # d/dx ndtr(x) = e^(-x^2 / 2) / sqrt(2 pi)
    return _with_vjp(result, [x], lambda cotangent: [cotangent * _INV_SQRT_2PI * _exp_neg_half_square(x)])


# erfc(x) = 1 - erf(x), as XLA computes it in float32: 1 - erf(x) for |x| < 1, and outside e^(-x^2) erfcx(|x|) (or 2
# minus it for x < 0), which keeps its relative accuracy in the right tail, where 1 - erf(x) is 0 from x = 4 on
# (erfc(4) = 1.5e-8). e^(-x^2) does not round x^2 first, unlike XLA's.
def _erfc_value(value: Array) -> Array:
    magnitude = abs(value)
    small = 1.0 - _erf(minimum(maximum(value, -1.0), 1.0))
    tail = _exp_neg_scaled_square(value, 1.0) * _erfcx_large(magnitude)  # erfc(|x|)
    result = where(magnitude < 1.0, small, where(value < 0, 2.0 - tail, tail))
    return where(isnan(value), np.float32(np.nan), result)


def _erfc(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        import math
        return _as_constant(np.vectorize(math.erfc)(np.asarray(x, dtype=np.float64)).astype(F32))  # in float64, narrowed
    x = _cast(x, F32)
    result = _erfc_value(_stop_gradient(x))
    return _with_vjp(result, [x], lambda cotangent: [cotangent * _erfc_derivative(x)])


# d/dx erfc(x) = -2 / sqrt(pi) e^(-x^2), and its own derivative -2 x times it, as JAX differentiates it (that of the
# split e^(-x^2) goes through |x|, and gave +0 instead of -0 at x = -0). x is clamped to |x| <= 16, where the derivative
# is already 0, so that it is 0 at inf too (not -inf * 0 = nan).
def _erfc_derivative(x: Traced) -> Array:
    derivative = _MINUS_TWO_OVER_SQRT_PI * _exp_neg_scaled_square(_stop_gradient(x), 1.0)
    output = _with_vjp(derivative, [x], lambda cotangent: [cotangent * (-2.0 * minimum(maximum(x, -16.0), 16.0)) * output])
    return output


# log ndtr(x), as JAX's log_ndtr: log1p(-ndtr(-x)) for x > 0 (log(ndtr(x)) rounds ndtr(x) to 1 first: it was -2.98e-7
# instead of -2.87e-7 at x = 5), log(ndtr(x)) on [-sqrt 2, 0], and below the log of the erfcx form,
# -x^2 / 2 + log(erfcx(|x| / sqrt 2) / 2), which stays finite where ndtr(x) underflows (log ndtr(-30) = -454.3).
# Its derivative is ndtr'(x) / ndtr(x); below -sqrt 2, e^(-x^2 / 2) cancels: sqrt(2 / pi) / erfcx(|x| / sqrt 2).
def _log_ndtr_value(value: Array) -> Array:
    magnitude = abs(value)
    ndtr_of_negative = _ndtr_value(-magnitude)
    tail = -2.0 * ((0.5 * magnitude) * (0.5 * magnitude)) + log(0.5 * _erfcx_large(magnitude * _SQRT_HALF))
    result = where(value > 0, log1p(-ndtr_of_negative), where(value >= -_SQRT_2, log(ndtr_of_negative), tail))
    return where(isnan(value), np.float32(np.nan), result)


def _log_ndtr(x: ArrayLike) -> Array:
    x = _as_float32(x)
    with np.errstate(all="ignore"):  # as in _ndtr
        result = _log_ndtr_value(_stop_gradient(x) if isinstance(x, Traced) else x)
    if not isinstance(x, Traced):
        return result

    def vjp(cotangent: Traced) -> list[Array]:
        upper = maximum(x, -_SQRT_2)  # each branch on inputs where it is finite, so that a hessian does not get 0 * nan
        ratio_upper = _INV_SQRT_2PI * _exp_neg_half_square(upper) / _ndtr(upper)
        ratio_lower = np.float32(np.sqrt(2 / np.pi)) / _erfcx_large(abs(x) * _SQRT_HALF)
        return [cotangent * where(x >= -_SQRT_2, ratio_upper, ratio_lower)]

    return _with_vjp(result, [x], vjp)


# x * log(y) and x * log1p(y), as in JAX: 0 where x == 0 unless y is NaN, and the derivatives of the plain
# products (log(y) for x, x / y for y), also at x == 0, where differentiating the `where` would give 0.
def _x_times_log(x: ArrayLike, y: ArrayLike, log_function: Callable[[ArrayLike], Array],
                 derivative_denominator: Callable[[Array], Array]) -> Array:
    if _first_traced(x, y) is None:
        x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            numpy_log = np.log if log_function is log else np.log1p
            # x log y, with 0 log 0 := 0
            return _as_constant(np.where((x != 0) | np.isnan(y), x * numpy_log(y), np.float32(0.0)))
    from .._ad import _sum_to

    x, y = array(x).astype(F32), array(y).astype(F32)
    x_value, y_value = _stop_gradient(x), _stop_gradient(y)  # value only; the gradient comes from vjp below
    # f = x log y (x != 0 or y = nan), else 0
    value = where(logical_or(x_value != 0, isnan(y_value)), x_value * log_function(y_value), 0.0)
    primals = [operand for operand in (x, y) if isinstance(operand, Traced)]

    def vjp(cotangent: Traced) -> list[Array]:
        # df/dx = log y; df/dy = x / y (xlogy) or x / (1 + y) (xlog1py)
        grads = {id(x): cotangent * log_function(y), id(y): cotangent * x / derivative_denominator(y)}
        return [_sum_to(grads[id(primal)], primal.shape) for primal in primals]

    return _with_vjp(value, primals, vjp)


def _xlogy(x: ArrayLike, y: ArrayLike) -> Array:
    return _x_times_log(x, y, log, lambda y: y)  # x log y, d/dy log y = 1 / y


def _xlog1py(x: ArrayLike, y: ArrayLike) -> Array:
    return _x_times_log(x, y, log1p, lambda y: 1 + y)  # x log(1 + y), d/dy log(1 + y) = 1 / (1 + y)


def _logsumexp(a: ArrayLike, axis: Axis = None, keepdims: bool = False) -> Array:
    if not isinstance(a, Traced):
        import scipy.special as sp
        return _as_constant(sp.logsumexp(a, axis=axis, keepdims=keepdims))
    return _reduce("ReduceLogSumExp", _cast(a, F32), axis, keepdims)  # log sum_i e^(a_i)


# ONNX has no log-gamma, so it is computed with the Lanczos approximation (g = 7, the coefficients XLA uses).
_LANCZOS_BASE = 0.99999999999980993
_LANCZOS_COEFFICIENTS = (676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
                         12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7)


def _lgamma_float64(x: ArrayLike) -> np.ndarray:
    """log |gamma(x)| of constants, in float64."""
    import math

    def lgamma(value: float) -> float:
        if math.isnan(value):
            return math.nan
        # math.lgamma raises at the poles; poles of gamma at x = 0, -1, -2, ...
        if value <= 0 and value == math.floor(value):
            return math.inf
        return math.lgamma(value)  # log |gamma(x)|

    return np.vectorize(lgamma, otypes=[np.float64])(np.asarray(x, np.float64))


def _digamma(x: Traced) -> Array:
    """digamma(x) = d/dx log |gamma(x)| of a float32 value: nan at the negative integers, -inf at +0 and inf at -0, as
    in JAX. The value is the derivative of the Lanczos approximation, as XLA computes it, but in float64 and rounded
    once (in float32 it cancelled to 1e-6 relative); below 1/2 the reflection digamma(1 - x) - pi cot(pi x).
    The derivative is trigamma."""
    def add(a: ArrayLike, b: ArrayLike) -> Traced:
        return _binary("Add", a, b, force=F64)

    def subtract(a: ArrayLike, b: ArrayLike) -> Traced:
        return _binary("Sub", a, b, force=F64)

    def multiply(a: ArrayLike, b: ArrayLike) -> Traced:
        return _binary("Mul", a, b, force=F64)

    def divide(a: ArrayLike, b: ArrayLike) -> Traced:
        return _binary("Div", a, b, force=F64)

    operand = _stop_gradient(x)
    wide = _cast(operand, F64)
    reflect = operand < 0.5
    z = _where64(reflect, _unary("Neg", wide), subtract(wide, np.float64(1)))  # z >= -1/2, so z + k > 0 below
    numerator, denominator = np.float64(0), np.float64(_LANCZOS_BASE)
    for index, coefficient in enumerate(_LANCZOS_COEFFICIENTS):
        shifted = add(z, np.float64(index + 1))
        numerator = subtract(numerator, divide(np.float64(coefficient), multiply(shifted, shifted)))  # A_g'(z) = -sum c_k / (z + k)^2
        denominator = add(denominator, divide(np.float64(coefficient), shifted))  # A_g(z) = c_0 + sum c_k / (z + k)
    t = add(z, np.float64(7.5))  # t = z + g + 1/2
    # d/dz log gamma(z + 1) = log t + A_g'(z) / A_g(z) - g / t
    value = subtract(add(_unary("Log", t), divide(numerator, denominator)), divide(np.float64(7), t))
    # cot(pi x) of x reduced to [-1/2, 1/2] (exactly), with cos(pi r) = sin(pi (1/2 - |r|)): onnxruntime-web has no
    # float64 Cos, and near r = +-1/2, where cos(pi r) is near 0, the sine keeps its relative accuracy where the cosine
    # does not (reviewed and kept on 2026-12-28, ADR 0002: with jax-js's float64 Cos the gradient of gammaln below 0
    # was 5,585 ulp off at most instead of 3,488, 2.8 on average instead of 1.9). 1/2 where the reflection is not used,
    # to keep the unused branch finite.
    reduced = _where64(reflect, subtract(wide, _unary("Round", wide)), np.float64(0.5))
    cosine = _unary("Sin", multiply(subtract(np.float64(0.5), _unary("Abs", reduced)), np.float64(np.pi)))
    sine = _unary("Sin", multiply(reduced, np.float64(np.pi)))
    value = _where64(reflect, subtract(value, divide(multiply(cosine, np.float64(np.pi)), sine)), value)
    value = _cast(value, F32)
    pole = (operand <= 0) & (operand == floor(operand))
    value = where(pole, where(operand == 0, where(signbit(operand), np.inf, -np.inf), np.nan), value)
    return _with_vjp(value, [x], lambda cotangent: [cotangent * _trigamma(x)])


def _trigamma(x: Traced) -> Array:
    """trigamma(x) = d/dx digamma(x) in float32: inf at the poles (0, -1, -2, ...) and at -inf, 0 at inf, as in JAX.
    For x >= 1/2 the recurrence trigamma(y) = 1 / y^2 + trigamma(y + 1) up to y >= 6, then the asymptotic series;
    below 1/2 the reflection pi^2 / sin^2(pi x) - trigamma(1 - x). The terms are positive, so float32 keeps its
    digits. The derivative is that of these formulas (within 1e-3 relative near the negative half-integers, where
    the derivative of sin^2(pi x) is 0 and the float32 cos(pi / 2) is not)."""
    reflect = x < 0.5
    pole = (x <= 0) & (x == floor(x))
    shifted = where(reflect, 1.0 - x, x)  # >= 1/2
    reciprocal_squares = 0.0
    for _ in range(6):
        below = shifted < 6.0
        inverse = 1.0 / shifted
        reciprocal_squares = reciprocal_squares + where(below, inverse * inverse, 0.0)
        shifted = where(below, shifted + 1.0, shifted)
    inverse = 1.0 / shifted
    inverse_squared = inverse * inverse
    # 1/t + 1/(2 t^2) + 1/(6 t^3) - 1/(30 t^5) + 1/(42 t^7) - 1/(30 t^9)
    series = inverse + inverse_squared * (0.5 + inverse * (float(1 / 6) + inverse_squared * (
        float(-1 / 30) + inverse_squared * (float(1 / 42) + inverse_squared * float(-1 / 30)))))
    positive = reciprocal_squares + series
    # sin(pi x) of x reduced to [-1/2, 1/2]; 1/2 where the reflection is not used and at the poles
    reduced = where(reflect & ~pole, x - round(x), 0.5)
    sine = sin(reduced * float(np.pi))
    value = where(reflect, float(np.pi ** 2) / (sine * sine) - positive, positive)
    return where(pole | (x == -np.inf), np.inf, value)


def _gammaln(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(_lgamma_float64(x))
    x = _cast(x, F32)
    # The value is the formula below; the derivative is digamma, as in JAX. The formula's own derivative was -inf
    # at -0 (inf in JAX), -inf at -1 and -2 (nan) and nan at inf (inf).
    return _with_vjp(_gammaln_value(_stop_gradient(x)), [x], lambda cotangent: [cotangent * _digamma(x)])


def _gammaln_value(x: Traced) -> Array:
    # Below 0.5, use the reflection formula: lgamma(x) = log(pi / |sin(pi x)|) - lgamma(1 - x).
    reflect = x < 0.5
    z = where(reflect, 1 - x, x) - 1  # z = x - 1 >= -1/2 (or -x after reflection), so gamma(x) = gamma(z + 1)
    series = _LANCZOS_BASE
    for index, coefficient in enumerate(_LANCZOS_COEFFICIENTS):
        series = series + coefficient / (z + (index + 1))  # A_g(z) = c_0 + sum_{k=1}^{8} c_k / (z + k)
    t = z + 7.5  # t = z + g + 1/2 with g = 7
    # Lanczos: log gamma(z + 1) = log sqrt(2 pi) + (z + 1/2) log t - t + log A_g(z)
    result = float(0.5 * np.log(2 * np.pi)) + (z + 0.5) * log(t) - t + log(series)
    # |sin(pi x)| has period 1; reducing x first keeps float32 accurate and gives exactly 0 at the poles.
    # Where the reflection is not used, pass 0.5 instead (sine = 1), which keeps the unused branch finite.
    sine = abs(sin(where(reflect, x - round(x), 0.5) * float(np.pi)))  # |sin(pi x)| = |sin(pi (x - round(x)))|
    # log |gamma(x)| = log pi - log |sin(pi x)| - log gamma(1 - x) (Euler reflection)
    result = where(reflect, float(np.log(np.pi)) - log(sine) - result, result)
    return where(isinf(x), np.inf, result)  # the formula gives inf - inf = nan there


# Remainder of Stirling's series, gammaln(x) - ((x - 1/2) log x - x + log(2 pi) / 2), for x >= 8
# (the first omitted term is below 1e-10 there).
def _stirling_remainder(x: Array) -> Array:
    inverse = 1.0 / x  # 1 / x
    inverse_squared = inverse * inverse  # 1 / x^2
    # 1/(12x) - 1/(360x^3) + 1/(1260x^5), Horner form in 1/x^2
    return inverse * (float(1 / 12) + inverse_squared * (float(-1 / 360) + inverse_squared * float(1 / 1260)))


def _betaln(a: ArrayLike, b: ArrayLike) -> Array:
    """log |B(a, b)| = gammaln(a) + gammaln(b) - gammaln(a + b).

    That difference cancels badly once the arguments are large (betaln(1e6, 1) is -13.8, the gammaln values
    1.3e7), so as in JAX, with p = min(a, b) and q = max(a, b) >= 8, gammaln(q) - gammaln(p + q) is written with
    Stirling's series as -p log q + p - (p + q - 1/2) log1p(p / q) + remainders; for p >= 8 gammaln(p) is too,
    and the terms combine into p log(p / q) - (p + q - 1/2) log1p(p / q) without the cancelling p's.
    Below 8 (and for arguments <= 0) the three gammaln values are used.
    """
    if _first_traced(a, b) is None:
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        with np.errstate(invalid="ignore"):
            # log |B(a, b)| = log |gamma(a)| + log |gamma(b)| - log |gamma(a + b)|
            return _as_constant(_lgamma_float64(a) + _lgamma_float64(b) - _lgamma_float64(a + b))
    a, b = array(a).astype(F32), array(b).astype(F32)
    smaller, larger = minimum(a, b), maximum(a, b)  # p = min(a, b), q = max(a, b); B is symmetric
    direct = logical_or(larger < 8, smaller <= 0)  # Stirling needs q >= 8 (and p > 0)
    # Each branch only sees arguments it is valid for, so the unused ones stay finite (and so do the gradients).
    a_direct, b_direct = where(direct, a, 1.0), where(direct, b, 1.0)
    # log B = lgamma(a) + lgamma(b) - lgamma(a + b)
    direct_value = _gammaln(a_direct) + _gammaln(b_direct) - _gammaln(a_direct + b_direct)
    # safe stand-ins (p = 1, q = 8) where the direct branch is taken
    p, q = where(direct, 1.0, smaller), where(direct, 8.0, larger)
    log1p_ratio = log1p(p / q)  # log(1 + p/q) = log((p + q) / q), accurate for p << q
    remainders = _stirling_remainder(q) - _stirling_remainder(p + q)  # R(q) - R(p + q)
    # log B = lgamma(p) + [lgamma(q) - lgamma(p + q)] with the bracket from Stirling
    medium_value = _gammaln(p) - p * log(q) + p - (p + q - 0.5) * log1p_ratio + remainders
    # Stirling for lgamma(p) too:
    # log sqrt(2 pi) - (1/2) log p + p log(p/q) - (p + q - 1/2) log(1 + p/q) + R(p) + R(q) - R(p + q)
    large_value = (float(0.5 * np.log(2 * np.pi)) - 0.5 * log(p) + p * log(p / q) - (p + q - 0.5) * log1p_ratio
                   + _stirling_remainder(p) + remainders)
    return where(direct, direct_value, where(p < 8, medium_value, large_value))  # pick the branch valid for (p, q)


# n! = gamma(n + 1), and 0 for negative n (same as JAX).
def _factorial(n: ArrayLike, exact: bool = False) -> Array:
    if exact:
        raise NotImplementedError("factorial with exact=True")
    n = array(n).astype(F32)
    negative_n = n < 0  # n! := 0 for n < 0
    # n! = gamma(n + 1) = exp(lgamma(n + 1)) (gamma > 0 for n >= 0)
    return where(negative_n, 0.0, exp(_gammaln(where(negative_n, 0.0, n) + 1)).astype(F32))
