"""Implementations behind jax.nn and jax.scipy.special."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ._arithmetic import logical_or
from ._array import Traced, _as_constant
from ._elementwise import abs, exp, isinf, isnan, log, log1p, maximum, minimum, round, sin
from ._primitives import _cast, _first_traced, _stop_gradient, _unary, _with_vjp
from ._reductions import _reduce
from ._select import where
from ._shaping import array
from ._types import Array, ArrayLike, Axis, F32


# Implementations behind jax.nn and jax.scipy.special.
def _sigmoid(x: ArrayLike) -> Array:
    # sigma(x) = 1 / (1 + e^-x)
    return _unary("Sigmoid", x, float_only=True) if isinstance(x, Traced) else _as_constant(1 / (1 + np.exp(-np.asarray(x))))


def _erf(x: ArrayLike) -> Array:
    if isinstance(x, Traced):
        return _unary("Erf", x, float_only=True)  # erf(x) = (2 / sqrt(pi)) int_0^x e^(-t^2) dt
    import math
    return _as_constant(np.vectorize(math.erf)(np.asarray(x, dtype=np.float64)))  # erf in float64, narrowed to float32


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


def _gammaln(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(_lgamma_float64(x))
    x = _cast(x, F32)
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
    # Where the reflection is not used, pass 0.5 instead (sine = 1): at positive integers log(0) in the
    # unused branch would otherwise turn the gradient into nan.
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
