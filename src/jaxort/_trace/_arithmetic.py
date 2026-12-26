"""Division, powers, and the function forms of the operators."""
from __future__ import annotations

import builtins
import functools
import operator
from collections.abc import Callable
from typing import Any, cast

import numpy as np

from ._array import Traced, _as_constant
from ._elementwise import abs, logical_not, round, sign
from ._primitives import (
    _batch_const,
    _binary,
    _bitwise,
    _cast,
    _dtype_of,
    _first_traced,
    _promote,
    _shift,
    _stop_gradient,
    _with_vjp,
    ndim,
    shape,
)
from ._select import where
from ._shaping import array, ones_like
from ._types import Array, ArrayLike, BOOL, F32, I32, U32, _NamedFunction


def _is_integer(value: ArrayLike) -> bool:
    dtype = value.dtype if isinstance(value, Traced) else np.asarray(value).dtype
    return np.dtype(dtype).kind in "iub"  # value in Z (bool counts as {0, 1} subset of Z)


# True division, in float32.
def _divide(lhs: ArrayLike, rhs: ArrayLike) -> Array:
    quotient = _binary("Div", lhs, rhs, force=F32)  # q = fl32(lhs / rhs), IEEE: x / 0 = sign(x) * inf, 0 / 0 = nan
    # JAX (through XLA) gives 0 for False / scalar even where 0 / scalar would be NaN.
    if _dtype_of(lhs) == BOOL and shape(rhs) == ():
        return where(lhs, quotient, 0.0)  # lhs ? 1 / rhs : 0
    return quotient


# Floor division with NumPy / JAX rounding (toward negative infinity).
def _floordiv(lhs: ArrayLike, rhs: ArrayLike) -> Array:
    if _is_integer(lhs) and _is_integer(rhs):
        return _integer_division(lhs, rhs, remainder=False)
    # JAX's float_divmod (as in CPython): divide what is left after taking out the remainder, so that
    # infinite operands give the same results.
    lhs, rhs = array(lhs).astype(F32), array(rhs).astype(F32)
    remainder = _binary("Mod", lhs, rhs, fmod=1)  # r = fmod(a, b) = a - trunc(a / b) * b, sign(r) = sign(a)
    # q = (a - r) / b = trunc(a / b), exact in theory
    quotient = _binary("Div", where(equal(rhs, 0), lhs, _binary("Sub", lhs, remainder)), rhs)
    step_down = (remainder != 0) & (sign(rhs) != sign(remainder))  # trunc != floor iff r != 0 and sign(r) != sign(b)
    # floor(a / b) = trunc(a / b) - 1 there; round removes the division's rounding error
    return round(where(step_down, quotient - 1, quotient))


# Remainder with the sign of the divisor, as in Python. For floats, ONNX Mod gives the remainder with
# the sign of the dividend (like C's fmod); add the divisor where the signs differ.
def _mod(lhs: ArrayLike, rhs: ArrayLike) -> Array:
    if _is_integer(lhs) and _is_integer(rhs):
        return _integer_division(lhs, rhs, remainder=True)
    # r = a - trunc(a / b) * b, so |r| < |b| and sign(r) = sign(a)
    remainder = _binary("Mod", lhs, rhs, force=F32, fmod=1)
    signs_differ = (remainder < 0) != less(rhs, 0)  # sign(r) != sign(b)
    # a mod b = r + b, now with sign(b)
    return where(signs_differ & (remainder != 0), _binary("Add", remainder, rhs, force=F32), remainder)


# What JAX returns for integer division by zero: x % 0 is 0; x // 0 is -2 (-1 for x == 0), or the
# largest value for uint32.
def _zero_divisor_result(lhs: ArrayLike, result_dtype: np.dtype, remainder: bool) -> ArrayLike:
    if remainder:
        return 0  # x mod 0 := 0
    # x // 0 := 2^32 - 1 (uint32); -1 if x = 0 else -2
    return np.uint32(0xFFFFFFFF) if result_dtype == U32 else where(equal(lhs, 0), -1, -2)


# A divisor onnxruntime can divide by: 1 in place of 0, where it fails, and in place of -1 for a dividend of INT_MIN,
# whose quotient overflows: integer Div traps with SIGFPE there, killing the process, for the elements it does not
# divide with SIMD (an input of 1 to 3 elements, for instance). INT_MIN / 1 = INT_MIN is the wrapped quotient JAX
# gives, and INT_MIN rem 1 = 0 its remainder.
def _safe_divisor(lhs: Array, rhs: Array, dtype: np.dtype) -> Array:
    replace = equal(rhs, 0)
    minus_one = equal(rhs, -1)
    if dtype.kind == "i" and (isinstance(minus_one, Traced) or bool(np.any(minus_one))):  # nothing to do for a constant b != -1
        replace = logical_or(replace, logical_and(equal(lhs, np.iinfo(dtype).min), minus_one))
    may_replace = isinstance(replace, Traced) or bool(np.any(replace))
    return where(replace, 1, rhs) if may_replace else rhs


# Integer // and % of traced values. onnxruntime fails on a zero divisor, so divide by 1 there and
# then write JAX's result.
def _integer_division(lhs: ArrayLike, rhs: ArrayLike, remainder: bool) -> Traced:
    result_dtype = _promote(lhs, rhs)
    dtype = I32 if result_dtype == BOOL else result_dtype  # {0, 1} -> Z
    lhs, rhs = array(lhs).astype(dtype), array(rhs).astype(dtype)
    by_zero = equal(rhs, 0)  # mask of b = 0
    may_be_zero = isinstance(by_zero, Traced) or bool(np.any(by_zero))
    divisor = _safe_divisor(lhs, rhs, dtype)  # b' != 0 everywhere, and != -1 for a = INT_MIN
    if remainder:
        # ONNX integer Mod (fmod=0) is floored: sign(a mod b) = sign(b), as in Python
        output = _binary("Mod", lhs, divisor)
    else:
        # truncates toward zero, so step down where the signs differ and it is inexact
        quotient = _binary("Div", lhs, divisor)
        # a - trunc(a / b) * b != 0, i.e. b does not divide a
        inexact = _binary("Sub", lhs, _binary("Mul", quotient, divisor)) != 0
        signs_differ = less(lhs, 0) != less(divisor, 0)  # a / b < 0
        # floor(a / b) = trunc(a / b) - [inexact and a / b < 0]
        output = _binary("Sub", quotient, _cast(_binary("And", inexact, signs_differ, force=BOOL), dtype))
    if may_be_zero:
        output = where(by_zero, _zero_divisor_result(lhs, dtype, remainder), output)
    return _cast(cast(Traced, output), dtype)


# jax.lax.div and lax.rem. Unlike // and %, integers truncate toward zero, as in C.
def _lax_division(lhs: ArrayLike, rhs: ArrayLike, remainder: bool) -> Array:
    dtype = _promote(lhs, rhs)
    if dtype == BOOL:
        raise TypeError("lax.div and lax.rem do not accept booleans")
    traced = _first_traced(lhs, rhs) is not None
    lhs, rhs = array(lhs).astype(dtype), array(rhs).astype(dtype)
    if dtype.kind == "f":
        if not traced:
            lhs_value, rhs_value = cast(np.ndarray, lhs), cast(np.ndarray, rhs)
            with np.errstate(divide="ignore", invalid="ignore"):
                # rem = a - trunc(a / b) * b; div = a / b
                return _as_constant(np.fmod(lhs_value, rhs_value) if remainder else np.divide(lhs_value, rhs_value))
        # the same in ONNX: fmod, IEEE division
        return _binary("Mod", lhs, rhs, fmod=1) if remainder else _binary("Div", lhs, rhs)
    # JAX returns x for x rem 0, and -1 (the largest value for uint32) for x div 0.
    by_zero = equal(rhs, 0)
    divisor = _safe_divisor(lhs, rhs, dtype)  # b' != 0 everywhere, and != -1 for a = INT_MIN
    if not traced:
        lhs_value, divisor_value = cast(np.ndarray, lhs), cast(np.ndarray, divisor)
        # rem = fmod(a, b) (sign of a); div = (a - fmod(a, b)) // b = trunc(a / b),
        # since b divides a - fmod(a, b) exactly
        result = np.fmod(lhs_value, divisor_value) if remainder else np.subtract(lhs_value, np.fmod(lhs_value, divisor_value)) // np.asarray(divisor_value)
        result = _as_constant(result)
    else:
        # fmod(a, b); integer Div = trunc(a / b)
        result = _binary("Mod", lhs, divisor, fmod=1) if remainder else _binary("Div", lhs, divisor)
    # a rem 0 := a; a div 0 := -1 (2^32 - 1 for uint32)
    fill = lhs if remainder else np.uint32(0xFFFFFFFF) if dtype == U32 else -1
    return where(by_zero, fill, result).astype(dtype)


# Integer ** of constants or traced values, following JAX: products that wrap around on overflow.
def _integer_power(base: ArrayLike, exponent: ArrayLike, dtype: np.dtype, scalar_exponent: bool) -> Array:
    base = array(base).astype(dtype)
    with np.errstate(over="ignore"):  # products are taken mod 2^32 (two's complement), as in JAX
        if scalar_exponent:  # lax.integer_pow: square and multiply over all bits of the known exponent
            count = operator.index(cast("int", exponent))  # n = sum_k bit_k * 2^k
            if count < 0:
                raise TypeError("integers cannot be raised to negative powers")
            result = None  # x^0 = 1 until the first set bit
            while count:
                if count & 1:
                    result = base if result is None else multiply(result, base)  # result *= x^(2^k) for each set bit k
                count >>= 1
                if count:
                    base = multiply(base, base)  # x^(2^k) -> x^(2^(k+1))
            return ones_like(base) if result is None else result  # x^n = prod_{bit_k = 1} x^(2^k)
        # Otherwise JAX looks only at the low 6 bits of the exponent (so -1 acts as 63).
        exponent = array(exponent).astype(dtype)
        # start: 0^n = 0 for n != 0, else 1
        result = where(logical_and(equal(base, 0), not_equal(exponent, 0)), 0, 1).astype(dtype)
        for bit in range(6):  # n mod 64 = sum_{k < 6} bit_k * 2^k
            # bit_k = 1: result *= x^(2^k)
            result = where(not_equal(bitwise_and(exponent, 1 << bit), 0), multiply(result, base), result)
            base = multiply(base, base)  # x^(2^k) -> x^(2^(k+1))
        return result


def power(a: ArrayLike, b: ArrayLike) -> Array:
    dtype = _promote(a, b)
    base_dtype, exponent_dtype = _dtype_of(a), _dtype_of(b)
    # As in JAX, a constant integer scalar exponent keeps the dtype of an integer or boolean base.
    scalar_exponent = not isinstance(b, Traced) and np.ndim(b) == 0 and exponent_dtype.kind in "biu" and base_dtype.kind != "f"
    if scalar_exponent:
        dtype = base_dtype
    if dtype.kind == "f":
        count = _concrete_integer(b)  # n in Z known at trace time, or None
        if count is not None:
            # x^n by repeated products
            return _float_integer_pow(_cast(a, F32) if isinstance(a, Traced) else array(a).astype(F32), count)
        # x^y = exp(y log x) (ONNX Pow)
        return _as_constant(np.power(a, b)) if _first_traced(a, b) is None else _binary("Pow", a, b, force=F32)
    return _integer_power(a, b, I32 if dtype == BOOL else dtype, scalar_exponent)


# A known integer scalar exponent (Python int, NumPy integer, 0-d integer array), as jnp.power tests it
# with operator.index; None for anything else.
def _concrete_integer(exponent: ArrayLike) -> int | None:
    if isinstance(exponent, Traced) or np.ndim(exponent) != 0:
        return None
    try:
        return operator.index(cast("int", exponent))  # exponent in Z (floats such as 2.0 are rejected)
    except TypeError:
        return None


# Like lax.integer_pow on a float32 base: multiplications instead of ONNX Pow, which onnxruntime computes
# with the C library's powf for one-element inputs (off by 1 ulp for some inputs, and on different inputs
# in onnxruntime and onnxruntime-web, e.g. x**2 for x = -2.0115857). The multiplications are in JAX's
# order, so values match JAX bit for bit, and the gradient is JAX's n * x**(n - 1), not the derivative of
# the multiplications.
def _float_integer_pow(base: Array, count: int) -> Array:
    if not isinstance(base, Traced):
        return _integer_pow_value(base, count)
    if count == 0:
        return ones_like(base)  # x^0 = 1 (also 0^0 = 1), d/dx = 0
    if count == 1:
        return base  # x^1 = x, d/dx = 1
    value = _integer_pow_value(_stop_gradient(base), count)  # x^n with no gradient path; the rule below supplies it

    def vjp(cotangent: Traced) -> list[Array]:
        # d(x^n)/dx = n x^(n-1); for n = 2 this is 2x (no x^1 call).
        # n x^(n-1) is itself an integer pow, so hessians work.
        slope = multiply(np.float32(2.0), base) if count == 2 else multiply(np.float32(count), _float_integer_pow(base, count - 1))
        return [multiply(cotangent, slope)]  # x_bar = y_bar * n x^(n-1)

    return _with_vjp(value, [base], vjp)


# lax.integer_pow's value: square and multiply over the bits of |count|, then 1 / result for a negative count.
def _integer_pow_value(base: Array, count: int) -> Array:
    if count == 0:
        return ones_like(base)  # x^0 = 1
    remaining, result = builtins.abs(count), cast("Array", None)  # count != 0, so the loop sets result
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        while remaining:  # |n| = sum_k bit_k * 2^k
            if remaining & 1:
                result = base if result is None else multiply(result, base)  # result *= x^(2^k)
            remaining >>= 1
            if remaining:
                base = multiply(base, base)  # x^(2^k) -> x^(2^(k+1))
        if count > 0:
            return result  # x^n
        if not isinstance(result, Traced):
            return divide(np.float32(1.0), result)  # x^(-n) = 1 / x^n
        # 1 / result with the 1 expanded to the batch at run time (like JAX's full_like): onnxruntime's
        # DivMulFusion rewrites c * Div(1, y) with a constant 1 into Div(c, y), which rounds once instead of
        # twice (the gradient -3 * x**-4 of x**-3 changed by 1 ulp). Its Reciprocal kernel is not exact for
        # vectors (1 / 1e-45 gave -inf).
        return divide(_batch_const(np.ones(result.shape, np.float32), result), result)  # x^(-n) = 1 / x^n


# Wrap a pair (NumPy function, traced implementation) into the jnp function of an operator.
def _binary_function(numpy_func: _NamedFunction, traced_func: Callable[[ArrayLike, ArrayLike], Array]) -> Callable[[ArrayLike, ArrayLike], Array]:
    def function(x1: ArrayLike, x2: ArrayLike) -> Array:
        if _first_traced(x1, x2) is None:
            return _as_constant(numpy_func(x1, x2))  # f(x1, x2) evaluated now
        return traced_func(x1, x2)  # f(x1, x2) recorded as ONNX nodes
    function.__name__ = numpy_func.__name__
    return function


# Shorthand for "record this ONNX op through _binary".
def _onnx_binary(op_type: str, **options: Any) -> Callable[[ArrayLike, ArrayLike], Traced]:
    def record(lhs: ArrayLike, rhs: ArrayLike) -> Traced:
        return _binary(op_type, lhs, rhs, **options)
    return record


# Each line below is one operator in function form.
add = _binary_function(np.add, _onnx_binary("Add"))  # x1 + x2
subtract = _binary_function(np.subtract, _onnx_binary("Sub"))  # x1 - x2
multiply = _binary_function(np.multiply, _onnx_binary("Mul"))  # x1 * x2


def divide(x1: ArrayLike, x2: ArrayLike) -> Array:  # x1 / x2 in float32
    if _first_traced(x1, x2) is not None:
        return _divide(x1, x2)
    result = _as_constant(np.divide(x1, x2))
    if _dtype_of(x1) == BOOL and ndim(x2) == 0:  # as in _divide
        return where(x1, result, 0.0)  # False / c := 0
    return result


true_divide = divide


# // and % of constants: NumPy, except that integer division by zero gives JAX's results.
def _division_function(numpy_func: _NamedFunction, traced_func: Callable[[ArrayLike, ArrayLike], Array],
                       remainder: bool) -> Callable[[ArrayLike, ArrayLike], Array]:
    def function(x1: ArrayLike, x2: ArrayLike) -> Array:
        if _first_traced(x1, x2) is not None:
            return traced_func(x1, x2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = _as_constant(numpy_func(x1, x2))  # floor(x1 / x2) or x1 - floor(x1 / x2) * x2
        by_zero = np.asarray(x2) == 0
        if result.dtype.kind in "iu" and np.any(by_zero):
            # JAX's x // 0, x % 0
            result = where(by_zero, _zero_divisor_result(x1, result.dtype, remainder), result).astype(result.dtype)
        return result
    function.__name__ = numpy_func.__name__
    return function


floor_divide = _division_function(np.floor_divide, _floordiv, remainder=False)  # floor(x1 / x2)
mod = remainder = _division_function(np.mod, _mod, remainder=True)  # x1 - floor(x1 / x2) * x2, sign of x2


def divmod(x1: ArrayLike, x2: ArrayLike) -> tuple[Array, Array]:
    """(floor_divide(x1, x2), mod(x1, x2)), with JAX's results for an integer divisor of 0."""
    return floor_divide(x1, x2), mod(x1, x2)
pow = float_power = power  # x1 ** x2
equal = _binary_function(np.equal, _onnx_binary("Equal", output_dtype=BOOL))  # x1 = x2
# x1 != x2 = not (x1 = x2); nan != nan is True
not_equal = _binary_function(np.not_equal, lambda lhs, rhs: logical_not(equal(lhs, rhs)))
less = _binary_function(np.less, _onnx_binary("Less", output_dtype=BOOL))  # x1 < x2
less_equal = _binary_function(np.less_equal, _onnx_binary("LessOrEqual", output_dtype=BOOL))  # x1 <= x2
greater = _binary_function(np.greater, _onnx_binary("Greater", output_dtype=BOOL))  # x1 > x2
greater_equal = _binary_function(np.greater_equal, _onnx_binary("GreaterOrEqual", output_dtype=BOOL))  # x1 >= x2
logical_and = _binary_function(np.logical_and, _onnx_binary("And", force=BOOL))  # bool(x1) and bool(x2)
logical_or = _binary_function(np.logical_or, _onnx_binary("Or", force=BOOL))  # bool(x1) or bool(x2)
logical_xor = _binary_function(np.logical_xor, _onnx_binary("Xor", force=BOOL))  # bool(x1) != bool(x2)
bitwise_and = _binary_function(np.bitwise_and, functools.partial(_bitwise, "And"))  # x1 & x2 per bit
bitwise_or = _binary_function(np.bitwise_or, functools.partial(_bitwise, "Or"))  # x1 | x2 per bit
bitwise_xor = _binary_function(np.bitwise_xor, functools.partial(_bitwise, "Xor"))  # x1 ^ x2 per bit
left_shift = _binary_function(np.left_shift, functools.partial(_shift, direction="LEFT"))  # x1 * 2^x2 mod 2^32
# floor(x1 / 2^x2) (unsigned)
right_shift = _binary_function(np.right_shift, functools.partial(_shift, direction="RIGHT"))
absolute = abs  # |x|


def invert(x: ArrayLike) -> Array:
    # ~x = -x - 1 (two's complement); not x for booleans
    return ~x if isinstance(x, Traced) else _as_constant(np.invert(x))


bitwise_not = bitwise_invert = invert


def positive(x: ArrayLike) -> Array:
    return x if isinstance(x, Traced) else _as_constant(np.positive(x))  # +x = x
