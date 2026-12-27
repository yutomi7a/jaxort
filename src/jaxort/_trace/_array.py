"""The two array types: eager constants (`ConstArray`) and recorded values (`Traced`)."""
from __future__ import annotations

import builtins
import functools
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NoReturn, cast

import numpy as np

from .._tree import tree_leaves
from . import _graph
from ._types import Array, ArrayLike, Axis, BOOL, ConstantLike, DTypeLike, F32, I32, U32, _canonical_dtype, _narrow_integers


# A ConstArray method that runs the ndarray method `name` and narrows the result to JAX's dtypes.
def _narrowed(name: str) -> Callable[..., ConstArray]:
    def method(self: np.ndarray, *args: Any, **kwargs: Any) -> ConstArray:
        # NumPy result, narrowed (float64 -> float32, int64 -> int32)
        return _as_constant(getattr(np.ndarray, name)(self, *args, **kwargs))
    method.__name__ = name
    return method


class ConstArray(np.ndarray):
    """Eager constant. Differences from ndarray: indexing with a traced index records a Gather, and operators and
    reductions return the dtypes JAX returns instead of NumPy's (no int64 / float64)."""

    # Operators go through the jnp functions imported at the bottom of this module, which handle constants and traced values alike.
    def __add__(self, other: ArrayLike) -> Array: return add(self, other)
    def __radd__(self, other: ArrayLike) -> Array: return add(other, self)
    def __sub__(self, other: ArrayLike) -> Array: return subtract(self, other)
    def __rsub__(self, other: ArrayLike) -> Array: return subtract(other, self)
    def __mul__(self, other: ArrayLike) -> Array: return multiply(self, other)
    def __rmul__(self, other: ArrayLike) -> Array: return multiply(other, self)
    def __truediv__(self, other: ArrayLike) -> Array: return divide(self, other)
    def __rtruediv__(self, other: ArrayLike) -> Array: return divide(other, self)
    def __floordiv__(self, other: ArrayLike) -> Array: return floor_divide(self, other)
    def __rfloordiv__(self, other: ArrayLike) -> Array: return floor_divide(other, self)
    def __mod__(self, other: ArrayLike) -> Array: return mod(self, other)
    def __rmod__(self, other: ArrayLike) -> Array: return mod(other, self)
    def __divmod__(self, other: ArrayLike) -> tuple[Array, Array]: return floor_divide(self, other), mod(self, other)
    def __rdivmod__(self, other: ArrayLike) -> tuple[Array, Array]: return floor_divide(other, self), mod(other, self)
    # `mod` matches ndarray's signature; three-argument pow is not supported.
    def __pow__(self, other: ArrayLike, mod: None = None) -> Array: return power(self, other) if mod is None else NotImplemented
    def __rpow__(self, other: ArrayLike, mod: None = None) -> Array: return power(other, self) if mod is None else NotImplemented
    def __matmul__(self, other: ArrayLike) -> Array: return matmul(self, other)
    def __rmatmul__(self, other: ArrayLike) -> Array: return matmul(other, self)
    def __eq__(self, other: ArrayLike) -> Array: return equal(self, other)
    def __ne__(self, other: ArrayLike) -> Array: return not_equal(self, other)
    def __lt__(self, other: ArrayLike) -> Array: return less(self, other)
    def __le__(self, other: ArrayLike) -> Array: return less_equal(self, other)
    def __gt__(self, other: ArrayLike) -> Array: return greater(self, other)
    def __ge__(self, other: ArrayLike) -> Array: return greater_equal(self, other)
    def __and__(self, other: ArrayLike) -> Array: return bitwise_and(self, other)
    __rand__ = __and__
    def __or__(self, other: ArrayLike) -> Array: return bitwise_or(self, other)
    __ror__ = __or__
    def __xor__(self, other: ArrayLike) -> Array: return bitwise_xor(self, other)
    __rxor__ = __xor__
    def __lshift__(self, other: ArrayLike) -> Array: return left_shift(self, other)
    def __rshift__(self, other: ArrayLike) -> Array: return right_shift(self, other)
    def __neg__(self) -> Array: return negative(self)
    def __abs__(self) -> Array: return abs(self)
    def __invert__(self) -> Array: return invert(self)

    # ndarray.astype already returns a ConstArray; this only tells the type checker so.
    def astype(self, dtype: DTypeLike, *args: Any, **kwargs: Any) -> ConstArray:
        return cast(ConstArray, super().astype(dtype, *args, **kwargs))

    # Reductions keep NumPy's computation and only narrow the result.
    sum, prod, mean, var = _narrowed("sum"), _narrowed("prod"), _narrowed("mean"), _narrowed("var")
    std, max, min = _narrowed("std"), _narrowed("max"), _narrowed("min")
    cumsum, dot = _narrowed("cumsum"), _narrowed("dot")

    # `key` may be a scalar index or a tuple of indices; look for a traced one in either form.
    def __getitem__(self, key: Any) -> Array:
        keys = key if isinstance(key, tuple) else (key,)
        if builtins.any(isinstance(item, Traced) for item in keys):
            return _gather_const(np.asarray(self), keys)
        result = super().__getitem__(key)
        # As in JAX, picking a single element gives a 0-d array, not a NumPy scalar.
        # a scalar is a 0-d array, shape ()
        return result if isinstance(result, np.ndarray) else np.asarray(result).view(ConstArray)

    # JAX's functional update syntax, `x.at[key].set(values)` (memo's print_table uses it).
    @property
    def at(self) -> _At:
        return _At(self)


class _At:
    """`x.at`: indexing it picks the elements to update."""

    def __init__(self, array: Array) -> None:
        self.array = array

    def __getitem__(self, key: Any) -> _AtIndex:
        return _AtIndex(self.array, key)


class _AtIndex:
    """`x.at[key]`. Only `set` and `add` are supported."""

    def __init__(self, array: Array, key: Any) -> None:
        self.array, self.key = array, key

    def set(self, values: ArrayLike) -> Array:
        """Return a copy of the array with the elements at `key` replaced. With constants only, an index out of bounds
        raises IndexError, unlike JAX, which drops the update. With a traced array, index or value, the update is
        recorded (see _at_set), and a traced index out of bounds is dropped as in JAX."""
        keys = self.key if isinstance(self.key, tuple) else (self.key,)
        if _first_traced(self.array, *keys, *tree_leaves(values)) is not None:
            return _at_set(self.array, self.key, values)
        result = np.array(cast(ConstArray, self.array))
        result[self.key] = values  # y = x except y[key] = values
        return result.view(ConstArray)

    def add(self, values: ArrayLike) -> Array:
        """Return a copy of the array with `values` added at `key`; a repeated index adds every value. With constants
        only, an index out of bounds raises IndexError, unlike JAX, which drops the update. With a traced array, index
        or value, the update is recorded (see _at_add), and a traced index out of bounds is dropped as in JAX."""
        keys = self.key if isinstance(self.key, tuple) else (self.key,)
        if _first_traced(self.array, *keys, *tree_leaves(values)) is not None:
            return _at_add(self.array, self.key, values)
        if np.asarray(self.array).dtype == np.bool_:
            raise TypeError("x.at[...].add does not accept booleans")  # as JAX's scatter-add
        result = np.array(cast(ConstArray, self.array))
        np.add.at(result, self.key, np.asarray(values).astype(result.dtype))  # y = x, then y[k_j] += v_j for each j
        return result.view(ConstArray)


# ConstArray's arithmetic and bitwise operators narrow an int64 / uint64 NumPy operand first, as JAX does (see
# _narrow_integers). The comparisons compare exactly, as NumPy does: np.testing keeps a ConstArray (an ndarray
# subclass) and compares it with ==, so a uint32 result above 2**31 has to equal the int64 array of the same numbers.
def _narrowing_operator(method: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(method)
    def operator(self: ConstArray, other: ArrayLike, *args: Any) -> Any:
        return method(self, _narrow_integers(other), *args)
    return operator


for _name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "divmod", "pow", "matmul", "and", "or", "xor", "lshift", "rshift"):
    for _side in ("", "r"):
        if hasattr(ConstArray, f"__{_side}{_name}__"):
            setattr(ConstArray, f"__{_side}{_name}__", _narrowing_operator(getattr(ConstArray, f"__{_side}{_name}__")))
del _name, _side


def _as_constant(value: ConstantLike) -> ConstArray:
    """Eager value → ConstArray with JAX-like default dtypes."""
    np_array = np.asarray(value)
    # Narrow float64 / int64 / small int types. Booleans and the already supported dtypes are kept.
    if np_array.dtype.kind in "fiu" and np_array.dtype not in (F32, I32, U32):
        np_array = np_array.astype(_canonical_dtype(np_array.dtype))  # float64 -> float32, int64 -> int32, ...
    return np_array.view(ConstArray)


class Traced:
    """Traced value: ONNX tensor of physical shape (B, *shape)."""
    __array_ufunc__ = None  # make NumPy defer to our reflected operators

    # `shape` is the logical shape (what user code sees). The recorded tensor is (B, *shape).
    def __init__(self, name: str, shape: Iterable[int], dtype: DTypeLike) -> None:
        self.name, self.shape, self.dtype = name, tuple(int(size) for size in shape), np.dtype(dtype)
        if _graph.current is not None:
            _graph.current.value_specs[name] = (self.shape, self.dtype)

    # ndim and size, like all shapes here, exclude the batch axis.
    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))  # size = prod_i d_i (1 for shape ())

    # __len__ also lets Python iterate over a traced array element by element.
    def __len__(self) -> int:
        return self.shape[0]  # length of the first logical axis

    # The value is unknown at trace time, so `if x:` or `while x:` cannot be recorded.
    def __bool__(self) -> NoReturn:
        raise TypeError("traced value used in Python control flow (not allowed in memo/JAX either)")

    def __repr__(self) -> str:
        return f"Traced({self.name}, {self.shape}, {self.dtype})"

    # The array methods below mirror the jax.Array methods and delegate to the jnp functions.
    def astype(self, dtype: DTypeLike) -> Traced:
        return _cast(self, _canonical_dtype(dtype))

    def sum(self, axis: Axis = None, keepdims: bool = False) -> Traced:
        return _reduce("ReduceSum", self, axis, keepdims)  # sum over the axes

    def max(self, axis: Axis = None, keepdims: bool = False) -> Traced:
        return _reduce("ReduceMax", self, axis, keepdims)  # max over the axes

    def min(self, axis: Axis = None, keepdims: bool = False) -> Traced:
        return _reduce("ReduceMin", self, axis, keepdims)  # min over the axes

    def mean(self, axis: Axis = None, keepdims: bool = False) -> Array:
        return mean(self, axis, keepdims=keepdims)

    def ravel(self) -> Array:  # (d_0, ..., d_{n-1}) -> (prod d_i,), row-major
        return reshape(self, (-1,))

    flatten = ravel
    @property
    def T(self) -> Array:
        return permute_dims(self)  # x^T: all axes reversed

    @property
    def at(self) -> _At:
        return _At(self)

    def squeeze(self, axis: Axis = None) -> Array:
        return squeeze(self, axis)

    # Both accept the sizes as separate arguments or as one sequence, as ndarray methods do.
    def transpose(self, *axes: int | Sequence[int]) -> Array:
        order = axes[0] if len(axes) == 1 and isinstance(axes[0], (tuple, list)) else axes
        return permute_dims(self, cast("Sequence[int]", order) or None)

    def reshape(self, *shape: int | Sequence[int]) -> Array:
        sizes = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        return reshape(self, cast("Sequence[int]", sizes))

    # Case 1: some index is traced, so the selected elements are only known at run time.
    # Case 2 (below): all indices are static. Apply `key` to an array of flat positions with NumPy
    # (which handles slices, ellipsis, newaxis and integer arrays for free), then Gather those
    # positions from the flattened value.
    def __getitem__(self, key: Any) -> Traced:
        keys = key if isinstance(key, tuple) else (key,)
        if builtins.any(isinstance(item, Traced) for item in keys):
            return _gather_traced(self, keys)
        # positions P[i] = row-major position of x[i]; P[key] picks the positions to read
        indices = np.arange(self.size).reshape(self.shape)[key]
        return _gather_positions(self, indices)  # x[key] = flat(x)[P[key]]

    # Python operators. The r-variants cover `constant <op> traced`.
    # `/` always computes in float32.
    # arithmetic
    def __add__(self, other: ArrayLike) -> Traced: return _binary("Add", self, other)
    def __radd__(self, other: ArrayLike) -> Traced: return _binary("Add", other, self)
    def __sub__(self, other: ArrayLike) -> Traced: return _binary("Sub", self, other)
    def __rsub__(self, other: ArrayLike) -> Traced: return _binary("Sub", other, self)
    def __mul__(self, other: ArrayLike) -> Traced: return _binary("Mul", self, other)
    def __rmul__(self, other: ArrayLike) -> Traced: return _binary("Mul", other, self)
    def __truediv__(self, other: ArrayLike) -> Array: return _divide(self, other)  # x / y in float32
    def __rtruediv__(self, other: ArrayLike) -> Array: return _divide(other, self)
    def __pow__(self, other: ArrayLike) -> Array: return power(self, other)
    def __rpow__(self, other: ArrayLike) -> Array: return power(other, self)
    def __floordiv__(self, other: ArrayLike) -> Array: return _floordiv(self, other)  # floor(x / y)
    def __rfloordiv__(self, other: ArrayLike) -> Array: return _floordiv(other, self)
    def __mod__(self, other: ArrayLike) -> Array: return _mod(self, other)  # x - floor(x / y) * y (sign of y)
    def __rmod__(self, other: ArrayLike) -> Array: return _mod(other, self)
    def __divmod__(self, other: ArrayLike) -> tuple[Array, Array]: return _floordiv(self, other), _mod(self, other)
    def __rdivmod__(self, other: ArrayLike) -> tuple[Array, Array]: return _floordiv(other, self), _mod(other, self)
    def __eq__(self, other: ArrayLike) -> Traced: return _binary("Equal", self, other, output_dtype=BOOL)
    # x != y = not (x = y), so nan != nan
    def __ne__(self, other: ArrayLike) -> Traced: return _unary("Not", _binary("Equal", self, other, output_dtype=BOOL))
    def __lt__(self, other: ArrayLike) -> Traced: return _binary("Less", self, other, output_dtype=BOOL)
    def __le__(self, other: ArrayLike) -> Traced: return _binary("LessOrEqual", self, other, output_dtype=BOOL)
    def __gt__(self, other: ArrayLike) -> Traced: return _binary("Greater", self, other, output_dtype=BOOL)
    def __ge__(self, other: ArrayLike) -> Traced: return _binary("GreaterOrEqual", self, other, output_dtype=BOOL)
    # &, |, ^ are commutative, so the reflected methods are the same functions.
    def __and__(self, other: ArrayLike) -> Traced: return _bitwise("And", self, other)
    __rand__ = __and__
    def __or__(self, other: ArrayLike) -> Traced: return _bitwise("Or", self, other)
    __ror__ = __or__
    def __xor__(self, other: ArrayLike) -> Traced: return _bitwise("Xor", self, other)
    __rxor__ = __xor__
    def __lshift__(self, other: ArrayLike) -> Traced: return _shift(self, other, "LEFT")
    def __rshift__(self, other: ArrayLike) -> Traced: return _shift(self, other, "RIGHT")
    def __rlshift__(self, other: ArrayLike) -> Traced: return _shift(other, self, "LEFT")
    def __rrshift__(self, other: ArrayLike) -> Traced: return _shift(other, self, "RIGHT")
    def __matmul__(self, other: ArrayLike) -> Array: return matmul(self, other)
    def __rmatmul__(self, other: ArrayLike) -> Array: return matmul(other, self)

    def __invert__(self) -> Traced:
        if self.dtype == BOOL:
            return _unary("Not", self)  # not x
        return _unary("BitwiseNot", self)  # ~x = -x - 1 (two's complement)
    def __neg__(self) -> Traced: return _unary("Neg", self)
    def __abs__(self) -> Traced: return _unary("Abs", self)
    # Defining __eq__ removes the default hash; restore identity hashing so values can be dict keys.
    __hash__ = object.__hash__


# The methods above call into modules that are built on these classes, so import them last.
from ._arithmetic import (  # noqa: E402
    _divide,
    _floordiv,
    _mod,
    add,
    bitwise_and,
    bitwise_or,
    bitwise_xor,
    divide,
    equal,
    floor_divide,
    greater,
    greater_equal,
    invert,
    left_shift,
    less,
    less_equal,
    mod,
    multiply,
    not_equal,
    power,
    right_shift,
    subtract,
)
from ._elementwise import abs, negative  # noqa: E402
from ._indexing import _at_add, _at_set, _gather_const, _gather_positions, _gather_traced  # noqa: E402
from ._primitives import _binary, _bitwise, _cast, _first_traced, _shift, _unary  # noqa: E402
from ._products import matmul  # noqa: E402
from ._reductions import _reduce, mean  # noqa: E402
from ._shaping import permute_dims, reshape, squeeze  # noqa: E402
