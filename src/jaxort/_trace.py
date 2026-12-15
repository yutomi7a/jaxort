"""Core of the jax / jax.numpy stand-in: records computations as an ONNX graph.

memo-lang (pure Python) compiles `@memo` models into `@jax.jit` functions. jaxort's `jit` traces such a function once
per combination of argument types and records computations on argument-dependent values (class `Traced`) as ONNX nodes.
Values that do not depend on the arguments (domains, constants) are computed eagerly with NumPy (class `ConstArray`).
The recorded graph is serialized to an ONNX model (`_onnx.py`) and run with onnxruntime (onnxruntime-web in the browser).
Every recorded value has a leading batch axis B, so the same model computes both a single call (B=1) and
a call mapped with `jax.vmap` (B=N).
"""
from __future__ import annotations

import builtins
import functools
import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, NoReturn, Protocol, cast

import numpy as np

from . import _onnx, _runtime
from ._tree import PyTreeDef, tree_flatten, tree_leaves, tree_map

# Types used in the annotations. A jnp function returns an Array: a Traced value while tracing (when it
# depends on the arguments), otherwise an eager ConstArray. Like JAX's, it accepts arrays (traced or NumPy) and
# scalars (ArrayLike); constructors such as jnp.array also take nested lists. ConstantLike is what is turned
# into a NumPy array.
type Array = Traced | ConstArray
type ArrayLike = Traced | np.ndarray | np.generic | bool | int | float
type ConstantLike = np.ndarray | np.generic | bool | int | float | list[Any] | tuple[Any, ...]
type DTypeLike = np.dtype | type | str
type Axis = int | Sequence[int] | None
type ShapeLike = int | Sequence[int]
type Shape = tuple[int, ...]


class _NamedFunction(Protocol):
    """A NumPy function or ufunc (anything callable with a __name__)."""

    @property
    def __name__(self) -> str: ...

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


# Loop body: (iteration counter, carries) -> (new carries, per-iteration outputs).
type LoopBody = Callable[[Traced, list[Traced]], tuple[Sequence[ArrayLike], Sequence[ArrayLike]]]
# What jit records for one argument signature: the session (None if every output is constant),
# the constant outputs (None where the session computes the output) and the output structure.
type _Recording = tuple[_runtime.Session | None, list[ConstArray | None], PyTreeDef]

# The graph currently being recorded; None outside tracing (ops on Traced only run while tracing).
_graph = cast("Graph", None)

# Short aliases for the dtypes that traced values may have.
_ONNX_TYPE = _onnx.DTYPE_TO_ONNX
F32, I32, I64, BOOL, U32 = (np.dtype(name) for name in ("float32", "int32", "int64", "bool", "uint32"))


# Map any NumPy dtype onto the few dtypes jaxort records, as JAX does with x64 disabled
# (float64 -> float32, int64 -> int32). Only wide unsigned types stay unsigned.
def _canonical_dtype(dtype: DTypeLike) -> np.dtype:
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        return F32
    if dtype.kind == "u" and dtype.itemsize >= 4:
        return U32  # PRNG keys (jax.random) are uint32
    if dtype.kind in "iu":
        return I32
    if dtype.kind == "b":
        return BOOL
    raise TypeError(f"unsupported dtype {dtype}")


class Graph:
    """A graph being recorded. A Loop body (a graph with a parent) shares the name counter, constants and shape table with the outer graph."""

    # nodes: list of (op_type, input names, output names, attrs), in execution order.
    def __init__(self, parent: Graph | None = None) -> None:
        self.nodes, self.parent = [], parent
        # The outermost graph creates the shared tables; a Loop body aliases them, so that names stay
        # unique and constants and shapes recorded outside are visible inside the body.
        if parent is None:
            self.root, self.initializers, self.name_count = self, [], 0
            self.value_specs = {}      # name -> (shape without the batch axis, dtype). Registered when a Traced is created (used by grad)
            self.constants = {}    # constant name -> value
            self.no_grad = set()  # outputs of stop_gradient
            self.loops = {}     # name of a Loop's first output -> information for differentiation (see _loop)
            self.stacked = {}   # name of per-iteration Loop outputs reordered to (B, iterations, ...) -> name of the Loop output
            self.custom_vjps = {}  # output of _with_vjp -> (names of the values it differentiates to, vjp rule)
        else:
            self.root, self.initializers = parent.root, parent.initializers
            self.value_specs, self.constants, self.no_grad = parent.value_specs, parent.constants, parent.no_grad
            self.loops, self.stacked = parent.loops, parent.stacked
            self.custom_vjps = parent.custom_vjps
        self.batch_ref = None  # a traced value used to get the size of the batch axis B (used by _batch_const)

    # Return a new unique value name (the counter lives on the root graph).
    def fresh(self, prefix: str = "v") -> str:
        self.root.name_count += 1
        return f"{prefix}{self.root.name_count}"

    # Register a NumPy array as an initializer (a constant of the model) and return its name.
    # Constants do not carry the batch axis B.
    def const(self, np_array: ConstantLike, dtype: DTypeLike | None = None) -> str:
        np_array = np.asarray(np_array)
        if dtype is not None:
            np_array = np_array.astype(dtype)
        name = self.fresh("c")
        np_array = np.array(np_array, order="C")  # ascontiguousarray would turn a 0-d array into a 1-d one
        self.initializers.append((name, np_array))
        self.constants[name] = np_array
        return name

    # Append a single-output node and return the name of its output.
    def op(self, op_type: str, inputs: Iterable[str], **attrs: Any) -> str:
        output = self.fresh()
        self.nodes.append((op_type, list(inputs), [output], attrs))
        return output


# A ConstArray method that runs the ndarray method `name` and narrows the result to JAX's dtypes.
def _narrowed(name: str) -> Callable[..., ConstArray]:
    def method(self: np.ndarray, *args: Any, **kwargs: Any) -> ConstArray:
        return _as_constant(getattr(np.ndarray, name)(self, *args, **kwargs))
    method.__name__ = name
    return method


class ConstArray(np.ndarray):
    """Eager constant. Differences from ndarray: indexing with a traced index records a Gather, and operators and
    reductions return the dtypes JAX returns instead of NumPy's (no int64 / float64)."""

    # Operators go through the jnp functions defined further down, which handle constants and traced values alike.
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
        return result if isinstance(result, np.ndarray) else np.asarray(result).view(ConstArray)

    # JAX's functional update syntax, `x.at[key].set(values)` (memo's print_table uses it).
    @property
    def at(self) -> _At:
        return _At(self)


class _At:
    """`x.at`: indexing it picks the elements to update."""

    def __init__(self, array: ConstArray) -> None:
        self.array = array

    def __getitem__(self, key: Any) -> _AtIndex:
        return _AtIndex(self.array, key)


class _AtIndex:
    """`x.at[key]`. Only `set` on constant arrays is supported."""

    def __init__(self, array: ConstArray, key: Any) -> None:
        self.array, self.key = array, key

    def set(self, values: ConstantLike) -> ConstArray:
        """Return a copy of the array with the elements at `key` replaced. Unlike JAX, which drops
        out-of-bounds updates, an index out of bounds raises IndexError."""
        keys = self.key if isinstance(self.key, tuple) else (self.key,)
        if _first_traced(*keys, *tree_leaves(values)) is not None:
            raise NotImplementedError(".at[...].set with a traced index or value is not supported yet")
        result = np.array(self.array)
        result[self.key] = values
        return result.view(ConstArray)


def _as_constant(value: ConstantLike) -> ConstArray:
    """Eager value → ConstArray with JAX-like default dtypes."""
    np_array = np.asarray(value)
    # Narrow float64 / int64 / small int types. Booleans and the already supported dtypes are kept.
    if np_array.dtype.kind in "fiu" and np_array.dtype not in (F32, I32, U32):
        np_array = np_array.astype(_canonical_dtype(np_array.dtype))
    return np_array.view(ConstArray)


class Traced:
    """Traced value: ONNX tensor of physical shape (B, *shape)."""
    __array_ufunc__ = None  # make NumPy defer to our reflected operators

    # `shape` is the logical shape (what user code sees). The recorded tensor is (B, *shape).
    def __init__(self, name: str, shape: Iterable[int], dtype: DTypeLike) -> None:
        self.name, self.shape, self.dtype = name, tuple(int(size) for size in shape), np.dtype(dtype)
        if _graph is not None:
            _graph.value_specs[name] = (self.shape, self.dtype)

    # ndim and size, like all shapes here, exclude the batch axis.
    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    # __len__ also lets Python iterate over a traced array element by element.
    def __len__(self) -> int:
        return self.shape[0]

    # The value is unknown at trace time, so `if x:` or `while x:` cannot be recorded.
    def __bool__(self) -> NoReturn:
        raise TypeError("traced value used in Python control flow (not allowed in memo/JAX either)")

    def __repr__(self) -> str:
        return f"Traced({self.name}, {self.shape}, {self.dtype})"

    # The array methods below mirror the jax.Array methods and delegate to the jnp functions.
    def astype(self, dtype: DTypeLike) -> Traced:
        return _cast(self, _canonical_dtype(dtype))

    def sum(self, axis: Axis = None, keepdims: bool = False) -> Traced:
        return _reduce("ReduceSum", self, axis, keepdims)

    def max(self, axis: Axis = None, keepdims: bool = False) -> Traced:
        return _reduce("ReduceMax", self, axis, keepdims)

    def min(self, axis: Axis = None, keepdims: bool = False) -> Traced:
        return _reduce("ReduceMin", self, axis, keepdims)

    def mean(self, axis: Axis = None, keepdims: bool = False) -> Array:
        return mean(self, axis, keepdims)

    def ravel(self) -> Array:
        return reshape(self, (-1,))

    flatten = ravel
    @property
    def T(self) -> Array:
        return permute_dims(self)

    @property
    def at(self) -> NoReturn:
        raise NotImplementedError(".at[...] on a traced value is not supported yet")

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
        indices = np.arange(self.size).reshape(self.shape)[key]
        return _gather_positions(self, indices)

    # Python operators. The r-variants cover `constant <op> traced`.
    # `/` always computes in float32.
    # arithmetic
    def __add__(self, other: ArrayLike) -> Traced: return _binary("Add", self, other)
    def __radd__(self, other: ArrayLike) -> Traced: return _binary("Add", other, self)
    def __sub__(self, other: ArrayLike) -> Traced: return _binary("Sub", self, other)
    def __rsub__(self, other: ArrayLike) -> Traced: return _binary("Sub", other, self)
    def __mul__(self, other: ArrayLike) -> Traced: return _binary("Mul", self, other)
    def __rmul__(self, other: ArrayLike) -> Traced: return _binary("Mul", other, self)
    def __truediv__(self, other: ArrayLike) -> Array: return _divide(self, other)
    def __rtruediv__(self, other: ArrayLike) -> Array: return _divide(other, self)
    def __pow__(self, other: ArrayLike) -> Array: return power(self, other)
    def __rpow__(self, other: ArrayLike) -> Array: return power(other, self)
    def __floordiv__(self, other: ArrayLike) -> Array: return _floordiv(self, other)
    def __rfloordiv__(self, other: ArrayLike) -> Array: return _floordiv(other, self)
    def __mod__(self, other: ArrayLike) -> Array: return _mod(self, other)
    def __rmod__(self, other: ArrayLike) -> Array: return _mod(other, self)
    def __eq__(self, other: ArrayLike) -> Traced: return _binary("Equal", self, other, output_dtype=BOOL)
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
    def __matmul__(self, other: ArrayLike) -> Array: return matmul(self, other)
    def __rmatmul__(self, other: ArrayLike) -> Array: return matmul(other, self)

    def __invert__(self) -> Traced:
        if self.dtype == BOOL:
            return _unary("Not", self)
        return _unary("BitwiseNot", self)
    def __neg__(self) -> Traced: return _unary("Neg", self)
    def __abs__(self) -> Traced: return _unary("Abs", self)
    # Defining __eq__ removes the default hash; restore identity hashing so values can be dict keys.
    __hash__ = object.__hash__


# Record a Cast node, unless the value already has the requested dtype.
def _cast(value: Traced, dtype: np.dtype) -> Traced:
    if value.dtype == dtype:
        return value
    return Traced(_graph.op("Cast", [value.name], to=_ONNX_TYPE[dtype]), value.shape, dtype)


<<<<<<< HEAD
def _add_leading_axes(value, rank):
=======
def _pad(value: Traced, rank: int) -> Traced:
>>>>>>> refs/remotes/origin/main
    """Insert logical axes at the front (after the batch axis) to reach `rank`."""
    num_new_axes = rank - value.ndim
    if num_new_axes <= 0:
        return value
    # Axis 0 is the batch axis, so the new axes are inserted starting at position 1.
    output = _graph.op("Unsqueeze", [value.name, _graph.const(list(range(1, 1 + num_new_axes)), I64)])
    return Traced(output, (1,) * num_new_axes + value.shape, value.dtype)


# Promotion order for mixed-dtype operations: the operand with the higher rank wins, as in JAX with
# x64 disabled (bool < uint32 < int32 < int64 < float32). float64 is only used internally
# (FMA in random and float32 sums).
_DTYPE_RANK = {BOOL: 0, U32: 1, I32: 2, I64: 3, F32: 4, np.dtype("float64"): 5}
_KIND_RANK = {"b": 0, "u": 1, "i": 1, "f": 2}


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
    return builtins.max(lhs_dtype, rhs_dtype, key=lambda candidate: _DTYPE_RANK[candidate])


# Name of an operand of an elementwise op: traced values are cast and padded to the output rank so that
# ONNX broadcasting lines up behind the batch axis; constants are stored in the model and broadcast from the right.
def _as_input(operand, dtype, rank):
    if isinstance(operand, Traced):
        return _add_leading_axes(_cast(operand, dtype), rank).name
    return _graph.const(np.asarray(operand), dtype)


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
            op_type = "Or" if op_type == "Add" else "And"
        elif op_type != "Equal":  # Max, Min and the order comparisons
            dtype = I32
    lhs_shape = lhs.shape if isinstance(lhs, Traced) else np.shape(lhs)
    rhs_shape = rhs.shape if isinstance(rhs, Traced) else np.shape(rhs)
    shape = np.broadcast_shapes(lhs_shape, rhs_shape)
<<<<<<< HEAD
    lhs_name, rhs_name = _as_input(lhs, dtype, len(shape)), _as_input(rhs, dtype, len(shape))
=======

    # Traced operands are cast and padded to the output rank so that ONNX broadcasting lines up
    # behind the batch axis; constants are stored in the model and broadcast from the right.
    def as_input(operand: ArrayLike) -> str:
        if isinstance(operand, Traced):
            return _pad(_cast(operand, dtype), len(shape)).name
        return _graph.const(np.asarray(operand), dtype)

    lhs_name, rhs_name = as_input(lhs), as_input(rhs)
>>>>>>> refs/remotes/origin/main
    output = Traced(_graph.op(op_type, [lhs_name, rhs_name], **attrs), shape, output_dtype or dtype)
    return output if output_dtype else _cast(output, result_dtype)


def _bitwise(kind: str, lhs: ArrayLike, rhs: ArrayLike) -> Traced:
    """& | ^. Logical ops for booleans, bitwise ops for integers (same as JAX)."""
    if _dtype_of(lhs) == BOOL and _dtype_of(rhs) == BOOL:
        return _binary(kind, lhs, rhs, force=BOOL)
    return _binary("Bitwise" + kind, lhs, rhs)


def _shift(lhs: ArrayLike, rhs: ArrayLike, direction: str) -> Traced:
    """<< and >>. ONNX BitShift only supports unsigned integers, so these work only on uint32 (PRNG keys)."""
    if _dtype_of(lhs) != U32:
        raise NotImplementedError("<< and >> on traced values only support uint32")
    return _binary("BitShift", lhs, rhs, force=U32, direction=direction)


def _is_integer(value: ArrayLike) -> bool:
    dtype = value.dtype if isinstance(value, Traced) else np.asarray(value).dtype
    return np.dtype(dtype).kind in "iub"


# True division, in float32.
def _divide(lhs: ArrayLike, rhs: ArrayLike) -> Array:
    quotient = _binary("Div", lhs, rhs, force=F32)
    # JAX (through XLA) gives 0 for False / scalar even where 0 / scalar would be NaN.
    if _dtype_of(lhs) == BOOL and shape(rhs) == ():
        return where(lhs, quotient, 0.0)
    return quotient


# Floor division with NumPy / JAX rounding (toward negative infinity).
def _floordiv(lhs: ArrayLike, rhs: ArrayLike) -> Array:
    if _is_integer(lhs) and _is_integer(rhs):
        return _integer_division(lhs, rhs, remainder=False)
    # JAX's float_divmod (as in CPython): divide what is left after taking out the remainder, so that
    # infinite operands give the same results.
    lhs, rhs = array(lhs).astype(F32), array(rhs).astype(F32)
    remainder = _binary("Mod", lhs, rhs, fmod=1)
    quotient = _binary("Div", where(equal(rhs, 0), lhs, _binary("Sub", lhs, remainder)), rhs)
    step_down = (remainder != 0) & (sign(rhs) != sign(remainder))
    return round(where(step_down, quotient - 1, quotient))


# Remainder with the sign of the divisor, as in Python. For floats, ONNX Mod gives the remainder with
# the sign of the dividend (like C's fmod); add the divisor where the signs differ.
def _mod(lhs: ArrayLike, rhs: ArrayLike) -> Array:
    if _is_integer(lhs) and _is_integer(rhs):
        return _integer_division(lhs, rhs, remainder=True)
    remainder = _binary("Mod", lhs, rhs, force=F32, fmod=1)
    signs_differ = (remainder < 0) != less(rhs, 0)
    return where(signs_differ & (remainder != 0), _binary("Add", remainder, rhs, force=F32), remainder)


# What JAX returns for integer division by zero: x % 0 is 0; x // 0 is -2 (-1 for x == 0), or the
# largest value for uint32.
def _zero_divisor_result(lhs: ArrayLike, result_dtype: np.dtype, remainder: bool) -> ArrayLike:
    if remainder:
        return 0
    return np.uint32(0xFFFFFFFF) if result_dtype == U32 else where(equal(lhs, 0), -1, -2)


# Integer // and % of traced values. onnxruntime fails on a zero divisor, so divide by 1 there and
# then write JAX's result.
def _integer_division(lhs: ArrayLike, rhs: ArrayLike, remainder: bool) -> Traced:
    result_dtype = _promote(lhs, rhs)
    dtype = I32 if result_dtype == BOOL else result_dtype
    lhs, rhs = array(lhs).astype(dtype), array(rhs).astype(dtype)
    by_zero = equal(rhs, 0)
    may_be_zero = isinstance(by_zero, Traced) or bool(np.any(by_zero))
    divisor = where(by_zero, 1, rhs) if may_be_zero else rhs
    if remainder:
        output = _binary("Mod", lhs, divisor)
    else:
        quotient = _binary("Div", lhs, divisor)  # truncates toward zero, so step down where the signs differ and it is inexact
        inexact = _binary("Sub", lhs, _binary("Mul", quotient, divisor)) != 0
        signs_differ = less(lhs, 0) != less(divisor, 0)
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
                return _as_constant(np.fmod(lhs_value, rhs_value) if remainder else np.divide(lhs_value, rhs_value))
        return _binary("Mod", lhs, rhs, fmod=1) if remainder else _binary("Div", lhs, rhs)
    # JAX returns x for x rem 0, and -1 (the largest value for uint32) for x div 0.
    by_zero = equal(rhs, 0)
    divisor = where(by_zero, 1, rhs)
    if not traced:
        lhs_value, divisor_value = cast(np.ndarray, lhs), cast(np.ndarray, divisor)
        result = np.fmod(lhs_value, divisor_value) if remainder else np.subtract(lhs_value, np.fmod(lhs_value, divisor_value)) // np.asarray(divisor_value)
        result = _as_constant(result)
    else:
        result = _binary("Mod", lhs, divisor, fmod=1) if remainder else _binary("Div", lhs, divisor)
    fill = lhs if remainder else np.uint32(0xFFFFFFFF) if dtype == U32 else -1
    return where(by_zero, fill, result).astype(dtype)


# Integer ** of constants or traced values, following JAX: products that wrap around on overflow.
def _integer_power(base: ArrayLike, exponent: ArrayLike, dtype: np.dtype, scalar_exponent: bool) -> Array:
    base = array(base).astype(dtype)
    with np.errstate(over="ignore"):
        if scalar_exponent:  # lax.integer_pow: square and multiply over all bits of the known exponent
            count = operator.index(cast("int", exponent))
            if count < 0:
                raise TypeError("integers cannot be raised to negative powers")
            result = None
            while count:
                if count & 1:
                    result = base if result is None else multiply(result, base)
                count >>= 1
                if count:
                    base = multiply(base, base)
            return ones_like(base) if result is None else result
        # Otherwise JAX looks only at the low 6 bits of the exponent (so -1 acts as 63).
        exponent = array(exponent).astype(dtype)
        result = where(logical_and(equal(base, 0), not_equal(exponent, 0)), 0, 1).astype(dtype)
        for bit in range(6):
            result = where(not_equal(bitwise_and(exponent, 1 << bit), 0), multiply(result, base), result)
            base = multiply(base, base)
        return result


# Elementwise op that keeps shape and dtype. float_only casts integer / bool inputs to float32.
def _unary(op_type: str, value: Traced, float_only: bool = False) -> Traced:
    if float_only:
        value = _cast(value, F32)
    elif op_type in ("Floor", "Ceil") and value.dtype.kind != "f":
        return value  # already whole numbers
    elif op_type == "Not":
        value = _cast(value, BOOL)
    elif value.dtype == BOOL:
        if op_type == "Abs":
            return value
        if op_type in ("Neg", "Sign"):
            raise TypeError(f"{op_type} is not defined for booleans")
    elif value.dtype == U32 and op_type == "Neg":
        return _binary("Sub", 0, value)  # ONNX Neg has no uint32 kernel
    return Traced(_graph.op(op_type, [value.name]), value.shape, value.dtype)


# Turn `axis` (None, int or sequence, possibly negative) into a list of logical axes.
def _normalize_axes(value: Traced, axis: Axis) -> list[int]:
    if axis is None:
        return list(range(value.ndim))
    return [int(dim) % value.ndim for dim in _int_list(axis)]


def _int_list(value: int | Sequence[int]) -> list[int]:
    """An axis argument (one int or a sequence of them) as a list."""
    return list(value) if isinstance(value, (tuple, list)) else [cast("int", value)]


# onnxruntime reductions and CumSum have no kernels for bool and uint32, so compute these in a wider type.
_WIDENED = {BOOL: I32, U32: I64}


# For max / min / argmax / argmin, uint32 is shifted into the int32 range instead (which keeps the order),
# because int64 ReduceMax is wrong in some onnxruntime builds.
def _shift_to_int32(value: Traced) -> Traced:
    return _cast(_binary("Sub", value, 2 ** 31, force=I64), I32)


def _shift_to_uint32(value: Traced) -> Traced:
    return _cast(_binary("Add", value, 2 ** 31, force=I64), U32)


# Shared by sum / max / min / prod / logsumexp. As in JAX, sums and products of booleans are int32,
# while max and min stay boolean.
def _reduce(op_type: str, value: Traced, axis: Axis, keepdims: bool) -> Traced:
    axes = _normalize_axes(value, axis)
    result_dtype = I32 if value.dtype == BOOL and op_type not in ("ReduceMax", "ReduceMin") else value.dtype
    if not axes:
        return _cast(value, result_dtype)
    shifted = value.dtype == U32 and op_type in ("ReduceMax", "ReduceMin")
    # onnxruntime's int32 ReduceSum saturates on overflow, but JAX wraps around: sum in int64 and cast back.
    # Its float32 ReduceSum adds almost sequentially, so the error grows with the element count: sum in float64.
    wide = {I32: I64, F32: np.dtype("float64")}.get(value.dtype) if op_type == "ReduceSum" else None
    wide = wide or _WIDENED.get(value.dtype, value.dtype)
    value = _shift_to_int32(value) if shifted else _cast(value, wide)
    output = _graph.op(op_type, [value.name, _graph.const([dim + 1 for dim in axes], I64)], keepdims=int(keepdims))
    shape = tuple((1 if dim_index in axes else size) for dim_index, size in enumerate(value.shape) if keepdims or dim_index not in axes)
    result = Traced(output, shape, value.dtype)
    return _shift_to_uint32(result) if shifted else _cast(result, result_dtype)


<<<<<<< HEAD
def _gather_positions(value, indices):
    """Elements of a traced value at constant flat (row-major) positions, in the shape of `indices`."""
    flat = Traced(_graph.op("Reshape", [value.name, _graph.const([0, -1], I64)]), (value.size,), value.dtype).name
    output = _graph.op("Gather", [flat, _graph.const(indices, I64)], axis=1)
    return Traced(output, indices.shape, value.dtype)


def _gather_const(table, key):
=======
def _gather_const(table: ConstantLike, key: Sequence[Any]) -> Traced:
>>>>>>> refs/remotes/origin/main
    """table[key] where some key entries are traced integer arrays (memo's array lookups)."""
    table = np.asarray(table)
    num_indexed = len(key)
    if num_indexed > table.ndim:
        raise IndexError("too many indices")
    flat_index, stride = _flat_index(table.shape, key)
    data = table.reshape((stride,) + table.shape[num_indexed:])
    flat_index = _cast(cast(Traced, flat_index), I64)  # some index is traced
    output = _graph.op("Gather", [_graph.const(data, _canonical_dtype(table.dtype)), flat_index.name], axis=0)
    return Traced(output, flat_index.shape + table.shape[num_indexed:], _canonical_dtype(table.dtype))


# Combine the indices for the leading len(key) axes into one row-major flat index.
# Returns (flat_index, stride), where stride is the product of the indexed axis sizes.
# Negative indices count from the end of their axis.
def _flat_index(shape: Sequence[int], key: Sequence[Any]) -> tuple[ArrayLike, int]:
    flat_index: ArrayLike | None = None
    stride = 1
    for dim in reversed(range(len(key))):
        index, size = key[dim], shape[dim]
        if isinstance(index, slice) or index is None or index is Ellipsis:
            raise NotImplementedError("mixing slices and traced indices")
        if isinstance(index, Traced):
            wide_index = _cast(index, I64)
            index = where(wide_index < 0, wide_index + size, wide_index)
        else:
            index = np.asarray(index) % size
        term = index * stride
        flat_index = term if flat_index is None else cast("Array", flat_index) + term
        stride *= size
    return cast("ArrayLike", flat_index), stride


def _gather_traced(value: Traced, key: Sequence[Any]) -> Traced:
    """value[key] where value is traced and key holds integer indices (some traced) for the leading axes."""
    num_indexed = len(key)
    flat_index, flat_size = _flat_index(value.shape, key)
    # Flatten the indexed leading axes of `value` into one, then pick one position per batch
    # element with GatherND (batch_dims=1 keeps each batch element's data separate).
    flat_index = _cast(flat_index if isinstance(flat_index, Traced) else _batch_const(flat_index, value), I64)
    trailing_shape = list(value.shape[num_indexed:])
    data = Traced(_graph.op("Reshape", [value.name, _graph.const([0, flat_size] + trailing_shape, I64)]), [flat_size] + trailing_shape, value.dtype).name
    indices = _graph.op("Unsqueeze", [flat_index.name, _graph.const([-1], I64)])
    output = _graph.op("GatherND", [data, indices], batch_dims=1)
    return Traced(output, flat_index.shape + tuple(trailing_shape), value.dtype)


def _batch_const(constant: ConstantLike, batch_ref: Traced) -> Traced:
    """Turn an eager constant into a traced value with the batch axis of `batch_ref`."""
    constant = np.asarray(constant)
    # B is only known at run time: read it from `batch_ref` and Expand the constant to (B, *shape).
    batch_size = _graph.op("Shape", [batch_ref.name], start=0, end=1)
    target_shape = _graph.op("Concat", [batch_size, _graph.const(list(constant.shape), I64)], axis=0)
    constant_name = _graph.const(constant[None], _canonical_dtype(constant.dtype))
    return Traced(_graph.op("Expand", [constant_name, target_shape]), constant.shape, _canonical_dtype(constant.dtype))


# ---------------------------------------------------------------- jax.numpy stand-in

# Helpers used by the jnp functions to decide between computing eagerly and recording.
def _first_traced(*values: object) -> Traced | None:
    return next((value for value in values if isinstance(value, Traced)), None)


# Like isinstance(value, Traced), but also looks inside nested lists and tuples.
def _contains_traced(value: object) -> bool:
    if isinstance(value, Traced):
        return True
    return isinstance(value, (list, tuple)) and builtins.any(_contains_traced(element) for element in value)


# jnp.array: traced values pass through, nested lists holding traced values are stacked,
# and everything else becomes a constant.
def array(x: ArrayLike | Sequence[Any], dtype: DTypeLike | None = None, copy: bool | None = None) -> Array:
    if isinstance(x, Traced):
        return x.astype(dtype) if dtype is not None else x
    if isinstance(x, type):
        x = list(cast("Iterable[Any]", x))
    if isinstance(x, (list, tuple)) and _contains_traced(x):
        return stack([array(element) for element in x])
    constant = _as_constant(cast("ConstantLike", x))
    return _as_constant(constant.astype(dtype)) if dtype is not None else constant


asarray = array


# ones / zeros and their *_like forms are always constants, even inside a trace.
def ones(shape: ShapeLike, dtype: DTypeLike = F32) -> ConstArray:
    return _as_constant(np.ones(shape, dtype))


def zeros(shape: ShapeLike, dtype: DTypeLike = F32) -> ConstArray:
    return _as_constant(np.zeros(shape, dtype))


def zeros_like(x: ArrayLike, dtype: DTypeLike | None = None) -> ConstArray:
    if isinstance(x, Traced):
        return _as_constant(np.zeros(x.shape, dtype or x.dtype))
    return _as_constant(np.zeros_like(x, dtype=dtype))


def ones_like(x: ArrayLike, dtype: DTypeLike | None = None) -> ConstArray:
    if isinstance(x, Traced):
        return _as_constant(np.ones(x.shape, dtype or x.dtype))
    return _as_constant(np.ones_like(x, dtype=dtype))


broadcast_shapes = np.broadcast_shapes


# Prepend axes up to the target rank, then Expand (the leading 1 keeps the batch axis as is).
def broadcast_to(x: ArrayLike, shape: Sequence[int]) -> Array:
    shape = tuple(int(size) for size in shape)
    if not isinstance(x, Traced):
        return _as_constant(np.broadcast_to(x, shape))
    padded = _add_leading_axes(x, len(shape))
    output = _graph.op("Expand", [padded.name, _graph.const([1] + list(shape), I64)])
    return Traced(output, shape, x.dtype)


def broadcast_arrays(*xs: ArrayLike) -> list[Array]:
    shape = np.broadcast_shapes(*[np.shape(item) if not isinstance(item, Traced) else item.shape for item in xs])
    return [broadcast_to(item, shape) for item in xs]


def reshape(x: ArrayLike, shape: ShapeLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.reshape(x, shape))
    # Let NumPy resolve -1 and validate the new shape; the 0 in the Reshape target keeps B.
    shape = list(np.empty(x.shape, dtype=np.int8).reshape(shape).shape)
    output = _graph.op("Reshape", [x.name, _graph.const([0] + shape, I64)])
    return Traced(output, shape, x.dtype)


# The Transpose permutation keeps axis 0 (batch) in place and shifts the logical axes by one.
def permute_dims(x: ArrayLike, axes: Sequence[int] | None = None) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.transpose(x, axes))
    axes = list(reversed(range(x.ndim))) if axes is None else [int(dim) % x.ndim for dim in axes]
    output = _graph.op("Transpose", [x.name], perm=[0] + [dim + 1 for dim in axes])
    return Traced(output, tuple(x.shape[dim] for dim in axes), x.dtype)


transpose = permute_dims


def swapaxes(x: ArrayLike, a: int, b: int) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.swapaxes(x, a, b))
    perm = list(range(x.ndim))
    a, b = a % x.ndim, b % x.ndim
    perm[a], perm[b] = perm[b], perm[a]
    return permute_dims(x, perm)


# Build the permutation: moved axes go to their destinations, the others fill the remaining
# slots in their original order.
def moveaxis(x: ArrayLike, src: int | Sequence[int], dst: int | Sequence[int]) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.moveaxis(np.asarray(x), src, dst))
    all_axes = list(range(x.ndim))
    sources = [source % x.ndim for source in _int_list(src)]
    destinations = [destination % x.ndim for destination in _int_list(dst)]
    remaining = [dim for dim in all_axes if dim not in sources]
    moved: list[int | None] = [None] * x.ndim
    for source, destination in zip(sources, destinations):
        moved[destination] = source
    remaining_iter = iter(remaining)
    return permute_dims(x, [entry if entry is not None else next(remaining_iter) for entry in moved])


# expand_dims and squeeze are Unsqueeze / Squeeze with every axis shifted past the batch axis.
def expand_dims(x: ArrayLike, axis: int | Sequence[int]) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.expand_dims(x, axis))
    new_ndim = x.ndim + (len(axis) if isinstance(axis, (tuple, list)) else 1)
    axes = sorted(dim % new_ndim for dim in _int_list(axis))
    output = _graph.op("Unsqueeze", [x.name, _graph.const([dim + 1 for dim in axes], I64)])
    shape = list(x.shape)
    for dim in axes:
        shape.insert(dim, 1)
    return Traced(output, shape, x.dtype)


def squeeze(x: ArrayLike, axis: Axis = None) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.squeeze(x, axis))
    axes = [dim_index for dim_index, size in enumerate(x.shape) if size == 1] if axis is None else _normalize_axes(x, axis)
    if not axes:
        return x
    output = _graph.op("Squeeze", [x.name, _graph.const([dim + 1 for dim in axes], I64)])
    return Traced(output, [size for dim_index, size in enumerate(x.shape) if dim_index not in axes], x.dtype)


# Bring all inputs to one shape and dtype with a batch axis, add the new axis, and Concat.
def stack(xs: Sequence[ArrayLike], axis: int = 0) -> Array:
    batch_ref = _first_traced(*xs)
    if batch_ref is None:
        return _as_constant(np.stack([np.asarray(item) for item in xs], axis))
    xs = broadcast_arrays(*xs)
    dtype = builtins.max((_dtype_of(item) for item in xs), key=lambda candidate: _DTYPE_RANK[candidate])
    xs = [_cast(item if isinstance(item, Traced) else _batch_const(item, batch_ref), dtype) for item in xs]
    new_ndim = xs[0].ndim + 1
    dim = axis % new_ndim
    unsqueezed_shape = list(xs[0].shape)
    unsqueezed_shape.insert(dim, 1)
    unsqueezed = [
        Traced(_graph.op("Unsqueeze", [item.name, _graph.const([dim + 1], I64)]), unsqueezed_shape, dtype).name for item in xs
    ]
    shape = list(xs[0].shape)
    shape.insert(dim, len(xs))
    return Traced(_graph.op("Concat", unsqueezed, axis=dim + 1), shape, dtype)


# Elementwise selection: c ? a : b, with broadcasting and the same weak-scalar rule as _binary.
def where(c: ArrayLike, a: ArrayLike, b: ArrayLike) -> Array:
    if _first_traced(c, a, b) is None:
        return _as_constant(np.where(c, a, b))
    dtype = _promote(a, b)
    c_shape = c.shape if isinstance(c, Traced) else np.shape(c)
    a_shape = a.shape if isinstance(a, Traced) else np.shape(a)
    b_shape = b.shape if isinstance(b, Traced) else np.shape(b)
    shape = np.broadcast_shapes(c_shape, a_shape, b_shape)

<<<<<<< HEAD
    select_dtype = {BOOL: I32, U32: I64}.get(dtype, dtype)  # onnxruntime has no Where kernel for bool or uint32
    output = _graph.op("Where", [_as_input(c, BOOL, len(shape)), _as_input(a, select_dtype, len(shape)), _as_input(b, select_dtype, len(shape))])
    return _cast(Traced(output, shape, select_dtype), dtype)
=======
    def as_input(operand: ArrayLike, dtype: np.dtype) -> str:
        if isinstance(operand, Traced):
            return _pad(_cast(operand, dtype), len(shape)).name
        return _graph.const(np.asarray(operand), dtype)

    select_dtype = {BOOL: I32, U32: I64}.get(dtype, dtype)  # onnxruntime has no Where kernel for bool or uint32
    # onnxruntime (CPU and web) fills the unpicked places of each operand with 0 and merges with
    # x != 0 ? x : y, so -0.0 picked from the first operand (X) becomes +0.0. The second operand (Y) is
    # copied exactly only when both selections are full vectors; when broadcasting makes one of them a
    # scalar along the last axis, a -0.0 scalar is lost from either side. JAX keeps -0.0.
    keep_negative_zero = dtype.kind == "f" and (_may_be_negative_zero(a) or _may_be_negative_zero(b))
    if keep_negative_zero and c_shape != shape:
        # A condition of the full output shape makes both selections full vectors.
        c = broadcast_to(_cast(c, BOOL), shape) if isinstance(c, Traced) else np.broadcast_to(np.asarray(c, bool), shape)
    condition = as_input(c, BOOL)
    if not keep_negative_zero or not _may_be_negative_zero(a):
        output = _graph.op("Where", [condition, as_input(a, select_dtype), as_input(b, select_dtype)])
        return _cast(Traced(output, shape, select_dtype), dtype)
    if isinstance(c, Traced):
        traced_condition = _pad(_cast(c, BOOL), len(shape))
        inverted = _graph.op("Xor", [traced_condition.name, _graph.const(np.bool_(True))])
        _graph.value_specs.setdefault(inverted, (traced_condition.shape, BOOL))
    else:
        inverted = _graph.const(np.logical_not(np.asarray(c, bool)), BOOL)
    # Xor rather than Not: onnxruntime's NotWhereFusion turns Where(Not(c), b, a) back into Where(c, a, b).
    if not _may_be_negative_zero(b):
        # Swap the operands so that the one that may be -0.0 is in the exact Y slot.
        return Traced(_graph.op("Where", [inverted, as_input(b, dtype), as_input(a, dtype)]), shape, dtype)
    # Both may be -0.0. picked = Where(c, a, b) is wrong only for -0.0 from a, swapped = Where(!c, b, a) only
    # for -0.0 from b, so where picked is 0 the right sign is the sign of picked * swapped. The final Where
    # only puts nonzero values in X. The value is built from stop_gradient copies and the gradient is the
    # usual one of where (picked * swapped would give 0 at zeros).
    a_value, b_value = as_input(_stop_gradient(a), dtype), as_input(_stop_gradient(b), dtype)
    picked = _graph.op("Where", [condition, a_value, b_value])
    swapped = _graph.op("Where", [inverted, b_value, a_value])
    is_zero = _graph.op("Equal", [picked, _graph.const(np.float32(0.0))])
    nonzero = _graph.op("Xor", [is_zero, _graph.const(np.bool_(True))])
    value = Traced(_graph.op("Where", [nonzero, picked, _graph.op("Mul", [picked, swapped])]), shape, dtype)
    primals = [operand for operand in (a, b) if isinstance(operand, Traced)]
    if not primals:
        return value

    def vjp(cotangent: Traced) -> list[Array]:
        from ._ad import _sum_to

        grads = {id(a): where(c, cotangent, 0.0), id(b): where(c, 0.0, cotangent)}
        return [_sum_to(grads[id(primal)], primal.shape) for primal in primals]

    return _with_vjp(value, primals, vjp)


# Whether an operand of where can hold -0.0: any traced value, or a constant with a -0.0 element.
def _may_be_negative_zero(operand: ArrayLike) -> bool:
    if isinstance(operand, Traced):
        return True
    values = np.asarray(operand)
    return values.dtype.kind == "f" and bool(np.any((values == 0) & np.signbit(values)))
>>>>>>> refs/remotes/origin/main


# Replace NaN, then +inf, then -inf, one Where at a time. Integers cannot hold them.
def nan_to_num(x: ArrayLike, nan: float = 0.0, posinf: float | None = None, neginf: float | None = None) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.nan_to_num(np.asarray(x), nan=nan, posinf=posinf, neginf=neginf))
    if x.dtype != F32:
        return x
    float_max = float(np.finfo(np.float32).max)
    nan_mask = Traced(_graph.op("IsNaN", [x.name]), x.shape, BOOL)
    result = cast(Traced, where(nan_mask, nan, x))
    posinf_mask = Traced(_graph.op("IsInf", [result.name], detect_negative=0), x.shape, BOOL)
    result = cast(Traced, where(posinf_mask, float_max if posinf is None else posinf, result))
    neginf_mask = Traced(_graph.op("IsInf", [result.name], detect_positive=0), x.shape, BOOL)
    return where(neginf_mask, -float_max if neginf is None else neginf, result)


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


def power(a: ArrayLike, b: ArrayLike) -> Array:
    dtype = _promote(a, b)
    base_dtype, exponent_dtype = _dtype_of(a), _dtype_of(b)
    # As in JAX, a constant integer scalar exponent keeps the dtype of an integer or boolean base.
    scalar_exponent = not isinstance(b, Traced) and np.ndim(b) == 0 and exponent_dtype.kind in "biu" and base_dtype.kind != "f"
    if scalar_exponent:
        dtype = base_dtype
    if dtype.kind == "f":
        count = _concrete_integer(b)
        if count is not None:
            return _float_integer_pow(_cast(a, F32) if isinstance(a, Traced) else array(a).astype(F32), count)
        return _as_constant(np.power(a, b)) if _first_traced(a, b) is None else _binary("Pow", a, b, force=F32)
    return _integer_power(a, b, I32 if dtype == BOOL else dtype, scalar_exponent)


# A known integer scalar exponent (Python int, NumPy integer, 0-d integer array), as jnp.power tests it
# with operator.index; None for anything else.
def _concrete_integer(exponent: ArrayLike) -> int | None:
    if isinstance(exponent, Traced) or np.ndim(exponent) != 0:
        return None
    try:
        return operator.index(cast("int", exponent))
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
        return ones_like(base)
    if count == 1:
        return base
    value = _integer_pow_value(_stop_gradient(base), count)

    def vjp(cotangent: Traced) -> list[Array]:
        slope = multiply(np.float32(2.0), base) if count == 2 else multiply(np.float32(count), _float_integer_pow(base, count - 1))
        return [multiply(cotangent, slope)]

    return _with_vjp(value, [base], vjp)


# lax.integer_pow's value: square and multiply over the bits of |count|, then 1 / result for a negative count.
def _integer_pow_value(base: Array, count: int) -> Array:
    if count == 0:
        return ones_like(base)
    remaining, result = builtins.abs(count), cast("Array", None)  # count != 0, so the loop sets result
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        while remaining:
            if remaining & 1:
                result = base if result is None else multiply(result, base)
            remaining >>= 1
            if remaining:
                base = multiply(base, base)
        if count > 0:
            return result
        if not isinstance(result, Traced):
            return divide(np.float32(1.0), result)
        # 1 / result with the 1 expanded to the batch at run time (like JAX's full_like): onnxruntime's
        # DivMulFusion rewrites c * Div(1, y) with a constant 1 into Div(c, y), which rounds once instead of
        # twice (the gradient -3 * x**-4 of x**-3 changed by 1 ulp). Its Reciprocal kernel is not exact for
        # vectors (1 / 1e-45 gave -inf).
        return divide(_batch_const(np.ones(result.shape, np.float32), result), result)


def _with_vjp(value: Array, primals: Sequence[Traced], vjp: Callable[[Traced], Sequence[ArrayLike | None]]) -> Traced:
    """`value` (computed without a gradient path, e.g. from stop_gradient copies) whose gradient is given by a rule.

    vjp(cotangent) returns the cotangent of each of `primals`. The rule is written with jaxort ops, so its
    result can be differentiated again (hessian).
    """
    value = cast(Traced, value)  # computed from traced primals
    output = Traced(_graph.op("Identity", [value.name]), value.shape, value.dtype)
    _graph.custom_vjps[output.name] = ([primal.name for primal in primals], vjp)
    return output


def min(x: ArrayLike, axis: Axis = None, keepdims: bool = False, **kwargs: Any) -> Array:
    return x.min(axis, keepdims) if isinstance(x, Traced) else _as_constant(np.min(x, axis=axis, keepdims=keepdims, **kwargs))


# The element count comes from the static shape, so it is a constant in the graph.
def mean(x: ArrayLike, axis: Axis = None, keepdims: bool = False, **kwargs: Any) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.mean(x, axis=axis, keepdims=keepdims, **kwargs))
    count = int(np.prod([x.shape[dim] for dim in _normalize_axes(x, axis)]))
    return _cast(x, F32).sum(axis, keepdims) / count


# Mean of squared deviations; ddof lowers the divisor (sample variance for ddof=1).
def var(x: ArrayLike, axis: Axis = None, keepdims: bool = False, ddof: int = 0) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.var(x, axis=axis, keepdims=keepdims, ddof=ddof))
    count = int(np.prod([x.shape[dim] for dim in _normalize_axes(x, axis)]))
    deviation = x - mean(x, axis, keepdims=True)
    return (deviation * deviation).sum(axis, keepdims) / (count - ddof)


def std(x: ArrayLike, axis: Axis = None, keepdims: bool = False, ddof: int = 0) -> Array:
    return sqrt(var(x, axis, keepdims, ddof))


# Promote to a common dtype, give constants a batch axis, and Concat along the shifted axis.
def concatenate(xs: Sequence[ArrayLike], axis: int = 0) -> Array:
    batch_ref = _first_traced(*xs)
    if batch_ref is None:
        return _as_constant(np.concatenate([np.asarray(item) for item in xs], axis))
    dtype = builtins.max((_dtype_of(item) for item in xs), key=lambda candidate: _DTYPE_RANK[candidate])
    xs = [_cast(item if isinstance(item, Traced) else _batch_const(item, batch_ref), dtype) for item in xs]
    dim = axis % xs[0].ndim
    shape = list(xs[0].shape)
    shape[dim] = builtins.sum(item.shape[dim] for item in xs)
    return Traced(_graph.op("Concat", [item.name for item in xs], axis=dim + 1), shape, dtype)


def dot(a: ArrayLike, b: ArrayLike) -> Array:
    """Vector/matrix product (1-D and 2-D only). Written with multiply and sum, so it is differentiable as is."""
    if _first_traced(a, b) is None:
        return _as_constant(np.dot(a, b))
    dtype = _promote(a, b)
    return _cast(cast(Traced, _dot(a, b)), dtype)


def _dot(a: ArrayLike, b: ArrayLike) -> Array:
    a, b = cast("Array", a), cast("Array", b)  # at least one is traced, and it handles the other operand
    a_ndim, b_ndim = ndim(a), ndim(b)
    if a_ndim == 0 or b_ndim == 0:
        return a * b
    if a_ndim == 1 and b_ndim == 1:
        return sum(a * b)
    if a_ndim == 2 and b_ndim == 1:
        return sum(a * expand_dims(b, 0), axis=1)
    if a_ndim == 1 and b_ndim == 2:
        return sum(expand_dims(a, 1) * b, axis=0)
    if a_ndim == 2 and b_ndim == 2:
        return sum(expand_dims(a, 2) * expand_dims(b, 0), axis=1)
    raise NotImplementedError("jnp.dot on traced values only supports 1-D and 2-D arrays")


def matmul(a: ArrayLike, b: ArrayLike) -> Array:
    if _first_traced(a, b) is None:
        return _as_constant(np.matmul(cast("ConstantLike", a), cast("ConstantLike", b)))
    return dot(a, b)


def _batched_matmul(a: ArrayLike, b: ArrayLike) -> Array:
    """a @ b in float32 for operands with at least two axes (the leading axes broadcast), as one ONNX MatMul.

    dot / matmul multiply and sum, which holds every product a[i, j] * b[j, k] in memory; this does not.
    Used by the linear algebra functions (differentiable through the MatMul rule in _ad).
    """
    if _first_traced(a, b) is None:
        return _as_constant(np.matmul(np.asarray(cast("ConstantLike", a), np.float32), np.asarray(cast("ConstantLike", b), np.float32)))
    a_shape, b_shape = shape(a), shape(b)
    output_shape = np.broadcast_shapes(a_shape[:-2], b_shape[:-2]) + (a_shape[-2], b_shape[-1])

    # Traced operands are padded to the output rank so that ONNX broadcasting lines up behind the batch axis.
    def as_input(operand: ArrayLike) -> str:
        if isinstance(operand, Traced):
            return _pad(_cast(operand, F32), len(output_shape)).name
        return _graph.const(np.asarray(operand), F32)

    return Traced(_graph.op("MatMul", [as_input(a), as_input(b)]), output_shape, F32)


# Dot product of the flattened inputs.
def vdot(a: ArrayLike, b: ArrayLike) -> Array:
    return dot(reshape(a, (-1,)), reshape(b, (-1,)))


# Column of `a` times row of `b`, by broadcasting.
def outer(a: ArrayLike, b: ArrayLike) -> Array:
    if _first_traced(a, b) is None:
        return _as_constant(np.outer(a, b))
    return expand_dims(reshape(a, (-1,)), 1) * expand_dims(reshape(b, (-1,)), 0)


def bincount(x: ArrayLike, weights: ArrayLike | None = None, minlength: int = 0, *, length: int | None = None) -> Array:
    """Count (or sum `weights` of) each non-negative int. Traced input needs a static `length`, as in JAX under jit.
    Values outside [0, length) are dropped, as in JAX."""
    if not isinstance(x, Traced) and not isinstance(weights, Traced):
        counts = np.bincount(np.asarray(x).ravel(), None if weights is None else np.asarray(weights).ravel(), minlength)
        if length is not None:
            counts = np.pad(counts, (0, builtins.max(0, length - counts.size)))[:length]
        return _as_constant(counts if weights is not None else counts.astype(np.int32))
    if length is None:
        raise NotImplementedError("jnp.bincount on a traced value needs length=")
    x = ravel(x)
    hits = equal(expand_dims(x, -1), np.arange(length, dtype=np.int32))
    if weights is None:
        return sum(_cast(cast(Traced, hits), I32), axis=0)
    return sum(where(hits, expand_dims(ravel(weights), -1), 0.0), axis=0)


# With axis=None the input is flattened first, as in NumPy.
def cumsum(x: ArrayLike, axis: int | None = None) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.cumsum(x, axis=axis))
    if axis is None:
        x, axis = cast(Traced, reshape(x, (-1,))), 0
    dim = axis % x.ndim
    result_dtype = I32 if x.dtype == BOOL else x.dtype
    x = _cast(x, _WIDENED.get(x.dtype, x.dtype))
    return _cast(Traced(_graph.op("CumSum", [x.name, _graph.const(dim + 1, I64)]), x.shape, x.dtype), result_dtype)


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


def sum(x: ArrayLike, axis: Axis = None, keepdims: bool = False, **kwargs: Any) -> Array:
    return x.sum(axis, keepdims) if isinstance(x, Traced) else _as_constant(np.sum(x, axis=axis, keepdims=keepdims, **kwargs))


def max(x: ArrayLike, axis: Axis = None, keepdims: bool = False, **kwargs: Any) -> Array:
    return x.max(axis, keepdims) if isinstance(x, Traced) else _as_constant(np.max(x, axis=axis, keepdims=keepdims, **kwargs))


# all / any: reduce the truth values as int32 with min / max, then compare with zero.
def all(x: ArrayLike, axis: Axis = None, keepdims: bool = False) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.all(x, axis=axis, keepdims=keepdims))
    return _reduce("ReduceMin", _cast(_cast(x, BOOL), I32), axis, keepdims) > 0


def any(x: ArrayLike, axis: Axis = None, keepdims: bool = False) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.any(x, axis=axis, keepdims=keepdims))
    return _reduce("ReduceMax", _cast(_cast(x, BOOL), I32), axis, keepdims) > 0


def argmin(x: ArrayLike, axis: int | None = None, keepdims: bool = False) -> Array:
    return _arg_reduce("ArgMin", np.argmin, x, axis, keepdims)


def argmax(x: ArrayLike, axis: int | None = None, keepdims: bool = False) -> Array:
    return _arg_reduce("ArgMax", np.argmax, x, axis, keepdims)


# ONNX returns int64 indices; cast them to int32 like JAX with x64 disabled.
def _arg_reduce(op_type: str, numpy_func: Callable[..., Any], value: ArrayLike, axis: int | None, keepdims: bool) -> Array:
    if not isinstance(value, Traced):
        return _as_constant(numpy_func(value, axis=axis, keepdims=keepdims))
    if axis is None:
        value = cast(Traced, reshape(value, (-1,)))
        axis = 0
    dim = axis % value.ndim
    value = _shift_to_int32(value) if value.dtype == U32 else _cast(value, _WIDENED.get(value.dtype, value.dtype))
    output = _graph.op(op_type, [value.name], axis=dim + 1, keepdims=int(keepdims))
    shape = tuple((1 if dim_index == dim else size) for dim_index, size in enumerate(value.shape) if keepdims or dim_index != dim)
    return _cast(Traced(output, shape, I64), I32)


def diagonal(x: ArrayLike, offset: int = 0, axis1: int = 0, axis2: int = 1) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.diagonal(x, offset, axis1, axis2))
    # Take the diagonal of the flat positions with NumPy, then Gather them from the flat value.
    indices = np.diagonal(np.arange(x.size).reshape(x.shape), offset, axis1, axis2)
    return _gather_positions(x, indices)


# Shape queries work on traced values too, because shapes are static.
def isscalar(x: ArrayLike) -> bool:
    if isinstance(x, Traced):
        return x.ndim == 0
    return np.isscalar(x) or (isinstance(x, np.ndarray) and x.ndim == 0)


def ndim(x: ArrayLike) -> int:
    return x.ndim if isinstance(x, Traced) else np.ndim(x)


def shape(x: ArrayLike) -> Shape:
    return x.shape if isinstance(x, Traced) else np.shape(x)


def errstate(**kwargs: Any) -> np.errstate:
    return np.errstate(**kwargs)


# ---------------------------------------------------------------- function forms of operators

# Wrap a pair (NumPy function, traced implementation) into the jnp function of an operator.
def _binary_function(numpy_func: _NamedFunction, traced_func: Callable[[ArrayLike, ArrayLike], Array]) -> Callable[[ArrayLike, ArrayLike], Array]:
    def function(x1: ArrayLike, x2: ArrayLike) -> Array:
        if _first_traced(x1, x2) is None:
            return _as_constant(numpy_func(x1, x2))
        return traced_func(x1, x2)
    function.__name__ = numpy_func.__name__
    return function


# Shorthand for "record this ONNX op through _binary".
def _onnx_binary(op_type: str, **options: Any) -> Callable[[ArrayLike, ArrayLike], Traced]:
    def record(lhs: ArrayLike, rhs: ArrayLike) -> Traced:
        return _binary(op_type, lhs, rhs, **options)
    return record


# Each line below is one operator in function form.
add = _binary_function(np.add, _onnx_binary("Add"))
subtract = _binary_function(np.subtract, _onnx_binary("Sub"))
multiply = _binary_function(np.multiply, _onnx_binary("Mul"))


def divide(x1: ArrayLike, x2: ArrayLike) -> Array:
    if _first_traced(x1, x2) is not None:
        return _divide(x1, x2)
    result = _as_constant(np.divide(x1, x2))
    if _dtype_of(x1) == BOOL and ndim(x2) == 0:  # as in _divide
        return where(x1, result, 0.0)
    return result


true_divide = divide


# // and % of constants: NumPy, except that integer division by zero gives JAX's results.
def _division_function(numpy_func: _NamedFunction, traced_func: Callable[[ArrayLike, ArrayLike], Array],
                       remainder: bool) -> Callable[[ArrayLike, ArrayLike], Array]:
    def function(x1: ArrayLike, x2: ArrayLike) -> Array:
        if _first_traced(x1, x2) is not None:
            return traced_func(x1, x2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = _as_constant(numpy_func(x1, x2))
        by_zero = np.asarray(x2) == 0
        if result.dtype.kind in "iu" and np.any(by_zero):
            result = where(by_zero, _zero_divisor_result(x1, result.dtype, remainder), result).astype(result.dtype)
        return result
    function.__name__ = numpy_func.__name__
    return function


floor_divide = _division_function(np.floor_divide, _floordiv, remainder=False)
mod = remainder = _division_function(np.mod, _mod, remainder=True)
pow = float_power = power
equal = _binary_function(np.equal, _onnx_binary("Equal", output_dtype=BOOL))
not_equal = _binary_function(np.not_equal, lambda lhs, rhs: logical_not(equal(lhs, rhs)))
less = _binary_function(np.less, _onnx_binary("Less", output_dtype=BOOL))
less_equal = _binary_function(np.less_equal, _onnx_binary("LessOrEqual", output_dtype=BOOL))
greater = _binary_function(np.greater, _onnx_binary("Greater", output_dtype=BOOL))
greater_equal = _binary_function(np.greater_equal, _onnx_binary("GreaterOrEqual", output_dtype=BOOL))
logical_and = _binary_function(np.logical_and, _onnx_binary("And", force=BOOL))
logical_or = _binary_function(np.logical_or, _onnx_binary("Or", force=BOOL))
logical_xor = _binary_function(np.logical_xor, _onnx_binary("Xor", force=BOOL))
bitwise_and = _binary_function(np.bitwise_and, functools.partial(_bitwise, "And"))
bitwise_or = _binary_function(np.bitwise_or, functools.partial(_bitwise, "Or"))
bitwise_xor = _binary_function(np.bitwise_xor, functools.partial(_bitwise, "Xor"))
left_shift = _binary_function(np.left_shift, functools.partial(_shift, direction="LEFT"))
right_shift = _binary_function(np.right_shift, functools.partial(_shift, direction="RIGHT"))
absolute = abs


def invert(x: ArrayLike) -> Array:
    return ~x if isinstance(x, Traced) else _as_constant(np.invert(x))


bitwise_not = bitwise_invert = invert


def positive(x: ArrayLike) -> Array:
    return x if isinstance(x, Traced) else _as_constant(np.positive(x))


# ---------------------------------------------------------------- common array operations

# IsNaN / IsInf are only defined on floating-point tensors, hence the cast.
def isnan(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.isnan(x))
    return Traced(_graph.op("IsNaN", [_cast(x, F32).name]), x.shape, BOOL)


def isinf(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.isinf(x))
    return Traced(_graph.op("IsInf", [_cast(x, F32).name]), x.shape, BOOL)


def isfinite(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(np.isfinite(x))
    return ~(isnan(x) | isinf(x))


# `out` exists for signature compatibility and is ignored.
def prod(a: ArrayLike, axis: Axis = None, dtype: DTypeLike | None = None, out: None = None, keepdims: bool = False) -> Array:
    if not isinstance(a, Traced):
        return _as_constant(np.prod(a, axis=axis, dtype=dtype, keepdims=keepdims))
    if dtype is not None:
        a = a.astype(dtype)
    result = _reduce("ReduceProd", a, axis, keepdims)
    return result if dtype is None else result.astype(dtype)


# A traced fill value is broadcast at run time; otherwise the array is a plain constant.
def full(shape: ShapeLike, fill_value: ArrayLike, dtype: DTypeLike | None = None) -> Array:
    shape = tuple(shape) if np.iterable(shape) else (shape,)
    if not _contains_traced(fill_value):
        return array(np.full(shape, fill_value, dtype))
    return broadcast_to(array(fill_value, dtype), shape)


def full_like(a: ArrayLike, fill_value: ArrayLike, dtype: DTypeLike | None = None, shape: ShapeLike | None = None) -> Array:
    template = a if isinstance(a, Traced) else _as_constant(a)
    return full(template.shape if shape is None else shape, fill_value, dtype or template.dtype)


def linspace(start: ArrayLike, stop: ArrayLike, num: int = 50, endpoint: bool = True, retstep: bool = False,
             dtype: DTypeLike | None = None, axis: int = 0) -> Array | tuple[Array, Array]:
    if not (_contains_traced(start) or _contains_traced(stop)):
        result = np.linspace(start, stop, num, endpoint=endpoint, retstep=retstep, dtype=dtype, axis=axis)
        return (_as_constant(result[0]), _as_constant(result[1])) if retstep else _as_constant(result)
    # Traced endpoints: interpolate as start * (1 - t) + stop * t with constant fractions t,
    # laid out along the new axis.
    start, stop = broadcast_arrays(array(start), array(stop))
    num = int(num)
    divisor = num - 1 if endpoint else num
    new_ndim = ndim(start) + 1
    fraction_shape = [1] * new_ndim
    fraction_shape[axis % new_ndim] = num
    fraction = (np.arange(num, dtype=np.float32) / np.float32(builtins.max(divisor, 1))).reshape(fraction_shape)
    result = expand_dims(start, axis) * (1 - fraction) + expand_dims(stop, axis) * fraction
    if dtype is not None:
        if _canonical_dtype(dtype).kind != "f":
            result = floor(result)
        result = result.astype(dtype)
    if not retstep:
        return result
    return result, (stop - start) / divisor if divisor > 0 else _as_constant(np.nan)


# Flatten in row-major order.
def ravel(a: ArrayLike, order: str = "C") -> Array:
    if not isinstance(a, Traced):
        return _as_constant(np.ravel(a, order))
    if order != "C":
        raise NotImplementedError("jnp.ravel on a traced value only supports order='C'")
    return reshape(a, (-1,))


def _take_constant(value: Traced, indices: ConstantLike, axis: int) -> Traced:
    """Gather along a logical axis of a traced value with constant, in-range indices."""
    indices = np.asarray(indices)
    dim = axis % value.ndim
    output = _graph.op("Gather", [value.name, _graph.const(indices, I64)], axis=dim + 1)
    return Traced(output, value.shape[:dim] + indices.shape + value.shape[dim + 1:], value.dtype)


def _take_traced(value: Traced, indices: Traced, axis: int) -> Array:
    """Like _take_constant, but the indices are traced (they differ between batch elements, hence GatherElements)."""
    dim = axis % value.ndim
    prefix, size, suffix = value.shape[:dim], value.shape[dim], value.shape[dim + 1:]
    num_indices, num_before, num_after = (int(np.prod(dims)) for dims in (indices.shape, prefix, suffix))
    data = cast(Traced, reshape(value, (num_before, size, num_after)))
    repeated = cast(Traced, broadcast_to(reshape(indices, (1, num_indices, 1)), (num_before, num_indices, num_after)))
    output = _graph.op("GatherElements", [data.name, _cast(repeated, I64).name], axis=2)
    gathered = Traced(output, (num_before, num_indices, num_after), value.dtype)
    return reshape(gathered, prefix + indices.shape + suffix)


# Value that JAX writes into out-of-bounds positions of `take` for each dtype.
def _default_fill(dtype: np.dtype) -> float | bool | int:
    if dtype.kind == "f":
        return np.nan
    if dtype.kind == "b":
        return True
    return np.iinfo(dtype).min if dtype.kind == "i" else np.iinfo(dtype).max


def take(a: ArrayLike, indices: ArrayLike, axis: int | None = None, out: None = None, mode: str | None = None,
         unique_indices: bool = False, indices_are_sorted: bool = False, fill_value: ArrayLike | None = None) -> Array:
    """As in JAX, the default mode fills out-of-bounds positions (NaN for floats) instead of raising."""
    mode = mode or "fill"
    if mode not in ("fill", "clip", "wrap"):
        raise ValueError(f"jnp.take: unknown mode {mode!r}")
    batch_ref = _first_traced(a, indices)
    a, indices = array(a), array(indices)
    if axis is None:
        a, axis = ravel(a), 0
    dim = axis % a.ndim
    size = a.shape[dim]
    invalid = None
    # "wrap" reduces the indices modulo the size and "clip" clamps them. "fill" counts negative
    # indices from the end once, remembers what is still out of range, and overwrites it below.
    if mode == "wrap":
        indices = mod(indices, size)
    else:
        if mode == "fill":
            indices = where(less(indices, 0), add(indices, size), indices)
            invalid = logical_or(less(indices, 0), greater_equal(indices, size))
        indices = clip(indices, 0, size - 1)
    if isinstance(indices, Traced):
        value = a if isinstance(a, Traced) else _batch_const(a, cast(Traced, batch_ref))
        result = _take_traced(value, indices, dim)
    elif isinstance(a, Traced):
        result = _take_constant(a, indices, dim)
    else:
        result = _as_constant(np.take(np.asarray(a), np.asarray(indices), axis=dim))
    if invalid is None or (not isinstance(invalid, Traced) and not np.any(invalid)):
        return result
    # Align the mask with the taken axes so it broadcasts against the result.
    invalid = reshape(invalid, (1,) * dim + shape(invalid) + (1,) * (a.ndim - dim - 1))
    fill = np.asarray(_default_fill(a.dtype) if fill_value is None else fill_value, a.dtype)
    return where(invalid, fill, result)


# Reversing an axis is a Gather with descending indices.
def flip(m: ArrayLike, axis: Axis = None) -> Array:
    if not isinstance(m, Traced):
        return _as_constant(np.flip(m, axis))
    flipped = m
    for dim in _normalize_axes(m, axis):
        flipped = _take_constant(flipped, np.arange(flipped.shape[dim])[::-1], dim)
    return flipped


# A traced shift needs per-batch indices; a static one uses constant indices.
def roll(a: ArrayLike, shift: ArrayLike | Sequence[ArrayLike], axis: Axis = None) -> Array:
    if _first_traced(a) is None and not _contains_traced(shift):
        return _as_constant(np.roll(a, shift, axis))
    original_shape = shape(a)
    value = a if isinstance(a, Traced) else _batch_const(np.asarray(array(a)), cast(Traced, _first_traced(shift)))
    if axis is None:
        value, axis = cast(Traced, ravel(value)), 0
    shifts = list(shift) if isinstance(shift, (tuple, list)) else [shift]
    axes = _int_list(axis)
    count = builtins.max(len(shifts), len(axes))
    # Pair every shift with an axis, repeating whichever of the two has length one.
    shifts, axes = shifts * (count // len(shifts)), axes * (count // len(axes))
    for amount, dim in zip(shifts, axes):
        size = value.shape[dim]
        if size == 0:
            continue
        if isinstance(amount, Traced):
            value = cast(Traced, _take_traced(value, cast(Traced, mod(subtract(np.arange(size), amount), size)), dim))
        else:
            value = _take_constant(value, np.roll(np.arange(size), cast("int", amount)), dim)
    return reshape(value, original_shape)


# Implemented as a Gather of repeated indices, so `repeats` must be known at trace time.
def repeat(a: ArrayLike, repeats: int | Sequence[int], axis: int | None = None, *, total_repeat_length: int | None = None) -> Array:
    if _contains_traced(repeats):
        raise NotImplementedError("jnp.repeat: traced repeats are not supported yet")
    a = array(a)
    if axis is None:
        a, axis = ravel(a), 0
    indices = np.repeat(np.arange(a.shape[axis]), repeats)
    if total_repeat_length is not None:  # truncate, or pad by repeating the last value
        indices = indices[:total_repeat_length]
        indices = np.pad(indices, (0, total_repeat_length - len(indices)), mode="edge")
    if not isinstance(a, Traced):
        return _as_constant(np.take(np.asarray(a), indices, axis=axis))
    return _take_constant(a, indices, axis)


# Give A and reps the same rank, then repeat one axis at a time with a Gather.
def tile(A: ArrayLike, reps: ShapeLike) -> Array:
    if not isinstance(A, Traced):
        return _as_constant(np.tile(A, reps))
    reps = tuple(reps) if np.iterable(reps) else (reps,)
    new_ndim = builtins.max(A.ndim, len(reps))
    reps = (1,) * (new_ndim - len(reps)) + reps
    result = cast(Traced, reshape(A, (1,) * (new_ndim - A.ndim) + A.shape))
    for dim, count in enumerate(reps):
        if count != 1:
            result = _take_constant(result, np.tile(np.arange(result.shape[dim]), count), dim)
    return result


# Split the indices with NumPy, then Gather each part.
def split(ary: ArrayLike, indices_or_sections: int | Sequence[int], axis: int = 0) -> list[Array]:
    if not isinstance(ary, Traced):
        return [_as_constant(part) for part in np.split(np.asarray(ary), indices_or_sections, axis)]
    parts = np.split(np.arange(ary.shape[axis]), indices_or_sections)
    return [_take_constant(ary, part, axis) for part in parts]


# Padding modes where every output element is a copy of an input element.
_PAD_INDEX_MODES = ("edge", "reflect", "symmetric", "wrap")


def pad(array: ArrayLike, pad_width: Any, mode: str = "constant", **kwargs: Any) -> Array:
    if not isinstance(array, Traced):
        return _as_constant(np.pad(np.asarray(array), pad_width, mode, **kwargs))
    allowed = {"constant_values"} if mode == "constant" else set()
    if mode not in ("constant",) + _PAD_INDEX_MODES or set(kwargs) - allowed:
        raise NotImplementedError(f"jnp.pad on a traced value does not support mode={mode!r} with {sorted(kwargs)}")
    widths = np.broadcast_to(pad_width, (array.ndim, 2))
    constant_values = kwargs.get("constant_values", 0)
    if _contains_traced(constant_values):
        raise NotImplementedError("jnp.pad: traced constant_values are not supported yet")
    fills = np.broadcast_to(constant_values, (array.ndim, 2))
    result = array
    # Pad one axis at a time: "constant" concatenates filled blocks, the index modes pad the
    # index range with NumPy and Gather.
    for dim, (before, after) in enumerate(widths):
        if before == 0 and after == 0:
            continue
        if mode == "constant":
            parts = [
                np.full(result.shape[:dim] + (int(width),) + result.shape[dim + 1:], fill).astype(result.dtype)
                for width, fill in zip((before, after), fills[dim])
            ]
            result = cast(Traced, concatenate([parts[0], result, parts[1]], axis=dim))
        else:
            result = _take_constant(result, np.pad(np.arange(result.shape[dim]), (before, after), mode), dim)
    return result


# 2-D input extracts a diagonal; 1-D input builds a matrix with the vector on diagonal k.
def diag(v: ArrayLike, k: int = 0) -> Array:
    if not isinstance(v, Traced):
        return _as_constant(np.diag(v, k))
    if v.ndim == 2:
        return diagonal(v, k)
    if v.ndim != 1:
        raise ValueError("jnp.diag requires a 1-D or 2-D array")
    length = v.shape[0]
    indices = np.diag(np.arange(1, length + 1), k) - 1
    indices[indices < 0] = length  # off-diagonal positions read the appended zero
    return _take_constant(cast(Traced, concatenate([v, np.zeros(1, v.dtype)])), indices, 0)


# Keep the part selected by a constant boolean mask and zero out the rest.
def _triangle(m: ArrayLike, numpy_func: _NamedFunction, k: int) -> Array:
    if ndim(m) < 2:
        raise ValueError(f"jnp.{numpy_func.__name__} requires an array that is at least 2-D")
    if not isinstance(m, Traced):
        return _as_constant(numpy_func(m, k))
    mask = numpy_func(np.ones(m.shape[-2:], bool), k)
    return where(mask, m, np.zeros((), m.dtype))


def tril(m: ArrayLike, k: int = 0) -> Array:
    return _triangle(m, np.tril, k)


def triu(m: ArrayLike, k: int = 0) -> Array:
    return _triangle(m, np.triu, k)


# n-th discrete difference: concatenate prepend / append (if given), then subtract
# neighbouring slices n times. For booleans the difference is "not equal".
def diff(a: ArrayLike, n: int = 1, axis: int = -1, prepend: ArrayLike | None = None, append: ArrayLike | None = None) -> Array:
    if n < 0:
        raise ValueError("jnp.diff: order must be non-negative")
    if n == 0:
        return array(a)
    a = array(a)
    dim = axis % a.ndim
    parts = []
    for part in (prepend, a, append):
        if part is None:
            continue
        part = array(part)
        if part.ndim == 0:
            part = broadcast_to(part, a.shape[:dim] + (1,) + a.shape[dim + 1:])
        parts.append(part)
    if len(parts) > 1:
        a = concatenate(parts, axis=dim)
    if not isinstance(a, Traced):
        return _as_constant(np.diff(np.asarray(a), n, dim))
    for _ in range(n):
        size = a.shape[dim]
        upper = _take_constant(a, np.arange(1, size), dim)
        lower = _take_constant(a, np.arange(builtins.max(size - 1, 0)), dim)
        a = upper != lower if a.dtype == BOOL else upper - lower
    return a


# dtype aliases and constants of jnp.
float32, int32, int64, bool_, uint32 = np.float32, np.int32, np.int64, np.bool_, np.uint32
float_, int_ = np.float32, np.int32
ndarray = np.ndarray
pi, e, inf, nan = np.pi, np.e, np.inf, np.nan


# Backs `jnp.__getattr__`: names not defined here come from NumPy. Callables are wrapped so
# that they reject traced values and return ConstArray results.
def _numpy_fallback(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)
    numpy_attr = getattr(np, name)
    if not callable(numpy_attr) or isinstance(numpy_attr, type):
        return numpy_attr

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if _first_traced(*args, *kwargs.values()) is not None:
            raise NotImplementedError(f"jnp.{name} on a traced value is not supported yet")
        result = numpy_attr(*args, **kwargs)
        return _as_constant(result) if isinstance(result, (np.ndarray, np.generic)) else result
    return wrapper


# ---------------------------------------------------------------- jax stand-in

# Description of an argument (shape and dtype only), as in jax.ShapeDtypeStruct.
class ShapeDtypeStruct:
    def __init__(self, shape: Iterable[int], dtype: DTypeLike) -> None:
        self.shape, self.dtype = tuple(shape), np.dtype(dtype)


# Trace f into a throwaway graph to learn the output shapes and dtypes without computing anything.
def eval_shape(f: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    global _graph
    saved_graph, _graph = _graph, Graph()
    try:
        def as_traced(arg: Any) -> Any:
            if isinstance(arg, ShapeDtypeStruct):
                return Traced(_graph.fresh("x"), arg.shape, _canonical_dtype(arg.dtype))
            return arg

        def describe(value: ArrayLike) -> ShapeDtypeStruct:
            value = value if isinstance(value, Traced) else _as_constant(value)
            return ShapeDtypeStruct(value.shape, value.dtype)

        output = f(*[as_traced(a) for a in args], **{name: as_traced(arg_value) for name, arg_value in kwargs.items()})
        return tree_map(describe, output)
    finally:
        _graph = saved_graph


<<<<<<< HEAD
def _run_graph(graph, inputs, output_values, feeds):
=======
def _flatten(tree: Any) -> list[Any]:
    return tree_flatten(tree)[0]


def _run_graph(graph: Graph, inputs: Sequence[tuple[str, np.dtype, list[int]]], output_values: Sequence[Any],
               feeds: Mapping[str, np.ndarray] | None) -> tuple[_runtime.Session | None, list[ConstArray | None]]:
>>>>>>> refs/remotes/origin/main
    """Build an ONNX model from `graph` and load it. inputs: [(name, dtype, shape without the batch axis)]."""
    # Each output is either a graph output or a constant (independent of the arguments), which
    # is returned without running the model.
    outputs, constant_outputs, seen_names = [], [], set()
    input_names = {entry[0] for entry in inputs}
    for value in output_values:
        if isinstance(value, Traced):
            name = value.name
            # A name can be a graph output only once and cannot also be an input, so alias it.
            if name in seen_names or name in input_names:
                name = graph.op("Identity", [value.name])
            seen_names.add(name)
            outputs.append((name, _ONNX_TYPE[value.dtype], ["B", *value.shape]))
            constant_outputs.append(None)
        else:
            constant_outputs.append(_as_constant(value))
    if outputs:
        input_infos = [(name, _ONNX_TYPE[dtype], ["B", *dims]) for name, dtype, dims in inputs]
        session = _runtime.build_and_load(graph.nodes, graph.initializers, input_infos, outputs)
    else:
        session = None
    return session, constant_outputs


# Run the model and merge its outputs with the constant ones, in the original order.
# Constants are repeated along the batch axis to match.
def _results(session: _runtime.Session | None, constant_outputs: Sequence[ConstArray | None], feeds: Mapping[str, np.ndarray],
             batch_size: int) -> list[np.ndarray]:
    computed = iter(session.run(feeds)) if session is not None else iter(())
    return [
        next(computed) if constant is None else np.broadcast_to(constant[None], (batch_size,) + constant.shape)
        for constant in constant_outputs
    ]


# in_axes may be one value for all arguments or one per argument.
def _per_arg(spec: Any, num_args: int, what: str) -> list[Any]:
    if isinstance(spec, (list, tuple)):
        if len(spec) != num_args:
            raise ValueError(f"length {len(spec)} of {what} does not match the number of arguments {num_args}")
        return list(spec)
    return [spec] * num_args


def vmap(f: Callable[..., Any], in_axes: int | None | Sequence[int | None] = 0, out_axes: int = 0, **kwargs: Any) -> Callable[..., Any]:
    """Fold the mapped axis (0) into the batch axis and compute f in one go. Arguments and return values may be pytrees."""
    if out_axes != 0:
        raise NotImplementedError("vmap only supports out_axes=0")

    def vmapped(*args: Any) -> Any:
        global _graph
        axes = _per_arg(in_axes, len(args), "in_axes")
        if builtins.any(axis not in (0, None) for axis in axes):
            raise NotImplementedError("vmap only supports in_axes of 0 or None")
        # Flatten every argument, remembering which leaves are mapped and how to rebuild the trees.
        leaves, mapped, treedefs = [], [], []
        for arg, axis in zip(args, axes):
            arg_leaves, treedef = tree_flatten(arg)
            treedefs.append(treedef)
            leaves += arg_leaves
            mapped += [axis is not None] * len(arg_leaves)
        mapped_indices = [index for index, is_mapped in enumerate(mapped) if is_mapped]
        if not mapped_indices:
            raise ValueError("vmap: no mapped arguments")
        sizes = {int(shape(leaves[index])[0]) for index in mapped_indices}
        if len(sizes) != 1:
            raise ValueError(f"vmap: mapped axis sizes differ: {sorted(sizes)}")
        batch_size = sizes.pop()

        def rebuild(values: Iterable[Any]) -> list[Any]:
            values_iter, trees = iter(values), []
            for treedef in treedefs:
                trees.append(treedef.unflatten([next(values_iter) for _ in range(treedef.num_leaves)]))
            return trees

        batch_ref = _first_traced(*leaves)
        if batch_ref is None and _graph is not None:
            batch_ref = _graph.batch_ref
        # Case 1: vmap inside a trace. Merge the mapped axis into B (B -> B * batch_size), call f
        # once on the folded values, then split the two axes apart again in the outputs.
        if _graph is not None and batch_ref is not None:
            new_leaves = list(leaves)
            for index in mapped_indices:
                # (batch, *shape) per batch element -> (B * batch, *shape): the mapped axis joins B.
                value = leaves[index]
                if not isinstance(value, Traced):
                    value = _batch_const(np.asarray(value), batch_ref)
                dims = list(value.shape[1:])
                new_leaves[index] = Traced(_graph.op("Reshape", [value.name, _graph.const([-1] + dims, I64)]), dims, value.dtype)
            for index, arg in enumerate(leaves):
                if not mapped[index] and isinstance(arg, Traced):  # unmapped traced values are repeated along the new axis
                    unsqueezed = Traced(_graph.op("Unsqueeze", [arg.name, _graph.const([1], I64)]), (1,) + arg.shape, arg.dtype)
                    repeats = _graph.const([1, batch_size] + [1] * arg.ndim, I64)
                    expanded = Traced(_graph.op("Expand", [unsqueezed.name, repeats]), (batch_size,) + arg.shape, arg.dtype)
                    flat_shape = _graph.const([-1] + list(arg.shape), I64)
                    new_leaves[index] = Traced(_graph.op("Reshape", [expanded.name, flat_shape]), arg.shape, arg.dtype)
            saved_batch_ref, _graph.batch_ref = _graph.batch_ref, new_leaves[mapped_indices[0]]
            try:
                output = f(*rebuild(new_leaves))
            finally:
                _graph.batch_ref = saved_batch_ref
            # Split B * batch back into (B, batch). Outputs that do not depend on the inputs are
            # broadcast along the mapped axis.
            output_leaves, output_treedef = tree_flatten(output)
            reshaped = []
            for value_out in output_leaves:
                if isinstance(value_out, Traced):
                    split_shape = _graph.const([-1, batch_size] + list(value_out.shape), I64)
                    reshaped.append(Traced(_graph.op("Reshape", [value_out.name, split_shape]),
                                           (batch_size,) + value_out.shape, value_out.dtype))
                else:
                    reshaped.append(broadcast_to(_as_constant(value_out), (batch_size,) + np.shape(value_out)))
            return output_treedef.unflatten(reshaped)
        # all mapped arguments are concrete: record f with batch size `batch_size` and compute it right away with onnxruntime
        saved_graph, _graph = _graph, Graph()
        try:
            new_leaves, inputs, feeds = list(leaves), [], {}
            for position, index in enumerate(mapped_indices):
                np_array = np.asarray(leaves[index])
                dtype = _canonical_dtype(np_array.dtype)
                name = f"m{position}"
                new_leaves[index] = Traced(name, np_array.shape[1:], dtype)
                inputs.append((name, dtype, list(np_array.shape[1:])))
                feeds[name] = np.ascontiguousarray(np_array.astype(dtype))
            _graph.batch_ref = new_leaves[mapped_indices[0]]
            output_leaves, output_treedef = tree_flatten(f(*rebuild(new_leaves)))
            recorded = _graph
        finally:
            _graph = saved_graph
        session, constant_outputs = _run_graph(recorded, inputs, output_leaves, feeds)
        results = _results(session, constant_outputs, feeds, batch_size)
        return output_treedef.unflatten([_as_constant(result) for result in results])
    return vmapped


def _strip(value: np.ndarray) -> ConstArray:
    """Remove the batch axis (of size 1)."""
    value = np.asarray(value)[0]
    return value.view(ConstArray) if value.ndim > 0 else _as_constant(value)


def jit(f: Callable[..., Any] | None = None, *, static_argnums: int | Sequence[int] = (), static_argnames: str | Sequence[str] = (),
        **kwargs: Any) -> Any:
    """Record f once per argument signature (pytree structure, shape and dtype of each leaf, values of static arguments) and compute it with ONNX.

    Array arguments also become ONNX inputs (changing their values does not trigger re-recording). Arguments in static_argnums
    are re-recorded for each value (same as JAX).
    """
    if f is None:
        return lambda func: jit(func, static_argnums=static_argnums, static_argnames=static_argnames, **kwargs)
    static = (static_argnums,) if isinstance(static_argnums, int) else tuple(static_argnums)
    cache = {}

    def prepare(args: tuple[Any, ...]) -> tuple[_Recording, dict[str, np.ndarray]]:
        num_args = len(args)
        static_indices = tuple(sorted(index % num_args for index in static if -num_args <= index < num_args))
        # Static arguments are passed to f as they are; all others become ONNX inputs x0, x1, ...
        dynamic_args = tuple(arg for index, arg in enumerate(args) if index not in static_indices)
        leaves, treedef = tree_flatten(dynamic_args)
        specs, feeds = [], {}
        for position, leaf in enumerate(leaves):
            np_array = np.asarray(leaf)
            dtype = _canonical_dtype(np_array.dtype)
            specs.append((np_array.shape, dtype))
            feeds[f"x{position}"] = np.ascontiguousarray(np_array.astype(dtype).reshape((1,) + np_array.shape))
        # Everything that can change the recorded graph is part of the key. Array values are not.
        cache_key = (treedef, tuple(specs), tuple((index, args[index]) for index in static_indices))
        if cache_key not in cache:
            cache[cache_key] = _trace(f, args, static_indices, treedef, specs)
        return cache[cache_key], feeds

    @functools.wraps(f)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        # Already inside a trace (the caller records these ops), keyword arguments, or nothing to
        # trace: just call f directly.
        if _graph is not None or kwargs or not args or _first_traced(*tree_leaves(args)) is not None:
            return f(*args, **kwargs)
        (session, constant_outputs, output_treedef), feeds = prepare(args)
        return output_treedef.unflatten([_strip(value) for value in _results(session, constant_outputs, feeds, 1)])

    def export_onnx(*args: Any) -> bytes | None:
        """Return the bytes of the ONNX model recorded for this argument signature (the pytree leaves of the arguments become inputs x0, x1, ...,
        each with a leading batch axis B). Returns None when every output is a constant independent of the arguments."""
        (session, _, _), _ = prepare(args)
        return None if session is None else session.data

    setattr(wrapped, "export_onnx", export_onnx)  # functools.wraps returns a type without this attribute
    return wrapped


# Record one call of func into a fresh graph, then build and load its model.
# The graph being recorded is saved and restored, so tracing can nest.
def _trace(func: Callable[..., Any], args: Sequence[Any], static: Sequence[int], treedef: PyTreeDef,
           specs: Sequence[tuple[Shape, np.dtype]]) -> _Recording:
    global _graph
    saved_graph, _graph = _graph, Graph()
    try:
        inputs_traced = [Traced(f"x{position}", dims, dtype) for position, (dims, dtype) in enumerate(specs)]
        _graph.batch_ref = inputs_traced[0] if inputs_traced else None
        inputs_iter = iter(treedef.unflatten(inputs_traced))
        full_args = [args[index] if index in static else next(inputs_iter) for index in range(len(args))]
        output_leaves, output_treedef = tree_flatten(func(*full_args))
        graph = _graph
    finally:
        _graph = saved_graph
    inputs = [(f"x{position}", dtype, list(dims)) for position, (dims, dtype) in enumerate(specs)]
    session, constant_outputs = _run_graph(graph, inputs, output_leaves, None)
    return session, constant_outputs, output_treedef


# ---------------------------------------------------------------- jax.nn / jax.scipy.special

# Implementations behind jax.nn and jax.scipy.special.
def _sigmoid(x: ArrayLike) -> Array:
    return _unary("Sigmoid", x, float_only=True) if isinstance(x, Traced) else _as_constant(1 / (1 + np.exp(-np.asarray(x))))


def _erf(x: ArrayLike) -> Array:
    if isinstance(x, Traced):
        return _unary("Erf", x, float_only=True)
    import math
    return _as_constant(np.vectorize(math.erf)(np.asarray(x, dtype=np.float64)))


# x * log(y) and x * log1p(y), as in JAX: 0 where x == 0 unless y is NaN, and the derivatives of the plain
# products (log(y) for x, x / y for y), also at x == 0, where differentiating the `where` would give 0.
def _x_times_log(x: ArrayLike, y: ArrayLike, log_function: Callable[[ArrayLike], Array],
                 derivative_denominator: Callable[[Array], Array]) -> Array:
    if _first_traced(x, y) is None:
        x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            numpy_log = np.log if log_function is log else np.log1p
            return _as_constant(np.where((x != 0) | np.isnan(y), x * numpy_log(y), np.float32(0.0)))
    from ._ad import _sum_to

    x, y = array(x).astype(F32), array(y).astype(F32)
    x_value, y_value = _stop_gradient(x), _stop_gradient(y)
    value = where(logical_or(x_value != 0, isnan(y_value)), x_value * log_function(y_value), 0.0)
    primals = [operand for operand in (x, y) if isinstance(operand, Traced)]

    def vjp(cotangent: Traced) -> list[Array]:
        grads = {id(x): cotangent * log_function(y), id(y): cotangent * x / derivative_denominator(y)}
        return [_sum_to(grads[id(primal)], primal.shape) for primal in primals]

    return _with_vjp(value, primals, vjp)


def _xlogy(x: ArrayLike, y: ArrayLike) -> Array:
    return _x_times_log(x, y, log, lambda y: y)


def _xlog1py(x: ArrayLike, y: ArrayLike) -> Array:
    return _x_times_log(x, y, log1p, lambda y: 1 + y)


def _logsumexp(a: ArrayLike, axis: Axis = None, keepdims: bool = False) -> Array:
    if not isinstance(a, Traced):
        import scipy.special as sp
        return _as_constant(sp.logsumexp(a, axis=axis, keepdims=keepdims))
    return _reduce("ReduceLogSumExp", _cast(a, F32), axis, keepdims)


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
        if value <= 0 and value == math.floor(value):  # math.lgamma raises at the poles
            return math.inf
        return math.lgamma(value)

    return np.vectorize(lgamma, otypes=[np.float64])(np.asarray(x, np.float64))


def _gammaln(x: ArrayLike) -> Array:
    if not isinstance(x, Traced):
        return _as_constant(_lgamma_float64(x))
    x = _cast(x, F32)
    # Below 0.5, use the reflection formula: lgamma(x) = log(pi / |sin(pi x)|) - lgamma(1 - x).
    reflect = x < 0.5
    z = where(reflect, 1 - x, x) - 1
    series = _LANCZOS_BASE
    for index, coefficient in enumerate(_LANCZOS_COEFFICIENTS):
        series = series + coefficient / (z + (index + 1))
    t = z + 7.5
    result = float(0.5 * np.log(2 * np.pi)) + (z + 0.5) * log(t) - t + log(series)
    # |sin(pi x)| has period 1; reducing x first keeps float32 accurate and gives exactly 0 at the poles.
    # Where the reflection is not used, pass 0.5 instead (sine = 1): at positive integers log(0) in the
    # unused branch would otherwise turn the gradient into nan.
    sine = abs(sin(where(reflect, x - round(x), 0.5) * float(np.pi)))
    result = where(reflect, float(np.log(np.pi)) - log(sine) - result, result)
    return where(isinf(x), inf, result)  # the formula gives inf - inf = nan there


# Remainder of Stirling's series, gammaln(x) - ((x - 1/2) log x - x + log(2 pi) / 2), for x >= 8
# (the first omitted term is below 1e-10 there).
def _stirling_remainder(x: Array) -> Array:
    inverse = 1.0 / x
    inverse_squared = inverse * inverse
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
            return _as_constant(_lgamma_float64(a) + _lgamma_float64(b) - _lgamma_float64(a + b))
    a, b = array(a).astype(F32), array(b).astype(F32)
    smaller, larger = minimum(a, b), maximum(a, b)
    direct = logical_or(larger < 8, smaller <= 0)
    # Each branch only sees arguments it is valid for, so the unused ones stay finite (and so do the gradients).
    a_direct, b_direct = where(direct, a, 1.0), where(direct, b, 1.0)
    direct_value = _gammaln(a_direct) + _gammaln(b_direct) - _gammaln(a_direct + b_direct)
    p, q = where(direct, 1.0, smaller), where(direct, 8.0, larger)
    log1p_ratio = log1p(p / q)
    remainders = _stirling_remainder(q) - _stirling_remainder(p + q)
    medium_value = _gammaln(p) - p * log(q) + p - (p + q - 0.5) * log1p_ratio + remainders
    large_value = (float(0.5 * np.log(2 * np.pi)) - 0.5 * log(p) + p * log(p / q) - (p + q - 0.5) * log1p_ratio
                   + _stirling_remainder(p) + remainders)
    return where(direct, direct_value, where(p < 8, medium_value, large_value))


# n! = gamma(n + 1), and 0 for negative n (same as JAX).
def _factorial(n: ArrayLike, exact: bool = False) -> Array:
    if exact:
        raise NotImplementedError("factorial with exact=True")
    n = array(n).astype(F32)
    negative_n = n < 0
    return where(negative_n, 0.0, exp(_gammaln(where(negative_n, 0.0, n) + 1)).astype(F32))


# ---------------------------------------------------------------- lax control flow (ONNX Loop)


def _to_traced(value: ArrayLike, batch_ref: Traced) -> Traced:
    """Keep a traced value as is; turn a concrete value into a traced value with a batch axis."""
    return value if isinstance(value, Traced) else _batch_const(_as_constant(value), batch_ref)


def _loop(n_iter: int | None, carries: Sequence[Traced], body: LoopBody,
          while_cond: Callable[[Sequence[Traced]], ArrayLike] | None = None) -> tuple[list[Traced], list[Traced]]:
    """Record an ONNX Loop.

    n_iter: number of iterations (int). If None, loop while while_cond(carries) is true (for any batch element).
    carries: values passed between iterations (a list of traced values).
    body(iteration, carries) -> (list of new carries, list of per-iteration outputs). iteration is an int32 traced value.
    For while, batch elements whose condition became false keep their values (same as a vmapped JAX while_loop).
    Returns: (list of final carries, list of per-iteration outputs stacked along the leading axis)
    """
    global _graph
    parent = _graph
    batch_ref = parent.batch_ref
    assert batch_ref is not None, "loop recorded outside a trace"
    # Record the body once, into its own graph, with fresh placeholders for the loop inputs.
    body_graph = Graph(parent)
    body_graph.batch_ref = batch_ref
    iter_name, cond_name = body_graph.fresh("it"), body_graph.fresh("cond")
    _graph = body_graph
    try:
        body_carries = [Traced(body_graph.fresh("carry"), carry.shape, carry.dtype) for carry in carries]
        # The ONNX iteration counter is an int64 without a batch axis: cast it and repeat it B times.
        iteration = Traced(_graph.op("Expand", [_graph.op("Cast", [_graph.op("Reshape", [iter_name, _graph.const([1], I64)])], to=_ONNX_TYPE[I32]),
                                _graph.op("Shape", [batch_ref.name], start=0, end=1)]), (), I32)
        new_carries, step_outputs = body(iteration, body_carries)
        if len(new_carries) != len(body_carries):
            raise TypeError("the number of loop carries changed")
        # A carry must keep its shape and dtype from one iteration to the next.
        next_carries: list[Traced] = []
        for carry, new_carry in zip(body_carries, new_carries):
            new_carry = _to_traced(new_carry, batch_ref)
            if new_carry.shape != carry.shape:
                raise TypeError(f"loop carry shape changed: {carry.shape} -> {new_carry.shape} (this is an error in JAX too)")
            next_carries.append(_cast(new_carry, carry.dtype))
        # while: finished batch elements keep their old carry, and the loop continues as long as
        # any element is still active. A counted loop passes its condition through unchanged.
        if while_cond is not None:
            active = while_cond(body_carries)
            next_carries = [cast(Traced, where(active, new_carry, carry)) for new_carry, carry in zip(next_carries, body_carries)]
            cond_out = _any_scalar(cast(Traced, while_cond(next_carries)))
        else:
            cond_out = _graph.op("Identity", [cond_name])
        # Identity nodes give every body output its own name.
        step_outputs = [_to_traced(step_output, batch_ref) for step_output in step_outputs]
        out_names = [_graph.op("Identity", [value.name]) for value in next_carries + step_outputs]
    finally:
        _graph = parent
    # Turn the recorded body into an ONNX subgraph. A Loop body takes (iteration, condition,
    # carries...) and returns (condition, carries..., per-iteration outputs...).
    def value_info(name: str, value: Traced) -> _onnx.ValueInfo:
        return (name, _ONNX_TYPE[value.dtype], ["B", *value.shape])
    subgraph = _onnx.SubGraph(
        body_graph.nodes,
        [(iter_name, _onnx.INT64, []), (cond_name, _onnx.BOOL, [])] + [value_info(carry.name, carry) for carry in body_carries],
        [(cond_out, _onnx.BOOL, [])] + [value_info(output_name, value) for output_name, value in zip(out_names, next_carries + step_outputs)],
    )
    # A while loop sets only the initial condition; a counted loop sets only the trip count.
    # Unused Loop inputs are passed as empty names.
    if while_cond is not None:
        trip_count_input, cond_input = "", _any_scalar(cast(Traced, while_cond(carries)))
    else:
        trip_count_input, cond_input = _graph.const(np.array(n_iter, np.int64)), ""
    # Append the Loop node itself: final carries first, then the stacked per-iteration outputs.
    results = [_graph.fresh() for _ in next_carries + step_outputs]
    _graph.nodes.append(("Loop", [trip_count_input, cond_input] + [carry.name for carry in carries], results, {"body": subgraph}))
    final = [Traced(result_name, carry.shape, carry.dtype) for result_name, carry in zip(results, carries)]
    stacked = []
    for result_name, step_output in zip(results[len(next_carries):], step_outputs):
        perm = [1, 0] + list(range(2, step_output.ndim + 2))  # Loop stacks as (iterations, B, ...); reorder to (B, iterations, ...)
        reordered = Traced(_graph.op("Transpose", [result_name], perm=perm), (cast("int", n_iter),) + step_output.shape, step_output.dtype)
        _graph.stacked[reordered.name] = result_name
        stacked.append(reordered)
    # reverse-mode differentiation (_ad._loop_vjp) re-records and uses the body
    _graph.loops[results[0]] = {"n": n_iter, "body": body, "carries": list(carries), "while": while_cond is not None,
                        "inputs": [carry.name for carry in body_carries] + [iter_name, cond_name],
                        "ys": [(step_output.shape, step_output.dtype) for step_output in step_outputs]}
    return final, stacked


def _any_scalar(mask: Traced) -> str:
    """Reduce "any element is true" over all elements, including the batch axis, to an ONNX boolean scalar."""
    mask = _cast(mask, BOOL) if mask.dtype != BOOL else mask
    reduced = _graph.op("ReduceMax", [_graph.op("Cast", [mask.name], to=_ONNX_TYPE[I32])], keepdims=0)
    return _graph.op("Greater", [reduced, _graph.const(np.int32(0))])


# An Identity node whose output the autodiff pass is told to treat as constant.
def _stop_gradient[V: ArrayLike](value: V) -> V:
    if not isinstance(value, Traced):
        return value
    output = Traced(_graph.op("Identity", [value.name]), value.shape, value.dtype)
    _graph.no_grad.add(output.name)
    return cast("V", output)
