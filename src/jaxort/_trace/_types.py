"""Type aliases and dtype rules shared by the whole package."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, cast
from typing import TYPE_CHECKING

import numpy as np

from .. import _onnx

if TYPE_CHECKING:
    from ._array import ConstArray, Traced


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


# Short aliases for the dtypes that traced values may have.
_ONNX_TYPE = _onnx.DTYPE_TO_ONNX
F32, I32, I64, BOOL, U32 = (np.dtype(name) for name in ("float32", "int32", "int64", "bool", "uint32"))


# Map any NumPy dtype onto the few dtypes jaxort records, as JAX does with x64 disabled
# (float64 -> float32, int64 -> int32). Only wide unsigned types stay unsigned.
def _canonical_dtype(dtype: DTypeLike) -> np.dtype:
    dtype = np.dtype(dtype)
    if dtype.kind == "f":  # float16 / float64 -> float32
        return F32
    if dtype.kind == "u" and dtype.itemsize >= 4:  # uint32 / uint64 -> uint32
        return U32  # PRNG keys (jax.random) are uint32
    if dtype.kind in "iu":  # int8..int64, uint8 / uint16 -> int32 (every value of the small unsigned types fits)
        return I32
    if dtype.kind == "b":
        return BOOL
    raise TypeError(f"unsupported dtype {dtype}")


def _narrow_integers(value: Any) -> Any:
    """A NumPy int64 / uint64 value (also inside a list or tuple) as int32 / uint32, wrapping around, as JAX converts
    its inputs with x64 disabled. Applied to the arguments of the jnp functions and of ConstArray's operators,
    because their constants are computed with NumPy: in int64 the results were narrowed only afterwards, so
    floor_divide(2**40 + 5, 3) was 1431655767 instead of 5 // 3 = 1, and the max of [2**40 + 5, 2**31 - 1] was 5.
    Python ints are left alone (JAX gives them the other operand's type)."""
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in "iu" and value.dtype.itemsize == 8:
        return value.astype(I32 if value.dtype.kind == "i" else U32)
    if type(value) in (list, tuple):
        return type(value)(_narrow_integers(item) for item in value)
    return value


# Promotion order for mixed-dtype operations: the operand with the higher rank wins, as in JAX with
# x64 disabled (bool < uint32 < int32 < int64 < float32). float64 is only used internally
# (FMA in random and float32 sums).
# a total order; the promoted dtype of (s, t) is max(s, t)
_DTYPE_RANK = {BOOL: 0, U32: 1, I32: 2, I64: 3, F32: 4, np.dtype("float64"): 5}
_KIND_RANK = {"b": 0, "u": 1, "i": 1, "f": 2}  # bool < integer < float; a weak scalar only promotes to a higher kind


def _int_list(value: int | Sequence[int]) -> list[int]:
    """An axis argument (one int or a sequence of them) as a list."""
    return list(value) if isinstance(value, (tuple, list)) else [cast("int", value)]


# onnxruntime reductions and CumSum have no kernels for bool and uint32, so compute these in a wider type.
_WIDENED = {BOOL: I32, U32: I64}
