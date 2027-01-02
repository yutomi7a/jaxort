"""Stand-in for `jax.dtypes`.

jaxort has five dtypes, float32, int32, uint32, bool and (inside) int64, as JAX with x64 disabled; an array of another
dtype becomes one of them (float16 float32, int8 int32), where JAX keeps int8, float16 and bfloat16. There is no
bfloat16, and no extended dtype: random keys are uint32 arrays, as JAX's `PRNGKey` makes them, so no dtype is a
subdtype of `prng_key`.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ._trace import result_type
from ._trace._types import DTypeLike, _canonical_dtype

__all__ = ["TypePromotionError", "canonicalize_dtype", "extended", "finfo", "float0", "iinfo", "issubdtype",
           "itemsize_bits", "prng_key", "result_type", "scalar_type_of"]

finfo, iinfo, issubdtype = np.finfo, np.iinfo, np.issubdtype


class extended(np.generic):  # JAX's name
    """The scalar class of JAX's extended dtypes, which jaxort has none of: for `issubdtype` checks."""


class prng_key(extended):  # JAX's name
    """The scalar class of JAX's typed random keys, which jaxort has none of: for `issubdtype` checks."""


# The dtype of the tangent of an integer or bool value.
float0 = np.dtype([("float0", np.void, 0)])


class TypePromotionError(ValueError):
    """JAX raises it for a promotion its strict mode forbids; jaxort has no such mode."""


def canonicalize_dtype(dtype: DTypeLike, allow_extended_dtype: bool = False) -> np.dtype:
    """The dtype that jaxort gives an array of this dtype: float64 float32, int64 int32 and uint64 uint32, as JAX
    with x64 disabled, and Python's float, int and bool float32, int32 and bool."""
    return _canonical_dtype(np.dtype(dtype))


def scalar_type_of(x: Any) -> type:
    """The Python scalar type of a value's dtype: bool, int or float."""
    kind = result_type(x).kind
    if kind == "b":
        return bool
    if kind in "iu":
        return int
    if kind == "f":
        return float
    raise TypeError(f"Invalid scalar value {x}")


def itemsize_bits(dtype: DTypeLike) -> int:
    """The number of bits of an element of this dtype."""
    return np.dtype(dtype).itemsize * 8
