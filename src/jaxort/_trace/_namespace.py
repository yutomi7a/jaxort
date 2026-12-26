"""jnp names that come straight from NumPy."""
from __future__ import annotations

from typing import Any

import numpy as np

from ._array import _as_constant
from ._primitives import _first_traced
from ._types import _narrow_integers


# dtype aliases and constants of jnp.
float32, int32, int64, bool_, uint32 = np.float32, np.int32, np.int64, np.bool_, np.uint32
float_, int_ = np.float32, np.int32
ndarray = np.ndarray
pi, e, inf, nan = np.pi, np.e, np.inf, np.nan  # pi = 3.14159..., e = 2.71828..., IEEE +inf and nan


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
        args, kwargs = tuple(map(_narrow_integers, args)), {key: _narrow_integers(value) for key, value in kwargs.items()}
        result = numpy_attr(*args, **kwargs)
        return _as_constant(result) if isinstance(result, (np.ndarray, np.generic)) else result
    return wrapper
