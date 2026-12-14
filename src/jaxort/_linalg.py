"""Stand-in for `jax.numpy.linalg` (`jnp.linalg`). Functions not defined here fall back to NumPy
(but cannot be used on traced values)."""
import numpy as np

from . import _trace as core
from ._trace import F32, Traced


def _inexact(x):
    """x as float32 (constants stay constants), as JAX promotes integer and boolean inputs."""
    return core.array(x).astype(F32)


def _axes_tuple(axis, ndim):
    return tuple(int(dim) % ndim for dim in (axis if isinstance(axis, (tuple, list)) else (axis,)))


def _sum_of_squares(x, axis, keepdims):
    return core.sqrt(core.sum(x * x, axis=axis, keepdims=keepdims))


def _vector_norm(x, ord, axis, keepdims):
    if ord is None or ord == 2:
        return _sum_of_squares(x, axis, keepdims)
    if ord == np.inf:
        return core.max(core.abs(x), axis=axis, keepdims=keepdims)
    if ord == -np.inf:
        return core.min(core.abs(x), axis=axis, keepdims=keepdims)
    if ord == 0:
        return core.sum(core.not_equal(x, 0).astype(F32), axis=axis, keepdims=keepdims)
    if ord == 1:
        return core.sum(core.abs(x), axis=axis, keepdims=keepdims)
    if isinstance(ord, str):
        raise ValueError(f"Invalid order '{ord}' for vector norm.")
    # As in JAX, a float32 exponent (ONNX Pow), not repeated multiplication.
    total = core.sum(core.power(core.abs(x), np.float32(ord)), axis=axis, keepdims=keepdims)
    return core.power(total, np.float32(1.0 / ord))


def _matrix_norm(x, ord, axes, keepdims):
    row_axis, col_axis = axes
    if ord is None or ord in ("f", "fro"):
        return _sum_of_squares(x, axes, keepdims)
    if ord in (1, -1, np.inf, -np.inf):
        # 1 / -1: largest / smallest column sum; inf / -inf: largest / smallest row sum.
        summed_axis, other_axis = (row_axis, col_axis) if ord in (1, -1) else (col_axis, row_axis)
        if not keepdims and other_axis > summed_axis:
            other_axis -= 1
        sums = core.sum(core.abs(x), axis=summed_axis, keepdims=keepdims)
        reduce = core.max if ord in (1, np.inf) else core.min
        return reduce(sums, axis=other_axis, keepdims=keepdims)
    if ord in ("nuc", 2, -2):
        raise NotImplementedError(f"jnp.linalg.norm with ord={ord!r} needs singular values, which are not supported yet")
    raise ValueError(f"Invalid order '{ord}' for matrix norm.")


def norm(x, ord=None, axis=None, keepdims=False):
    """Vector or matrix norm, with JAX's rules for `ord` and `axis` (ord 2, -2 and 'nuc' of matrices are not supported)."""
    if not isinstance(x, Traced):
        return core._as_constant(np.linalg.norm(np.asarray(x, np.float32), ord, axis, keepdims))
    x = _inexact(x)
    if axis is None:
        if ord is None:
            return _sum_of_squares(x, None, keepdims)
        axis = tuple(range(x.ndim))
    axes = _axes_tuple(axis, x.ndim)
    if len(axes) == 1:
        return _vector_norm(x, ord, axes, keepdims)
    if len(axes) == 2:
        return _matrix_norm(x, ord, axes, keepdims)
    raise ValueError(f"Improper number of axes for norm: {axis=}. Pass one axis to compute a vector-norm, "
                     "or two axes to compute a matrix-norm.")


# Any other name comes from numpy.linalg, wrapped so that it rejects traced values.
def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    numpy_func = getattr(np.linalg, name)
    if not callable(numpy_func) or isinstance(numpy_func, type):
        return numpy_func

    def wrapper(*args, **kwargs):
        if core._first_traced(*args, *kwargs.values()) is not None:
            raise NotImplementedError(f"jnp.linalg.{name} on a traced value is not supported yet")
        result = numpy_func(*args, **kwargs)
        return core._as_constant(result) if isinstance(result, (np.ndarray, np.generic)) else result

    wrapper.__name__ = name
    return wrapper
