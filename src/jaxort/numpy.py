"""Stand-in for `jax.numpy` (`import jaxort.numpy as jnp`).

Records ONNX nodes for argument-dependent (traced) values and computes everything else eagerly with NumPy.
Functions not defined here fall back to NumPy (but cannot be used on traced values).
"""
from ._trace import (  # noqa: F401
    abs, all, any, argmax, argmin, array, asarray, bool_, broadcast_arrays, broadcast_shapes,
    broadcast_to, ceil, clip, diagonal, e, errstate, exp, expand_dims, float32, float_, floor, inf,
    int32, int64, int_, isclose, isscalar, log, log1p, logical_not, max, maximum, minimum, moveaxis,
    nan, nan_to_num, ndarray, ndim, negative, ones, ones_like, permute_dims, pi, reshape, round,
    shape, sqrt, squeeze, stack, sum, swapaxes, tanh, transpose, where, zeros, zeros_like,
    _numpy_fallback, concatenate, cos, cumsum, dot, expm1, matmul, mean, min, outer, power, reciprocal,
    sign, sin, square, std, uint32, var, vdot,
)


def __getattr__(name):
    return _numpy_fallback(name)
