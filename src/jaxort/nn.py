"""Stand-in for `jax.nn`."""
from __future__ import annotations

import numpy as np

from . import _trace as core
from ._trace import Array, ArrayLike, Axis, DTypeLike
from ._trace import _logsumexp as logsumexp
from ._trace import _sigmoid as sigmoid  # noqa: F401


# Activation functions, built from jnp operations so that they are differentiable.
# relu'(0) = 0, as in JAX (its custom_jvp uses x > 0), not the 1/2 that the tie of maximum(x, 0) gives.
# NaN stays NaN (as with maximum), through a term without gradient that is exactly 0 for other inputs.
def relu(x: ArrayLike) -> Array:
    if not isinstance(x, core.Traced):
        return core.maximum(x, 0.0)
    nan_or_zero = core._stop_gradient(core.where(core.isnan(x), x, 0.0))
    return core.where(x > 0, x, 0.0) + nan_or_zero


def softplus(x: ArrayLike) -> Array:
    """log(1 + exp(x)), smooth at 0: x + log1p(exp(-x)) for x > 0, log1p(exp(x)) otherwise.

    Each branch only sees the arguments it is used for, so neither overflows (and the masked branch
    cannot put 0 * inf = NaN into the gradient). Derivatives: sigmoid(x) and sigmoid'(x), also at x = 0.
    """
    if not isinstance(x, core.Traced):
        return core.maximum(x, 0.0) + core.log1p(core.exp(-core.abs(x)))
    positive = x > 0
    x_positive = core.where(positive, x, 0.0)
    x_other = core.where(positive, 0.0, x)
    return core.where(positive, x_positive + core.log1p(core.exp(-x_positive)), core.log1p(core.exp(x_other)))


def log_sigmoid(x: ArrayLike) -> Array:
    return core.negative(softplus(core.negative(x)))


# x - logsumexp(x) is numerically stable; softmax is its exponential.
def log_softmax(x: ArrayLike, axis: Axis = -1) -> Array:
    return core.subtract(x, logsumexp(x, axis=axis, keepdims=True))


def softmax(x: ArrayLike, axis: Axis = -1) -> Array:
    return core.exp(log_softmax(x, axis))


def one_hot(x: ArrayLike, num_classes: int, dtype: DTypeLike = np.float32, axis: int = -1) -> Array:
    """1 where the last axis position equals x, 0 elsewhere (out-of-range x gives all zeros, as in JAX)."""
    if axis != -1:
        raise NotImplementedError("one_hot only supports axis=-1")
    classes = np.arange(num_classes, dtype=np.int32)
    return core.array(core.equal(core.expand_dims(x, -1), classes), dtype=dtype)
