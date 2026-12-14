"""Stand-in for `jax.nn`."""
import numpy as np

from . import _trace as core
from ._trace import _logsumexp as logsumexp
from ._trace import _sigmoid as sigmoid  # noqa: F401


# Activation functions, built from jnp operations so that they are differentiable.
def relu(x):
    return core.maximum(x, 0.0)


def softplus(x):
    # compute log(1 + exp(x)) without overflow for large x
    return core.maximum(x, 0.0) + core.log1p(core.exp(-core.abs(x)))


def log_sigmoid(x):
    return -softplus(-x)


# x - logsumexp(x) is numerically stable; softmax is its exponential.
def log_softmax(x, axis=-1):
    return x - logsumexp(x, axis=axis, keepdims=True)


def softmax(x, axis=-1):
    return core.exp(log_softmax(x, axis))


def one_hot(x, num_classes, dtype=np.float32, axis=-1):
    """1 where the last axis position equals x, 0 elsewhere (out-of-range x gives all zeros, as in JAX)."""
    if axis != -1:
        raise NotImplementedError("one_hot only supports axis=-1")
    classes = np.arange(num_classes, dtype=np.int32)
    return core.array(core.equal(core.expand_dims(x, -1), classes), dtype=dtype)
