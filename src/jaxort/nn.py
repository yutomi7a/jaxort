"""Stand-in for `jax.nn`."""
from . import _trace as core
from ._trace import _logsumexp as logsumexp
from ._trace import _sigmoid as sigmoid  # noqa: F401


def relu(x):
    return core.maximum(x, 0.0)


def softplus(x):
    # compute log(1 + exp(x)) without overflow for large x
    return core.maximum(x, 0.0) + core.log1p(core.exp(-core.abs(x)))


def log_sigmoid(x):
    return -softplus(-x)


def log_softmax(x, axis=-1):
    return x - logsumexp(x, axis=axis, keepdims=True)


def softmax(x, axis=-1):
    return core.exp(log_softmax(x, axis))
