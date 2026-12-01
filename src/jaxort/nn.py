"""Stand-in for `jax.nn`."""
from . import _trace as _t
from ._trace import _logsumexp as logsumexp  # noqa: F401
from ._trace import _sigmoid as sigmoid  # noqa: F401


def relu(x):
    return _t.maximum(x, 0.0)


def softplus(x):
    # compute log(1 + exp(x)) without overflow for large x
    return _t.maximum(x, 0.0) + _t.log1p(_t.exp(-_t.abs(x)))


def log_sigmoid(x):
    return -softplus(-x)


def log_softmax(x, axis=-1):
    return x - logsumexp(x, axis=axis, keepdims=True)


def softmax(x, axis=-1):
    return _t.exp(log_softmax(x, axis))
