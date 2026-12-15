"""Stand-in for `jax.scipy.stats.multivariate_normal`. Works on traced values (including the covariance)
and is differentiable."""
from __future__ import annotations

import numpy as np

from ... import _linalg
from ... import _trace as core
from ..._trace import Array, ArrayLike
from ._common import inexact

_LOG_2PI = float(np.log(2 * np.pi))


def logpdf(x: ArrayLike, mean: ArrayLike, cov: ArrayLike, allow_singular: bool | None = None) -> Array:
    """log density of N(mean, cov) at x (..., n), through the Cholesky factor of cov (..., n, n).

    As in JAX, a scalar mean is the one-dimensional case and a scalar cov is cov * identity.
    """
    if allow_singular is not None:
        raise NotImplementedError("allow_singular argument of multivariate_normal.logpdf")
    x, mean, cov = inexact(x, mean, cov)
    if not core.shape(mean):
        return -0.5 * core.square(x - mean) / cov - 0.5 * (_LOG_2PI + core.log(cov))
    size = core.shape(mean)[-1]
    if not core.shape(cov):
        deviation = x - mean
        return -0.5 * core.sum(deviation * deviation, axis=-1) / cov - size / 2 * (_LOG_2PI + core.log(cov))
    if core.ndim(cov) < 2 or core.shape(cov)[-2:] != (size, size):
        raise ValueError("multivariate_normal.logpdf got incompatible shapes")
    factor = _linalg.cholesky(cov)
    # y = L^-1 (x - mean), so y . y is the Mahalanobis distance; log det cov is twice the sum of log diag(L).
    deviation = core.expand_dims(x - mean, -1)
    whitened = core.squeeze(_linalg._apply(_linalg._triangular_solve, factor, deviation, lower=True), -1)
    log_diagonal = core.log(core.diagonal(factor, 0, -2, -1))
    return -0.5 * core.sum(whitened * whitened, axis=-1) - size / 2 * _LOG_2PI - core.sum(log_diagonal, axis=-1)


def pdf(x: ArrayLike, mean: ArrayLike, cov: ArrayLike) -> Array:
    return core.exp(logpdf(x, mean, cov))
