"""Stand-in for `jax.scipy.stats.expon`. Works on traced values and is differentiable."""
from __future__ import annotations

import numpy as np

from ... import _trace as core
from ..._trace import Array, ArrayLike
from ._common import inexact, log1mexp


def logpdf(x: ArrayLike, loc: ArrayLike = 0, scale: ArrayLike = 1) -> Array:
    """-(x - loc) / scale - log(scale), and -inf below loc."""
    x, loc, scale = inexact(x, loc, scale)
    log_probs = -((x - loc) / scale + core.log(scale))
    return core.where(x < loc, -np.inf, log_probs)


def pdf(x: ArrayLike, loc: ArrayLike = 0, scale: ArrayLike = 1) -> Array:
    return core.exp(logpdf(x, loc, scale))


def cdf(x: ArrayLike, loc: ArrayLike = 0, scale: ArrayLike = 1) -> Array:
    x, loc, scale = inexact(x, loc, scale)
    return core.where(x < loc, 0.0, -core.expm1((loc - x) / scale))


def logcdf(x: ArrayLike, loc: ArrayLike = 0, scale: ArrayLike = 1) -> Array:
    x, loc, scale = inexact(x, loc, scale)
    below_loc = x < loc
    return core.where(below_loc, -np.inf, log1mexp(core.where(below_loc, 1.0, (x - loc) / scale)))


def logsf(x: ArrayLike, loc: ArrayLike = 0, scale: ArrayLike = 1) -> Array:
    x, loc, scale = inexact(x, loc, scale)
    return core.where(x < loc, 0.0, (loc - x) / scale)


def sf(x: ArrayLike, loc: ArrayLike = 0, scale: ArrayLike = 1) -> Array:
    return core.exp(logsf(x, loc, scale))


def ppf(q: ArrayLike, loc: ArrayLike = 0, scale: ArrayLike = 1) -> Array:
    q, loc, scale = inexact(q, loc, scale)
    return core.where(core.isnan(q) | (q < 0) | (q > 1), np.nan, loc - scale * core.log1p(-q))
