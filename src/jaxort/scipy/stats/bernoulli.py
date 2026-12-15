"""Stand-in for `jax.scipy.stats.bernoulli`. Works on traced values and is differentiable."""
from __future__ import annotations

import numpy as np

from ... import _trace as core
from ..._trace import Array, ArrayLike
from ._common import inexact


def logpmf(k: ArrayLike, p: ArrayLike, loc: ArrayLike = 0) -> Array:
    """log p for k - loc == 1, log(1 - p) for 0, -inf elsewhere (including non-integers)."""
    k, p, loc = inexact(k, p, loc)
    x = k - loc
    log_probs = core._xlogy(x, p) + core._xlog1py(1 - x, -p)
    outside = (x < 0) | (x > 1) | (core.floor(x) != x)
    return core.where(outside, -np.inf, log_probs)


def pmf(k: ArrayLike, p: ArrayLike, loc: ArrayLike = 0) -> Array:
    return core.exp(logpmf(k, p, loc))


def cdf(k: ArrayLike, p: ArrayLike) -> Array:
    k, p = inexact(k, p)
    invalid = core.isnan(k) | core.isnan(p) | (p < 0) | (p > 1)
    return core.where(invalid, np.nan, core.where(k < 0, 0.0, core.where(k < 1, 1 - p, 1.0)))


def ppf(q: ArrayLike, p: ArrayLike) -> Array:
    q, p = inexact(q, p)
    invalid = core.isnan(q) | core.isnan(p) | (p < 0) | (p > 1) | (q < 0) | (q > 1)
    return core.where(invalid, np.nan, core.where(q <= 1 - p, 0.0, 1.0))
