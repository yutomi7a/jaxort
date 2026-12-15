"""Stand-in for `jax.scipy.stats.poisson`. Works on traced values and is differentiable."""
from __future__ import annotations

import numpy as np

from ... import _trace as core
from ..._trace import Array, ArrayLike
from ._common import inexact


def logpmf(k: ArrayLike, mu: ArrayLike, loc: ArrayLike = 0) -> Array:
    """k log mu - log k! - mu, and -inf where k - loc is negative or not an integer."""
    k, mu, loc = inexact(k, mu, loc)
    x = k - loc
    log_probs = core._xlogy(x, mu) - core._gammaln(x + 1) - mu
    return core.where((x < 0) | (core.round(x) != x), -np.inf, log_probs)


def pmf(k: ArrayLike, mu: ArrayLike, loc: ArrayLike = 0) -> Array:
    return core.exp(logpmf(k, mu, loc))
