"""Stand-in for `jax.scipy.stats.beta`. Works on traced values and is differentiable."""
from __future__ import annotations

import numpy as np

from ... import _trace as core
from ..._trace import Array, ArrayLike
from ._common import inexact


def logpdf(x: ArrayLike, a: ArrayLike, b: ArrayLike, loc: ArrayLike = 0, scale: ArrayLike = 1) -> Array:
    """(a - 1) log y + (b - 1) log(1 - y) - betaln(a, b) - log(scale) with y = (x - loc) / scale.

    As in JAX: -inf outside [loc, loc + scale], NaN where a, b or scale is not positive.
    """
    x, a, b, loc, scale = inexact(x, a, b, loc, scale)
    y = (x - loc) / scale
    log_linear_term = core._xlogy(a - 1, y) + core._xlog1py(b - 1, -y)
    log_probs = -core._betaln(a, b) + log_linear_term - core.log(scale)
    result = core.where((x > loc + scale) | (x < loc), -np.inf, log_probs)
    return core.where((a <= 0) | (b <= 0) | (scale <= 0), np.nan, result)


def pdf(x: ArrayLike, a: ArrayLike, b: ArrayLike, loc: ArrayLike = 0, scale: ArrayLike = 1) -> Array:
    return core.exp(logpdf(x, a, b, loc, scale))
