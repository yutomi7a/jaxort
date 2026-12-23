"""Stand-in for `jax.scipy.stats.norm`. Works on traced values and is differentiable."""
from __future__ import annotations

from typing import cast

import numpy as np

from ... import _trace as core
from ..._trace import Array, ArrayLike

# log(sqrt(2 * pi)), the normalizing constant of the normal density.
_LOG_SQRT_2PI = np.float32(0.5 * np.log(2 * np.pi))


# log density: -z^2 / 2 - log(scale) - log(sqrt(2 pi)), where z = (x - loc) / scale.
def logpdf(x: ArrayLike, loc: ArrayLike = 0.0, scale: ArrayLike = 1.0) -> Array:
    x, loc = cast("Array", x), cast("Array", loc)  # the operators accept every ArrayLike
    standardized = (x - loc) / scale
    return -0.5 * standardized * standardized - core.log(core.array(scale, dtype=np.float32) if not isinstance(scale, core.Traced) else scale) - _LOG_SQRT_2PI


def pdf(x: ArrayLike, loc: ArrayLike = 0.0, scale: ArrayLike = 1.0) -> Array:
    return core.exp(logpdf(x, loc, scale))


# Cumulative distribution, as JAX: ndtr((x - loc) / scale), which keeps its relative accuracy in the left tail.
def cdf(x: ArrayLike, loc: ArrayLike = 0.0, scale: ArrayLike = 1.0) -> Array:
    x, scale = cast("Array", x), cast("Array", scale)  # the operators accept every ArrayLike
    return core._ndtr((x - loc) / scale)


# log ndtr((x - loc) / scale): finite far into the left tail (log cdf(-30) = -454.3), where log(cdf) is -inf.
def logcdf(x: ArrayLike, loc: ArrayLike = 0.0, scale: ArrayLike = 1.0) -> Array:
    x, scale = cast("Array", x), cast("Array", scale)
    return core._log_ndtr((x - loc) / scale)
