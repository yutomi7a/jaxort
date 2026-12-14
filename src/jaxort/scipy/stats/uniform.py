"""Stand-in for `jax.scipy.stats.uniform`. Works on traced values and is differentiable."""
import numpy as np

from ... import _trace as core
from ._common import inexact


def logpdf(x, loc=0, scale=1):
    """-log(scale) on [loc, loc + scale], -inf outside, NaN if any argument is NaN."""
    x, loc, scale = inexact(x, loc, scale)
    z = (x - loc) / scale
    inside = core.where((z >= 0) & (z <= 1), -core.log(scale), np.nan)
    return core.where((z < 0) | (z > 1), -np.inf, inside)


def pdf(x, loc=0, scale=1):
    return core.exp(logpdf(x, loc, scale))


def cdf(x, loc=0, scale=1):
    x, loc, scale = inexact(x, loc, scale)
    z = (x - loc) / scale
    return core.where(core.isnan(z), np.nan, core.clip(z, 0, 1))  # NaN in any argument gives NaN, as in JAX


def ppf(q, loc=0, scale=1):
    q, loc, scale = inexact(q, loc, scale)
    return core.where(core.isnan(q) | (q < 0) | (q > 1), np.nan, loc + scale * q)
