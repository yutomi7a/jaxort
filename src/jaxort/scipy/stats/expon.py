"""Stand-in for `jax.scipy.stats.expon`. Works on traced values and is differentiable."""
import numpy as np

from ... import _trace as core
from ._common import inexact, log1mexp


def logpdf(x, loc=0, scale=1):
    """-(x - loc) / scale - log(scale), and -inf below loc."""
    x, loc, scale = inexact(x, loc, scale)
    log_probs = -((x - loc) / scale + core.log(scale))
    return core.where(x < loc, -np.inf, log_probs)


def pdf(x, loc=0, scale=1):
    return core.exp(logpdf(x, loc, scale))


def cdf(x, loc=0, scale=1):
    x, loc, scale = inexact(x, loc, scale)
    return core.where(x < loc, 0.0, -core.expm1((loc - x) / scale))


def logcdf(x, loc=0, scale=1):
    x, loc, scale = inexact(x, loc, scale)
    below_loc = x < loc
    return core.where(below_loc, -np.inf, log1mexp(core.where(below_loc, 1.0, (x - loc) / scale)))


def logsf(x, loc=0, scale=1):
    x, loc, scale = inexact(x, loc, scale)
    return core.where(x < loc, 0.0, (loc - x) / scale)


def sf(x, loc=0, scale=1):
    return core.exp(logsf(x, loc, scale))


def ppf(q, loc=0, scale=1):
    q, loc, scale = inexact(q, loc, scale)
    return core.where(core.isnan(q) | (q < 0) | (q > 1), np.nan, loc - scale * core.log1p(-q))
