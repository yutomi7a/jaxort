"""Stand-in for `jax.scipy.stats.gamma`. Works on traced values and is differentiable."""
import numpy as np

from ... import _trace as core
from ._common import inexact


def logpdf(x, a, loc=0, scale=1):
    """(a - 1) log y - y - gammaln(a) - log(scale) with y = (x - loc) / scale; -inf below loc."""
    x, a, loc, scale = inexact(x, a, loc, scale)
    ok = x >= loc
    y = core.where(ok, (x - loc) / scale, 1.0)  # keeps the unused branch (and its gradient) finite
    log_linear_term = core._xlogy(a - 1, y) - y
    shape_terms = core._gammaln(a) + core.log(scale)
    return core.where(ok, log_linear_term - shape_terms, -np.inf)


def pdf(x, a, loc=0, scale=1):
    return core.exp(logpdf(x, a, loc, scale))
