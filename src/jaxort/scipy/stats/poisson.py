"""Stand-in for `jax.scipy.stats.poisson`. Works on traced values and is differentiable."""
import numpy as np

from ... import _trace as core
from ._common import inexact


def logpmf(k, mu, loc=0):
    """k log mu - log k! - mu, and -inf where k - loc is negative or not an integer."""
    k, mu, loc = inexact(k, mu, loc)
    x = k - loc
    log_probs = core._xlogy(x, mu) - core._gammaln(x + 1) - mu
    return core.where((x < 0) | (core.round(x) != x), -np.inf, log_probs)


def pmf(k, mu, loc=0):
    return core.exp(logpmf(k, mu, loc))
