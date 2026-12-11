"""Stand-in for `jax.scipy.stats.binom`. Works on traced values."""
import numpy as np

from ... import _trace as core


# x * log(y), defined as 0 where x == 0. (Unlike core._xlogy, constants do not need SciPy here.)
def _xlogy(x, y):
    with np.errstate(divide="ignore", invalid="ignore"):
        return core.where(x == 0, 0.0, x * core.log(y))


# log of C(n, k) p^k (1 - p)^(n - k), following JAX: -inf where k is not an integer in [loc, loc + n].
def logpmf(k, n, p, loc=0):
    # Outside the support, constant arguments can give inf - inf before the result is replaced by -inf.
    with np.errstate(invalid="ignore"):
        return _logpmf(k, n, p, loc)


def _logpmf(k, n, p, loc):
    k, n, p, loc = (core.array(value).astype(core.F32) for value in (k, n, p, loc))
    successes = k - loc
    combinations = core._gammaln(n + 1) - (core._gammaln(successes + 1) + core._gammaln(n - successes + 1))
    log_powers = _xlogy(successes, p) + _xlogy(n - successes, 1 - p)
    # The result is exactly 0 where there is only one possible outcome (n = 0, or p is 0 or 1).
    certain = core.logical_or(core.logical_and(successes == 0, n == 0), log_powers == 0)
    result = core.where(certain, 0.0, (combinations + log_powers).astype(core.F32))
    in_support = core.logical_and(core.logical_and(k >= loc, k < loc + n + 1), successes == core.floor(successes))
    return core.where(in_support, result, -core.inf)


def pmf(k, n, p, loc=0):
    return core.exp(logpmf(k, n, p, loc))
