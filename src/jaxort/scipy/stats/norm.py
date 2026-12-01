"""Stand-in for `jax.scipy.stats.norm`. Works on traced values and is differentiable."""
import numpy as np

from ... import _trace as _t

_LOG_SQRT_2PI = np.float32(0.5 * np.log(2 * np.pi))


def logpdf(x, loc=0.0, scale=1.0):
    z = (x - loc) / scale
    return -0.5 * z * z - _t.log(_t.array(scale, dtype=np.float32) if not isinstance(scale, _t.T) else scale) - _LOG_SQRT_2PI


def pdf(x, loc=0.0, scale=1.0):
    return _t.exp(logpdf(x, loc, scale))


def cdf(x, loc=0.0, scale=1.0):
    return 0.5 * (1.0 + _t._erf((x - loc) / (scale * np.float32(np.sqrt(2)))))


def logcdf(x, loc=0.0, scale=1.0):
    return _t.log(cdf(x, loc, scale))
