"""Stand-in for `jax.scipy.stats.t` (Student's t). Works on traced values and is differentiable."""
from ... import _trace as core
from ._common import inexact


def logpdf(x, df, loc=0, scale=1):
    """-(betaln(df / 2, 1 / 2) + log(df) / 2 + log(scale)) - (df + 1) / 2 * log1p(z^2 / df), z = (x - loc) / scale."""
    x, df, loc, scale = inexact(x, df, loc, scale)
    scaled_x = (x - loc) / scale
    df_over_two = df / 2
    normalize_term = core._betaln(df_over_two, 0.5) + (core.log(df) / 2 + core.log(scale))
    quadratic = scaled_x * scaled_x / df
    return -(normalize_term + (df_over_two + 0.5) * core.log1p(quadratic))


def pdf(x, df, loc=0, scale=1):
    return core.exp(logpdf(x, df, loc, scale))
