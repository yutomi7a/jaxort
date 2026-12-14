"""Stand-in for `jax.scipy.stats.t` (Student's t). Works on traced values and is differentiable."""
from __future__ import annotations

from ... import _trace as core
from ..._trace import Array, ArrayLike
from ._common import inexact


def logpdf(x: ArrayLike, df: ArrayLike, loc: ArrayLike = 0, scale: ArrayLike = 1) -> Array:
    """-(betaln(df / 2, 1 / 2) + log(df) / 2 + log(scale)) - (df + 1) / 2 * log1p(z^2 / df), z = (x - loc) / scale."""
    x, df, loc, scale = inexact(x, df, loc, scale)
    scaled_x = (x - loc) / scale
    df_over_two = df / 2
    normalize_term = core._betaln(df_over_two, 0.5) + (core.log(df) / 2 + core.log(scale))
    quadratic = scaled_x * scaled_x / df
    return -(normalize_term + (df_over_two + 0.5) * core.log1p(quadratic))


def pdf(x: ArrayLike, df: ArrayLike, loc: ArrayLike = 0, scale: ArrayLike = 1) -> Array:
    return core.exp(logpdf(x, df, loc, scale))
