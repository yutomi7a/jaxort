"""Stand-in for `jax.scipy.stats.dirichlet`. Works on traced values and is differentiable."""
from __future__ import annotations

import numpy as np

from ... import _trace as core
from ..._trace import Array, ArrayLike
from ._common import inexact


def logpdf(x: ArrayLike, alpha: ArrayLike) -> Array:
    """sum((alpha - 1) log x) - log B(alpha), along the first axis of x; -inf off the simplex.

    x may leave out its last component (then 1 - sum of the others), as in JAX.
    """
    x, alpha = inexact(x, alpha)
    if alpha.ndim != 1:
        raise ValueError(f"`alpha` must be one-dimensional; got alpha.shape={alpha.shape}")
    if x.shape[0] not in (alpha.shape[0], alpha.shape[0] - 1):
        raise ValueError("`x` must have either the same number of entries as `alpha` or one entry fewer; "
                         f"got x.shape={x.shape}, alpha.shape={alpha.shape}")
    if x.shape[0] != alpha.shape[0]:
        x = core.concatenate([x, 1 - core.sum(x, axis=0, keepdims=True)], axis=0)
    normalize_term = core.sum(core._gammaln(alpha)) - core._gammaln(core.sum(alpha))
    if x.ndim > 1:
        alpha = core.reshape(alpha, alpha.shape + (1,) * (x.ndim - 1))
    log_probs = core.sum(core._xlogy(alpha - 1, x), axis=0) - normalize_term
    on_simplex = core.all(x > 0, axis=0) & (core.abs(core.sum(x, axis=0) - 1) < 1e-6)
    return core.where(on_simplex, log_probs, -np.inf)


def pdf(x: ArrayLike, alpha: ArrayLike) -> Array:
    return core.exp(logpdf(x, alpha))
