"""Helpers shared by the distributions."""
import numpy as np

from ... import _trace as core


def inexact(*values):
    """Each value as float32 (constants stay constants), as JAX's promote_args_inexact."""
    return [core.array(value).astype(core.F32) for value in values]


def log1mexp(x):
    """log(1 - exp(-x)) for x > 0, accurate at both ends (Maechler 2012, as JAX's log1mexp)."""
    return core.where(x < np.float32(np.log(2.0)), core.log(-core.expm1(-x)), core.log1p(-core.exp(-x)))
