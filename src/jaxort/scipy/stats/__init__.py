"""Stand-in for `jax.scipy.stats` (currently the normal `norm` and binomial `binom` distributions)."""
# Makes `jax.scipy.stats.norm` and `jax.scipy.stats.binom` available as attributes.
from . import binom, norm  # noqa: F401
