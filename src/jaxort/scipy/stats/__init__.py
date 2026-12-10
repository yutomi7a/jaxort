"""Stand-in for `jax.scipy.stats` (currently only the normal distribution `norm`)."""
# Makes `jax.scipy.stats.norm` available as an attribute.
from . import norm  # noqa: F401
