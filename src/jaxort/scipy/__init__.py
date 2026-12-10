"""Stand-in for `jax.scipy`."""
# Imported eagerly so that `jax.scipy.special` and `jax.scipy.stats` work as attributes.
from . import special, stats  # noqa: F401
