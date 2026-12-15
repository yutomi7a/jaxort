"""Stand-in for `jax.scipy`."""
# Imported eagerly so that `jax.scipy.linalg`, `jax.scipy.special` and `jax.scipy.stats` work as attributes.
from . import linalg, special, stats  # noqa: F401
