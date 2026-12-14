"""Stand-in for `jax.scipy.stats`: the distributions below work on traced values and are differentiable."""
# Makes `jax.scipy.stats.<distribution>` available as attributes.
from . import bernoulli, beta, binom, dirichlet, expon, gamma, multivariate_normal, norm, poisson, t, uniform  # noqa: F401
