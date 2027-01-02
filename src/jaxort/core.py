"""Stand-in for `jax.core`: `Tracer`, for `isinstance` checks.

A traced value (inside `jit`, `grad`, `vmap` or a loop) is a `Tracer`, as in JAX; a concrete value is not. One
difference: jaxort computes a value that depends on no argument right away, so inside `jit`, `jnp.ones(3)` is a
constant, not a `Tracer` (in JAX it is one).
"""
from ._trace import Traced as Tracer

__all__ = ["Tracer"]
