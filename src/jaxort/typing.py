"""Stand-in for `jax.typing`: the same public names, bound to jaxort's own aliases."""
from ._trace._types import ArrayLike, DTypeLike

__all__ = ["ArrayLike", "DTypeLike"]
