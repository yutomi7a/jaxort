"""Check that jaxort.typing has the public names of jax.typing, bound to jaxort's own aliases."""
import jax.typing

import jaxort.typing
from jaxort._trace import _types


def public_names(module: object) -> set[str]:
    return {name for name in dir(module) if not name.startswith("_")}


def test_names_match_jax():
    assert public_names(jaxort.typing) == public_names(jax.typing)


def test_aliases_are_jaxorts():
    assert jaxort.typing.ArrayLike is _types.ArrayLike
    assert jaxort.typing.DTypeLike is _types.DTypeLike
