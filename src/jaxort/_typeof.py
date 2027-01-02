"""`jax.typeof`: the abstract type of a value, a `ShapedArray`, as JAX gives it on one device.

jaxort runs on one device and has no meshes, so the sharding of every value is JAX's for that case: no mesh axes, so
`mesh.are_all_axes_explicit` is False (optax reads it to choose between code for one device and for explicit sharding),
and a spec of one None per axis. Only what JAX shows of these is here; there is no `jax.sharding` module.
"""
from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from ._trace import Traced
from ._trace._primitives import _dtype_of, _is_weak


@dataclasses.dataclass(frozen=True)
class AbstractMesh:
    """A mesh without axes: the one device that jaxort runs on."""

    axis_names: tuple[str, ...] = ()
    axis_types: tuple[Any, ...] = ()

    @property
    def shape(self) -> dict[str, int]:
        return {}

    @property
    def empty(self) -> bool:
        return True

    @property
    def are_all_axes_explicit(self) -> bool:
        return False  # as JAX gives it for a mesh without axes

    def __repr__(self) -> str:
        return "AbstractMesh((), axis_types=())"


class PartitionSpec(tuple):
    """How each axis of a value is split over the mesh: None for every axis here."""

    def __repr__(self) -> str:
        return f"P({', '.join(map(repr, self))}{',' if len(self) == 1 else ''})"


@dataclasses.dataclass(frozen=True)
class NamedSharding:
    """How a value is laid out: on the one device, unsplit."""

    mesh: AbstractMesh
    spec: PartitionSpec

    def __repr__(self) -> str:
        return f"NamedSharding(mesh={self.mesh!r}, spec={self.spec!r})"


@dataclasses.dataclass(frozen=True)
class ShapedArray:
    """The shape and dtype of a value, and whether its dtype is weak (a Python int or float)."""

    shape: tuple[int, ...]
    dtype: np.dtype
    weak_type: bool = False

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def sharding(self) -> NamedSharding:
        return NamedSharding(AbstractMesh(), PartitionSpec((None,) * self.ndim))

    def str_short(self) -> str:
        return f"{self.dtype.name}[{','.join(map(str, self.shape))}]"

    def __str__(self) -> str:
        return ("~" if self.weak_type else "") + self.str_short()

    def __repr__(self) -> str:
        return f"ShapedArray({self.str_short()}{', weak_type=True' if self.weak_type else ''})"


def typeof(x: Any) -> ShapedArray:
    """The abstract type of `x`: its shape (without jaxort's batch axis), its dtype, and whether that is weak."""
    if isinstance(x, Traced):
        return ShapedArray(tuple(x.shape), x.dtype)
    if not isinstance(x, (np.ndarray, np.generic, bool, int, float)):
        raise TypeError(f"Argument '{x}' of type {type(x)} is not a valid JAX type")
    return ShapedArray(tuple(np.shape(x)), _dtype_of(x), _is_weak(x) and not isinstance(x, bool))
