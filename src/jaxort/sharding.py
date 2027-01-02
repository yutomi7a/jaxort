"""Stand-in for `jax.sharding`, for one device.

jaxort runs on one device and has no meshes: these classes are what `jax.typeof(x).sharding` is there (a mesh without
axes, nothing split), and what code written for JAX names in its annotations and isinstance checks. optax's annotations
name `jax.sharding.Sharding`, which Python 3.12 (Pyodide's) evaluates when it imports the module.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from typing import Any

__all__ = ["AbstractMesh", "NamedSharding", "PartitionSpec", "Sharding"]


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


class PartitionSpec:
    """How each axis of a value is split over the mesh (`PartitionSpec(None, None)`): None for every axis here."""

    def __init__(self, *partitions: Any) -> None:
        self._partitions = partitions

    def __iter__(self) -> Iterator[Any]:
        return iter(self._partitions)

    def __len__(self) -> int:
        return len(self._partitions)

    def __getitem__(self, index: Any) -> Any:
        return self._partitions[index]

    def __eq__(self, other: object) -> bool:  # as in JAX, not equal to a tuple
        return isinstance(other, PartitionSpec) and self._partitions == other._partitions

    def __hash__(self) -> int:
        return hash(self._partitions)

    def __repr__(self) -> str:
        return f"P({', '.join(map(repr, self))}{',' if len(self) == 1 else ''})"


class Sharding:
    """How the elements of a value are laid out over devices."""


@dataclasses.dataclass(frozen=True)
class NamedSharding(Sharding):
    """A layout over a mesh: here the mesh without axes, so on the one device, unsplit."""

    mesh: AbstractMesh
    spec: PartitionSpec

    def __repr__(self) -> str:
        return f"NamedSharding(mesh={self.mesh!r}, spec={self.spec!r})"
