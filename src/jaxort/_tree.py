"""Flatten pytrees (nested tuples, lists, dicts and None) into leaves and structure, and rebuild them.

Used as the stand-in for `jax.tree_util` / `jax.tree`, and for passing arguments and return values of jit, vmap, grad and lax.
Dicts are traversed in sorted key order (same as JAX). A leaf's key path (`tree_flatten_with_path`) is read from the
structure.
"""
from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Hashable, Iterable, Iterator
from typing import Any


class PyTreeDef:
    """Structure of a pytree (the nesting without the leaves). Supports equality and can be used as a dict key."""

    # kind: leaf, none, tuple, namedtuple, list or dict. aux: dict keys or the namedtuple class.
    # children: one PyTreeDef per element.
    __slots__ = ("aux", "children", "kind")

    def __init__(self, kind: str, aux: Any = None, children: Iterable[PyTreeDef] = ()) -> None:
        self.kind, self.aux, self.children = kind, aux, tuple(children)

    @property
    def num_leaves(self) -> int:
        if self.kind == "leaf":
            return 1
        return sum(child.num_leaves for child in self.children)

    # Rebuild the tree from exactly num_leaves leaves.
    def unflatten(self, leaves: Iterable[Any]) -> Any:
        leaf_iter = iter(leaves)
        tree = _build(self, leaf_iter)
        leftover = list(leaf_iter)
        if leftover:
            raise ValueError(f"too many leaves ({len(leftover)} left over)")
        return tree

    # Nested tuple used for equality and hashing.
    def _key(self) -> tuple:
        return (self.kind, self.aux, tuple(child._key() for child in self.children))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, PyTreeDef) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        if self.kind == "leaf":
            return "*"
        if self.kind == "none":
            return "None"
        inner = ", ".join(map(repr, self.children))
        if self.kind == "dict":
            return "{" + ", ".join(f"{key!r}: {child!r}" for key, child in zip(self.aux, self.children)) + "}"
        if self.kind == "list":
            return f"[{inner}]"
        return f"({inner}{',' if len(self.children) == 1 else ''})"


# All leaves share one PyTreeDef instance.
_LEAF = PyTreeDef("leaf")


def _is_namedtuple(value: Any) -> bool:
    return isinstance(value, tuple) and hasattr(type(value), "_fields")


# Depth-first traversal that appends leaves to `leaves` and returns the structure.
# None is a node without leaves, not a leaf (as in JAX).
def _flatten(node: Any, leaves: list[Any], is_leaf: Callable[[Any], bool] | None) -> PyTreeDef:
    if is_leaf is not None and is_leaf(node):
        leaves.append(node)
        return _LEAF
    if node is None:
        return PyTreeDef("none")
    if isinstance(node, tuple):
        kind = "namedtuple" if _is_namedtuple(node) else "tuple"
        aux = type(node) if kind == "namedtuple" else None
        return PyTreeDef(kind, aux, [_flatten(element, leaves, is_leaf) for element in node])
    if isinstance(node, list):
        return PyTreeDef("list", None, [_flatten(element, leaves, is_leaf) for element in node])
    if isinstance(node, dict):
        keys = tuple(sorted(node))
        return PyTreeDef("dict", keys, [_flatten(node[key], leaves, is_leaf) for key in keys])
    leaves.append(node)
    return _LEAF


# Inverse of _flatten: consume leaves in the same depth-first order.
def _build(treedef: PyTreeDef, leaf_iter: Iterator[Any]) -> Any:
    if treedef.kind == "leaf":
        return next(leaf_iter)
    if treedef.kind == "none":
        return None
    children = [_build(child, leaf_iter) for child in treedef.children]
    if treedef.kind == "tuple":
        return tuple(children)
    if treedef.kind == "namedtuple":
        return treedef.aux(*children)
    if treedef.kind == "list":
        return children
    return dict(zip(treedef.aux, children))


# Public functions with the signatures of jax.tree_util.
def tree_flatten(tree: Any, is_leaf: Callable[[Any], bool] | None = None) -> tuple[list[Any], PyTreeDef]:
    leaves: list[Any] = []
    treedef = _flatten(tree, leaves, is_leaf)
    return leaves, treedef


def tree_unflatten(treedef: PyTreeDef, leaves: Iterable[Any]) -> Any:
    return treedef.unflatten(leaves)


def tree_leaves(tree: Any, is_leaf: Callable[[Any], bool] | None = None) -> list[Any]:
    return tree_flatten(tree, is_leaf)[0]


def tree_structure(tree: Any, is_leaf: Callable[[Any], bool] | None = None) -> PyTreeDef:
    return tree_flatten(tree, is_leaf)[1]


# Apply f leaf by leaf; extra trees must have the same structure as the first.
def tree_map(f: Callable[..., Any], tree: Any, *rest: Any, is_leaf: Callable[[Any], bool] | None = None) -> Any:
    leaves, treedef = tree_flatten(tree, is_leaf)
    others = [_flatten_like(treedef, other) for other in rest]
    return treedef.unflatten([f(*args) for args in zip(leaves, *others)])


# Leaves of `tree`, after checking that its structure is `treedef`.
def _flatten_like(treedef: PyTreeDef, tree: Any) -> list[Any]:
    leaves, other_treedef = tree_flatten(tree)
    if other_treedef != treedef:
        raise ValueError(f"pytree structures differ: {treedef} and {other_treedef}")
    return leaves


def tree_all(tree: Any) -> bool:
    return all(tree_leaves(tree))


def tree_reduce(f: Callable[[Any, Any], Any], tree: Any, *initializer: Any) -> Any:
    return functools.reduce(f, tree_leaves(tree), *initializer)


# ---------------------------------------------------------------- key paths
# A leaf's path is the tuple of keys that lead to it from the root, one per container, as in jax.tree_util: the index
# in a tuple or list, the key in a dict, the field name in a namedtuple. `str` of a path's keys, joined, is how JAX
# writes it (`keystr`): ['params'][0].mu


@dataclasses.dataclass(frozen=True)
class SequenceKey:
    """The index of an element of a tuple or list."""

    idx: int

    def __str__(self) -> str:
        return f"[{self.idx!r}]"


@dataclasses.dataclass(frozen=True)
class DictKey:
    """The key of a value in a dict."""

    key: Hashable

    def __str__(self) -> str:
        return f"[{self.key!r}]"


@dataclasses.dataclass(frozen=True)
class GetAttrKey:
    """The name of a field of a namedtuple."""

    name: str

    def __str__(self) -> str:
        return f".{self.name}"


@dataclasses.dataclass(frozen=True)
class FlattenedIndexKey:
    """The index of a child among the children of a node that gives no keys (JAX's registered nodes without keys)."""

    key: int

    def __str__(self) -> str:
        return f"[<flat index {self.key}>]"


type KeyEntry = SequenceKey | DictKey | GetAttrKey | FlattenedIndexKey | Any
type KeyPath = tuple[KeyEntry, ...]


def _child_keys(treedef: PyTreeDef) -> list[KeyEntry]:
    if treedef.kind == "dict":
        return [DictKey(key) for key in treedef.aux]
    if treedef.kind == "namedtuple":
        return [GetAttrKey(name) for name in treedef.aux._fields]
    return [SequenceKey(index) for index in range(len(treedef.children))]


# The structure says which keys lead to each leaf, so the paths are read from it after flattening, and flattening
# (which every call of a jitted function does) stays as it is.
def _paths(treedef: PyTreeDef, prefix: KeyPath, paths: list[KeyPath]) -> None:
    if treedef.kind == "leaf":
        paths.append(prefix)
        return
    for key, child in zip(_child_keys(treedef), treedef.children):
        _paths(child, (*prefix, key), paths)


def tree_flatten_with_path(tree: Any, is_leaf: Callable[[Any], bool] | None = None,
                           ) -> tuple[list[tuple[KeyPath, Any]], PyTreeDef]:
    leaves, treedef = tree_flatten(tree, is_leaf)
    paths: list[KeyPath] = []
    _paths(treedef, (), paths)
    return list(zip(paths, leaves)), treedef


def tree_leaves_with_path(tree: Any, is_leaf: Callable[[Any], bool] | None = None) -> list[tuple[KeyPath, Any]]:
    return tree_flatten_with_path(tree, is_leaf)[0]


# Apply f(path, leaf, *leaves of the other trees) leaf by leaf; extra trees must have the same structure as the first.
def tree_map_with_path(f: Callable[..., Any], tree: Any, *rest: Any,
                       is_leaf: Callable[[Any], bool] | None = None) -> Any:
    paths_and_leaves, treedef = tree_flatten_with_path(tree, is_leaf)
    others = [_flatten_like(treedef, other) for other in rest]
    return treedef.unflatten([f(path, leaf, *args) for (path, leaf), *args in zip(paths_and_leaves, *others)])


def keystr(keys: KeyPath, *, simple: bool = False, separator: str = "") -> str:
    """A path as text: ['a'][0].b, or with simple=True only the keys (a, 0, b), joined by `separator`."""
    if not simple:
        return separator.join(map(str, keys))
    return separator.join(str(_simple_key(key)) for key in keys)


def _simple_key(key: KeyEntry) -> Any:
    if isinstance(key, SequenceKey):
        return key.idx
    if isinstance(key, (DictKey, FlattenedIndexKey)):
        return key.key
    if isinstance(key, GetAttrKey):
        return key.name
    return key
