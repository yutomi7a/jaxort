"""Flatten pytrees (tuples, lists, dicts, None, registered classes) into leaves and structure, and rebuild them.

Used as the stand-in for `jax.tree_util` / `jax.tree`, and for passing arguments and return values of jit, vmap, grad and lax.
Dicts are traversed in sorted key order (same as JAX). Classes registered with `register_pytree_node` and the like are
nodes whose children their own functions give; an instance of a subclass of one is a leaf, as in JAX. Flattening can
also give each leaf's key path (`tree_flatten_with_path`).
"""
from __future__ import annotations

import dataclasses
import functools
import operator
from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence
from typing import Any


class PyTreeDef:
    """Structure of a pytree (the nesting without the leaves). Supports equality and can be used as a dict key."""

    # kind: leaf, none, tuple, namedtuple, list, dict or custom. aux: dict keys, the namedtuple class, or for a
    # registered class (custom) the class and its aux data. children: one PyTreeDef per element.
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

    # Nested tuple used for equality.
    def _key(self) -> tuple:
        return (self.kind, self.aux, tuple(child._key() for child in self.children))

    # The same without the aux data of registered classes, which need not be hashable (JAX hashes such a structure
    # too): structures that are equal have the same hash.
    def _hash_key(self) -> tuple:
        aux = self.aux[0] if self.kind == "custom" else self.aux
        return (self.kind, aux, tuple(child._hash_key() for child in self.children))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, PyTreeDef) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._hash_key())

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
        if self.kind == "custom":
            return f"CustomNode({self.aux[0].__name__}[{self.aux[1]}], [{inner}])"
        return f"({inner}{',' if len(self.children) == 1 else ''})"


# All leaves share one PyTreeDef instance.
_LEAF = PyTreeDef("leaf")


def _is_namedtuple(value: Any) -> bool:
    return isinstance(value, tuple) and hasattr(type(value), "_fields")


# Depth-first traversal that appends leaves to `leaves` and returns the structure. Every call of a jitted function
# flattens its arguments this way; `_flatten_with_paths` does the same and makes the key paths too.
# None is a node without leaves, not a leaf (as in JAX).
def _flatten(node: Any, leaves: list[Any], is_leaf: Callable[[Any], bool] | None) -> PyTreeDef:
    if is_leaf is not None and is_leaf(node):
        leaves.append(node)
        return _LEAF
    if node is None:
        return PyTreeDef("none")
    if _REGISTRY and type(node) in _REGISTRY:
        nodetype = type(node)
        children, aux_data = _REGISTRY[nodetype].flatten(node)
        return PyTreeDef("custom", (nodetype, aux_data), [_flatten(child, leaves, is_leaf) for child in children])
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


# _flatten that also appends each leaf's key path to `paths`: `path` and the key of each container below it.
def _flatten_with_paths(node: Any, leaves: list[Any], is_leaf: Callable[[Any], bool] | None, paths: list[KeyPath],
                        path: KeyPath) -> PyTreeDef:
    if is_leaf is not None and is_leaf(node):
        leaves.append(node)
        paths.append(path)
        return _LEAF
    if node is None:
        return PyTreeDef("none")
    keys: Sequence[KeyEntry]
    registration = _REGISTRY.get(type(node))
    if registration is not None:
        if registration.flatten_with_keys is not None:
            keyed, aux_data = registration.flatten_with_keys(node)
            keyed = list(keyed)
            keys, children = [key for key, _ in keyed], [child for _, child in keyed]
        else:  # registered without keys: the index of each child
            children, aux_data = registration.flatten(node)
            children = list(children)
            keys = [FlattenedIndexKey(index) for index in range(len(children))]
        kind, aux = "custom", (type(node), aux_data)
    elif isinstance(node, tuple):
        kind = "namedtuple" if _is_namedtuple(node) else "tuple"
        aux, children = type(node) if kind == "namedtuple" else None, node
        keys = [GetAttrKey(name) for name in aux._fields] if aux is not None else [
            SequenceKey(index) for index in range(len(node))]
    elif isinstance(node, list):
        kind, aux, children = "list", None, node
        keys = [SequenceKey(index) for index in range(len(node))]
    elif isinstance(node, dict):
        aux = tuple(sorted(node))
        kind, children, keys = "dict", [node[key] for key in aux], [DictKey(key) for key in aux]
    else:
        leaves.append(node)
        paths.append(path)
        return _LEAF
    return PyTreeDef(kind, aux, [_flatten_with_paths(child, leaves, is_leaf, paths, (*path, key))
                                 for key, child in zip(keys, children)])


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
    if treedef.kind == "custom":
        nodetype, aux_data = treedef.aux
        return _REGISTRY[nodetype].unflatten(aux_data, tuple(children))  # a tuple, as JAX gives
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


# Stands for "no initializer", which None cannot: None is an initializer like any other.
_NO_INITIALIZER: Any = object()


def tree_reduce(function: Callable[[Any, Any], Any], tree: Any, initializer: Any = _NO_INITIALIZER,
                is_leaf: Callable[[Any], bool] | None = None) -> Any:
    """functools.reduce over the leaves; without an initializer, an empty tree raises TypeError, as in JAX."""
    leaves = tree_leaves(tree, is_leaf)
    if initializer is _NO_INITIALIZER:
        return functools.reduce(function, leaves)
    return functools.reduce(function, leaves, initializer)


# ---------------------------------------------------------------- key paths
# A leaf's path is the tuple of keys that lead to it from the root, one per container, as in jax.tree_util: the index
# in a tuple or list, the key in a dict, the field name in a namedtuple, and for a registered class the keys that its
# flatten_with_keys function gives (or the index of the child, FlattenedIndexKey). `str` of a path's keys, joined, is how JAX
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


def tree_flatten_with_path(tree: Any, is_leaf: Callable[[Any], bool] | None = None,
                           ) -> tuple[list[tuple[KeyPath, Any]], PyTreeDef]:
    leaves: list[Any] = []
    paths: list[KeyPath] = []
    treedef = _flatten_with_paths(tree, leaves, is_leaf, paths, ())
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


# ---------------------------------------------------------------- registered classes


@dataclasses.dataclass(frozen=True)
class _Registration:
    flatten: Callable[[Any], tuple[Iterable[Any], Any]]  # node -> (children, aux data)
    unflatten: Callable[[Any, tuple[Any, ...]], Any]  # (aux data, children) -> node
    flatten_with_keys: Callable[[Any], tuple[Iterable[tuple[KeyEntry, Any]], Any]] | None  # -> ((key, child)..., aux)


# By the exact type, as in JAX: a subclass of a registered class is a leaf unless it is registered itself.
_REGISTRY: dict[type, _Registration] = {}


def _register(nodetype: type, registration: _Registration) -> None:
    if nodetype in _REGISTRY or nodetype in (tuple, list, dict, type(None)):
        raise ValueError(f"Duplicate custom PyTreeDef type registration for {nodetype}.")
    _REGISTRY[nodetype] = registration


def register_pytree_node(nodetype: type, flatten_func: Callable[[Any], tuple[Iterable[Any], Any]],
                         unflatten_func: Callable[[Any, tuple[Any, ...]], Any],
                         flatten_with_keys_func: Callable[[Any], tuple[Iterable[tuple[KeyEntry, Any]], Any]]
                         | None = None) -> None:
    """Make instances of `nodetype` pytree nodes: `flatten_func(node)` gives (children, aux data), and
    `unflatten_func(aux data, children)` builds the node again. Without `flatten_with_keys_func`, the key of a child
    is its index (`FlattenedIndexKey`)."""
    _register(nodetype, _Registration(flatten_func, unflatten_func, flatten_with_keys_func))


def register_pytree_with_keys(nodetype: type, flatten_with_keys: Callable[[Any], tuple[Iterable[tuple[KeyEntry, Any]], Any]],
                              unflatten_func: Callable[[Any, tuple[Any, ...]], Any],
                              flatten_func: Callable[[Any], tuple[Iterable[Any], Any]] | None = None) -> None:
    """Like `register_pytree_node`, with `flatten_with_keys(node)` giving ((key, child), ...) and the aux data.
    `flatten_func`, if given, flattens where no keys are needed."""
    def without_keys(node: Any) -> tuple[list[Any], Any]:
        keyed, aux_data = flatten_with_keys(node)
        return [child for _, child in keyed], aux_data

    _register(nodetype, _Registration(flatten_func or without_keys, unflatten_func, flatten_with_keys))


def register_pytree_node_class[T: type[Any]](cls: T) -> T:
    """Class decorator: `cls().tree_flatten()` gives (children, aux data), `cls.tree_unflatten(aux data, children)`
    builds an instance."""
    register_pytree_node(cls, operator.methodcaller("tree_flatten"), cls.tree_unflatten)
    return cls


def register_pytree_with_keys_class[T: type[Any]](cls: T) -> T:
    """Class decorator: like `register_pytree_node_class`, with `tree_flatten_with_keys` giving the keys of the
    children (and `tree_flatten`, if the class has one, used where no keys are needed)."""
    flatten = operator.methodcaller("tree_flatten") if hasattr(cls, "tree_flatten") else None
    register_pytree_with_keys(cls, operator.methodcaller("tree_flatten_with_keys"), cls.tree_unflatten, flatten)
    return cls
