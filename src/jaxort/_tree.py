"""Flatten pytrees (nested tuples, lists, dicts and None) into leaves and structure, and rebuild them.

Used as the stand-in for `jax.tree_util` / `jax.tree`, and for passing arguments and return values of jit, vmap, grad and lax.
Dicts are traversed in sorted key order (same as JAX).
"""
from typing import Any


class PyTreeDef:
    """Structure of a pytree (the nesting without the leaves). Supports equality and can be used as a dict key."""

    __slots__ = ("aux", "children", "kind")

    def __init__(self, kind, aux: Any = None, children=()):
        self.kind, self.aux, self.children = kind, aux, tuple(children)

    @property
    def num_leaves(self):
        if self.kind == "leaf":
            return 1
        return sum(c.num_leaves for c in self.children)

    def unflatten(self, leaves):
        it = iter(leaves)
        out = _build(self, it)
        rest = list(it)
        if rest:
            raise ValueError(f"too many leaves ({len(rest)} left over)")
        return out

    def _key(self):
        return (self.kind, self.aux, tuple(c._key() for c in self.children))

    def __eq__(self, other):
        return isinstance(other, PyTreeDef) and self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    def __repr__(self):
        if self.kind == "leaf":
            return "*"
        if self.kind == "none":
            return "None"
        inner = ", ".join(map(repr, self.children))
        if self.kind == "dict":
            return "{" + ", ".join(f"{k!r}: {c!r}" for k, c in zip(self.aux, self.children)) + "}"
        if self.kind == "list":
            return f"[{inner}]"
        return f"({inner}{',' if len(self.children) == 1 else ''})"


_LEAF = PyTreeDef("leaf")


def _is_namedtuple(x):
    return isinstance(x, tuple) and hasattr(type(x), "_fields")


def _flatten(x, leaves, is_leaf):
    if is_leaf is not None and is_leaf(x):
        leaves.append(x)
        return _LEAF
    if x is None:
        return PyTreeDef("none")
    if isinstance(x, tuple):
        kind = "namedtuple" if _is_namedtuple(x) else "tuple"
        aux = type(x) if kind == "namedtuple" else None
        return PyTreeDef(kind, aux, [_flatten(e, leaves, is_leaf) for e in x])
    if isinstance(x, list):
        return PyTreeDef("list", None, [_flatten(e, leaves, is_leaf) for e in x])
    if isinstance(x, dict):
        keys = tuple(sorted(x))
        return PyTreeDef("dict", keys, [_flatten(x[k], leaves, is_leaf) for k in keys])
    leaves.append(x)
    return _LEAF


def _build(td, it):
    if td.kind == "leaf":
        return next(it)
    if td.kind == "none":
        return None
    kids = [_build(c, it) for c in td.children]
    if td.kind == "tuple":
        return tuple(kids)
    if td.kind == "namedtuple":
        return td.aux(*kids)
    if td.kind == "list":
        return kids
    return dict(zip(td.aux, kids))


def tree_flatten(tree, is_leaf=None):
    leaves = []
    td = _flatten(tree, leaves, is_leaf)
    return leaves, td


def tree_unflatten(treedef, leaves):
    return treedef.unflatten(leaves)


def tree_leaves(tree, is_leaf=None):
    return tree_flatten(tree, is_leaf)[0]


def tree_structure(tree, is_leaf=None):
    return tree_flatten(tree, is_leaf)[1]


def tree_map(f, tree, *rest, is_leaf=None):
    leaves, td = tree_flatten(tree, is_leaf)
    others = [_flatten_like(td, r) for r in rest]
    return td.unflatten([f(*xs) for xs in zip(leaves, *others)])


def _flatten_like(td, tree):
    leaves, td2 = tree_flatten(tree)
    if td2 != td:
        raise ValueError(f"pytree structures differ: {td} and {td2}")
    return leaves


def tree_all(tree):
    return all(tree_leaves(tree))


def tree_reduce(f, tree, *initializer):
    import functools

    return functools.reduce(f, tree_leaves(tree), *initializer)
