"""Flatten pytrees (nested tuples, lists, dicts and None) into leaves and structure, and rebuild them.

Used as the stand-in for `jax.tree_util` / `jax.tree`, and for passing arguments and return values of jit, vmap, grad and lax.
Dicts are traversed in sorted key order (same as JAX).
"""
from typing import Any


class PyTreeDef:
    """Structure of a pytree (the nesting without the leaves). Supports equality and can be used as a dict key."""

    # kind: leaf, none, tuple, namedtuple, list or dict. aux: dict keys or the namedtuple class.
    # children: one PyTreeDef per element.
    __slots__ = ("aux", "children", "kind")

    def __init__(self, kind, aux: Any = None, children=()):
        self.kind, self.aux, self.children = kind, aux, tuple(children)

    @property
    def num_leaves(self):
        if self.kind == "leaf":
            return 1
        return sum(child.num_leaves for child in self.children)

    # Rebuild the tree from exactly num_leaves leaves.
    def unflatten(self, leaves):
        leaf_iter = iter(leaves)
        tree = _build(self, leaf_iter)
        leftover = list(leaf_iter)
        if leftover:
            raise ValueError(f"too many leaves ({len(leftover)} left over)")
        return tree

    # Nested tuple used for equality and hashing.
    def _key(self):
        return (self.kind, self.aux, tuple(child._key() for child in self.children))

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
            return "{" + ", ".join(f"{key!r}: {child!r}" for key, child in zip(self.aux, self.children)) + "}"
        if self.kind == "list":
            return f"[{inner}]"
        return f"({inner}{',' if len(self.children) == 1 else ''})"


# All leaves share one PyTreeDef instance.
_LEAF = PyTreeDef("leaf")


def _is_namedtuple(value):
    return isinstance(value, tuple) and hasattr(type(value), "_fields")


# Depth-first traversal that appends leaves to `leaves` and returns the structure.
# None is a node without leaves, not a leaf (as in JAX).
def _flatten(node, leaves, is_leaf):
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
def _build(treedef, leaf_iter):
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
def tree_flatten(tree, is_leaf=None):
    leaves = []
    treedef = _flatten(tree, leaves, is_leaf)
    return leaves, treedef


def tree_unflatten(treedef, leaves):
    return treedef.unflatten(leaves)


def tree_leaves(tree, is_leaf=None):
    return tree_flatten(tree, is_leaf)[0]


def tree_structure(tree, is_leaf=None):
    return tree_flatten(tree, is_leaf)[1]


# Apply f leaf by leaf; extra trees must have the same structure as the first.
def tree_map(f, tree, *rest, is_leaf=None):
    leaves, treedef = tree_flatten(tree, is_leaf)
    others = [_flatten_like(treedef, other) for other in rest]
    return treedef.unflatten([f(*args) for args in zip(leaves, *others)])


# Leaves of `tree`, after checking that its structure is `treedef`.
def _flatten_like(treedef, tree):
    leaves, other_treedef = tree_flatten(tree)
    if other_treedef != treedef:
        raise ValueError(f"pytree structures differ: {treedef} and {other_treedef}")
    return leaves


def tree_all(tree):
    return all(tree_leaves(tree))


def tree_reduce(f, tree, *initializer):
    import functools

    return functools.reduce(f, tree_leaves(tree), *initializer)
