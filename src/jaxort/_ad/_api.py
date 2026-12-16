"""`jax.grad` and friends: value_and_grad, grad, jacrev (jacobian, jacfwd) and hessian."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

from .. import _trace as core
from .._trace import Array, ArrayLike, ConstArray, Traced
from .._tree import PyTreeDef, tree_flatten
from ._backward import _backward
from ._values import _current_graph


# argnums may be an int or a sequence of ints.
def _argnums(argnums: int | Sequence[int]) -> tuple[int, ...]:
    return (argnums,) if isinstance(argnums, int) else tuple(argnums)


def _prepare_leaves(args: Sequence[Any], argnums: Sequence[int]) -> tuple[list[Any], list[list[Traced]], list[PyTreeDef]]:
    """Turn each leaf of the differentiated arguments into a traced value with a fresh name (the gradient is taken w.r.t. that name)."""
    batch_ref = _current_graph().batch_ref
    new_args, wrt, treedefs = list(args), [], []
    for index in argnums:
        leaves, treedef = tree_flatten(args[index])
        traced_leaves = []
        for leaf in leaves:
            dtype = leaf.dtype if isinstance(leaf, Traced) else np.asarray(leaf).dtype
            if np.dtype(dtype).kind != "f":
                raise TypeError(f"grad can only differentiate floating-point arguments (got {np.dtype(dtype)})")
            if not isinstance(leaf, Traced):
                if batch_ref is None:
                    raise ValueError("grad: no traced value to differentiate")
                leaf = core._batch_const(core._as_constant(np.asarray(leaf, np.float32)), batch_ref)
            traced_leaves.append(Traced(_current_graph().op("Identity", [leaf.name]), leaf.shape, leaf.dtype))
        new_args[index] = treedef.unflatten(traced_leaves)
        wrt.append(traced_leaves)
        treedefs.append(treedef)
    return new_args, wrt, treedefs


def _zeros(like: Traced) -> ConstArray:
    return core._as_constant(np.zeros(like.shape, np.float32))


def _per_argument(leaf_values: Iterable[Any], wrt: Sequence[Sequence[Traced]], treedefs: Sequence[PyTreeDef],
                  argnums: int | Sequence[int]) -> Any:
    """Arrange one value per differentiated leaf like the arguments: one pytree per argument, as a tuple unless argnums is an int."""
    values = iter(leaf_values)
    trees = [treedef.unflatten([next(values) for _ in arg_leaves]) for arg_leaves, treedef in zip(wrt, treedefs)]
    return trees[0] if isinstance(argnums, int) else tuple(trees)


def _eager(func: Callable[..., Any], argnums: Sequence[int]) -> Callable[..., Any]:
    """Called outside jit: record with the arguments as ONNX inputs and compute (the recording is reused per function).

    As in JAX's grad, non-differentiated arguments that are Python numbers (int / float / bool) are passed as concrete values
    (so they can drive recursion depth or a Python `if`). The function is re-recorded for each such value.
    """
    jitted = {}

    def call(*args: Any, **kwargs: Any) -> Any:
        if kwargs:
            return core.jit(lambda *inner_args: func(*inner_args, **kwargs))(*args)
        static = tuple(index for index, arg in enumerate(args)
                       if index not in argnums and isinstance(arg, (bool, int, float)))
        if static not in jitted:
            jitted[static] = core.jit(func, static_argnums=static)
        return jitted[static](*args)
    return call


def _traced_or_eager(traced: Callable[..., Any], argnums: Sequence[int], name: str) -> Callable[..., Any]:
    """Call `traced` directly inside a trace; outside one, compile it through jit (see _eager)."""
    eager = _eager(traced, argnums)

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        return eager(*args, **kwargs) if core._graph.current is None else traced(*args, **kwargs)
    wrapped.__name__ = name
    return wrapped


# holomorphic, allow_int and reduce_axes exist only for signature compatibility.
def value_and_grad(fun: Callable[..., Any], argnums: int | Sequence[int] = 0, has_aux: bool = False, holomorphic: bool = False,
                   allow_int: bool = False, reduce_axes: Sequence[int] = ()) -> Callable[..., Any]:
    """Make a function returning (value of fun, gradient of fun). fun must return a floating-point scalar."""
    diff_argnums = _argnums(argnums)

    # The version used inside a trace: record fun, then append its backward pass.
    def traced(*args: Any, **kwargs: Any) -> Any:
        new_args, wrt, treedefs = _prepare_leaves(args, diff_argnums)
        start = len(_current_graph().nodes)
        result = fun(*new_args, **kwargs)
        value, aux = result if has_aux else (result, None)
        if core.shape(value) != ():
            raise TypeError(f"the function passed to grad must return a scalar (got shape {core.shape(value)})")
        if isinstance(value, Traced) and value.dtype.kind != "f":
            raise TypeError("the function passed to grad must return a floating-point value")
        wrt_leaves = [leaf for arg_leaves in wrt for leaf in arg_leaves]
        leaf_grads = _backward(start, value, [leaf.name for leaf in wrt_leaves])
        # A leaf the value does not depend on gets a zero gradient.
        gradient = _per_argument([_zeros(leaf) if leaf_grad is None else leaf_grad for leaf, leaf_grad in zip(wrt_leaves, leaf_grads)],
                                 wrt, treedefs, argnums)
        return ((value, aux), gradient) if has_aux else (value, gradient)

    return _traced_or_eager(traced, diff_argnums, getattr(fun, "__name__", "value_and_grad"))


def grad(fun: Callable[..., Any], argnums: int | Sequence[int] = 0, has_aux: bool = False, holomorphic: bool = False,
         allow_int: bool = False, reduce_axes: Sequence[int] = ()) -> Callable[..., Any]:
    """Make a function returning the gradient of fun (reverse-mode automatic differentiation)."""
    value_and_grad_fun = value_and_grad(fun, argnums, has_aux)

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if has_aux:
            (_, aux), gradient = value_and_grad_fun(*args, **kwargs)
            return gradient, aux
        return value_and_grad_fun(*args, **kwargs)[1]
    wrapped.__name__ = getattr(fun, "__name__", "grad")
    return wrapped


def jacrev(fun: Callable[..., Any], argnums: int | Sequence[int] = 0, has_aux: bool = False, holomorphic: bool = False,
           allow_int: bool = False) -> Callable[..., Any]:
    """Jacobian matrix (one reverse pass per output element; suited to small outputs)."""
    diff_argnums = _argnums(argnums)

    # Record fun once, then run one backward pass per output element with a one-hot seed.
    # `end` limits each pass to the nodes of fun itself.
    def traced(*args: Any) -> Any:
        new_args, wrt, treedefs = _prepare_leaves(args, diff_argnums)
        start = len(_current_graph().nodes)
        result = fun(*new_args)
        value, aux = result if has_aux else (result, None)
        output_leaves, output_treedef = tree_flatten(value)
        wrt_leaves = [leaf for arg_leaves in wrt for leaf in arg_leaves]
        wrt_names = [leaf.name for leaf in wrt_leaves]
        end = len(_current_graph().nodes)
        jac_leaves = [_per_argument(_output_jacobians(output_leaf, wrt_leaves, wrt_names, start, end), wrt, treedefs, argnums)
                      for output_leaf in output_leaves]
        jac = output_treedef.unflatten(jac_leaves)
        return (jac, aux) if has_aux else jac

    return _traced_or_eager(traced, diff_argnums, getattr(fun, "__name__", "jacrev"))


def _output_jacobians(output_leaf: ArrayLike, wrt_leaves: Sequence[Traced], wrt_names: Sequence[str], start: int, end: int) -> list[Array]:
    """d output_leaf / d leaf for each differentiated leaf, shaped output shape + leaf shape.

    Row k of each Jacobian is one backward pass over nodes[start:end] seeded with the one-hot vector e_k.
    """
    output_shape = core.shape(output_leaf)
    num_elements = int(np.prod(output_shape))
    rows = []  # rows[k][j]: gradient of output element k w.r.t. leaf j (None if it does not depend on it)
    for element in range(num_elements):
        seed = np.zeros(num_elements, np.float32)
        seed[element] = 1
        if isinstance(output_leaf, Traced):
            traced_seed = core._batch_const(seed.reshape(output_shape), output_leaf)
            rows.append(_backward(start, output_leaf, wrt_names, traced_seed, end))
        else:
            rows.append([None] * len(wrt_names))
    jacobians = []
    for position, leaf in enumerate(wrt_leaves):
        parts = [_zeros(leaf) if (part := row[position]) is None else part for row in rows]
        stacked = core.stack(parts) if parts else _zeros(leaf)
        jacobians.append(core.reshape(stacked, tuple(output_shape) + leaf.shape))
    return jacobians


jacobian = jacrev
jacfwd = jacrev  # same values (computed with reverse mode)


# Hessian = Jacobian of the Jacobian.
def hessian(fun: Callable[..., Any], argnums: int | Sequence[int] = 0, has_aux: bool = False, holomorphic: bool = False) -> Callable[..., Any]:
    return jacrev(jacrev(fun, argnums), argnums)
