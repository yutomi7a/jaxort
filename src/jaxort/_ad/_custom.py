"""`jax.custom_vjp`: a function whose gradient is given by a forward and a backward rule of its own."""
from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .. import _trace as core
from .._trace import ArrayLike, Traced
from .._tree import tree_flatten


class custom_vjp:  # JAX's name
    """Set up a JAX-transformable function for a custom VJP rule definition, as `jax.custom_vjp`.

    `f.defvjp(fwd, bwd)` gives the rules: `fwd(*args)` returns the output and residuals, and
    `bwd(*nondiff_args, residuals, g)` returns a tuple with the cotangent of each argument that is not in
    `nondiff_argnums` (None for one whose cotangent is zero). bwd's operations are recorded like any others, so its
    result can be differentiated again (grad of grad, hessian).

    Where the arguments are traced, the output is fwd's, with or without a gradient (JAX calls `f` itself when no
    gradient is taken; both give the same for a fwd that is written as fwd should be). Elsewhere `f` is called.
    """

    def __init__(self, fun: Callable[..., Any], nondiff_argnums: Sequence[int] = ()) -> None:
        functools.update_wrapper(self, fun)
        self.fun, self.nondiff_argnums = fun, tuple(nondiff_argnums)
        self.fwd: Callable[..., tuple[Any, Any]] | None = None
        self.bwd: Callable[..., Sequence[Any]] | None = None
        self._in_fwd = 0  # fwd may call the function itself (optax does), which is then f: JAX does the same

    def defvjp(self, fwd: Callable[..., tuple[Any, Any]], bwd: Callable[..., Sequence[Any]],
               symbolic_zeros: bool = False, optimize_remat: bool = False) -> None:
        if symbolic_zeros:
            raise NotImplementedError("custom_vjp: symbolic_zeros is not supported by jaxort")
        self.fwd, self.bwd = fwd, bwd

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        name = getattr(self.fun, "__name__", "custom_vjp")
        if self.fwd is None or self.bwd is None:
            raise AttributeError(f"No VJP defined for custom_vjp function {name} using defvjp.")
        args = _positional(self.fun, name, args, kwargs)
        diff_args = [arg for index, arg in enumerate(args) if index not in self.nondiff_argnums]
        arg_leaves = [tree_flatten(arg)[0] for arg in diff_args]
        primals = [leaf for leaves in arg_leaves for leaf in leaves if _differentiable(leaf)]
        if self._in_fwd or core._graph.current is None or not primals:
            return self.fun(*args)
        self._in_fwd += 1
        try:
            output, residuals = self.fwd(*args)
        finally:
            self._in_fwd -= 1
        output_leaves, output_treedef = tree_flatten(output)
        traced = [index for index, leaf in enumerate(output_leaves) if isinstance(leaf, Traced)]
        if not traced:
            return output
        bwd = self.bwd
        nondiff_args = [args[index] for index in self.nondiff_argnums]

        def vjp(cotangents: list[Traced | None]) -> list[ArrayLike | None]:
            g_leaves: list[Any] = [core.zeros_like(leaf) for leaf in output_leaves]  # 0 where nothing flows back
            for index, cotangent in zip(traced, cotangents):
                if cotangent is not None:
                    g_leaves[index] = cotangent
            result = bwd(*nondiff_args, residuals, output_treedef.unflatten(g_leaves))
            if not isinstance(result, (tuple, list)) or len(result) != len(diff_args):
                raise TypeError(_structure_error(result, diff_args))
            gradients = []
            for index, (arg, leaves, cotangent) in enumerate(zip(diff_args, arg_leaves, result)):
                cotangent_leaves = _cotangent_leaves(cotangent, arg, result, diff_args, name, index)
                gradients += [gradient for leaf, gradient in zip(leaves, cotangent_leaves) if _differentiable(leaf)]
            return gradients

        values = core._with_group_vjp([output_leaves[index] for index in traced], primals, vjp)
        for index, value in zip(traced, values):
            output_leaves[index] = value
        return output_treedef.unflatten(output_leaves)


def _differentiable(leaf: Any) -> bool:
    return isinstance(leaf, Traced) and leaf.dtype.kind == "f"


def _is_float(leaf: Any) -> bool:
    """A floating-point leaf, traced or not: JAX checks the shape of bwd's cotangent for constants too."""
    return (leaf.dtype if isinstance(leaf, Traced) else np.asarray(leaf).dtype).kind == "f"


def _positional(fun: Callable[..., Any], name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, ...]:
    """The arguments as positions, defaults included, as JAX binds them: a keyword-only parameter cannot be one."""
    message = (f"The input arguments to the custom_vjp-decorated function {name} could not be resolved to "
               "positional-only arguments. Binding failed with the error:\n")
    try:
        bound = inspect.signature(fun).bind(*args, **kwargs)
    except ValueError:  # no signature to bind with
        if kwargs:
            raise TypeError(f"{message}no signature") from None
        return args
    except TypeError as error:
        raise TypeError(f"{message}{error}") from None
    bound.apply_defaults()
    if bound.kwargs:
        raise TypeError(f"{message}The following keyword arguments could not be resolved to positions: "
                        f"{', '.join(bound.kwargs)}")
    return bound.args


def _cotangent_leaves(cotangent: Any, arg: Any, result: Sequence[Any], diff_args: Sequence[Any], name: str,
                      index: int) -> list[Any]:
    """One cotangent per leaf of `arg` (None for a zero), from bwd's entry for it, checked as JAX checks it."""
    leaves, treedef = tree_flatten(arg)
    if cotangent is None:
        return [None] * len(leaves)
    cotangent_leaves, cotangent_treedef = tree_flatten(cotangent)
    if cotangent_treedef != treedef:  # None in place of a leaf is a zero
        cotangent_leaves, cotangent_treedef = tree_flatten(cotangent, is_leaf=lambda value: value is None)
        if cotangent_treedef != treedef:
            raise TypeError(_structure_error(result, diff_args))
    for leaf, leaf_cotangent in zip(leaves, cotangent_leaves):
        if leaf_cotangent is not None and _is_float(leaf) and core.shape(leaf_cotangent) != core.shape(leaf):
            raise ValueError(f"Custom VJP bwd rule attached to {name} must produce an output with the same shape as "
                             f"the args tuple of the primal function, but at output[{index}] the bwd rule produced an "
                             f"output of shape {core.shape(leaf_cotangent)} corresponding to an input of shape "
                             f"{core.shape(leaf)}")
    return cotangent_leaves


def _structure_error(result: Any, diff_args: Sequence[Any]) -> str:
    return ("Custom VJP bwd rule must produce an output with the same container (pytree) structure as the args tuple "
            "of the primal function, and in particular must produce a tuple of length equal to the number of "
            f"arguments to the primal function, but got bwd output structure {tree_flatten(result)[1]} for primal "
            f"input structure {tree_flatten(tuple(diff_args))[1]}.")
