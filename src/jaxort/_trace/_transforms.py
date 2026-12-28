"""The jax transforms: jit, vmap and eval_shape."""
from __future__ import annotations

import builtins
import functools
import inspect
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from .. import _runtime
from .._tree import PyTreeDef, tree_flatten, tree_leaves, tree_map
from . import _graph
from ._array import ConstArray, Traced, _as_constant
from ._graph import Graph
from ._primitives import _batch_const, _first_traced, _reshape_empty, shape
from ._shaping import broadcast_to
from ._types import ArrayLike, DTypeLike, I64, Shape, _ONNX_TYPE, _canonical_dtype


# What jit records for one argument signature: the session (None if every output is constant),
# the constant outputs (None where the session computes the output) and the output structure.
type _Recording = tuple[_runtime.Session | None, list[ConstArray | None], PyTreeDef]


# Description of an argument (shape and dtype only), as in jax.ShapeDtypeStruct.
class ShapeDtypeStruct:
    def __init__(self, shape: Iterable[int], dtype: DTypeLike) -> None:
        self.shape, self.dtype = tuple(shape), np.dtype(dtype)


# Trace f into a throwaway graph to learn the output shapes and dtypes without computing anything.
def eval_shape(f: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    with _graph.recording(Graph()):
        def as_traced(arg: Any) -> Any:
            if isinstance(arg, ShapeDtypeStruct):
                return Traced(_graph.current.fresh("x"), arg.shape, _canonical_dtype(arg.dtype))
            return arg

        def describe(value: ArrayLike) -> ShapeDtypeStruct:
            value = value if isinstance(value, Traced) else _as_constant(value)
            return ShapeDtypeStruct(value.shape, value.dtype)

        traced_args = [as_traced(a) for a in args]
        traced_kwargs = {name: as_traced(arg_value) for name, arg_value in kwargs.items()}
        # the batch axis of loops and of constants made traced, as in jit (without it, a loop raised AssertionError)
        _graph.current.batch_ref = _first_traced(*traced_args, *traced_kwargs.values())
        return tree_map(describe, f(*traced_args, **traced_kwargs))


def _run_graph(graph: Graph, inputs: Sequence[tuple[str, np.dtype, list[int]]], output_values: Sequence[Any],
               feeds: Mapping[str, np.ndarray] | None) -> tuple[_runtime.Session | None, list[ConstArray | None]]:
    """Build an ONNX model from `graph` and load it. inputs: [(name, dtype, shape without the batch axis)]."""
    # Each output is either a graph output or a constant (independent of the arguments), which
    # is returned without running the model.
    outputs, constant_outputs, seen_names = [], [], set()
    input_names = {entry[0] for entry in inputs}
    for value in output_values:
        if isinstance(value, Traced):
            name = value.name
            # A name can be a graph output only once and cannot also be an input, so alias it.
            if name in seen_names or name in input_names:
                name = graph.op("Identity", [value.name])
            seen_names.add(name)
            outputs.append((name, _ONNX_TYPE[value.dtype], ["B", *value.shape]))
            constant_outputs.append(None)
        else:
            constant_outputs.append(_as_constant(value))
    if outputs:
        input_infos = [(name, _ONNX_TYPE[dtype], ["B", *dims]) for name, dtype, dims in inputs]
        session = _runtime.build_and_load(graph.nodes, graph.initializers, input_infos, outputs)
    else:
        session = None
    return session, constant_outputs


# Run the model and merge its outputs with the constant ones, in the original order.
# Constants are repeated along the batch axis to match.
def _results(session: _runtime.Session | None, constant_outputs: Sequence[ConstArray | None], feeds: Mapping[str, np.ndarray],
             batch_size: int) -> list[np.ndarray]:
    computed = iter(session.run(feeds)) if session is not None else iter(())
    return [
        # a constant output c becomes (B, *shape) with every row c
        next(computed) if constant is None else np.broadcast_to(constant[None], (batch_size,) + constant.shape)
        for constant in constant_outputs
    ]


# in_axes may be one value for all arguments or one per argument.
def _per_arg(spec: Any, num_args: int, what: str) -> list[Any]:
    if isinstance(spec, (list, tuple)):
        if len(spec) != num_args:
            raise ValueError(f"length {len(spec)} of {what} does not match the number of arguments {num_args}")
        return list(spec)
    return [spec] * num_args  # one spec for every argument


def vmap(f: Callable[..., Any], in_axes: int | None | Sequence[int | None] = 0, out_axes: int = 0, **kwargs: Any) -> Callable[..., Any]:
    """Fold the mapped axis (0) into the batch axis and compute f in one go. Arguments and return values may be pytrees."""
    if out_axes != 0:
        raise NotImplementedError("vmap only supports out_axes=0")

    def vmapped(*args: Any) -> Any:
        axes = _per_arg(in_axes, len(args), "in_axes")
        if builtins.any(axis not in (0, None) for axis in axes):
            raise NotImplementedError("vmap only supports in_axes of 0 or None")
        # Flatten every argument, remembering which leaves are mapped and how to rebuild the trees.
        leaves, mapped, treedefs = [], [], []
        for arg, axis in zip(args, axes):
            arg_leaves, treedef = tree_flatten(arg)
            treedefs.append(treedef)
            leaves += arg_leaves
            mapped += [axis is not None] * len(arg_leaves)
        mapped_indices = [index for index, is_mapped in enumerate(mapped) if is_mapped]
        if not mapped_indices:
            raise ValueError("vmap: no mapped arguments")
        # every mapped leaf has the same leading size n
        sizes = {int(shape(leaves[index])[0]) for index in mapped_indices}
        if len(sizes) != 1:
            raise ValueError(f"vmap: mapped axis sizes differ: {sorted(sizes)}")
        batch_size = sizes.pop()

        def apply(values: Iterable[Any]) -> Any:
            """Call f on a flat list of leaves, rebuilt into the trees of the arguments."""
            values_iter, trees = iter(values), []
            for treedef in treedefs:
                trees.append(treedef.unflatten([next(values_iter) for _ in range(treedef.num_leaves)]))
            return f(*trees)

        batch_ref = _first_traced(*leaves)
        if batch_ref is None and _graph.current is not None:
            batch_ref = _graph.current.batch_ref
        if _graph.current is not None and batch_ref is not None:
            return _vmap_traced(apply, leaves, mapped_indices, batch_size, batch_ref)
        return _vmap_concrete(apply, leaves, mapped_indices, batch_size)
    return vmapped


def _fold_mapped_axis(name: str, dims: Sequence[int], batch_size: int) -> str:
    """(B, batch_size, *dims) -> (B * batch_size, *dims)."""
    if 0 not in dims:
        return _graph.current.op("Reshape", [name, _graph.current.const([-1] + list(dims), I64)])
    size = _graph.current.op("Shape", [name], start=0, end=1)
    size = _graph.current.op("Mul", [size, _graph.current.const([batch_size], I64)])
    return _reshape_empty(name, size, dims)


def _vmap_traced(apply: Callable[[list[Any]], Any], leaves: Sequence[Any], mapped_indices: Sequence[int], batch_size: int,
                 batch_ref: Traced) -> Any:
    """vmap inside a trace: merge the mapped axis into B (B -> B * batch_size), call f once on the
    folded values, then split the two axes apart again in the outputs."""
    new_leaves = list(leaves)
    for index in mapped_indices:
        # (batch, *shape) per batch element -> (B * batch, *shape): the mapped axis joins B.
        value = leaves[index]
        if not isinstance(value, Traced):
            value = _batch_const(np.asarray(value), batch_ref)
        dims = list(value.shape[1:])
        # (B, n, *s) -> (B * n, *s), row b * n + k = x[b, k]
        new_leaves[index] = Traced(_fold_mapped_axis(value.name, dims, batch_size), dims, value.dtype)
    for index, arg in enumerate(leaves):
        # unmapped traced values are repeated along the new axis
        if index not in mapped_indices and isinstance(arg, Traced):
            # (B, *s) -> (B, 1, *s)
            unsqueezed = Traced(_graph.current.op("Unsqueeze", [arg.name, _graph.current.const([1], I64)]), (1,) + arg.shape, arg.dtype)
            repeats = _graph.current.const([1, batch_size] + [1] * arg.ndim, I64)
            # (B, 1, *s) -> (B, n, *s)
            expanded = Traced(_graph.current.op("Expand", [unsqueezed.name, repeats]), (batch_size,) + arg.shape, arg.dtype)
            # (B, n, *s) -> (B * n, *s): row b * n + k = x[b]
            new_leaves[index] = Traced(_fold_mapped_axis(expanded.name, arg.shape, batch_size), arg.shape, arg.dtype)
    saved_batch_ref, _graph.current.batch_ref = _graph.current.batch_ref, new_leaves[mapped_indices[0]]
    try:
        output = apply(new_leaves)
    finally:
        _graph.current.batch_ref = saved_batch_ref
    # Split B * batch back into (B, batch). Outputs that do not depend on the inputs are
    # broadcast along the mapped axis.
    output_leaves, output_treedef = tree_flatten(output)
    reshaped = []
    for value_out in output_leaves:
        if isinstance(value_out, Traced):
            split_shape = (batch_size,) + value_out.shape
            # (B * n, *s) -> (B, n, *s), the inverse of the fold above
            if 0 in split_shape:
                size = _graph.current.op("Shape", [batch_ref.name], start=0, end=1)  # B of the outer level
                split = _reshape_empty(value_out.name, size, split_shape)
            else:
                split = _graph.current.op("Reshape", [value_out.name, _graph.current.const([-1, *split_shape], I64)])
            reshaped.append(Traced(split, split_shape, value_out.dtype))
        else:
            # constant c -> (n, *s) with every row c
            reshaped.append(broadcast_to(_as_constant(value_out), (batch_size,) + np.shape(value_out)))
    return output_treedef.unflatten(reshaped)


def _vmap_concrete(apply: Callable[[list[Any]], Any], leaves: Sequence[Any], mapped_indices: Sequence[int], batch_size: int) -> Any:
    """vmap with concrete mapped arguments: record f with batch size `batch_size` and compute it right
    away on the backend (jax-js in Pyodide, onnxruntime in plain Python)."""
    with _graph.recording(Graph()) as recorded:
        new_leaves, inputs, feeds = list(leaves), [], {}
        for position, index in enumerate(mapped_indices):
            np_array = np.asarray(leaves[index])
            dtype = _canonical_dtype(np_array.dtype)
            name = f"m{position}"
            # the mapped axis n is the batch axis B itself
            new_leaves[index] = Traced(name, np_array.shape[1:], dtype)
            inputs.append((name, dtype, list(np_array.shape[1:])))
            feeds[name] = np.ascontiguousarray(np_array.astype(dtype))
        _graph.current.batch_ref = new_leaves[mapped_indices[0]]
        output_leaves, output_treedef = tree_flatten(apply(new_leaves))
    session, constant_outputs = _run_graph(recorded, inputs, output_leaves, feeds)
    results = _results(session, constant_outputs, feeds, batch_size)
    return output_treedef.unflatten([_as_constant(result) for result in results])


def _strip(value: np.ndarray) -> ConstArray:
    """Remove the batch axis (of size 1)."""
    value = np.asarray(value)[0]  # (1, *s) -> s
    return value.view(ConstArray) if value.ndim > 0 else _as_constant(value)


def _infer_static(f: Callable[..., Any], argnums: tuple[int, ...], argnames: tuple[str, ...]) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Complete static_argnums from static_argnames, or the other way round, through f's signature, as JAX does when
    only one of them is given: a static argument stays static whether it is passed by position or by keyword."""
    if bool(argnums) == bool(argnames):  # neither or both given: used as they are
        return argnums, argnames
    try:
        parameters = list(inspect.signature(f).parameters.values())
    except (TypeError, ValueError):  # no signature (some builtins)
        return argnums, argnames
    # Only parameters that can be passed both ways have both a position and a name.
    both_ways = [(index, parameter.name) for index, parameter in enumerate(parameters)
                 if parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
    if argnames:
        return tuple(index for index, name in both_ways if name in argnames), argnames
    return argnums, tuple(name for index, name in both_ways if index in argnums)


def jit(f: Callable[..., Any] | None = None, *, static_argnums: int | Sequence[int] = (), static_argnames: str | Sequence[str] = (),
        **kwargs: Any) -> Any:
    """Record f once per argument signature (pytree structure, shape and dtype of each leaf, values of static arguments) and compute it with ONNX.

    Array arguments, positional or keyword, also become ONNX inputs (changing their values does not trigger
    re-recording). Arguments in static_argnums or static_argnames are re-recorded for each value (same as JAX).
    """
    if f is None:
        return lambda func: jit(func, static_argnums=static_argnums, static_argnames=static_argnames, **kwargs)
    static = (static_argnums,) if isinstance(static_argnums, int) else tuple(static_argnums)
    static_names = (static_argnames,) if isinstance(static_argnames, str) else tuple(static_argnames)
    static, static_names = _infer_static(f, static, static_names)
    cache = {}

    def prepare(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[_Recording, dict[str, np.ndarray]]:
        num_args = len(args)
        static_indices = tuple(sorted(index % num_args for index in static if -num_args <= index < num_args))
        # Static arguments are passed to f as they are; all others become ONNX inputs x0, x1, ...
        # (the positional ones first, then the keyword ones in sorted order of their names).
        dynamic_args = tuple(arg for index, arg in enumerate(args) if index not in static_indices)
        dynamic_kwargs = {name: value for name, value in kwargs.items() if name not in static_names}
        static_kwargs = tuple(sorted(((name, value) for name, value in kwargs.items() if name in static_names),
                                     key=lambda item: item[0]))
        leaves, treedef = tree_flatten((dynamic_args, dynamic_kwargs))
        specs, feeds = [], {}
        for position, leaf in enumerate(leaves):
            np_array = np.asarray(leaf)
            dtype = _canonical_dtype(np_array.dtype)
            specs.append((np_array.shape, dtype))
            # s -> (1, *s): B = 1 for a plain call
            feeds[f"x{position}"] = np.ascontiguousarray(np_array.astype(dtype).reshape((1,) + np_array.shape))
        # Everything that can change the recorded graph is part of the key. Array values are not.
        cache_key = (treedef, tuple(specs), tuple((index, args[index]) for index in static_indices), static_kwargs)
        if cache_key not in cache:
            cache[cache_key] = _trace(f, args, kwargs, static_indices, static_names, treedef, specs)
        return cache[cache_key], feeds

    @functools.wraps(f)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        # Already inside a trace (the caller records these ops), or nothing to trace: just call f directly.
        if (_graph.current is not None or not (args or kwargs)
                or _first_traced(*tree_leaves(args), *tree_leaves(kwargs)) is not None):
            return f(*args, **kwargs)
        (session, constant_outputs, output_treedef), feeds = prepare(args, kwargs)
        return output_treedef.unflatten([_strip(value) for value in _results(session, constant_outputs, feeds, 1)])

    def export_onnx(*args: Any, **kwargs: Any) -> bytes | None:
        """Return the bytes of the ONNX model recorded for this argument signature (the pytree leaves of the arguments,
        positional ones first and then keyword ones in sorted order of their names, become inputs x0, x1, ..., each with
        a leading batch axis B). Returns None when every output is a constant independent of the arguments."""
        (session, _, _), _ = prepare(args, kwargs)
        return None if session is None else session.data

    setattr(wrapped, "export_onnx", export_onnx)  # functools.wraps returns a type without this attribute
    return wrapped


# Record one call of func into a fresh graph, then build and load its model.
# The graph being recorded is saved and restored, so tracing can nest.
def _trace(func: Callable[..., Any], args: Sequence[Any], kwargs: Mapping[str, Any], static: Sequence[int],
           static_names: Sequence[str], treedef: PyTreeDef, specs: Sequence[tuple[Shape, np.dtype]]) -> _Recording:
    with _graph.recording(Graph()) as graph:
        inputs_traced = [Traced(f"x{position}", dims, dtype) for position, (dims, dtype) in enumerate(specs)]
        _graph.current.batch_ref = inputs_traced[0] if inputs_traced else None
        traced_args, traced_kwargs = treedef.unflatten(inputs_traced)
        inputs_iter = iter(traced_args)
        full_args = [args[index] if index in static else next(inputs_iter) for index in range(len(args))]
        full_kwargs = {name: value if name in static_names else traced_kwargs[name] for name, value in kwargs.items()}
        output_leaves, output_treedef = tree_flatten(func(*full_args, **full_kwargs))
    inputs = [(f"x{position}", dtype, list(dims)) for position, (dims, dtype) in enumerate(specs)]
    session, constant_outputs = _run_graph(graph, inputs, output_leaves, None)
    return session, constant_outputs, output_treedef
