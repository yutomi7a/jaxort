"""Reverse-mode automatic differentiation (`jax.grad` and friends).

Walks the recorded ONNX graph backwards and, using a per-op differentiation rule (VJP), appends nodes that compute the gradient.
All rules are written with jaxort traced values (`Traced`), so the appended nodes are themselves differentiable (e.g. `hessian`).
Differentiation through `lax.scan` and fixed-count `fori_loop` (ONNX Loop) is done by `_loop_vjp`. Differentiation through `while_loop` is not supported (same as JAX).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, cast

import numpy as np

from . import _onnx
from . import _trace as core
from ._trace import F32, I64, Array, ArrayLike, ConstArray, Traced
from ._tree import PyTreeDef, tree_flatten

# A differentiation rule: (input names, output name, attributes, cotangent of the output) -> the cotangent
# of each input (None where it is not needed).
type Rule = Callable[[list[str], str, dict[str, Any], Traced], list[Array | None]]

# Ops whose outputs do not take part in differentiation (zero gradient, or integer / boolean outputs)
_NONDIFF = {
    "Shape", "Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Not", "And", "Or",
    "BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitwiseNot", "BitShift", "ArgMax", "ArgMin", "IsNaN", "IsInf",
    "Floor", "Ceil", "Round", "Sign",
}


# Read through the module so that the graph currently being recorded is always seen.
def _current_graph() -> core.Graph:
    return core._graph.current


def _val(name: str) -> Array:
    """Look up a value by name: a traced value is a Traced, a constant is a ConstArray (without the batch axis)."""
    graph = _current_graph()
    if name in graph.value_specs:
        shape, dtype = graph.value_specs[name]
        return Traced(name, shape, dtype)
    if name in graph.constants:
        return core._as_constant(graph.constants[name])
    raise NotImplementedError(f"grad: differentiating through value {name} of unknown shape is not supported")


# Sets of names of the values involved in the current differentiation (a stack, for nested differentiation).
_ACTIVE: list[set[str]] = []


# Whether a value takes part in the current differentiation. Rules use this to skip gradients nobody needs.
def _needs_grad(name: str) -> bool:
    return name in _ACTIVE[-1]


# Only floating-point values of known shape can carry a gradient.
def _is_float(name: str) -> bool:
    info = _current_graph().value_specs.get(name)
    return info is not None and info[1].kind == "f"


def _sum_to(value: ArrayLike, shape: Sequence[int]) -> Array:
    """Sum over axes that were expanded by broadcasting, so the result has shape `shape` again.

    The adjoint of broadcasting `shape` to the shape of `value`. Constants are summed with NumPy, so no nodes
    are recorded for them.
    """
    shape = tuple(shape)
    if not isinstance(value, Traced):
        value = np.asarray(value)
    # First remove the leading axes that broadcasting added, then sum the axes of size 1 that were stretched.
    num_extra = value.ndim - len(shape)
    if num_extra > 0:
        value = value.sum(axis=tuple(range(num_extra)))
    axes = tuple(dim for dim, (have, want) in enumerate(zip(value.shape, shape)) if want == 1 and have != 1)
    if axes:
        value = value.sum(axis=axes, keepdims=True)
    if not isinstance(value, Traced):
        return core._as_constant(value)
    return value if value.shape == shape else core.broadcast_to(value, shape)


def _restore_axes(cotangent: Array, axes: Sequence[int], keepdims: int | bool) -> Array:
    """Reshape the gradient of a reduction output so that the reduced axes are kept (axes are logical axes)."""
    return cotangent if keepdims else core.expand_dims(cotangent, axes)


# Logical axes of a Reduce* node. The node stores them as a constant input that counts the
# batch axis, hence the -1. No axes input means all axes.
def _reduce_axes(inputs: list[str], operand: Array) -> list[int]:
    if len(inputs) > 1 and inputs[1]:
        return [int(dim) - 1 for dim in np.atleast_1d(_current_graph().constants[inputs[1]])]
    return list(range(operand.ndim))


# ---------------------------------------------------------------- per-op rules
# rule(inputs, output, attrs, cotangent) -> gradient for each input (None if not needed). cotangent is a Traced with the same shape as the output.


# Add / Sub / Mul / Div: the usual calculus rules, summed back to each operand's shape.
def _vjp_add(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs = _val(inputs[0]), _val(inputs[1])
    return [_sum_to(cotangent, core.shape(lhs)), _sum_to(cotangent, core.shape(rhs))]


def _vjp_sub(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs = _val(inputs[0]), _val(inputs[1])
    return [_sum_to(cotangent, core.shape(lhs)), _sum_to(-cotangent, core.shape(rhs))]


def _vjp_mul(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs = _val(inputs[0]), _val(inputs[1])
    return [_sum_to(cotangent * rhs, core.shape(lhs)), _sum_to(cotangent * lhs, core.shape(rhs))]


def _vjp_div(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs = _val(inputs[0]), _val(inputs[1])
    return [_sum_to(cotangent / rhs, core.shape(lhs)), _sum_to(-cotangent * lhs / (rhs * rhs), core.shape(rhs))]


# fmod(a, b) = a - trunc(a / b) * b, where the truncated quotient is constant. (Integer Mod has no
# gradient and never reaches this rule.)
def _vjp_mod(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs, result = _val(inputs[0]), _val(inputs[1]), _val(output)
    quotient = core.round((lhs - result) / rhs)
    return [_sum_to(cotangent, core.shape(lhs)), _sum_to(-cotangent * quotient, core.shape(rhs))]


# d/da a^b = b * a^(b-1); d/db a^b = a^b * log(a), taken as 0 at a = 0. The exponent's
# gradient is only recorded if the exponent takes part in the differentiation.
def _vjp_pow(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs, result = _val(inputs[0]), _val(inputs[1]), _val(output)
    lhs_grad = _sum_to(cotangent * rhs * core.power(lhs, rhs - 1.0), core.shape(lhs))
    rhs_grad = None
    if _needs_grad(inputs[1]):
        rhs_grad = _sum_to(core.where(lhs == 0, 0.0, cotangent * result * core.log(core.where(lhs == 0, 1.0, lhs))), core.shape(rhs))
    return [lhs_grad, rhs_grad]


# The rule of Max (less=False) or Min (less=True): the gradient goes to the operand that was selected.
def _vjp_extremum(less: bool) -> Rule:
    def rule(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
        lhs, rhs = _val(inputs[0]), _val(inputs[1])
        lhs_wins = (lhs < rhs) if less else (lhs > rhs)
        lhs_weight = core.where(lhs_wins, 1.0, core.where(lhs == rhs, 0.5, 0.0))  # ties split the gradient in half (same as JAX)
        return [_sum_to(cotangent * lhs_weight, core.shape(lhs)), _sum_to(cotangent * (1.0 - lhs_weight), core.shape(rhs))]
    return rule


# Adapt "derivative(operand, result, cotangent)" to the common rule signature.
def _unary(derivative: Callable[[Array, Array, Traced], Array]) -> Rule:
    def rule(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
        return [derivative(_val(inputs[0]), _val(output), cotangent)]
    return rule


# 2 / sqrt(pi), the constant in d/dx erf(x).
_SQRT_PI = np.float32(2.0 / np.sqrt(np.pi))


# Every element of a sum receives the gradient of the sum.
def _vjp_reduce_sum(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    operand = _val(inputs[0])
    axes = _reduce_axes(inputs, operand)
    return [core.broadcast_to(_restore_axes(cotangent, axes, attrs.get("keepdims", 1)), operand.shape)]


# Only the elements equal to the extremum receive gradient; ties share it equally.
def _vjp_reduce_minmax(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    operand, result = _val(inputs[0]), _val(output)
    axes = _reduce_axes(inputs, operand)
    keepdims = attrs.get("keepdims", 1)
    mask = core._cast(cast(Traced, operand == _restore_axes(result, axes, keepdims)), F32)
    tie_count = mask.sum(axis=tuple(axes), keepdims=True)
    return [_restore_axes(cotangent, axes, keepdims) * mask / tie_count]


# d/dx logsumexp(x) = softmax(x), written as exp(x - result).
def _vjp_logsumexp(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    operand, result = _val(inputs[0]), _val(output)
    axes = _reduce_axes(inputs, operand)
    keepdims = attrs.get("keepdims", 1)
    return [_restore_axes(cotangent, axes, keepdims) * core.exp(operand - _restore_axes(result, axes, keepdims))]


# Reshape / Unsqueeze / Squeeze: restore the input shape.
# The target is [-1, *shape] rather than [0, *shape]: vmap's Reshapes change the batch size (B <-> B * n),
# and -1 recovers the operand's batch size from the element count in both cases.
def _vjp_reshape(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    operand = _val(inputs[0])
    graph = _current_graph()
    restored = graph.op("Reshape", [cotangent.name, graph.const([-1] + list(operand.shape), I64)])
    return [Traced(restored, tuple(operand.shape), cotangent.dtype)] + [None] * (len(inputs) - 1)


# The reverse of broadcasting is summing over the broadcast axes.
def _vjp_expand(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    operand = _val(inputs[0])
    return [_sum_to(cotangent, operand.shape), None]


# Apply the inverse permutation (perm without the batch axis).
def _vjp_transpose(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    perm = [dim - 1 for dim in attrs["perm"][1:]]
    return [core.permute_dims(cotangent, list(np.argsort(perm)))]


def _scatter_add(data: Traced, indices: str, updates: Traced, axis: int) -> Traced:
    """Zeros shaped like `data` with `updates` added at `indices` (the transpose of a gather). Names except `data` and `updates`."""
    graph = _current_graph()
    zeros = graph.op("Expand", [graph.const(np.float32(0)), graph.op("Shape", [data.name])])
    scattered = graph.op("ScatterElements", [zeros, indices, updates.name], axis=axis, reduction="add")
    return Traced(scattered, data.shape, F32)


# Only Gathers with constant indices along a logical axis are differentiable here.
def _vjp_gather(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    data = cast(Traced, _val(inputs[0]))  # it takes part in the differentiation, so it is traced
    graph = _current_graph()
    axis = attrs.get("axis", 0)
    if axis < 1 or inputs[1] not in graph.constants:
        raise NotImplementedError("grad: this Gather (with a traced index) is not supported")
    indices = np.asarray(graph.constants[inputs[1]]).reshape(-1)
    # Merge the index dimensions into one and scatter along the gathered axis. ScatterElements
    # needs indices shaped like the updates, so they are expanded to that shape.
    dim = axis - 1
    flat_cotangent = cast(Traced, core.reshape(cotangent, data.shape[:dim] + (indices.size,) + data.shape[dim + 1:]))
    index_shape = [1] * (data.ndim + 1)
    index_shape[axis] = indices.size
    batched_indices = graph.op("Expand", [graph.const(indices.reshape(index_shape)), graph.op("Shape", [flat_cotangent.name])])
    return [_scatter_add(data, batched_indices, flat_cotangent, axis), None]


# The indices are already shaped like the output, so they can be scattered directly.
def _vjp_gather_elements(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    return [_scatter_add(cast(Traced, _val(inputs[0])), inputs[1], cotangent, attrs.get("axis", 0)), None]


def _vjp_reduce_prod(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    """The derivative is the product of the other elements; written so that zeros do not cause 0/0."""
    operand = _val(inputs[0])
    axes = tuple(_reduce_axes(inputs, operand))
    is_zero = operand == 0
    safe = core.where(is_zero, 1.0, operand)
    nonzero_product = core.prod(safe, axis=axes, keepdims=True)
    zero_count = core._cast(cast(Traced, is_zero), F32).sum(axis=axes, keepdims=True)
    others = core.where(zero_count == 0, nonzero_product / safe, core.where((zero_count == 1) & is_zero, nonzero_product, 0.0))
    return [_restore_axes(cotangent, list(axes), attrs.get("keepdims", 1)) * others, None]


def _vjp_scatter(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    # Gradient w.r.t. the "updates" input of ScatterElements(0, indices, updates, reduction=add) (second derivative of what _vjp_gather produces)
    updates = _val(inputs[2])
    graph = _current_graph()
    gathered = graph.op("GatherElements", [cotangent.name, inputs[1]], axis=attrs.get("axis", 0))
    return [None, None, Traced(gathered, updates.shape, F32)]


# Inverse of _gather_traced's lookup: build a one-hot matrix of the picked rows and
# distribute each cotangent to its row. This needs index_count * row_count memory.
def _vjp_gather_nd(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    data = _val(inputs[0])
    flat_size, trailing_shape = data.shape[0], data.shape[1:]
    index_shape = cotangent.shape[:cotangent.ndim - len(trailing_shape)]
    graph = _current_graph()
    indices = Traced(graph.op("Squeeze", [inputs[1], graph.const([-1], I64)]), index_shape, np.dtype("int64"))
    onehot = core._cast(cast(Traced, core.expand_dims(indices, -1) == np.arange(flat_size, dtype=np.int64)), F32)   # index_shape + (flat_size,)
    onehot_expanded = core.reshape(onehot, tuple(index_shape) + (flat_size,) + (1,) * len(trailing_shape))
    cotangent_expanded = core.expand_dims(cotangent, len(index_shape))                                                     # index_shape + (1,) + trailing_shape
    data_grad = (onehot_expanded * cotangent_expanded).sum(axis=tuple(range(len(index_shape)))) if index_shape else (onehot_expanded * cotangent_expanded)
    return [data_grad, None]


# The gradient flows only into the branch that was selected.
def _vjp_where(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    condition, on_true, on_false = _val(inputs[0]), _val(inputs[1]), _val(inputs[2])
    return [
        None,
        _sum_to(core.where(condition, cotangent, 0.0), core.shape(on_true)),
        _sum_to(core.where(condition, 0.0, cotangent), core.shape(on_false)),
    ]


# Slice the cotangent back into one piece per input.
def _vjp_concat(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    axis = attrs["axis"] - 1
    grads, offset = [], 0
    for name in inputs:
        size = core.shape(_val(name))[axis]
        slices = (slice(None),) * axis + (slice(offset, offset + size),)
        grads.append(cotangent[slices])
        offset += size
    return grads


# The reverse of a cumulative sum is a cumulative sum from the end:
# total - cumsum(g) + g.
def _vjp_cumsum(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    axis = int(np.asarray(_current_graph().constants[inputs[1]])) - 1
    return [cotangent.sum(axis=axis, keepdims=True) - core.cumsum(cotangent, axis) + cotangent, None]


# (A @ B)' = G @ B^T for A and A^T @ G for B, summed over broadcast leading axes. Each product is only
# recorded for an operand that takes part in the differentiation (they cost as much as the forward MatMul).
def _vjp_matmul(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs = _val(inputs[0]), _val(inputs[1])
    lhs_grad = rhs_grad = None
    if _needs_grad(inputs[0]):
        lhs_grad = _sum_to(core._batched_matmul(cotangent, core.swapaxes(rhs, -1, -2)), core.shape(lhs))
    if _needs_grad(inputs[1]):
        rhs_grad = _sum_to(core._batched_matmul(core.swapaxes(lhs, -1, -2), cotangent), core.shape(rhs))
    return [lhs_grad, rhs_grad]


# A cast from int / bool stops the gradient.
def _vjp_cast(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    return [cotangent] if _is_float(inputs[0]) else [None]


# ONNX op type -> VJP rule. An op that takes part in differentiation and is missing here
# raises NotImplementedError.
_RULES: dict[str, Rule] = {
    "Add": _vjp_add, "Sub": _vjp_sub, "Mul": _vjp_mul, "Div": _vjp_div, "Mod": _vjp_mod, "Pow": _vjp_pow,
    "Max": _vjp_extremum(less=False), "Min": _vjp_extremum(less=True),
    "Neg": _unary(lambda operand, result, cotangent: -cotangent),
    "Identity": _unary(lambda operand, result, cotangent: cotangent),
    "Cast": _vjp_cast,
    "Exp": _unary(lambda operand, result, cotangent: cotangent * result),
    "Log": _unary(lambda operand, result, cotangent: cotangent / operand),
    "Sqrt": _unary(lambda operand, result, cotangent: cotangent * 0.5 / result),
    "Tanh": _unary(lambda operand, result, cotangent: cotangent * (1.0 - result * result)),
    "Sigmoid": _unary(lambda operand, result, cotangent: cotangent * result * (1.0 - result)),
    "Erf": _unary(lambda operand, result, cotangent: cotangent * _SQRT_PI * core.exp(-operand * operand)),
    # d|x|/dx = sign(x), taken as +1 at x = 0 (and -0), like JAX (select(x >= 0, 1, -1)).
    "Abs": _unary(lambda operand, result, cotangent: core.where(operand >= 0, cotangent, -cotangent)),
    "Sin": _unary(lambda operand, result, cotangent: cotangent * core.cos(operand)),
    "Cos": _unary(lambda operand, result, cotangent: -cotangent * core.sin(operand)),
    "ReduceSum": _vjp_reduce_sum, "ReduceMax": _vjp_reduce_minmax, "ReduceMin": _vjp_reduce_minmax,
    "ReduceLogSumExp": _vjp_logsumexp, "ReduceProd": _vjp_reduce_prod,
    "Reshape": _vjp_reshape, "Unsqueeze": _vjp_reshape, "Squeeze": _vjp_reshape,
    "Expand": _vjp_expand, "Transpose": _vjp_transpose,
    "Gather": _vjp_gather, "GatherElements": _vjp_gather_elements, "GatherND": _vjp_gather_nd, "ScatterElements": _vjp_scatter,
    "Where": _vjp_where, "Concat": _vjp_concat, "CumSum": _vjp_cumsum, "MatMul": _vjp_matmul,
}

# ---------------------------------------------------------------- Loop bodies


def _subgraphs(attrs: dict[str, Any]) -> Iterator[_onnx.SubGraph]:
    """Every Loop body in a node's attributes, including the bodies of loops nested in it."""
    for value in attrs.values():
        if isinstance(value, _onnx.SubGraph):
            yield value
            for _, _, _, node_attrs in value.nodes:
                yield from _subgraphs(node_attrs)


# Every name read inside a Loop body, including nested loops.
def _subgraph_refs(attrs: dict[str, Any]) -> set[str]:
    return {name for body in _subgraphs(attrs) for _, inputs, _, _ in body.nodes for name in inputs}


# Every name defined inside a Loop body (node outputs and body inputs); these are not closure variables.
def _subgraph_outputs(attrs: dict[str, Any]) -> set[str]:
    names = set()
    for body in _subgraphs(attrs):
        names.update(name for _, _, outputs, _ in body.nodes for name in outputs)
        names.update(info[0] for info in body.inputs)
    return names


# ---------------------------------------------------------------- the backward pass


def _backward(start: int, output: ArrayLike, leaves: Sequence[str], seed: Traced | None = None, end: int | None = None) -> list[Traced | None]:
    """Walk _graph.nodes[start:end] backwards and return the gradients of `output` w.r.t. `leaves` (a list of names).

    seed is the gradient of `output` (1 if omitted). Appended nodes are added to the end of _graph.nodes.
    """
    if not isinstance(output, Traced):
        return [None] * len(leaves)
    if seed is None:
        seed = core._batch_const(np.ones(output.shape, np.float32), output)
    return _backward_seeds(start, [(output, seed)], leaves, end)


def _active_values(graph: core.Graph, nodes: Sequence[_onnx.Node], leaves: Sequence[str]) -> set[str]:
    """Forward pass: the leaves and every value that depends on one, so that no work (and no rule) is needed for the rest."""
    active = set(leaves)
    for op, inputs, outputs, attrs in nodes:
        if op in _NONDIFF:
            continue
        if outputs and outputs[0] in graph.custom_vjps:  # depends on the values its rule differentiates to
            inputs = graph.custom_vjps[outputs[0]][0]
        if any(name_in in active for name_in in inputs) or (op == "Loop" and _subgraph_refs(attrs) & active):
            for name_out in outputs:
                # floating-point values of known shape, and values of unknown shape (Loop outputs etc.)
                if name_out not in graph.no_grad and (_is_float(name_out) or name_out not in graph.value_specs):
                    active.add(name_out)
    return active


def _backward_seeds(start: int, seeds: Sequence[tuple[ArrayLike, Traced | None]], leaves: Sequence[str], end: int | None = None) -> list[Traced | None]:
    """_backward for multiple outputs. seeds: [(output Traced, its gradient Traced)]."""
    graph = _current_graph()
    # Snapshot the nodes now: the rules below append new nodes to graph.nodes.
    nodes = list(graph.nodes[start:end])
    active = _active_values(graph, nodes, leaves)
    # cotangents: value name -> accumulated gradient. It starts from the seeds.
    cotangents: dict[str, Traced] = {}
    for output, seed in seeds:
        if isinstance(output, Traced) and output.name in active and seed is not None:
            cotangents[output.name] = seed if output.name not in cotangents else cotangents[output.name] + seed
    if not cotangents:
        return [None] * len(leaves)
    batch_ref = cast(Traced, seeds[0][0])  # a seeded output is traced

    # Accumulate a contribution into a value's gradient (a value used twice gets the sum).
    def add(name: str, contribution: ArrayLike) -> None:
        if name in graph.value_specs and core.shape(contribution) != graph.value_specs[name][0]:
            raise AssertionError(f"gradient shape mismatch: {name} {graph.value_specs[name][0]} {core.shape(contribution)}")
        if not isinstance(contribution, Traced):
            contribution = core._batch_const(np.asarray(contribution, np.float32), batch_ref)
        cotangents[name] = contribution if name not in cotangents else cotangents[name] + contribution

    _ACTIVE.append(active)
    try:
        # Backward pass: apply each node's rule once all of its consumers have contributed.
        for op, inputs, outputs, attrs in reversed(nodes):
            output_grads = [cotangents.get(name_out) for name_out in outputs]
            if all(output_grad is None for output_grad in output_grads):
                continue
            if op == "Transpose" and outputs[0] in graph.stacked:
                # per-iteration Loop outputs reordered: pass the gradient to the Loop rule as (B, iterations, ...)
                cotangents[inputs[0]] = cast(Traced, output_grads[0])  # single output, so not None
                continue
            if op == "Loop":
                input_grads, closure_grads = _loop_vjp(inputs, outputs, attrs, output_grads, active)
                for name, input_grad in closure_grads.items():
                    add(name, input_grad)
            elif outputs[0] in graph.custom_vjps:  # see core._with_vjp
                inputs, vjp = graph.custom_vjps[outputs[0]]
                input_grads = vjp(output_grads[0])
            else:
                rule = _RULES.get(op)
                if rule is None:
                    raise NotImplementedError(f"grad: no differentiation rule for ONNX op {op}")
                input_grads = rule(inputs, outputs[0], attrs, cast(Traced, output_grads[0]))  # single output, so not None
            for name, input_grad in zip(inputs, input_grads):
                if input_grad is None or name not in active:
                    continue
                add(name, input_grad)
    finally:
        _ACTIVE.pop()
    return [cotangents.get(name) for name in leaves]


def _loop_vjp(inputs: list[str], outputs: list[str], attrs: dict[str, Any], output_grads: Sequence[Traced | None],
              active: set[str]) -> tuple[list[Traced | None], dict[str, Traced]]:
    """Reverse-mode differentiation of a Loop (lax.scan / fori_loop).

    1. Recompute the carry of every iteration and stack them (run the forward loop once more).
    2. Run a reverse loop from the last iteration: re-trace and differentiate that iteration's body, and pass the carry gradient to the previous iteration.
       Gradients w.r.t. values the body captures from outside (closures) are accumulated into the reverse loop's carry.
    Same idea as JAX's scan differentiation. while_loop has no fixed iteration count, so (as in JAX) it cannot be reverse-differentiated.
    """
    graph = _current_graph()
    meta = graph.loops.get(outputs[0])
    if meta is None:
        raise NotImplementedError("grad: no information about this loop")
    if meta["while"]:
        raise NotImplementedError("reverse-mode differentiation through while_loop (or fori_loop with a traced trip count) is not supported "
                                  "(JAX cannot do it either). If the trip count is fixed, use fori_loop or scan")
    num_iters, body, carries = meta["n"], meta["body"], meta["carries"]
    num_carries = len(carries)
    # carries to differentiate (floating point)
    float_indices = [carry_index for carry_index, carry in enumerate(carries) if carry.dtype.kind == "f"]
    batch_ref = cast(Traced, carries[0] if carries else graph.batch_ref)  # a loop is only recorded inside a trace
    inner = set(meta["inputs"]) | set(_subgraph_outputs(attrs))
    closure = sorted((_subgraph_refs(attrs) & active) - inner)
    for name in closure:
        if name not in graph.value_specs:
            raise NotImplementedError(f"grad: shape of value {name} referenced by the loop is unknown")

    def batched_zeros(shape: Sequence[int]) -> Traced:
        return core._batch_const(np.zeros(shape, np.float32), batch_ref)

    # 1. stack the carry at the start of each iteration
    # This is step 1 of the docstring: rerun the loop, emitting the incoming carry each time.
    _, stacked = core._loop(num_iters, carries, lambda iteration, values: (body(iteration, values)[0], list(values)))
    final_carry_grads = [
        output_grad if (output_grad := output_grads[carry_index]) is not None else batched_zeros(carries[carry_index].shape)
        for carry_index in float_indices
    ]
    step_output_grads = list(output_grads[num_carries:])

    # Step 2: body of the reverse loop. Its carry is [gradient of each float carry...,
    # accumulated gradient of each captured value...].
    def reverse_body(reverse_step: Traced, values: list[Traced]) -> tuple[list[Traced], list[Traced]]:
        iteration = (num_iters - 1) - reverse_step
        carry_grads, closure_acc = values[:len(float_indices)], values[len(float_indices):]
        carry_at_i = [history[iteration] for history in stacked]
        # Identity gives each carry a fresh name to differentiate with respect to.
        wrt_carries = list(carry_at_i)
        for carry_index in float_indices:
            carry = carry_at_i[carry_index]
            wrt_carries[carry_index] = Traced(_current_graph().op("Identity", [carry.name]), carry.shape, carry.dtype)
        start = len(_current_graph().nodes)
        new_carries, step_outputs = body(iteration, wrt_carries)
        seeds: list[tuple[ArrayLike, Traced | None]] = [
            (new_carries[carry_index], carry_grad) for carry_index, carry_grad in zip(float_indices, carry_grads)
        ]
        for step_output, step_output_grad in zip(step_outputs, step_output_grads):
            if step_output_grad is not None and isinstance(step_output, Traced) and step_output.dtype.kind == "f":
                seeds.append((step_output, step_output_grad[iteration]))
        grads = _backward_seeds(start, seeds, [wrt_carries[carry_index].name for carry_index in float_indices] + closure)
        new_carry_grads = [
            partial if partial is not None else batched_zeros(wrt_carries[carry_index].shape)
            for partial, carry_index in zip(grads[:len(float_indices)], float_indices)
        ]
        new_closure_acc = [
            total if partial is None else total + partial for total, partial in zip(closure_acc, grads[len(float_indices):])
        ]
        return new_carry_grads + new_closure_acc, []

    # Start from the gradient of the final carry; the captured values start at zero.
    reverse_init = final_carry_grads + [batched_zeros(graph.value_specs[name][0]) for name in closure]
    if not reverse_init:
        return [None] * len(inputs), {}
    reverse_final, _ = core._loop(num_iters, reverse_init, reverse_body)
    input_grads: list[Traced | None] = [None] * len(inputs)
    # Loop inputs are (trip count, condition, carries...), so carry i is input 2 + i.
    for position, carry_index in enumerate(float_indices):
        input_grads[2 + carry_index] = reverse_final[position]
    closure_grads = dict(zip(closure, reverse_final[len(float_indices):]))
    return input_grads, closure_grads


# ---------------------------------------------------------------- jax.grad and friends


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
