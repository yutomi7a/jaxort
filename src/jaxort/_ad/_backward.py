"""The backward pass: walk the recorded nodes in reverse and apply each one's rule."""
from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np

from .. import _onnx
from .. import _trace as core
from .._trace import ArrayLike, Traced
from ._loops import _loop_vjp, _subgraph_refs
from ._rules import _NONDIFF, _RULES
from ._values import _ACTIVE, _current_graph, _is_float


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
            custom = graph.custom_vjps.get(outputs[0]) if outputs else None  # see core._with_group_vjp
            output_grads = [cotangents.get(name_out) for name_out in (custom[2] if custom else outputs)]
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
            elif custom is not None:
                inputs, vjp, _ = custom
                input_grads = vjp(output_grads)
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
