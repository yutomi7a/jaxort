"""Differentiation through an ONNX Loop (lax.scan and fixed-count fori_loop)."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, cast

import numpy as np

from .. import _onnx
from .. import _trace as core
from .._trace import ArrayLike, Traced
from ._values import _current_graph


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


def _batched_zeros(shape: Sequence[int], batch_ref: Traced) -> Traced:
    return core._batch_const(np.zeros(shape, np.float32), batch_ref)


def _differentiate_iteration(info: core._graph.LoopInfo, iteration: Traced, carries_at_iteration: list[Traced], float_indices: list[int],
                             carry_grads: list[Traced], step_output_grads: list[Traced | None],
                             closure: list[str]) -> tuple[list[Traced | None], list[Traced | None]]:
    """Record one iteration of the loop body again and differentiate it.

    carry_grads are the gradients of the float carries after the iteration, step_output_grads those of the per-iteration outputs.
    Returns the gradients with respect to the float carries before the iteration and to the captured values (closure),
    each None where nothing flows to it.
    """
    # Imported here because the backward pass imports this module (it hands Loop nodes to _loop_vjp).
    from ._backward import _backward_seeds

    # Identity gives each carry a fresh name to differentiate with respect to.
    wrt_carries = list(carries_at_iteration)
    for carry_index in float_indices:
        carry = carries_at_iteration[carry_index]
        wrt_carries[carry_index] = Traced(_current_graph().op("Identity", [carry.name]), carry.shape, carry.dtype)
    start = len(_current_graph().nodes)
    new_carries, step_outputs = info.body(iteration, wrt_carries)
    seeds: list[tuple[ArrayLike, Traced | None]] = [
        (new_carries[carry_index], carry_grad) for carry_index, carry_grad in zip(float_indices, carry_grads)
    ]
    for step_output, step_output_grad in zip(step_outputs, step_output_grads):
        if step_output_grad is not None and isinstance(step_output, Traced) and step_output.dtype.kind == "f":
            seeds.append((step_output, step_output_grad[iteration]))
    grads = _backward_seeds(start, seeds, [wrt_carries[carry_index].name for carry_index in float_indices] + closure)
    return grads[:len(float_indices)], grads[len(float_indices):]


def _loop_vjp(inputs: list[str], outputs: list[str], attrs: dict[str, Any], output_grads: Sequence[Traced | None],
              active: set[str]) -> tuple[list[Traced | None], dict[str, Traced]]:
    """Reverse-mode differentiation of a Loop (lax.scan / fori_loop).

    1. Recompute the carry of every iteration and stack them (run the forward loop once more).
    2. Run a reverse loop from the last iteration: re-trace and differentiate that iteration's body (_differentiate_iteration),
       and pass the carry gradient to the previous iteration.
       Gradients w.r.t. values the body captures from outside (closures) are accumulated into the reverse loop's carry.
    Same idea as JAX's scan differentiation. while_loop has no fixed iteration count, so (as in JAX) it cannot be reverse-differentiated.
    """
    graph = _current_graph()
    info = graph.loops.get(outputs[0])
    if info is None:
        raise NotImplementedError("grad: no information about this loop")
    if info.num_iters is None:
        raise NotImplementedError("reverse-mode differentiation through while_loop (or fori_loop with a traced trip count) is not supported "
                                  "(JAX cannot do it either). If the trip count is fixed, use fori_loop or scan")
    num_iters, body, carries = info.num_iters, info.body, info.carries
    num_carries = len(carries)
    # carries to differentiate (floating point)
    float_indices = [carry_index for carry_index, carry in enumerate(carries) if carry.dtype.kind == "f"]
    batch_ref = cast(Traced, carries[0] if carries else graph.batch_ref)  # a loop is only recorded inside a trace
    inner = set(info.body_inputs) | set(_subgraph_outputs(attrs))
    closure = sorted((_subgraph_refs(attrs) & active) - inner)
    for name in closure:
        if name not in graph.value_specs:
            raise NotImplementedError(f"grad: shape of value {name} referenced by the loop is unknown")

    # 1. stack the carry at the start of each iteration
    # This is step 1 of the docstring: rerun the loop, emitting the incoming carry each time.
    _, stacked = core._loop(num_iters, carries, lambda iteration, values: (body(iteration, values)[0], list(values)))
    final_carry_grads = [
        output_grad if (output_grad := output_grads[carry_index]) is not None else _batched_zeros(carries[carry_index].shape, batch_ref)
        for carry_index in float_indices
    ]
    step_output_grads = list(output_grads[num_carries:])

    # Step 2: body of the reverse loop. Its carry is [gradient of each float carry...,
    # accumulated gradient of each captured value...].
    def reverse_body(reverse_step: Traced, values: list[Traced]) -> tuple[list[Traced], list[Traced]]:
        iteration = (num_iters - 1) - reverse_step
        carry_grads, closure_acc = values[:len(float_indices)], values[len(float_indices):]
        carries_at_iteration = [history[iteration] for history in stacked]
        carry_partials, closure_partials = _differentiate_iteration(
            info, iteration, carries_at_iteration, float_indices, carry_grads, step_output_grads, closure)
        new_carry_grads = [
            partial if partial is not None else _batched_zeros(carries_at_iteration[carry_index].shape, batch_ref)
            for partial, carry_index in zip(carry_partials, float_indices)
        ]
        new_closure_acc = [
            total if partial is None else total + partial for total, partial in zip(closure_acc, closure_partials)
        ]
        return new_carry_grads + new_closure_acc, []

    # Start from the gradient of the final carry; the captured values start at zero.
    reverse_init = final_carry_grads + [_batched_zeros(graph.value_specs[name][0], batch_ref) for name in closure]
    if not reverse_init:
        return [None] * len(inputs), {}
    reverse_final, _ = core._loop(num_iters, reverse_init, reverse_body)
    input_grads: list[Traced | None] = [None] * len(inputs)
    # Loop inputs are (trip count, condition, carries...), so carry i is input 2 + i.
    for position, carry_index in enumerate(float_indices):
        input_grads[2 + carry_index] = reverse_final[position]
    closure_grads = dict(zip(closure, reverse_final[len(float_indices):]))
    return input_grads, closure_grads
