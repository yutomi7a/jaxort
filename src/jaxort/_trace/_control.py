"""lax control flow: recording an ONNX Loop."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

import numpy as np

from .. import _onnx
from . import _graph
from ._array import Traced, _as_constant
from ._graph import Graph
from ._primitives import _batch_const, _cast
from ._select import where
from ._types import ArrayLike, BOOL, I32, I64, _ONNX_TYPE


# Loop body: (iteration counter, carries) -> (new carries, per-iteration outputs).
type LoopBody = Callable[[Traced, list[Traced]], tuple[Sequence[ArrayLike], Sequence[ArrayLike]]]


def _to_traced(value: ArrayLike, batch_ref: Traced) -> Traced:
    """Keep a traced value as is; turn a concrete value into a traced value with a batch axis."""
    return value if isinstance(value, Traced) else _batch_const(_as_constant(value), batch_ref)


def _loop(n_iter: int | None, carries: Sequence[Traced], body: LoopBody,
          while_cond: Callable[[Sequence[Traced]], ArrayLike] | None = None) -> tuple[list[Traced], list[Traced]]:
    """Record an ONNX Loop.

    n_iter: number of iterations (int). If None, loop while while_cond(carries) is true (for any batch element).
    carries: values passed between iterations (a list of traced values).
    body(iteration, carries) -> (list of new carries, list of per-iteration outputs). iteration is an int32 traced value.
    For while, batch elements whose condition became false keep their values (same as a vmapped JAX while_loop).
    Returns: (list of final carries, list of per-iteration outputs stacked along the leading axis)
    """
    parent = _graph.current
    batch_ref = parent.batch_ref
    assert batch_ref is not None, "loop recorded outside a trace"
    # Record the body once, into its own graph, with fresh placeholders for the loop inputs.
    body_graph = Graph(parent)
    body_graph.batch_ref = batch_ref
    iter_name, cond_name = body_graph.fresh("it"), body_graph.fresh("cond")
    with _graph.recording(body_graph):
        body_carries = [Traced(body_graph.fresh("carry"), carry.shape, carry.dtype) for carry in carries]
        # The ONNX iteration counter is an int64 without a batch axis: cast it and repeat it B times.
        # i (int64 scalar) -> [i] -> int32 -> (B,): the same i in every batch row
        iteration = Traced(body_graph.op("Expand", [
            body_graph.op("Cast", [body_graph.op("Reshape", [iter_name, body_graph.const([1], I64)])], to=_ONNX_TYPE[I32]),
            body_graph.op("Shape", [batch_ref.name], start=0, end=1),
        ]), (), I32)
        new_carries, step_outputs = body(iteration, body_carries)  # (c', y_i) = body(i, c)
        if len(new_carries) != len(body_carries):
            raise TypeError("the number of loop carries changed")
        # A carry must keep its shape and dtype from one iteration to the next.
        next_carries: list[Traced] = []
        for carry, new_carry in zip(body_carries, new_carries):
            new_carry = _to_traced(new_carry, batch_ref)
            if new_carry.shape != carry.shape:
                raise TypeError(f"loop carry shape changed: {carry.shape} -> {new_carry.shape} (this is an error in JAX too)")
            next_carries.append(_cast(new_carry, carry.dtype))
        # while: finished batch elements keep their old carry, and the loop continues as long as
        # any element is still active. A counted loop passes its condition through unchanged.
        if while_cond is not None:
            active = while_cond(body_carries)
            # c <- active ? c' : c per batch row
            next_carries = [cast(Traced, where(active, new_carry, carry)) for new_carry, carry in zip(next_carries, body_carries)]
            cond_out = _any_scalar(cast(Traced, while_cond(next_carries)))  # continue while exists b: cond(c_b)
        else:
            cond_out = _graph.current.op("Identity", [cond_name])
        # Identity nodes give every body output its own name.
        step_outputs = [_to_traced(step_output, batch_ref) for step_output in step_outputs]
        out_names = [_graph.current.op("Identity", [value.name]) for value in next_carries + step_outputs]
    # Turn the recorded body into an ONNX subgraph. A Loop body takes (iteration, condition,
    # carries...) and returns (condition, carries..., per-iteration outputs...).
    def value_info(name: str, value: Traced) -> _onnx.ValueInfo:
        return (name, _ONNX_TYPE[value.dtype], ["B", *value.shape])
    subgraph = _onnx.SubGraph(
        body_graph.nodes,
        [(iter_name, _onnx.INT64, []), (cond_name, _onnx.BOOL, [])] + [value_info(carry.name, carry) for carry in body_carries],
        [(cond_out, _onnx.BOOL, [])] + [value_info(output_name, value) for output_name, value in zip(out_names, next_carries + step_outputs)],
    )
    # A while loop sets only the initial condition; a counted loop sets only the trip count.
    # Unused Loop inputs are passed as empty names.
    if while_cond is not None:
        trip_count_input, cond_input = "", _any_scalar(cast(Traced, while_cond(carries)))
    else:
        trip_count_input, cond_input = _graph.current.const(np.array(n_iter, np.int64)), ""
    # Append the Loop node itself: final carries first, then the stacked per-iteration outputs.
    results = [_graph.current.fresh() for _ in next_carries + step_outputs]
    _graph.current.nodes.append(("Loop", [trip_count_input, cond_input] + [carry.name for carry in carries], results, {"body": subgraph}))
    final = [Traced(result_name, carry.shape, carry.dtype) for result_name, carry in zip(results, carries)]
    stacked = []
    for result_name, step_output in zip(results[len(next_carries):], step_outputs):
        # Loop stacks as (iterations, B, ...); reorder to (B, iterations, ...); (n, B, ...) -> (B, n, ...)
        perm = [1, 0] + list(range(2, step_output.ndim + 2))
        reordered = Traced(_graph.current.op("Transpose", [result_name], perm=perm), (cast("int", n_iter),) + step_output.shape, step_output.dtype)
        _graph.current.stacked[reordered.name] = result_name
        stacked.append(reordered)
    # reverse-mode differentiation (_ad._loops._loop_vjp) re-records and uses the body
    _graph.current.loops[results[0]] = {"n": n_iter, "body": body, "carries": list(carries), "while": while_cond is not None,
                        "inputs": [carry.name for carry in body_carries] + [iter_name, cond_name],
                        "ys": [(step_output.shape, step_output.dtype) for step_output in step_outputs]}
    return final, stacked


def _any_scalar(mask: Traced) -> str:
    """Reduce "any element is true" over all elements, including the batch axis, to an ONNX boolean scalar."""
    mask = _cast(mask, BOOL) if mask.dtype != BOOL else mask
    # max over every element (B included) of [mask]
    reduced = _graph.current.op("ReduceMax", [_graph.current.op("Cast", [mask.name], to=_ONNX_TYPE[I32])], keepdims=0)
    return _graph.current.op("Greater", [reduced, _graph.current.const(np.int32(0))])  # exists b, i: mask[b, i]
