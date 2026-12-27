"""lax control flow: recording an ONNX Loop."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

import numpy as np

from .. import _onnx
from . import _graph
from ._array import Traced, _as_constant
from ._graph import Graph, LoopInfo
from ._primitives import _batch_const, _cast, _promote
from ._select import where
from ._types import ArrayLike, BOOL, I32, I64, _ONNX_TYPE


# Loop body: (iteration counter, carries) -> (new carries, per-iteration outputs).
type LoopBody = Callable[[Traced, list[Traced]], tuple[Sequence[ArrayLike], Sequence[ArrayLike]]]


def _to_traced(value: ArrayLike, batch_ref: Traced) -> Traced:
    """Keep a traced value as is; turn a concrete value into a traced value with a batch axis."""
    return value if isinstance(value, Traced) else _batch_const(_as_constant(value), batch_ref)


class _Promote(Exception):
    """Raised inside the recording of a body to record the loop again from carries of these dtypes."""

    def __init__(self, dtypes: list[np.dtype]) -> None:
        super().__init__()
        self.dtypes = dtypes


def _type_name(value: Traced) -> str:
    return f"{value.dtype}[{','.join(str(size) for size in value.shape)}]"


def _carry_dtypes(carries: Sequence[Traced], new_carries: Sequence[Traced], weak: Sequence[bool] | None, name: str) -> None:
    """Check the dtypes that the body gives its carries, as JAX does for lax loops (weak is None for jaxort's own
    loops, whose carries are cast back). A weakly typed initial carry (a Python int or float) whose dtype the body
    changes is promoted to the dtype of both, and the loop is recorded again; any other change raises TypeError."""
    if weak is None:
        return
    if any(is_weak and new.dtype != old.dtype for old, new, is_weak in zip(carries, new_carries, weak)):
        raise _Promote([_promote(0 if old.dtype.kind in "iu" else 0.0, np.zeros((), new.dtype)) if is_weak else old.dtype
                        for old, new, is_weak in zip(carries, new_carries, weak)])
    differences = [f"The input carry leaf {index} has type {_type_name(old)} but the corresponding output carry "
                   f"component has type {_type_name(new)}, so the dtypes do not match"
                   for index, (old, new) in enumerate(zip(carries, new_carries)) if new.dtype != old.dtype]
    if differences:
        raise TypeError(f"{name} function carry input and carry output must have equal types, but they differ:\n\n"
                        + ";\n".join(differences) + ".\n\nRevise the function so that all output types match the "
                        "corresponding input types.")


def _loop(n_iter: int | None, carries: Sequence[Traced], body: LoopBody,
          while_cond: Callable[[Sequence[Traced]], ArrayLike] | None = None, weak: Sequence[bool] | None = None,
          name: str = "scan body") -> tuple[list[Traced], list[Traced]]:
    """Record an ONNX Loop.

    n_iter: number of iterations (int). If None, loop while while_cond(carries) is true (for any batch element).
    carries: values passed between iterations (a list of traced values).
    body(iteration, carries) -> (list of new carries, list of per-iteration outputs). iteration is an int32 traced value.
    For while, batch elements whose condition became false keep their values (same as a vmapped JAX while_loop).
    weak: for the loops of lax, which initial carries are weakly typed; the dtypes are then checked as in JAX
    (_carry_dtypes), with `name` in the error. None casts each new carry to its carry's dtype.
    Returns: (list of final carries, list of per-iteration outputs stacked along the leading axis)
    """
    try:
        return _record_loop(n_iter, carries, body, while_cond, weak, name)
    except _Promote as promotion:
        # as JAX: trace the body again with the promoted carries, and require equal dtypes this time
        promoted = [_cast(carry, dtype) for carry, dtype in zip(carries, promotion.dtypes)]
        return _record_loop(n_iter, promoted, body, while_cond, [False] * len(carries), name)


def _record_loop(n_iter: int | None, carries: Sequence[Traced], body: LoopBody,
                 while_cond: Callable[[Sequence[Traced]], ArrayLike] | None, weak: Sequence[bool] | None,
                 name: str) -> tuple[list[Traced], list[Traced]]:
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
        new_carries = [_to_traced(new_carry, batch_ref) for new_carry in new_carries]
        for carry, new_carry in zip(body_carries, new_carries):
            if new_carry.shape != carry.shape:
                raise TypeError(f"loop carry shape changed: {carry.shape} -> {new_carry.shape} (this is an error in JAX too)")
        _carry_dtypes(body_carries, new_carries, weak, name)
        for carry, new_carry in zip(body_carries, new_carries):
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
    _graph.current.loops[results[0]] = LoopInfo(
        num_iters=None if while_cond is not None else n_iter,
        body=body,
        carries=list(carries),
        body_inputs=[carry.name for carry in body_carries] + [iter_name, cond_name],
    )
    return final, stacked


def _any_scalar(mask: Traced) -> str:
    """Reduce "any element is true" over all elements, including the batch axis, to an ONNX boolean scalar."""
    mask = _cast(mask, BOOL) if mask.dtype != BOOL else mask
    # max over every element (B included) of [mask]
    reduced = _graph.current.op("ReduceMax", [_graph.current.op("Cast", [mask.name], to=_ONNX_TYPE[I32])], keepdims=0)
    return _graph.current.op("Greater", [reduced, _graph.current.const(np.int32(0))])  # exists b, i: mask[b, i]
