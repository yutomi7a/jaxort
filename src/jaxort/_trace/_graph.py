"""The ONNX graph being recorded."""
from __future__ import annotations

import contextlib
from collections.abc import Generator, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ._types import ConstantLike, DTypeLike

if TYPE_CHECKING:
    from ._array import Traced
    from ._control import LoopBody


# The graph currently being recorded; None outside tracing (ops on Traced only run while tracing).
current = cast("Graph", None)


@dataclass(frozen=True)
class LoopInfo:
    """What differentiation needs to know about a recorded Loop (see _control._loop)."""

    num_iters: int | None    # trip count; None for a while loop, which cannot be reverse-differentiated
    body: LoopBody           # recorded again, one iteration at a time, by the reverse pass
    carries: list[Traced]    # initial carries in the outer graph
    body_inputs: list[str]   # input names of the body subgraph: carries, iteration counter, condition


class Graph:
    """A graph being recorded. A Loop body (a graph with a parent) shares the name counter, constants and shape table with the outer graph."""

    # nodes: list of (op_type, input names, output names, attrs), in execution order.
    def __init__(self, parent: Graph | None = None) -> None:
        self.nodes, self.parent = [], parent
        # The outermost graph creates the shared tables; a Loop body aliases them, so that names stay
        # unique and constants and shapes recorded outside are visible inside the body.
        if parent is None:
            self.root, self.initializers, self.name_count = self, [], 0
            # name -> (shape without the batch axis, dtype). Registered when a Traced is created (used by grad)
            self.value_specs = {}
            self.constants = {}    # constant name -> value
            self.no_grad = set()  # outputs of stop_gradient
            self.loops: dict[str, LoopInfo] = {}  # keyed by the name of the Loop's first output
            # name of per-iteration Loop outputs reordered to (B, iterations, ...) -> name of the Loop output
            self.stacked = {}
            # output of _with_group_vjp -> (names of the values it differentiates to, vjp rule, outputs whose
            # cotangents the rule gets)
            self.custom_vjps = {}
        else:
            self.root, self.initializers = parent.root, parent.initializers
            self.value_specs, self.constants, self.no_grad = parent.value_specs, parent.constants, parent.no_grad
            self.loops, self.stacked = parent.loops, parent.stacked
            self.custom_vjps = parent.custom_vjps
        self.batch_ref = None  # a traced value used to get the size of the batch axis B (used by _batch_const)

    # Return a new unique value name (the counter lives on the root graph).
    def fresh(self, prefix: str = "v") -> str:
        self.root.name_count += 1  # names v1, v2, ... are unique across the root graph and its Loop bodies
        return f"{prefix}{self.root.name_count}"

    # Register a NumPy array as an initializer (a constant of the model) and return its name.
    # Constants do not carry the batch axis B.
    def const(self, np_array: ConstantLike, dtype: DTypeLike | None = None) -> str:
        np_array = np.asarray(np_array)
        if dtype is not None:
            np_array = np_array.astype(dtype)
        name = self.fresh("c")
        np_array = np.array(np_array, order="C")  # ascontiguousarray would turn a 0-d array into a 1-d one
        self.initializers.append((name, np_array))
        self.constants[name] = np_array
        return name

    # Append a single-output node and return the name of its output.
    def op(self, op_type: str, inputs: Iterable[str], **attrs: Any) -> str:
        output = self.fresh()
        # output = op_type(inputs; attrs), appended in topological order
        self.nodes.append((op_type, list(inputs), [output], attrs))
        return output


@contextlib.contextmanager
def recording(graph: Graph) -> Generator[Graph]:
    """Record into `graph` inside the block, then go back to the previous graph (so traces nest)."""
    global current
    saved_graph, current = current, graph
    try:
        yield graph
    finally:
        current = saved_graph
