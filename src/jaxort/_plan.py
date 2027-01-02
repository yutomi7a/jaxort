"""Turns an ONNX model that jaxort wrote into a plan: steps with known shapes, for jax-js (`_jax_js.py`).

A model has a symbolic batch size B, so it computes shapes and indices at run time, in int64. For given input shapes
all of that is constant. `make_plan` computes it with NumPy once and leaves only the steps that depend on the values of
the inputs, each with its output's shape and dtype. Runtimes such as jax-js need the shapes, and have no int64.

`make_plan` raises `Unsupported` for what a plan cannot express: a Loop, an operator that is not listed here, or int64
arithmetic whose result might not fit in int32.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from typing import Any

import numpy as np

from . import _onnx

F32, F64, I32, I64, U32, U8, BOOL = (
    np.dtype(name) for name in ("float32", "float64", "int32", "int64", "uint32", "uint8", "bool"))
# Dtypes of the inputs and outputs of a plan. Inside it there are also float64, int64 and uint8 (see `_check_wide`).
FEED_DTYPES = frozenset((F32, I32, U32, BOOL))


class Unsupported(Exception):
    """The model needs something that a plan cannot express."""


# ---------------------------------------------------------------- reading the model


@dataclasses.dataclass(frozen=True)
class Model:
    """The parts of a ModelProto that jaxort writes."""

    nodes: list[_onnx.Node]
    constants: dict[str, np.ndarray]
    inputs: list[tuple[str, np.dtype]]
    outputs: list[tuple[str, np.dtype]]
    # the declared dims of the inputs and outputs: sizes, or "B" for the batch axis
    dims: dict[str, list[int | str]] = dataclasses.field(default_factory=dict)


def _varint(data: bytes, position: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[position]
        position += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return value, position


def _fields(data: bytes) -> Iterator[tuple[int, Any]]:
    """(field number, value) of each field of a message: an int, or bytes for strings, sub-messages and floats."""
    position = 0
    while position < len(data):
        tag, position = _varint(data, position)
        wire_type = tag & 7
        if wire_type == 0:
            value, position = _varint(data, position)
            yield tag >> 3, value - (1 << 64) if value >> 63 else value
            continue
        if wire_type == 2:
            size, position = _varint(data, position)
        elif wire_type == 5:
            size = 4
        else:
            raise ValueError(f"unexpected protobuf wire type {wire_type}")
        yield tag >> 3, data[position:position + size]
        position += size


def _read_tensor(data: bytes) -> tuple[str, np.ndarray]:
    dims, dtype, name, raw = [], F32, "", b""
    for field, value in _fields(data):
        if field == 1:
            dims.append(value)
        elif field == 2:
            dtype = _onnx.ONNX_TO_DTYPE[value]
        elif field == 8:
            name = value.decode()
        elif field == 9:
            raw = value
    return name, np.frombuffer(raw, dtype.newbyteorder("<")).astype(dtype, copy=False).reshape(dims)


def _read_attribute(data: bytes) -> tuple[str, Any]:
    name, value, ints, floats = "", None, [], []
    for field, content in _fields(data):
        if field == 1:
            name = content.decode()
        elif field == 2:
            value = float(np.frombuffer(content, "<f4")[0])
        elif field == 3:
            value = content
        elif field == 4:
            value = content.decode()
        elif field == 6:  # the body of a Loop
            value = _read_graph(content)
        elif field == 7:
            floats.append(float(np.frombuffer(content, "<f4")[0]))
        elif field == 8:
            ints.append(content)
    return name, value if value is not None else floats or ints


def _read_value_info(data: bytes) -> tuple[str, np.dtype]:
    fields = dict(_fields(data))
    tensor_type = dict(_fields(dict(_fields(fields[2]))[1]))
    return fields[1].decode(), _onnx.ONNX_TO_DTYPE[tensor_type[1]]


def _read_dims(data: bytes) -> list[int | str]:
    """The dims of a ValueInfoProto: a size (dim_value), or a symbolic name (dim_param) such as "B"."""
    tensor_type = dict(_fields(dict(_fields(dict(_fields(data))[2]))[1]))
    shape = tensor_type.get(2, b"")
    dims: list[int | str] = []
    for field, dimension in _fields(shape):
        if field == 1:
            kind, value = next(_fields(dimension), (1, 0))
            dims.append(bytes(value).decode() if kind == 2 else int(value))
    return dims


def read_model(data: bytes) -> Model:
    """Read a model written by `_onnx.model` (not any ONNX model: only the fields that it writes)."""
    return _read_graph(next(value for field, value in _fields(data) if field == 7))


def _read_graph(graph: bytes) -> Model:
    """A GraphProto: the model's, or the body of a Loop (which reads the values of the graphs around it by name)."""
    model = Model([], {}, [], [])
    for field, value in _fields(graph):
        if field == 1:
            inputs, outputs, op_type, attributes = [], [], "", {}
            for node_field, content in _fields(value):
                if node_field == 1:
                    inputs.append(content.decode())
                elif node_field == 2:
                    outputs.append(content.decode())
                elif node_field == 4:
                    op_type = content.decode()
                elif node_field == 5:
                    name, attribute = _read_attribute(content)
                    attributes[name] = attribute
            model.nodes.append((op_type, inputs, outputs, attributes))
        elif field == 5:
            name, array = _read_tensor(value)
            model.constants[name] = array
        elif field in (11, 12):
            (model.inputs if field == 11 else model.outputs).append(_read_value_info(value))
            model.dims[_read_value_info(value)[0]] = _read_dims(value)
    return model


# ---------------------------------------------------------------- the plan


@dataclasses.dataclass(frozen=True)
class Step:
    """One operation. `op` is an ONNX operator, or Reshape / Expand for every operator that only does that; their
    target is `shape`. Axes in `attributes` are never negative."""

    op: str
    inputs: list[str]
    output: str
    attributes: dict[str, Any]
    shape: tuple[int, ...]
    dtype: np.dtype


@dataclasses.dataclass(frozen=True)
class Plan:
    steps: list[Step]
    constants: dict[str, np.ndarray]  # those that the steps or the outputs use
    outputs: list[tuple[str, np.dtype]]
    largest: int  # number of elements of the largest value that a step computes


_COMPARISONS = ("Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual")
_LOGICAL = ("And", "Or", "Xor")
_ARITHMETIC = ("Add", "Sub", "Mul", "Div", "Max", "Min", "Mod", "Pow")
_BITWISE = ("BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitwiseNot", "BitShift")
_UNARY = ("Neg", "Abs", "Sign", "Floor", "Ceil", "Round", "Exp", "Log", "Sqrt", "Sin", "Cos", "Tan", "Asin", "Acos",
          "Atan", "Sinh", "Cosh", "Tanh", "Asinh", "Acosh", "Atanh", "Erf", "Reciprocal", "Sigmoid")
_REDUCTIONS = ("ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceLogSumExp")
_ELEMENTWISE = frozenset((*_COMPARISONS, *_LOGICAL, *_ARITHMETIC, *_BITWISE, *_UNARY, "Where", "Not", "IsNaN", "IsInf",
                          "Cast"))
_MOVES = frozenset(("Reshape", "Expand", "Transpose", "Concat"))
# Integer operations whose results agree modulo 2^32 when their operands do, so that computing them in int32 instead of
# int64 changes nothing once the result is cast back to 32 bits. Where selects.
_WRAPPING = frozenset(("Add", "Sub", "Mul", "Neg", "ReduceSum", "ReduceProd", "CumSum", "Where"))
_VIEWS = frozenset(("Reshape", "Expand", "Transpose"))  # these only change how an array is indexed

# A value is stored before a step whose result has at least this many elements, and this many times those of the value.
# Storing it takes one more kernel, which is not worth it for small results.
STORED_MIN_ELEMENTS, STORED_MIN_RATIO = 10_000, 4
# Values are stored so that no fused expression would have more nodes than this if every shared subexpression were
# copied, as jax-js 0.1.30 does (`_stored_against_copies`). It compiled about 5 microseconds a node: 0.9 s for the
# 180,000 nodes of 6 leapfrog steps.
FUSED_NODES_LIMIT = 1_000
# Steps whose results jax-js stores itself: it computes a gather into an array of its own.
_STORED_BY_JAX_JS = frozenset(("Gather", "GatherND", "GatherElements"))


def _truncated_divide(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.dtype.kind == "f":
        return left / right
    quotient = np.floor_divide(left, right)
    return quotient + ((quotient * right != left) & ((left < 0) != (right < 0)))


# NumPy versions of the operators whose results are exact or correctly rounded, so that computing them ahead of time
# changes nothing. Shapes and axes are resolved before these are called.
_FOLD: dict[str, Callable[..., Any]] = {
    "Add": np.add, "Sub": np.subtract, "Mul": np.multiply, "Div": _truncated_divide, "Max": np.maximum,
    "Min": np.minimum, "Equal": np.equal, "Less": np.less, "LessOrEqual": np.less_equal, "Greater": np.greater,
    "GreaterOrEqual": np.greater_equal, "And": np.logical_and, "Or": np.logical_or, "Xor": np.logical_xor,
    "Not": np.logical_not, "Where": np.where, "Neg": np.negative, "Abs": np.abs, "IsNaN": np.isnan,
    "BitwiseAnd": np.bitwise_and, "BitwiseOr": np.bitwise_or, "BitwiseXor": np.bitwise_xor, "BitwiseNot": np.invert,
}


# Loops are unrolled into at most this many nodes of their bodies: jax-js compiles a plan as one function, which takes
# longer the more steps it has. In Node.js on WebAssembly, a scan of 1,000 steps with a body of 25 nodes took 1.2 s to
# plan and compile, and 27 ms a run (3,000 steps: 3.6 s and 170 ms).
UNROLL_LIMIT = 20_000

# What a reduction over no elements gives (as in ONNX), and a product with an inner size of 0.
_EMPTY_RESULTS = {"ReduceSum": 0.0, "ReduceProd": 1.0, "ReduceMax": -np.inf, "ReduceMin": np.inf, "ReduceLogSumExp": -np.inf,
                  "MatMul": 0.0}


def _axes(axes: Sequence[int] | np.ndarray, rank: int) -> list[int]:
    return sorted(int(axis) % rank for axis in axes)


class _Planner:
    def __init__(self, model: Model, input_shapes: Mapping[str, tuple[int, ...]]) -> None:
        self.constants = dict(model.constants)
        # name -> (shape, dtype) of every value
        self.known = {name: (array.shape, array.dtype) for name, array in model.constants.items()}
        for name, dtype in model.inputs:
            if dtype not in FEED_DTYPES:
                raise Unsupported(f"an input of dtype {dtype}")
            self.known[name] = (tuple(input_shapes[name]), dtype)
        self.steps: list[Step] = []
        self.batch = next(iter(input_shapes.values()), (1,))[0] if input_shapes else 1  # the size of B
        self.renames: dict[str, str] = {}  # inside an unrolled Loop: the names of the values of the bodies around it
        self.unrolled = 0  # nodes of Loop bodies planned so far

    def shape(self, name: str) -> tuple[int, ...]:
        return self.known[name][0]

    def constant(self, name: str, op_type: str) -> np.ndarray:
        if name not in self.constants:
            raise Unsupported(f"{op_type} with a shape or axes that depend on the values of the inputs")
        return self.constants[name]

    def add(self, op: str, inputs: list[str], output: str, shape: Sequence[int], dtype: np.dtype,
            **attributes: Any) -> None:
        shape = tuple(int(size) for size in shape)
        self.known[output] = (shape, dtype)
        # Empty arrays are left to the planner: an empty result is a constant, and so is what a reduction or a product
        # makes of an empty array, which depends only on the shapes. A runtime never sees an array without elements.
        if 0 in shape:
            self.constants[output] = np.zeros(shape, dtype)
            return
        empty = [name for name in inputs if 0 in self.shape(name)]
        if empty and op == "Concat":
            inputs = [name for name in inputs if name not in empty]
        elif empty and op == "ScatterElements" and inputs[0] not in empty:  # no updates: the data as it is
            op, inputs, attributes = "Reshape", inputs[:1], {}
        elif empty:
            if op not in _EMPTY_RESULTS:
                raise Unsupported(f"{op} of an empty array")
            fill = _EMPTY_RESULTS[op]
            if dtype.kind != "f" and not np.isfinite(fill):  # the extremes of an integer type for -inf and inf
                fill = np.iinfo(dtype).min if fill < 0 else np.iinfo(dtype).max
            self.constants[output] = np.full(shape, fill, dtype)
            return
        if all(name in self.constants for name in inputs):
            folded = self.fold(op, [self.constants[name] for name in inputs], shape, dtype, attributes)
            if folded is not None:
                self.constants[output] = folded
                return
        self.steps.append(Step(op, inputs, output, attributes, shape, dtype))

    @staticmethod
    def fold(op: str, values: list[np.ndarray], shape: tuple[int, ...], dtype: np.dtype,
             attributes: dict[str, Any]) -> np.ndarray | None:
        with np.errstate(all="ignore"):
            if op == "Reshape":
                return values[0].reshape(shape)
            if op == "Expand":
                return np.broadcast_to(values[0], shape)
            if op == "Transpose":
                return np.transpose(values[0], attributes["perm"])
            if op == "Concat":
                return np.concatenate(values, attributes["axis"])
            if op == "Gather":
                return np.take(values[0], values[1].astype(np.intp), axis=attributes["axis"])
            if op == "GatherElements":  # the indices may be shorter than the data along the other axes
                axis, indices = attributes["axis"], values[1].astype(np.intp)
                data = values[0][tuple(slice(None) if dim == axis else slice(size) for dim, size in enumerate(indices.shape))]
                return np.take_along_axis(data, indices, axis)
            if op == "Cast":
                # What a float out of range becomes as an integer depends on the runtime.
                return None if values[0].dtype.kind == "f" and dtype.kind in "iu" else values[0].astype(dtype)
            # NumPy raises on, or defines differently, an integer division by zero.
            if op == "Div" and dtype.kind != "f" and not np.all(values[1]):
                return None
            if op == "BitShift":  # jaxort shifts uint32 by less than 32, where both directions are defined
                return (np.left_shift if attributes["direction"] == "LEFT" else np.right_shift)(*values).astype(dtype)
            if op in _FOLD:
                return np.asarray(_FOLD[op](*values), dtype)
        return None

    def node(self, op_type: str, inputs: list[str], outputs: list[str], attributes: dict[str, Any]) -> None:
        if op_type == "TopK":
            self.top_k(inputs, outputs, attributes)
            return
        if op_type == "Loop":
            self.loop(inputs, outputs, attributes["body"])
            return
        if len(outputs) != 1:  # every other operator that the plan knows has one output
            raise Unsupported(f"the operator {op_type}")
        (output,) = outputs
        shape, dtype = self.known[inputs[0]]
        rank = len(shape)
        if op_type == "Shape":
            sizes = shape[attributes.get("start", 0):attributes.get("end", rank)]
            self.constants[output] = np.array(sizes, I64)
            self.known[output] = ((len(sizes),), I64)
        elif op_type == "Identity":
            self.add("Reshape", inputs, output, shape, dtype)
        elif op_type == "Reshape":
            target = [shape[index] if size == 0 and not attributes.get("allowzero") else int(size)
                      for index, size in enumerate(self.constant(inputs[1], op_type))]
            if -1 in target:
                rest = -math.prod(target)
                target[target.index(-1)] = math.prod(shape) // rest if rest else 0
            self.add("Reshape", inputs[:1], output, target, dtype)
        elif op_type == "Unsqueeze":
            axes = self.constant(inputs[1], op_type)
            expanded = list(shape)
            for axis in _axes(axes, rank + len(axes)):
                expanded.insert(axis, 1)
            self.add("Reshape", inputs[:1], output, expanded, dtype)
        elif op_type == "Squeeze":
            axes = _axes(self.constant(inputs[1], op_type), rank)
            self.add("Reshape", inputs[:1], output, [size for axis, size in enumerate(shape) if axis not in axes], dtype)
        elif op_type == "Expand":
            target = np.broadcast_shapes(shape, tuple(int(size) for size in self.constant(inputs[1], op_type)))
            self.add("Expand", inputs[:1], output, target, dtype)
        elif op_type == "Transpose":
            perm = list(attributes.get("perm") or reversed(range(rank)))
            self.add("Transpose", inputs, output, [shape[axis] for axis in perm], dtype, perm=perm)
        elif op_type == "Concat":
            axis = attributes["axis"] % rank
            total = sum(self.shape(name)[axis] for name in inputs)
            self.add("Concat", inputs, output, [*shape[:axis], total, *shape[axis + 1:]], dtype, axis=axis)
        elif op_type == "Gather":
            axis = attributes.get("axis", 0) % rank
            self.add("Gather", inputs, output, [*shape[:axis], *self.shape(inputs[1]), *shape[axis + 1:]], dtype, axis=axis)
        elif op_type == "GatherElements":
            self.add("GatherElements", inputs, output, self.shape(inputs[1]), dtype, axis=attributes.get("axis", 0) % rank)
        elif op_type == "ScatterElements":
            if attributes.get("reduction", "none") != "add":
                raise Unsupported("ScatterElements that does not add")
            self.add("ScatterElements", inputs, output, shape, dtype, axis=attributes.get("axis", 0) % rank)
        elif op_type == "GatherND":
            batch_dims, index_shape = attributes.get("batch_dims", 0), self.shape(inputs[1])
            self.add("GatherND", inputs, output, [*index_shape[:-1], *shape[batch_dims + index_shape[-1]:]], dtype,
                     batch_dims=batch_dims)
        elif op_type in _REDUCTIONS:
            axes = _axes(self.constant(inputs[1], op_type), rank) if len(inputs) > 1 else (
                _axes(attributes["axes"], rank) if "axes" in attributes else list(range(rank)))
            self.reduce(op_type, inputs[:1], output, axes, bool(attributes.get("keepdims", 1)), dtype)
        elif op_type in ("ArgMax", "ArgMin"):
            self.reduce(op_type, inputs, output, [attributes.get("axis", 0) % rank], bool(attributes.get("keepdims", 1)), I64)
        elif op_type == "CumSum":
            if attributes.get("exclusive") or attributes.get("reverse"):
                raise Unsupported("CumSum with exclusive or reverse")
            axis = int(self.constant(inputs[1], op_type).item()) % rank
            self.add("CumSum", inputs[:1], output, shape, dtype, axis=axis)
        elif op_type == "MatMul":
            right = self.shape(inputs[1])
            if rank < 2 or len(right) < 2 or dtype.kind != "f":
                raise Unsupported("MatMul of vectors or integers")
            batch = np.broadcast_shapes(shape[:-2], right[:-2])
            self.add("MatMul", inputs, output, [*batch, shape[-2], right[-1]], dtype)
        elif op_type in _ELEMENTWISE:
            if op_type in _COMPARISONS or op_type in ("IsNaN", "IsInf"):
                dtype = BOOL
            elif op_type == "Cast":
                dtype = _onnx.ONNX_TO_DTYPE[attributes["to"]]
            elif op_type == "Where":
                dtype = self.known[inputs[1]][1]
            kept = {name: value for name, value in attributes.items() if name != "to"}
            self.add(op_type, inputs, output, np.broadcast_shapes(*map(self.shape, inputs)), dtype, **kept)
        else:
            raise Unsupported(f"the operator {op_type}")

    def loop(self, inputs: list[str], outputs: list[str], body: Model) -> None:
        """A Loop with a known number of iterations, unrolled: the body once per iteration, with the iteration as a
        constant (so that what depends on it alone, such as the rows of a factorization, is computed here). jaxort writes
        a counted loop (fori_loop, scan, map, the factorizations) with a trip count and a body that passes the condition
        on; a while loop has no trip count."""
        trip_count, condition, *initial = inputs
        iteration_input, condition_input, *carry_inputs = [name for name, _ in body.inputs]
        condition_output, *body_outputs = [name for name, _ in body.outputs]
        for name, array in body.constants.items():
            self.constants[name] = array
            self.known[name] = (array.shape, array.dtype)
        producers = {output: node for node in body.nodes for output in node[2]}
        counted = bool(trip_count) and (not condition or condition in self.constants and bool(self.constants[condition])) and (
            producers.get(condition_output, ("", [], [], {}))[:2] == ("Identity", [condition_input]))
        if not counted:
            self.while_loop(inputs, outputs, body)
            return
        count = int(self.constant(trip_count, "Loop").item())
        if self.unrolled + count * len(body.nodes) > UNROLL_LIMIT:
            raise Unsupported(f"a Loop too long to unroll ({count} iterations of {len(body.nodes)} operations, more than "
                              f"the {UNROLL_LIMIT} that a plan may unroll)")
        carries, stacked = list(initial), [[] for _ in body_outputs[len(initial):]]
        enclosing = self.renames
        for iteration in range(count):
            self.unrolled += len(body.nodes)
            prefix = f"{outputs[0]}@{iteration}/"  # the Loop's first output is a name of its own
            self.constants[prefix + "iteration"] = np.array(iteration, I64)
            self.constants[prefix + "condition"] = np.array(True)
            for name in ("iteration", "condition"):
                self.known[prefix + name] = ((), self.constants[prefix + name].dtype)
            names = {**enclosing, iteration_input: prefix + "iteration", condition_input: prefix + "condition",
                     **dict(zip(carry_inputs, carries))}
            self.renames = names
            for op_type, node_inputs, node_outputs, node_attributes in body.nodes:
                renamed = [names.get(name, name) for name in node_inputs]
                names.update((name, prefix + name) for name in node_outputs)
                self.node(op_type, renamed, [prefix + name for name in node_outputs], node_attributes)
            results = [names.get(name, name) for name in body_outputs]
            carries = results[:len(carries)]
            for column, value in zip(stacked, results[len(carries):]):
                column.append(value)
        self.renames = enclosing
        for output, carry in zip(outputs, carries):  # the final carries
            self.add("Reshape", [carry], output, self.shape(carry), self.known[carry][1])
        for output, name, column in zip(outputs[len(carries):], body_outputs[len(carries):], stacked):
            # the per-iteration outputs, stacked along axis 0
            dtype = dict(body.outputs)[name]
            if not column:  # no iterations: empty, of the declared shape
                sizes = [self.batch if size == "B" else int(size) for size in body.dims[name]]
                self.add("Concat", [], output, (0, *sizes), dtype, axis=0)
                continue
            shape = self.known[column[0]][0]
            for iteration, value in enumerate(column):
                self.add("Reshape", [value], f"{output}@{iteration}", (1, *shape), dtype)
            self.add("Concat", [f"{output}@{iteration}" for iteration in range(count)], output, (count, *shape), dtype, axis=0)

    def while_loop(self, inputs: list[str], outputs: list[str], body: Model) -> None:
        """A Loop that runs while a condition holds, which the runtime runs. Its body is planned once into steps of its
        own, which a "Loop" step holds; "LoopOutput" steps take its results out. The body reads the iteration, the
        condition, the carries and the values of the outer plan that it uses ("free").

        A counted loop too long to unroll could run so too, but called so, a scan of 3,000 steps took 6.3 s a run on jax-js,
        against 26 ms on onnxruntime-web (a while loop of 1,000 iterations of a small body: 66 ms, against 16 ms)."""
        trip_count, condition, *initial = inputs
        iteration_input, condition_input, *carry_inputs = [name for name, _ in body.inputs]
        condition_output, *body_outputs = [name for name, _ in body.outputs]
        if len(body_outputs) > len(initial):
            raise Unsupported("a while Loop with outputs per iteration")
        if trip_count:
            raise Unsupported("a Loop with a trip count and a condition")
        prefix = f"{outputs[0]}/"
        body_inputs = [prefix + "iteration", prefix + "condition", *(f"{prefix}carry{index}" for index in range(len(initial)))]
        self.known[body_inputs[0]], self.known[body_inputs[1]] = ((), I64), ((), BOOL)
        for name, carry in zip(body_inputs[2:], initial):
            self.known[name] = self.known[carry]
        outer_steps, enclosing = self.steps, self.renames
        self.steps = []
        names = {**enclosing, iteration_input: body_inputs[0], condition_input: body_inputs[1],
                 **dict(zip(carry_inputs, body_inputs[2:]))}
        self.renames = names
        try:
            for op_type, node_inputs, node_outputs, node_attributes in body.nodes:
                renamed = [names.get(name, name) for name in node_inputs]
                names.update((name, prefix + name) for name in node_outputs)
                self.node(op_type, renamed, [prefix + name for name in node_outputs], node_attributes)
            body_steps = self.steps
        finally:
            self.steps, self.renames = outer_steps, enclosing
        results = [names.get(name, name) for name in [condition_output, *body_outputs]]
        for carry, result in zip(initial, results[1:]):
            if self.known[result] != self.known[carry]:
                raise Unsupported("a Loop whose carries change their shape or dtype")
        body_steps, needed = _needed_steps(body_steps, [(name, BOOL) for name in results])
        if any(0 in step.shape for step in body_steps):
            raise Unsupported("an empty array")
        # the results go to the next iteration, where any use may tell that one wrapped
        _check_wide(body_steps, self.known, self.constants, escaping=set(results))
        produced = {step.output for step in body_steps} | set(body_inputs)
        free = sorted(name for name in needed if name not in produced and name not in self.constants)
        loop = prefix + "loop"
        self.known[loop] = ((), F32)  # stands for the results, which LoopOutput takes out
        self.steps.append(Step("Loop", [*initial, condition, *free], loop, {
            "body": [[step.op, step.inputs, step.output, step.attributes, list(step.shape), step.dtype.name] for step in body_steps],
            "body_inputs": [*body_inputs, *free], "body_outputs": results, "carries": len(initial), "constants": sorted(name for name in needed if name in self.constants)}, (), F32))
        for index, output in enumerate(outputs):
            if output:
                self.add("LoopOutput", [loop], output, *self.known[initial[index]], index=index)

    def top_k(self, inputs: list[str], outputs: list[str], attributes: dict[str, Any]) -> None:
        """TopK as a step that gives the indices (the lower index first among equal values, as in ONNX), and the values
        gathered at them."""
        values, indices = outputs
        shape, dtype = self.known[inputs[0]]
        if not attributes.get("sorted", 1):
            raise Unsupported("TopK that does not sort")
        axis = attributes.get("axis", -1) % len(shape)
        k = int(self.constant(inputs[1], "TopK").item())
        result = tuple(k if dim == axis else size for dim, size in enumerate(shape))
        self.add("TopK", inputs[:1], indices, result, I64, axis=axis, k=k, largest=int(attributes.get("largest", 1)))
        self.add("GatherElements", [inputs[0], indices], values, result, dtype, axis=axis)

    def reduce(self, op: str, inputs: list[str], output: str, axes: list[int], keepdims: bool, dtype: np.dtype) -> None:
        shape = [1 if axis in axes else size for axis, size in enumerate(self.shape(inputs[0]))]
        if not keepdims:
            shape = [size for axis, size in enumerate(shape) if axis not in axes]
        self.add(op, inputs, output, shape, dtype, axes=axes)


_TYPE_BOUNDS = {BOOL: (0, 1), U8: (0, 255), I32: (-2**31, 2**31 - 1), U32: (0, 2**32 - 1), I64: (-2**63, 2**63 - 1)}


def _integer_bounds(steps: Sequence[Step], known: Mapping[str, tuple[tuple[int, ...], np.dtype]],
                    constants: Mapping[str, np.ndarray]) -> dict[str, tuple[int, int]]:
    """Lower and upper bounds of the integer values that the steps compute, from those of their inputs.

    jaxort brings indices into range with Max and Min before it multiplies them by strides, so that a flat index is
    known to be smaller than the array, although it is computed in int64. A step without a rule gets the bounds of its
    type. Python's integers do not overflow, so the bounds are exact for the rules below."""
    bounds: dict[str, tuple[int, int]] = {}

    def of(name: str) -> tuple[int, int]:
        if name in bounds:
            return bounds[name]
        if name in constants and constants[name].dtype.kind in "biu":
            values = constants[name]
            return (int(values.min()), int(values.max())) if values.size else (0, 0)
        return _TYPE_BOUNDS.get(known[name][1], _TYPE_BOUNDS[I64])

    for step in steps:
        if step.dtype.kind not in "biu":
            continue
        inputs = [of(name) if known[name][1].kind in "biu" else _TYPE_BOUNDS[I64] for name in step.inputs]
        low, high = _TYPE_BOUNDS.get(step.dtype, _TYPE_BOUNDS[I64])
        if step.op in ("Reshape", "Expand", "Transpose", "Cast", "Gather", "GatherElements", "GatherND", "ReduceMax",
                       "ReduceMin") and inputs:
            low, high = inputs[0]
        elif step.op == "Concat":
            low, high = min(bound[0] for bound in inputs), max(bound[1] for bound in inputs)
        elif step.op == "Where":
            low, high = min(inputs[1][0], inputs[2][0]), max(inputs[1][1], inputs[2][1])
        elif step.op in ("Max", "Min"):
            pick = max if step.op == "Max" else min
            low, high = pick(bound[0] for bound in inputs), pick(bound[1] for bound in inputs)
        elif step.op == "Add":
            low, high = inputs[0][0] + inputs[1][0], inputs[0][1] + inputs[1][1]
        elif step.op == "Sub":
            low, high = inputs[0][0] - inputs[1][1], inputs[0][1] - inputs[1][0]
        elif step.op == "Mul":
            corners = [a * b for a in inputs[0] for b in inputs[1]]
            low, high = min(corners), max(corners)
        elif step.op == "Neg":
            low, high = -inputs[0][1], -inputs[0][0]
        elif step.op in ("ReduceSum", "CumSum"):  # a sum of at most `count` values
            count = math.prod(known[step.inputs[0]][0]) // max(math.prod(step.shape), 1) if step.op == "ReduceSum" else (
                known[step.inputs[0]][0][step.attributes["axis"]])
            low, high = min(inputs[0][0], inputs[0][0] * count), max(inputs[0][1], inputs[0][1] * count)
        elif step.op in ("ArgMax", "ArgMin", "TopK"):  # positions along the axis
            low, high = 0, max(known[step.inputs[0]][0]) - 1
        type_low, type_high = _TYPE_BOUNDS.get(step.dtype, _TYPE_BOUNDS[I64])
        # a result outside its type wraps (a cast to int32, say): then only the bounds of the type are known
        bounds[step.output] = (low, high) if type_low <= low and high <= type_high else (type_low, type_high)
    return bounds


def _check_wide(steps: Sequence[Step], known: Mapping[str, tuple[tuple[int, ...], np.dtype]],
                constants: Mapping[str, np.ndarray], escaping: Set[str] = frozenset()) -> None:
    """Raise unless every int64 and uint8 value may be computed in int32.

    jaxort widens to int64 where onnxruntime has no int32 kernel, and to normalize indices (until 2026-12-28 also
    for int32 sums, which onnxruntime saturates).
    Values that come from int32 fit. A sum or product may not: it wraps in int32, which is harmless only where the
    result is cast back to int32 or uint32 (which wraps too) or is an index, which is smaller than the array.
    Values that come from uint32 may not fit either (2^31 becomes -2^31 in int32), with the same exceptions. (Until
    2026-12-28 jaxort widened uint32 to int64 to sum it, and shifted it into int32 for max and argmax, for
    onnxruntime; it reduces uint32 as it is now.)
    A result whose bounds (see `_integer_bounds`) fit in int32 needs neither.
    """
    bounds = _integer_bounds(steps, known, constants)
    by_output = {step.output: step for step in steps}
    consumers: dict[str, list[tuple[Step, int]]] = {}
    for step in steps:
        for position, name in enumerate(step.inputs):
            consumers.setdefault(name, []).append((step, position))

    def may_wrap(step: Step) -> bool:
        """Whether no use of the step's value can tell that it wrapped (`escaping` values have uses elsewhere)."""
        if step.output in escaping:
            return False
        for consumer, position in consumers.get(step.output, ()):
            if consumer.op == "Cast":
                if consumer.dtype not in (I32, U32):
                    return False
            elif consumer.op in ("Gather", "GatherElements", "GatherND", "ScatterElements") and position == 1:
                continue
            elif consumer.op == "Where" and step.op == "Add" and any(
                    name in constants and np.all(constants[name] >= 0) for name in step.inputs):
                continue  # where(index < 0, index + size, index): index + size is only used where it does not wrap
            elif consumer.op not in _MOVES and consumer.op not in _WRAPPING or not may_wrap(consumer):
                return False
        return True

    for step in steps:
        for name in step.inputs:
            # u - 2^31, which shifts uint32 into int32 for max and argmax, may use -2^31 instead, and the 2^32 - 1 that
            # uint32 // 0 selects may be -1
            if known[name][1] == I64 and name in constants and constants[name].size and (
                    constants[name].min() < -2**31 or constants[name].max() >= 2**31) and not (
                    step.op in ("Add", "Sub", "Mul", "Where") and may_wrap(step)):
                raise Unsupported("an int64 constant that does not fit in int32")
        if step.dtype not in (I64, U8):
            continue
        source = known[step.inputs[0]][1]
        if step.op == "Cast" and source not in ((BOOL,) if step.dtype == U8 else (BOOL, I32, I64, U8)) and not (
                source == U32 and step.dtype == I64 and may_wrap(step)):
            raise Unsupported(f"a cast from {source} to {step.dtype}")
        fits = -2**31 <= bounds[step.output][0] and bounds[step.output][1] < 2**31
        if step.op in ("Add", "Sub", "Mul", "Neg", "Abs", "ReduceSum", "ReduceProd", "CumSum", "Pow", "Div") and not fits and not (
                may_wrap(by_output[step.output])):
            raise Unsupported(f"{step.op} in {step.dtype} whose result may not fit in int32")


def _stored_before_broadcast(steps: Sequence[Step]) -> list[str]:
    """The computed values that a step broadcasts to a much larger result.

    A runtime that fuses steps into one loop (jax-js) computes such a value again for every element of the result, unless
    it is told to store it. Views are looked through: what is stored is the value that they show.
    """
    by_output = {step.output: step for step in steps}
    stored: dict[str, None] = {}  # a set that keeps the order
    for step in steps:
        size = math.prod(step.shape)
        if size < STORED_MIN_ELEMENTS or step.op not in _ELEMENTWISE:
            continue
        for name in step.inputs:
            producer = by_output.get(name)
            while producer is not None and producer.op in _VIEWS:
                producer = by_output.get(producer.inputs[0])
            if producer is not None and math.prod(producer.shape) * STORED_MIN_RATIO <= size:
                stored[producer.output] = None
    return list(stored)


def _stored_against_copies(steps: Sequence[Step], stored: Set[str]) -> list[str]:
    """The computed values to store so that no fused expression has more than FUSED_NODES_LIMIT nodes, counted as if
    every shared subexpression were copied.

    jax-js 0.1.30 fuses steps into one expression, in which a subexpression shared by two inputs of a step often
    becomes two copies (`reindexGids` in its jit). Where two values update each other, as in leapfrog steps
    (p = p + f(q), q = q + p), the copies multiply at every step: 6 steps took 0.9 s to compile, 7 steps 6 s, and 8
    ran out of memory. A stored value is an input of the kernels that use it, so copying it costs nothing.

    Only a value used by two fused steps is copied, so only such values are stored. jax-js itself stores the inputs
    of a Concat and the results of a gather, so these need nothing. Storing more made each run slower: a scan of
    1,000 steps, whose Concat has 1,000 inputs, took 154 ms a run with all of them stored instead of 13 ms.
    """
    # How many steps that jax-js fuses with it use each value, looking through views: none for a Concat.
    fused_uses: dict[str, int] = {}
    for step in reversed(steps):
        for name in step.inputs:
            uses = fused_uses.get(step.output, 0) if step.op in _VIEWS else 0 if step.op == "Concat" else 1
            fused_uses[name] = fused_uses.get(name, 0) + uses
    nodes: dict[str, int] = {}  # computed value -> nodes of its expression, if shared subexpressions are copied
    chosen: dict[str, None] = {}  # a set that keeps the order
    for step in steps:
        if step.op == "Concat":
            nodes[step.output] = 1 + len(step.inputs)
            continue
        if 1 + sum(nodes.get(name, 1) for name in step.inputs) > FUSED_NODES_LIMIT:
            for name in step.inputs:
                if nodes.get(name, 1) > 1 and fused_uses.get(name, 0) > 1:
                    chosen[name] = None
                    nodes[name] = 1
        kept = step.op in _STORED_BY_JAX_JS or step.output in stored
        nodes[step.output] = 1 if kept else 1 + sum(nodes.get(name, 1) for name in step.inputs)
    return list(chosen)


def stored_values(steps: Sequence[Step]) -> list[str]:
    """The computed values that a runtime which fuses steps (jax-js) must compute once and keep in memory.

    They depend on all the steps, so they are found for the steps that run, after every change to the plan
    (`factor_sums`), and are not part of a `Plan`.
    """
    broadcast = _stored_before_broadcast(steps)
    return list(dict.fromkeys([*broadcast, *_stored_against_copies(steps, set(broadcast))]))


def _needed_steps(steps: Sequence[Step], outputs: Sequence[tuple[str, np.dtype]]) -> tuple[list[Step], set[str]]:
    """The steps that lead to the outputs, and the names of all values that these steps or the outputs use."""
    needed, kept = {name for name, _ in outputs}, []
    for step in reversed(steps):
        if step.output in needed:
            needed.update(step.inputs, step.attributes.get("constants", ()) if step.op == "Loop" else ())
            kept.append(step)
    return kept[::-1], needed


def factor_sums(plan: Plan) -> Plan:
    """The plan with sum(table * other) computed as sum(table) * other, where `other` is constant along the summed axes.

    memo multiplies two tables that share few axes and sums over one of them, so the products can be far more than the
    elements of the tables and of the result. Only the float64 sums of float32 products that jaxort writes are changed,
    and only for a runtime that has float64: in float32, sum(table) could overflow where no product does.

    The result may differ in the last bit, since the products are no longer rounded. It is inf or nan exactly where it was:
    a product is not finite only if that of the largest or of the smallest element of the table is not, and then the sum
    of these two is the sum of all: inf, or nan for inf - inf and 0 * inf. A nan in the table makes sum(table) nan.
    """
    by_output = {step.output: step for step in plan.steps}
    shapes = {name: array.shape for name, array in plan.constants.items()}
    shapes.update((step.output, step.shape) for step in plan.steps)
    steps: list[Step] = []

    def add(op: str, inputs: list[str], name: str, dtype: np.dtype, **attributes: Any) -> str:
        shape = np.broadcast_shapes(*(shapes[value] for value in inputs))
        if "axes" in attributes:
            shape = tuple(1 if axis in attributes["axes"] else size for axis, size in enumerate(shape))
        shapes[name] = shape
        steps.append(Step(op, inputs, name, attributes, shape, dtype))
        return name

    for step in plan.steps:
        factors = _table_and_factor(step, by_output, shapes)
        if factors is None:
            steps.append(step)
            continue
        table, other = factors
        axes, prefix = step.attributes["axes"], f"{step.output}_factored_"
        total = add("ReduceSum", [add("Cast", [table], prefix + "table", F64)], prefix + "total", F64, axes=axes)
        result = add("Mul", [total, add("Cast", [other], prefix + "other", F64)], prefix + "result", F64)
        extremes = []
        for op in ("ReduceMax", "ReduceMin"):
            extreme = add(op, [table], prefix + op, F32, axes=axes)
            product = add("Mul", [extreme, other], f"{prefix}{op}_product", F32)
            extremes.append(add("Cast", [product], f"{prefix}{op}_wide", F64))
        special = add("Add", extremes, prefix + "special", F64)
        not_finite = add("Or", [add("IsNaN", [special], prefix + "special_nan", BOOL),
                                add("IsInf", [special], prefix + "special_inf", BOOL)], prefix + "not_finite", BOOL)
        not_nan = add("Not", [add("IsNaN", [result], prefix + "result_nan", BOOL)], prefix + "not_nan", BOOL)
        use_special = add("And", [not_finite, not_nan], prefix + "use_special", BOOL)
        guarded = add("Where", [use_special, special, result], prefix + "guarded", F64)
        steps.append(Step("Reshape", [guarded], step.output, {}, step.shape, F64))
    steps, _ = _needed_steps(steps, plan.outputs)
    return dataclasses.replace(plan, steps=steps)


def _table_and_factor(step: Step, by_output: Mapping[str, Step],
                      shapes: Mapping[str, tuple[int, ...]]) -> tuple[str, str] | None:
    """(table, other) if `step` is a sum that `factor_sums` should change: over many more products than table elements."""
    cast = by_output.get(step.inputs[0]) if step.op == "ReduceSum" and step.dtype == F64 else None
    product = by_output.get(cast.inputs[0]) if cast is not None and cast.op == "Cast" else None
    if product is None or product.op != "Mul" or product.dtype != F32:
        return None
    size = math.prod(product.shape)
    if size < STORED_MIN_ELEMENTS or not all(name in shapes for name in product.inputs):
        return None
    left, right = product.inputs
    for table, other in ((left, right), (right, left)):
        if (len(shapes[table]) == len(shapes[other]) == len(product.shape)
                and all(shapes[other][axis] == 1 for axis in step.attributes["axes"])
                and math.prod(shapes[table]) * STORED_MIN_RATIO <= size):
            return table, other
    return None


def make_plan(model: Model, input_shapes: Mapping[str, tuple[int, ...]]) -> Plan:
    """The plan of `model` for inputs of these shapes (batch axis included). Raises `Unsupported`."""
    planner = _Planner(model, input_shapes)
    for node in model.nodes:
        planner.node(*node)
    # Drop what only led to shapes, then the constants that nothing uses any more.
    steps, needed = _needed_steps(planner.steps, model.outputs)
    for name, dtype in model.outputs:
        if dtype not in FEED_DTYPES:
            raise Unsupported(f"an output of dtype {dtype}")
    if any(0 in planner.shape(name) for step in steps for name in (*step.inputs, step.output)):
        raise Unsupported("an empty array")
    _check_wide(steps, planner.known, planner.constants)
    return Plan(steps, {name: array for name, array in planner.constants.items() if name in needed}, model.outputs,
                max((math.prod(step.shape) for step in steps), default=0))
