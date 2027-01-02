"""A small hand-written writer that serializes ONNX models to protobuf bytes, and a reader of what it writes.

Pyodide has no `onnx` package, so only the parts jaxort needs (nodes, constants, input/output types and shapes)
are written directly following the protobuf encoding rules. Field numbers follow onnx/onnx.proto (IR version 9).
`read_model` reads these fields back for `_plan.py`, which turns a model into steps for jax-js.
"""
from __future__ import annotations

import dataclasses
import struct
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

IR_VERSION = 9
OPSET = 18

# TensorProto.DataType
FLOAT, UINT8, INT8, INT32, INT64, BOOL, DOUBLE, UINT32 = 1, 2, 3, 6, 7, 9, 11, 12
DTYPE_TO_ONNX = {
    np.dtype("float32"): FLOAT,
    np.dtype("int32"): INT32,
    np.dtype("uint32"): UINT32,
    np.dtype("int64"): INT64,
    np.dtype("bool"): BOOL,
    np.dtype("uint8"): UINT8,
    np.dtype("int8"): INT8,
    np.dtype("float64"): DOUBLE,
}
ONNX_TO_DTYPE = {v: k for k, v in DTYPE_TO_ONNX.items()}

# A node: (op_type, input names, output names, attributes). A graph input or output: (name, element type, dims),
# where each dim is a size or a symbolic name such as "B".
type Node = tuple[str, list[str], list[str], dict[str, Any]]
type ValueInfo = tuple[str, int, list[int | str]]

# AttributeProto.AttributeType
_A_FLOAT, _A_INT, _A_STRING, _A_GRAPH, _A_FLOATS, _A_INTS = 1, 2, 3, 5, 6, 7


# ---------------------------------------------------------------- protobuf encoding


# Protobuf base-128 integer: 7 bits per byte, low bits first; the high bit means "more follows".
def _varint(value: int) -> bytes:
    value &= (1 << 64) - 1  # negative int64 values are 10 bytes in two's complement
    encoded = bytearray()
    while True:
        low_bits = value & 0x7F
        value >>= 7
        if value:
            encoded.append(low_bits | 0x80)
        else:
            encoded.append(low_bits)
            return bytes(encoded)


# Field tag = field number and wire type (0 varint, 2 length-delimited, 5 fixed 32-bit).
def _key(field: int, wire_type: int) -> bytes:
    return _varint((field << 3) | wire_type)


# Encoders for one field each: integer, bytes / string / sub-message, and float.
def _int(field: int, value: int | np.integer) -> bytes:
    return _key(field, 0) + _varint(int(value))


def _bytes(field: int, data: bytes | str) -> bytes:
    if isinstance(data, str):
        data = data.encode()
    return _key(field, 2) + _varint(len(data)) + data


def _float(field: int, value: float | np.floating) -> bytes:
    return _key(field, 5) + struct.pack("<f", float(value))


# ---------------------------------------------------------------- ONNX messages


def tensor(name: str, array: np.ndarray) -> bytes:
    """TensorProto (a constant). Values go into raw_data in little-endian order."""
    array = np.array(array, order="C")  # ascontiguousarray would turn a 0-d array into a 1-d one
    onnx_type = DTYPE_TO_ONNX[array.dtype]
    # TensorProto fields: 1 dims, 2 data_type, 8 name, 9 raw_data.
    message = b"".join(_int(1, size) for size in array.shape)
    message += _int(2, onnx_type) + _bytes(8, name)
    message += _bytes(9, array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes())
    return message


class SubGraph:
    """Body graph of a Loop / If (nodes and inputs/outputs only; constants are referenced by name from the outer graph)."""

    def __init__(self, nodes: list[Node], inputs: list[ValueInfo], outputs: list[ValueInfo], name: str = "body") -> None:
        self.nodes, self.inputs, self.outputs, self.name = nodes, inputs, outputs, name


# AttributeProto fields: 1 name, 2 f, 3 i, 4 s, 6 g, 7 floats, 8 ints, 20 type.
# The attribute type is chosen from the Python type of the value.
def _attribute(name: str, value: Any) -> bytes:
    message = _bytes(1, name)
    if isinstance(value, SubGraph):
        body = graph(value.nodes, [], value.inputs, value.outputs, value.name)
        return message + _bytes(6, body) + _int(20, _A_GRAPH)
    if isinstance(value, (bool, int, np.integer)):
        return message + _int(3, value) + _int(20, _A_INT)
    if isinstance(value, (float, np.floating)):
        return message + _float(2, value) + _int(20, _A_FLOAT)
    if isinstance(value, (str, bytes)):
        return message + _bytes(4, value) + _int(20, _A_STRING)
    if isinstance(value, (list, tuple)):
        if all(isinstance(item, (int, np.integer)) for item in value):
            return message + b"".join(_int(8, item) for item in value) + _int(20, _A_INTS)
        return message + b"".join(_float(7, item) for item in value) + _int(20, _A_FLOATS)
    raise TypeError(f"cannot serialize value {value!r} of ONNX attribute {name}")


# NodeProto fields: 1 input, 2 output, 4 op_type, 5 attribute (sorted for stable bytes).
def node(op_type: str, inputs: Sequence[str], outputs: Sequence[str], attrs: dict[str, Any] | None = None) -> bytes:
    message = b"".join(_bytes(1, input_name) for input_name in inputs)
    message += b"".join(_bytes(2, output_name) for output_name in outputs)
    message += _bytes(4, op_type)
    for attr_name, attr_value in sorted((attrs or {}).items()):
        message += _bytes(5, _attribute(attr_name, attr_value))
    return message


def value_info(name: str, elem_type: int, dims: Sequence[int | str]) -> bytes:
    """ValueInfoProto. Each element of dims is an int (a size) or a str (a symbolic size such as "B")."""
    shape = b""
    # Dimension: field 1 is a fixed size (dim_value), field 2 a symbolic name (dim_param).
    for size in dims:
        dimension = _bytes(2, size) if isinstance(size, str) else _int(1, size)
        shape += _bytes(1, dimension)
    tensor_type = _int(1, elem_type) + _bytes(2, shape)
    return _bytes(1, name) + _bytes(2, _bytes(1, tensor_type))


def graph(nodes: Sequence[Node], initializers: Sequence[tuple[str, np.ndarray]], inputs: Sequence[ValueInfo],
          outputs: Sequence[ValueInfo], name: str = "jaxort") -> bytes:
    """Bytes of a GraphProto."""
    # GraphProto fields: 1 node, 2 name, 5 initializer, 11 input, 12 output.
    message = b"".join(_bytes(1, node(*item)) for item in nodes)
    message += _bytes(2, name)
    message += b"".join(_bytes(5, tensor(item, array)) for item, array in initializers)
    message += b"".join(_bytes(11, value_info(*info)) for info in inputs)
    message += b"".join(_bytes(12, value_info(*info)) for info in outputs)
    return message


def model(nodes: Sequence[Node], initializers: Sequence[tuple[str, np.ndarray]], inputs: Sequence[ValueInfo],
          outputs: Sequence[ValueInfo], name: str = "jaxort") -> bytes:
    """Build the bytes of a ModelProto.

    nodes: [(op_type, inputs, outputs, attrs)], initializers: [(name, ndarray)],
    inputs / outputs: [(name, elem_type, dims)]. Attribute values may also be a SubGraph (body of a Loop / If).
    """
    graph_bytes = graph(nodes, initializers, inputs, outputs, name)
    # ModelProto fields: 1 ir_version, 2 producer_name, 7 graph, 8 opset_import.
    # The empty domain name means the default ONNX operator set.
    opset = _bytes(1, "") + _int(2, OPSET)
    return (
        _int(1, IR_VERSION)
        + _bytes(2, "jaxort")
        + _bytes(7, graph_bytes)
        + _bytes(8, opset)
    )


# ---------------------------------------------------------------- reading (for _plan.py)


@dataclasses.dataclass(frozen=True)
class Model:
    """The parts of a ModelProto that jaxort writes."""

    nodes: list[Node]
    constants: dict[str, np.ndarray]
    inputs: list[tuple[str, np.dtype]]
    outputs: list[tuple[str, np.dtype]]
    # the declared dims of the inputs and outputs: sizes, or "B" for the batch axis
    dims: dict[str, list[int | str]] = dataclasses.field(default_factory=dict)


def _read_varint(data: bytes, position: int) -> tuple[int, int]:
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
        tag, position = _read_varint(data, position)
        wire_type = tag & 7
        if wire_type == 0:
            value, position = _read_varint(data, position)
            yield tag >> 3, value - (1 << 64) if value >> 63 else value
            continue
        if wire_type == 2:
            size, position = _read_varint(data, position)
        elif wire_type == 5:
            size = 4
        else:
            raise ValueError(f"unexpected protobuf wire type {wire_type}")
        yield tag >> 3, data[position:position + size]
        position += size


def _read_tensor(data: bytes) -> tuple[str, np.ndarray]:
    dims, dtype, name, raw = [], np.dtype("float32"), "", b""
    for field, value in _fields(data):
        if field == 1:
            dims.append(value)
        elif field == 2:
            dtype = ONNX_TO_DTYPE[value]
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
    return fields[1].decode(), ONNX_TO_DTYPE[tensor_type[1]]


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
    """Read a model written by `model` (not any ONNX model: only the fields that it writes)."""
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
