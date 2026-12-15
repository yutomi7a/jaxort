"""A small hand-written writer that serializes ONNX models to protobuf bytes.

Pyodide has no `onnx` package, so only the parts jaxort needs (nodes, constants, input/output types and shapes)
are written directly following the protobuf encoding rules. Field numbers follow onnx/onnx.proto (IR version 9).
"""
from __future__ import annotations

import struct
from collections.abc import Sequence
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
