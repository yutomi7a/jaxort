"""A small hand-written writer that serializes ONNX models to protobuf bytes.

Pyodide has no `onnx` package, so only the parts jaxort needs (nodes, constants, input/output types and shapes)
are written directly following the protobuf encoding rules. Field numbers follow onnx/onnx.proto (IR version 9).
"""
import struct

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

# AttributeProto.AttributeType
_A_FLOAT, _A_INT, _A_STRING, _A_GRAPH, _A_FLOATS, _A_INTS = 1, 2, 3, 5, 6, 7


# ---------------------------------------------------------------- protobuf encoding


def _varint(n):
    n &= (1 << 64) - 1  # negative int64 values are 10 bytes in two's complement
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(field, wire):
    return _varint((field << 3) | wire)


def _int(field, n):
    return _key(field, 0) + _varint(int(n))


def _bytes(field, data):
    if isinstance(data, str):
        data = data.encode()
    return _key(field, 2) + _varint(len(data)) + data


def _float(field, x):
    return _key(field, 5) + struct.pack("<f", float(x))


# ---------------------------------------------------------------- ONNX messages


def tensor(name, arr):
    """TensorProto (a constant). Values go into raw_data in little-endian order."""
    arr = np.array(arr, order="C")  # ascontiguousarray would turn a 0-d array into a 1-d one
    dt = DTYPE_TO_ONNX[arr.dtype]
    out = b"".join(_int(1, d) for d in arr.shape)
    out += _int(2, dt) + _bytes(8, name)
    out += _bytes(9, arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes())
    return out


class SubGraph:
    """Body graph of a Loop / If (nodes and inputs/outputs only; constants are referenced by name from the outer graph)."""

    def __init__(self, nodes, inputs, outputs, name="body"):
        self.nodes, self.inputs, self.outputs, self.name = nodes, inputs, outputs, name


def _attribute(name, value):
    out = _bytes(1, name)
    if isinstance(value, SubGraph):
        g = graph(value.nodes, [], value.inputs, value.outputs, value.name)
        return out + _bytes(6, g) + _int(20, _A_GRAPH)
    if isinstance(value, bool) or isinstance(value, (int, np.integer)):
        return out + _int(3, value) + _int(20, _A_INT)
    if isinstance(value, (float, np.floating)):
        return out + _float(2, value) + _int(20, _A_FLOAT)
    if isinstance(value, (str, bytes)):
        return out + _bytes(4, value) + _int(20, _A_STRING)
    if isinstance(value, (list, tuple)):
        if all(isinstance(v, (int, np.integer)) for v in value):
            return out + b"".join(_int(8, v) for v in value) + _int(20, _A_INTS)
        return out + b"".join(_float(7, v) for v in value) + _int(20, _A_FLOATS)
    raise TypeError(f"cannot serialize value {value!r} of ONNX attribute {name}")


def node(op_type, inputs, outputs, attrs=None):
    out = b"".join(_bytes(1, i) for i in inputs)
    out += b"".join(_bytes(2, o) for o in outputs)
    out += _bytes(4, op_type)
    for k, v in sorted((attrs or {}).items()):
        out += _bytes(5, _attribute(k, v))
    return out


def value_info(name, elem_type, dims):
    """ValueInfoProto. Each element of dims is an int (a size) or a str (a symbolic size such as "B")."""
    shape = b""
    for d in dims:
        dim = _bytes(2, d) if isinstance(d, str) else _int(1, d)
        shape += _bytes(1, dim)
    tensor_type = _int(1, elem_type) + _bytes(2, shape)
    return _bytes(1, name) + _bytes(2, _bytes(1, tensor_type))


def graph(nodes, initializers, inputs, outputs, name="jaxort"):
    """Bytes of a GraphProto."""
    out = b"".join(_bytes(1, node(*n)) for n in nodes)
    out += _bytes(2, name)
    out += b"".join(_bytes(5, tensor(n, a)) for n, a in initializers)
    out += b"".join(_bytes(11, value_info(*v)) for v in inputs)
    out += b"".join(_bytes(12, value_info(*v)) for v in outputs)
    return out


def model(nodes, initializers, inputs, outputs, name="jaxort"):
    """Build the bytes of a ModelProto.

    nodes: [(op_type, inputs, outputs, attrs)], initializers: [(name, ndarray)],
    inputs / outputs: [(name, elem_type, dims)]. Attribute values may also be a SubGraph (body of a Loop / If).
    """
    graph_ = graph(nodes, initializers, inputs, outputs, name)
    opset = _bytes(1, "") + _int(2, OPSET)
    return (
        _int(1, IR_VERSION)
        + _bytes(2, "jaxort")
        + _bytes(7, graph_)
        + _bytes(8, opset)
    )
