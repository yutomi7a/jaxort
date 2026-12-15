"""Check that the hand-written protobuf writer (jaxort._onnx) produces valid models that the onnx package can read."""
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest

import jaxort
import jaxort.numpy as jnp
from jaxort import _onnx


# Known protobuf encodings, including a negative number.
def test_varint():
    assert _onnx._varint(0) == b"\x00"
    assert _onnx._varint(1) == b"\x01"
    assert _onnx._varint(300) == b"\xac\x02"
    assert _onnx._varint(-1) == b"\xff" * 9 + b"\x01"


# Build the same model with our writer and with the official onnx helpers and compare them.
def test_model_matches_onnx_helper():
    from onnx import TensorProto, helper, numpy_helper

    constant = np.arange(6, dtype=np.float32).reshape(2, 3)
    nodes: list[tuple[str, list[str], list[str], dict[str, Any]]] = [
        ("Add", ["x", "c"], ["y"], {}),
        ("ReduceSum", ["y", "ax"], ["z"], {"keepdims": 0}),
        ("Transpose", ["y"], ["t"], {"perm": [0, 2, 1]}),
    ]
    initializers = [("c", constant), ("ax", np.array([1], dtype=np.int64))]
    inputs = [("x", _onnx.FLOAT, ["B", 2, 3])]
    outputs = [("z", _onnx.FLOAT, ["B", 3]), ("t", _onnx.FLOAT, ["B", 3, 2])]
    ours = onnx.load_from_string(_onnx.model(nodes, initializers, inputs, outputs))
    onnx.checker.check_model(ours, full_check=True)

    ref_graph = helper.make_graph(
        [helper.make_node(op_type, node_inputs, node_outputs, **left) for op_type, node_inputs, node_outputs, left in nodes],
        "jaxort",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 2, 3])],
        [helper.make_tensor_value_info("z", TensorProto.FLOAT, ["B", 3]),
         helper.make_tensor_value_info("t", TensorProto.FLOAT, ["B", 3, 2])],
        [numpy_helper.from_array(left, name) for name, left in initializers],
    )
    reference_model = helper.make_model(ref_graph, opset_imports=[helper.make_opsetid("", _onnx.OPSET)])
    assert ours.ir_version == _onnx.IR_VERSION
    assert ours.opset_import[0].version == reference_model.opset_import[0].version
    assert ours.graph.input == reference_model.graph.input
    assert ours.graph.output == reference_model.graph.output
    for left, right in zip(ours.graph.node, reference_model.graph.node):
        assert (left.op_type, list(left.input), list(left.output)) == (right.op_type, list(right.input), list(right.output))
        assert {attribute.name: onnx.helper.get_attribute_value(attribute) for attribute in left.attribute} == \
               {attribute.name: onnx.helper.get_attribute_value(attribute) for attribute in right.attribute}
    for left, right in zip(ours.graph.initializer, reference_model.graph.initializer):
        np.testing.assert_array_equal(onnx.numpy_helper.to_array(left), onnx.numpy_helper.to_array(right))


# Constants of every dtype must survive the round trip.
@pytest.mark.parametrize("dtype", ["float32", "int32", "int64", "bool"])
def test_initializer_dtypes(dtype):
    array = (np.arange(5) % 2).astype(dtype)
    tensor_proto = onnx.TensorProto()
    tensor_proto.ParseFromString(_onnx.tensor("a", array))
    np.testing.assert_array_equal(onnx.numpy_helper.to_array(tensor_proto), array)


# A model recorded by jit passes the onnx checker and runs with a batch of 2.
def test_traced_model_is_valid_onnx():
    func = jaxort.jit(lambda left, right: jnp.where(left > right, jnp.exp(left), jnp.log(right + 1)) * jnp.arange(4))
    data = func.export_onnx(np.float32(1.0), np.float32(2.0))
    model = onnx.load_from_string(data)
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    result = np.asarray(session.run(None, {"x0": np.array([1.0, 3.0], np.float32), "x1": np.array([2.0, 2.0], np.float32)})[0])
    expected = np.stack([np.log(3.0) * np.arange(4), np.exp(3.0) * np.arange(4)])
    np.testing.assert_allclose(result, expected, rtol=1e-6)
