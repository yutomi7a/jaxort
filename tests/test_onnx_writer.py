"""Check that the hand-written protobuf writer (jaxort._onnx) produces valid models that the onnx package can read."""
import numpy as np
import onnx
import onnxruntime as ort
import pytest

import jaxort
import jaxort.numpy as jnp
from jaxort import _onnx


def test_varint():
    assert _onnx._varint(0) == b"\x00"
    assert _onnx._varint(1) == b"\x01"
    assert _onnx._varint(300) == b"\xac\x02"
    assert _onnx._varint(-1) == b"\xff" * 9 + b"\x01"


def test_model_matches_onnx_helper():
    from onnx import TensorProto, helper, numpy_helper

    c = np.arange(6, dtype=np.float32).reshape(2, 3)
    nodes = [
        ("Add", ["x", "c"], ["y"], {}),
        ("ReduceSum", ["y", "ax"], ["z"], {"keepdims": 0}),
        ("Transpose", ["y"], ["t"], {"perm": [0, 2, 1]}),
    ]
    inits = [("c", c), ("ax", np.array([1], dtype=np.int64))]
    inputs = [("x", _onnx.FLOAT, ["B", 2, 3])]
    outputs = [("z", _onnx.FLOAT, ["B", 3]), ("t", _onnx.FLOAT, ["B", 3, 2])]
    ours = onnx.load_from_string(_onnx.model(nodes, inits, inputs, outputs))
    onnx.checker.check_model(ours, full_check=True)

    ref_graph = helper.make_graph(
        [helper.make_node(op, i, o, **a) for op, i, o, a in nodes],
        "jaxort",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 2, 3])],
        [helper.make_tensor_value_info("z", TensorProto.FLOAT, ["B", 3]),
         helper.make_tensor_value_info("t", TensorProto.FLOAT, ["B", 3, 2])],
        [numpy_helper.from_array(a, n) for n, a in inits],
    )
    ref = helper.make_model(ref_graph, opset_imports=[helper.make_opsetid("", _onnx.OPSET)])
    assert ours.ir_version == _onnx.IR_VERSION
    assert ours.opset_import[0].version == ref.opset_import[0].version
    assert ours.graph.input == ref.graph.input
    assert ours.graph.output == ref.graph.output
    for a, b in zip(ours.graph.node, ref.graph.node):
        assert (a.op_type, list(a.input), list(a.output)) == (b.op_type, list(b.input), list(b.output))
        assert {x.name: onnx.helper.get_attribute_value(x) for x in a.attribute} == \
               {x.name: onnx.helper.get_attribute_value(x) for x in b.attribute}
    for a, b in zip(ours.graph.initializer, ref.graph.initializer):
        np.testing.assert_array_equal(onnx.numpy_helper.to_array(a), onnx.numpy_helper.to_array(b))


@pytest.mark.parametrize("dtype", ["float32", "int32", "int64", "bool"])
def test_initializer_dtypes(dtype):
    arr = (np.arange(5) % 2).astype(dtype)
    t = onnx.TensorProto()
    t.ParseFromString(_onnx.tensor("a", arr))
    np.testing.assert_array_equal(onnx.numpy_helper.to_array(t), arr)


def test_traced_model_is_valid_onnx():
    f = jaxort.jit(lambda a, b: jnp.where(a > b, jnp.exp(a), jnp.log(b + 1)) * jnp.arange(4))
    data = f.export_onnx(np.float32(1.0), np.float32(2.0))
    model = onnx.load_from_string(data)
    onnx.checker.check_model(model, full_check=True)
    sess = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"x0": np.array([1.0, 3.0], np.float32), "x1": np.array([2.0, 2.0], np.float32)})[0]
    expected = np.stack([np.log(3.0) * np.arange(4), np.exp(3.0) * np.arange(4)])
    np.testing.assert_allclose(out, expected, rtol=1e-6)
