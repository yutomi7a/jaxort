"""Plans for jax-js (`_plan.py`): reading a model back, shapes, and what is refused. The browser tests run them."""
import numpy as np
import onnx
import onnxruntime
import pytest

import jaxort
import jaxort.numpy as jnp
from jaxort import _onnx, _plan

F32, I32, I64 = _onnx.FLOAT, _onnx.INT32, _onnx.INT64


def memo_like(probabilities, scale):
    """A normalization with 0 / 0, indexing and reductions, as in a memo model."""
    normalized = jnp.nan_to_num(probabilities / probabilities.sum(axis=0, keepdims=True))
    chosen = normalized[jnp.array([1, 0, -1])]
    return jnp.exp(scale * chosen).sum(axis=1), jnp.argmax(chosen, axis=0), chosen.T > 0.5


ARGUMENTS = (np.arange(12, dtype=np.float32).reshape(3, 4) * np.array([0, 1, 1, 1], np.float32), np.float32(2.0))


def make(function, *arguments, batch=1):
    data = jaxort.jit(function).export_onnx(*arguments)
    shapes = {f"x{index}": (batch, *np.shape(value)) for index, value in enumerate(arguments)}
    return data, _plan.make_plan(_plan.read_model(data), shapes)


def test_reader_agrees_with_onnx():
    data, _ = make(memo_like, *ARGUMENTS)
    model, expected = _plan.read_model(data), onnx.load_from_string(data).graph
    assert [node[:3] for node in model.nodes] == [(node.op_type, list(node.input), list(node.output)) for node in expected.node]
    for node, reference in zip(model.nodes, expected.node, strict=True):
        assert node[3] == {item.name: onnx.helper.get_attribute_value(item) for item in reference.attribute}
    assert list(model.constants) == [tensor.name for tensor in expected.initializer]
    for tensor in expected.initializer:
        array = onnx.numpy_helper.to_array(tensor)
        assert model.constants[tensor.name].dtype == array.dtype
        np.testing.assert_array_equal(model.constants[tensor.name], array)
    assert [name for name, _ in model.inputs] == [value.name for value in expected.input]


@pytest.mark.parametrize("batch", [1, 3])
def test_shapes_and_dtypes_are_those_onnxruntime_computes(batch):
    data, plan = make(memo_like, *ARGUMENTS, batch=batch)
    model = onnx.load_from_string(data)
    kept = {output.name for output in model.graph.output}
    model.graph.output.extend(onnx.ValueInfoProto(name=step.output) for step in plan.steps if step.output not in kept)
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    feeds = {f"x{index}": np.stack([value] * batch) for index, value in enumerate(ARGUMENTS)}
    results = [np.asarray(result) for result in session.run(None, feeds)]
    computed = dict(zip([output.name for output in session.get_outputs()], results, strict=True))
    for step in plan.steps:
        assert (step.shape, step.dtype) == (computed[step.output].shape, computed[step.output].dtype), step


def test_shapes_and_indices_are_computed_ahead():
    # memo maps over its grid with vmap: the grid is repeated to the batch size of the input and used as an index.
    data, plan = make(lambda table: jaxort.vmap(lambda index: table[index])(jnp.arange(-1, 2)), ARGUMENTS[0])
    nodes = _plan.read_model(data).nodes
    assert "Shape" in {node[0] for node in nodes} and len(plan.steps) < len(nodes)
    assert not [step for step in plan.steps if step.dtype == _plan.I64]
    (gather,) = [step for step in plan.steps if step.op in ("Gather", "GatherND")]
    assert gather.inputs[1] in plan.constants


def test_integer_division_folds_towards_zero():
    left, right = np.array([7, -7, 7, -7, 6], np.int32), np.array([2, 2, -2, -2, 3], np.int32)
    np.testing.assert_array_equal(_plan._truncated_divide(left, right), [3, -3, -3, 3, 2])


def plan_of(nodes, constants, inputs, outputs, **shapes):
    return _plan.make_plan(_plan.read_model(_onnx.model(nodes, constants, inputs, outputs)), shapes)


# x * 65536 does not fit in int32 for x = 65536: fine if the result is cast back to int32 (it wraps in int64 too), but
# not if it is compared or becomes a float.
@pytest.mark.parametrize(("last", "dtype", "accepted"), [
    (("Cast", ["product"], ["y"], {"to": I32}), I32, True),
    (("Cast", ["product"], ["y"], {"to": F32}), F32, False),
    (("Less", ["product", "wide"], ["y"], {}), _onnx.BOOL, False),
])
def test_int64_that_may_not_fit_is_refused(last, dtype, accepted):
    nodes = [("Cast", ["x"], ["wide"], {"to": I64}), ("Mul", ["wide", "factor"], ["product"], {}), last]
    arguments = (nodes, [("factor", np.array(65536, np.int64))], [("x", I32, ["B"])], [("y", dtype, ["B"])])
    if accepted:
        assert [step.op for step in plan_of(*arguments, x=(2,)).steps] == ["Cast", "Mul", "Cast"]
    else:
        with pytest.raises(_plan.Unsupported, match="may not fit in int32"):
            plan_of(*arguments, x=(2,))


def broadcast_table(size):
    """A table of `size` elements that is normalized, seen through views, and multiplied into a size x size grid."""
    def function(x):
        table = jnp.exp(x) / jnp.exp(x).sum()
        return (table.reshape(size, 1) * jnp.sin(x).reshape(1, size)).sum(axis=0)
    return make(function, np.zeros(size, np.float32))[1]


def test_values_broadcast_to_a_large_grid_are_stored():
    plan = broadcast_table(100)  # 10,000 products
    by_output = {step.output: step for step in plan.steps}
    assert [by_output[name].op for name in plan.stored] == ["Div", "Sin"]  # not the views of them


def test_values_are_not_stored_for_small_or_equal_sizes():
    assert broadcast_table(99).stored == []  # 9,801 products
    # No broadcast: each value is used once per element.
    assert make(lambda x: jnp.sin(jnp.exp(x)) * jnp.cos(x), np.zeros(20_000, np.float32))[1].stored == []


def test_loops_and_empty_arrays_are_refused():
    def loop(x):
        return jaxort.lax.fori_loop(0, 3, lambda _, value: value * 2, x)

    with pytest.raises(_plan.Unsupported, match="Loop"):
        make(loop, np.float32(1.0))
    with pytest.raises(_plan.Unsupported, match="empty"):
        make(lambda x: x + 1, np.zeros((0, 2), np.float32))
