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


# A flat index i * 7 + j in int64 that is compared (a one-hot match): it fits in int32 when i and j were brought into
# [0, 6] by Max and Min first (see _plan._integer_bounds), and may not otherwise.
@pytest.mark.parametrize("clamped", [True, False])
def test_int64_values_with_known_bounds_are_planned(clamped):
    names = {"i": "i_low", "j": "j_low"} if clamped else {"i": "wide_i", "j": "wide_j"}
    nodes = [("Cast", ["i"], ["wide_i"], {"to": I64}), ("Cast", ["j"], ["wide_j"], {"to": I64}),
             ("Max", ["wide_i", "zero"], ["i_high"], {}), ("Min", ["i_high", "six"], ["i_low"], {}),
             ("Max", ["wide_j", "zero"], ["j_high"], {}), ("Min", ["j_high", "six"], ["j_low"], {}),
             ("Mul", [names["i"], "seven"], ["row"], {}), ("Add", ["row", names["j"]], ["flat"], {}),
             ("Equal", ["flat", "slots"], ["y"], {})]
    constants = [("zero", np.array(0, np.int64)), ("six", np.array(6, np.int64)), ("seven", np.array(7, np.int64)),
                 ("slots", np.arange(49, dtype=np.int64))]
    arguments = (nodes, constants, [("i", I32, ["B"]), ("j", I32, ["B"])], [("y", _onnx.BOOL, ["B", 49])])
    if clamped:
        assert "Mul" in [step.op for step in plan_of(*arguments, i=(1,), j=(1,)).steps]
    else:
        with pytest.raises(_plan.Unsupported, match="Mul in int64"):
            plan_of(*arguments, i=(1,), j=(1,))


# x.at[i, j].set matches the clamped flat index with each slot, and the gradient of x[i, j] does the same.
@pytest.mark.parametrize("function", [lambda x, i, j: x.at[i, j].set(0.0), jaxort.grad(lambda x, i, j: x[i, j] ** 2)],
                         ids=["at_set", "grad"])
def test_indices_on_several_axes_are_planned(function):
    make(function, np.arange(12, dtype=np.float32).reshape(3, 4), np.int32(1), np.int32(-9))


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


def run_with_numpy(plan, **feeds):
    """The outputs of a plan that has only the operators below."""
    reductions = {"ReduceSum": np.sum, "ReduceMax": np.max, "ReduceMin": np.min}
    values = {**plan.constants, **feeds}
    with np.errstate(all="ignore"):
        for step in plan.steps:
            inputs = [values[name] for name in step.inputs]
            if step.op == "Reshape":
                result = inputs[0].reshape(step.shape)
            elif step.op in reductions:
                result = reductions[step.op](inputs[0], axis=tuple(step.attributes["axes"])).reshape(step.shape)
            else:
                functions = {**_plan._FOLD, "IsInf": np.isinf, "Cast": lambda x, dtype=step.dtype: x.astype(dtype)}
                result = functions[step.op](*inputs)
            assert (result.shape, result.dtype) == (step.shape, step.dtype), step
            values[step.output] = result
    return [values[name] for name, _ in plan.outputs]


SPECIAL = np.array([0, 1, -1, 3e38, -3e38, 1e-30, np.inf, -np.inf, np.nan], np.float32)


def test_factored_sums_are_inf_and_nan_where_the_sums_were():
    # Every row of three special values, times every special value.
    rows = np.stack(np.meshgrid(SPECIAL, SPECIAL, SPECIAL, indexing="ij"), axis=-1).reshape(-1, 3)
    plan = make(lambda table, other: (table.reshape(-1, 1, 3) * other.reshape(1, -1, 1)).sum(axis=2), rows, SPECIAL)[1]
    factored = _plan.factor_sums(plan)
    size = len(rows) * len(SPECIAL) * 3
    assert plan.largest == size and max(np.prod(step.shape) for step in factored.steps) == size // 3
    feeds = {"x0": rows[None], "x1": SPECIAL[None]}
    (expected,), (got,) = run_with_numpy(plan, **feeds), run_with_numpy(factored, **feeds)
    assert np.isnan(expected).any() and np.isposinf(expected).any() and np.isneginf(expected).any()
    np.testing.assert_array_equal(np.where(np.isfinite(got), 0, got), np.where(np.isfinite(expected), 0, expected))
    finite = np.isfinite(expected)
    np.testing.assert_allclose(got[finite], expected[finite], rtol=3e-7, atol=0)


def test_only_sums_with_a_constant_factor_and_a_small_table_are_factored():
    table, other = np.ones((100, 20), np.float32), np.ones(100, np.float32)

    def sums(table, other):
        products = table.reshape(100, 1, 20) * other.reshape(1, 100, 1)
        return products.sum(axis=0), products.sum(axis=2), products.sum(axis=(0, 1))

    plan = make(sums, table, other)[1]
    factored = _plan.factor_sums(plan)  # axis 0 and axis 2, but both factors vary along (0, 1)
    assert sum(step.output.endswith("_total") for step in factored.steps) == 2
    for got, expected in zip(run_with_numpy(factored, x0=table[None], x1=other[None]),
                             run_with_numpy(plan, x0=table[None], x1=other[None]), strict=True):
        np.testing.assert_array_equal(got, expected)
    # Nothing to gain: as many products as table elements, few products, or a factor that varies along the axis.
    for function, arguments in [
        (lambda x, y: (x.reshape(200, 100) * y.reshape(200, 1)).sum(axis=1), (np.ones(20_000, np.float32), np.ones(200, np.float32))),
        (lambda x, y: (x.reshape(9, 1, 9) * y.reshape(1, 9, 1)).sum(axis=2), (np.ones(81, np.float32), np.ones(9, np.float32))),
        (lambda x, y: (x.reshape(100, 1, 20) * y.reshape(1, 100, 20)).sum(axis=2), (table, table)),
    ]:
        plan = make(function, *arguments)[1]
        assert _plan.factor_sums(plan).steps == plan.steps


# TopK (jax.random.permutation, shuffle and choice with replace=False) is a step for its indices, and a gather for its
# values where they are used. permutation sorts uint32 keys shifted into int32: an int64 composite key * n + position
# would not fit in the int32 of jax-js.
@pytest.mark.parametrize(("function", "largest"), [
    (lambda key: jaxort.random.permutation(key, 5), 0), (lambda key: jaxort.random.permutation(key, jnp.arange(6.0).reshape(2, 3), axis=1), 0),
    (lambda key: jaxort.random.choice(key, 5, (2,), replace=False, p=jnp.full(5, 0.2)), 1)],
    ids=["permutation", "shuffle", "choice"])
def test_top_k_is_planned(function, largest):
    plan = make(function, np.asarray(jaxort.random.PRNGKey(0)))[1]
    (step,) = [step for step in plan.steps if step.op == "TopK"]
    assert step.attributes["largest"] == largest and step.dtype == np.int64


# jnp.sort and argsort are TopK of the smallest along their axis: floats twice (the second moves nan behind inf).
@pytest.mark.parametrize(("value", "sorts"), [(np.array([[2.0, np.nan], [-0.0, 1.0]], np.float32), 2),
                                              (np.array([[3, -1], [0, 2]], np.int32), 1),
                                              (np.array([[2**31, 1], [0, 5]], np.uint32), 1)], ids=["float32", "int32", "uint32"])
@pytest.mark.parametrize("function", [lambda x: jnp.sort(x, axis=0), lambda x: jnp.argsort(x, descending=True)],
                         ids=["sort", "argsort"])
def test_sorts_are_planned(function, value, sorts):
    plan = make(function, value)[1]
    steps = [step for step in plan.steps if step.op == "TopK"]
    assert len(steps) == sorts and all(step.attributes["largest"] == 0 for step in steps)


def test_top_k_values_are_gathered():
    nodes = [("TopK", ["x", "k"], ["values", "indices"], {"axis": -1, "largest": 1, "sorted": 1})]
    arguments = (nodes, [("k", np.array([2], np.int64))], [("x", F32, ["B", 5])], [("values", F32, ["B", 2])])
    assert [step.op for step in plan_of(*arguments, x=(1, 5)).steps] == ["TopK", "GatherElements"]
    unsorted = [("TopK", ["x", "k"], ["values", "indices"], {"axis": -1, "largest": 1, "sorted": 0})]
    with pytest.raises(_plan.Unsupported, match="does not sort"):
        plan_of(unsorted, *arguments[1:], x=(1, 5))


# A Loop with a known number of iterations is unrolled: the body once per iteration, with the iteration as a constant.
# Per-iteration outputs are stacked along the first axis (B, the batch, comes second in a Loop), nested loops are
# unrolled within, and the gradient's Loop too.
@pytest.mark.parametrize(("function", "shape"), [
    (lambda x: jaxort.lax.fori_loop(0, 3, lambda i, value: value * 2 + i, x), (1, 4)),
    (lambda x: jaxort.lax.scan(lambda carry, value: (carry + value, carry * value), 0.0, x)[1], (1, 4)),
    (lambda x: jaxort.lax.fori_loop(0, 2, lambda i, value: jaxort.lax.fori_loop(0, 3, lambda j, inner: inner + i * j, value), x), (1, 4)),
    (lambda x: jaxort.grad(lambda v: jaxort.lax.scan(lambda carry, value: (carry * value, carry), 1.0, v)[0])(x), (1, 4)),
    (lambda x: jnp.linalg.cholesky(jnp.eye(4) * 2 + x[:, None] * x[None, :] * 0.1), (1, 4, 4))],
    ids=["fori_loop", "scan", "nested", "grad", "cholesky"])
def test_counted_loops_are_unrolled(function, shape):
    plan = make(function, np.linspace(0.5, 2.0, 4, dtype=np.float32))[1]
    assert "Loop" not in [step.op for step in plan.steps]
    (output,) = plan.outputs
    assert plan.steps[-1].output == output[0] and plan.steps[-1].shape == shape


# A while loop is a Loop step: its body planned once, called by the runtime with the iteration, the condition, the
# carries and the outer values that it reads, as long as the condition holds. LoopOutput steps take the results out.
def test_while_loops_are_loop_steps():
    from jaxort import _jax_js
    backend = object.__new__(_jax_js.JaxJsBackend)
    backend.device, backend.devices = "webgpu", ["wasm", "webgpu"]
    plan = make(lambda x, s: jaxort.lax.while_loop(lambda value: value < s, lambda value: value * 2 + s, x),
                np.float32(1.0), np.float32(10.0))[1]
    (loop,) = [step for step in plan.steps if step.op == "Loop"]
    assert "x1" in loop.inputs and "x1" in loop.attributes["body_inputs"]  # s, read by the body
    assert [step.op for step in plan.steps if step.inputs == [loop.output]] == ["LoopOutput"]
    assert backend._choose_device(plan) == "wasm"  # the condition is read back each iteration


# A counted loop too long to unroll is refused: called from the runtime, a scan of 3,000 steps took 6.3 s a run on jax-js.
def test_loops_too_long_to_unroll_are_refused():
    with pytest.raises(_plan.Unsupported, match="too long to unroll"):
        make(lambda x: jaxort.lax.fori_loop(0, _plan.UNROLL_LIMIT, lambda _, value: value * 2, x), np.float32(1.0))


def test_while_loops_in_unrolled_loops_have_names_of_their_own():
    def function(x):
        return jaxort.lax.fori_loop(0, 3, lambda i, value: jaxort.lax.while_loop(lambda inner: inner < 100, lambda inner: inner * 3, value + i), x)
    plan = make(function, np.float32(1.0))[1]
    loops = [step for step in plan.steps if step.op == "Loop"]
    assert len(loops) == 3 and len({name for loop in loops for name in loop.attributes["body_inputs"]}) == 3 * 3


# threefry (jax.random with a key that is an argument) shifts uint32 values, and `~x` inverts the bits: both run on jax-js.
@pytest.mark.parametrize("dtype", [np.int32, np.uint32])
def test_shifts_and_bitwise_not_are_planned(dtype):
    values, amounts = np.array([1, 7, -2**31], np.int64).astype(dtype), np.array([0, 3, 40], dtype)
    plan = make(lambda x, s: (x << s, x >> s, ~x), values, amounts)[1]
    assert {"BitShift", "BitwiseNot"} <= {step.op for step in plan.steps}
    make(lambda key: jaxort.random.uniform(key, (3,)), jaxort.random.PRNGKey(0))


def test_constant_shifts_fold():
    folded = _plan._Planner.fold
    shifted = [np.array([1, 2**31], np.uint32), np.array([3, 31], np.uint32)]
    np.testing.assert_array_equal(folded("BitShift", shifted, (2,), np.dtype(np.uint32), {"direction": "LEFT"}), [8, 0])
    np.testing.assert_array_equal(folded("BitShift", shifted, (2,), np.dtype(np.uint32), {"direction": "RIGHT"}), [0, 1])
    np.testing.assert_array_equal(folded("BitwiseNot", [np.array([0, -1], np.int32)], (2,), np.dtype(np.int32), {}), [-1, 0])


# The trigonometric and hyperbolic functions and their inverses (jax-js has its own formulas, see _jax_js.py).
@pytest.mark.parametrize("name", ["tan", "arcsin", "arccos", "arctan", "sinh", "cosh", "arcsinh", "arccosh", "arctanh"])
def test_trigonometric_functions_are_planned(name):
    function = getattr(jnp, name)
    plan = make(function, np.linspace(1.5, 2.5, 4, dtype=np.float32) if name == "arccosh" else np.linspace(-0.5, 0.5, 4, dtype=np.float32))[1]
    assert len(plan.steps) == 1


# logsumexp, softmax and log_softmax reduce with ReduceLogSumExp, which jax-js computes from max, exp, sum and log.
@pytest.mark.parametrize("function", [lambda x: jaxort.scipy.special.logsumexp(x, axis=1), jaxort.nn.softmax,
                                      jaxort.nn.log_softmax, lambda x: jaxort.scipy.special.logsumexp(x, axis=(0, 1))],
                         ids=["logsumexp", "softmax", "log_softmax", "logsumexp_of_all"])
def test_log_sum_exp_is_planned(function):
    plan = make(function, np.arange(12, dtype=np.float32).reshape(3, 4))[1]
    assert "ReduceLogSumExp" in [step.op for step in plan.steps]


# An empty array becomes a constant, and so does what a reduction or a product makes of one: no step is left with an
# array that has no elements. jaxort's cumprod pads with empty pieces.
@pytest.mark.parametrize(("function", "expected"), [
    (lambda x: jnp.sum(x[:0]), 0.0), (lambda x: jnp.prod(x[:0]), 1.0), (lambda x: jnp.max(x[:0], initial=-2.0), -2.0),
    (lambda x: x[:0].reshape(2, 0) @ x[:0].reshape(0, 3), np.zeros((2, 3))),
    (lambda x: jnp.concatenate([x[:0], x]), np.arange(4.0)), (lambda x: x[:0] * 2, np.zeros(0)),
    (jnp.cumprod, np.array([0.0, 0.0, 0.0, 0.0]))], ids=["sum", "prod", "max", "matmul", "concatenate", "result", "cumprod"])
def test_empty_arrays_are_planned(function, expected):
    values = np.arange(4, dtype=np.float32)
    data, plan = make(function, values)
    assert all(0 not in step.shape for step in plan.steps)
    session = onnxruntime.InferenceSession(data)
    np.testing.assert_array_equal(np.asarray(session.run(None, {"x0": values[None]})[0])[0], expected)


def test_empty_arguments_are_planned():
    plan = make(lambda x, y: jnp.sum(x) + y.sum(), np.zeros(0, np.float32), np.arange(3, dtype=np.float32))[1]
    assert all(0 not in step.shape for step in plan.steps)
    assert make(lambda x: x + 1, np.zeros((0, 2), np.float32))[1].steps == []  # an empty result: a constant


# jnp.cumsum: float32 and int32 as they are (float32 is added in float64), bool as int32.
@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.bool_])
def test_cumulative_sums_are_planned(dtype):
    values = np.arange(12).reshape(3, 4).astype(dtype)
    for axis in (None, 0, -1):
        plan = make(lambda x, axis=axis: jnp.cumsum(x, axis=axis), values)[1]
        (step,) = [step for step in plan.steps if step.op == "CumSum"]
        assert step.attributes["axis"] == (1 if axis is None else 1 + axis % 2)


# uint32 is widened to int64 to be summed (onnxruntime has no uint32 ReduceSum or CumSum), and shifted into int32 by
# u - 2^31 in int64 for max and argmax. jax-js computes int64 in int32, where 2^31 becomes -2^31, but both end in a cast
# back to uint32 or int32, which wraps in the same way.
@pytest.mark.parametrize("name", ["sum", "prod", "max", "min", "argmax", "argmin", "cumsum"])
def test_uint32_reductions_are_planned(name):
    plan = make(getattr(jnp, name), np.array([0, 2**31, 2**32 - 1], np.uint32))[1]
    assert any(step.op == "Cast" and step.dtype == np.int64 for step in plan.steps)


# A uint32 index is lowered to the size and cast to int32 before it is compared and clipped: as int32, 2^31 would be
# -2^31, and x[2^31] would give x[0], where JAX clips it to the last element.
@pytest.mark.parametrize("function", [
    lambda table, index: table[index], lambda table, index: jnp.take(table, index),
    lambda table, index: jnp.take_along_axis(table, index, axis=0), lambda table, index: table.at[index].set(0.0)],
    ids=["index", "take", "take_along_axis", "at_set"])
def test_uint32_indices_are_planned(function):
    plan = make(function, np.arange(4, dtype=np.float32), np.array([1, 2**31], np.uint32))[1]
    assert any(step.op == "Min" and step.dtype == np.uint32 for step in plan.steps)


# onnxruntime has no uint32 Where, so jaxort selects uint32 values in int64 (where, and the 2^32 - 1 of uint32 // 0)
# and casts the result back: selecting a value changes nothing modulo 2^32.
@pytest.mark.parametrize("function", [lambda u, v: jnp.where(u > 1, u, 3), lambda u, v: u // v, lambda u, v: jnp.divmod(u, v)[0],
                                      lambda u, v: jaxort.lax.div(u, v)], ids=["where", "floor_divide", "divmod", "lax_div"])
def test_uint32_selections_are_planned(function):
    values = np.array([1, 2**31, 2**32 - 1], np.uint32)
    make(function, values, np.array([3, 0, 2**31], np.uint32))


@pytest.mark.parametrize(("last", "dtype", "accepted"), [
    (("Cast", ["selected"], ["y"], {"to": _onnx.UINT32}), _onnx.UINT32, True),
    (("Cast", ["selected"], ["y"], {"to": F32}), F32, False)])
def test_selections_outside_int32_wrap(last, dtype, accepted):
    nodes = [("Cast", ["x"], ["wide"], {"to": I64}), ("Where", ["condition", "largest", "wide"], ["selected"], {}), last]
    arguments = (nodes, [("largest", np.array(2**32 - 1, np.int64))], [("condition", _onnx.BOOL, ["B"]), ("x", _onnx.UINT32, ["B"])],
                 [("y", dtype, ["B"])])
    if accepted:
        assert [step.op for step in plan_of(*arguments, condition=(2,), x=(2,)).steps] == ["Cast", "Where", "Cast"]
    else:
        with pytest.raises(_plan.Unsupported):
            plan_of(*arguments, condition=(2,), x=(2,))


# A uint32 value or an int64 constant outside int32 may be used where it wraps (in Add, Sub or Mul, then cast back to
# 32 bits), but not where it is compared or becomes a float.
@pytest.mark.parametrize(("last", "dtype", "accepted"), [
    (("Cast", ["difference"], ["y"], {"to": I32}), I32, True),
    (("Cast", ["difference"], ["y"], {"to": F32}), F32, False),
    (("Less", ["difference", "wide"], ["y"], {}), _onnx.BOOL, False),
])
@pytest.mark.parametrize(("source", "offset", "message"), [
    (_onnx.UINT32, 1, "cast from uint32 to int64"), (I32, 2**31, "constant that does not fit")])
def test_values_outside_int32_are_refused_unless_they_wrap(last, dtype, accepted, source, offset, message):
    nodes = [("Cast", ["x"], ["wide"], {"to": I64}), ("Sub", ["wide", "offset"], ["difference"], {}), last]
    arguments = (nodes, [("offset", np.array(offset, np.int64))], [("x", source, ["B"])], [("y", dtype, ["B"])])
    if accepted:
        assert [step.op for step in plan_of(*arguments, x=(2,)).steps] == ["Cast", "Sub", "Cast"]
    else:
        with pytest.raises(_plan.Unsupported, match=message):
            plan_of(*arguments, x=(2,))


# take_along_axis, and take with traced indices, gather with GatherElements, which keeps the shape of the indices.
def test_gathers_with_traced_indices_are_planned():
    table, indices = np.arange(12, dtype=np.float32).reshape(3, 4), np.array([[3, -1], [0, 9], [2, 2]], np.int32)
    for function, shape in [(lambda x, i: jnp.take_along_axis(x, i, axis=1), (1, 3, 2)),
                            (lambda x, i: jnp.take(x, i[:, 0], axis=1), (1, 3, 3, 1))]:  # as (prefix, indices, suffix)
        plan = make(function, table, indices)[1]
        (step,) = [step for step in plan.steps if step.op == "GatherElements"]
        assert step.shape == shape and step.attributes["axis"] == 2


def test_constant_gathers_fold():
    data, indices = np.arange(12).reshape(3, 4), np.array([[3, -1], [0, 1]])  # shorter than the data along axis 0
    folded = _plan._Planner.fold("GatherElements", [data, indices], (2, 2), data.dtype, {"axis": 1})
    np.testing.assert_array_equal(folded, [[3, 3], [4, 5]])


# The gradient of a gather adds the cotangents at the indices: ScatterElements with reduction="add", shaped as the data.
def test_gradients_of_gathers_are_planned():
    table, indices = np.arange(12, dtype=np.float32).reshape(3, 4), np.array([[3, -1], [0, 3], [2, 2]], np.int32)
    for function in [lambda x, i: jaxort.grad(lambda v: jnp.take_along_axis(v, i, axis=1).sum())(x),
                     lambda x, i: jaxort.grad(lambda v: v[0].sum())(x)]:
        plan = make(function, table, indices)[1]
        (step,) = [step for step in plan.steps if step.op == "ScatterElements"]
        assert np.prod(step.shape[1:]) == 12  # x[0] scatters into the flat data


# jax-js's WebGPU shader for float32 scatters failed to compile in Firefox: plans with one run on WebAssembly.
def test_scatters_run_on_webassembly():
    from jaxort import _jax_js
    backend = object.__new__(_jax_js.JaxJsBackend)
    backend.device, backend.devices = "webgpu", ["wasm", "webgpu"]
    table = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert backend._choose_device(make(lambda x: jaxort.grad(lambda v: v[0].sum())(x), table)[1]) == "wasm"
    assert backend._choose_device(make(lambda x: x + 1, table)[1]) == "webgpu"


# The remainders of floats (jnp.mod, fmod, remainder, floor_divide, sinc) are exact only in float64, which WebGPU lacks.
@pytest.mark.parametrize("function", [lambda x: jnp.mod(x, 0.3), lambda x: jnp.fmod(x, x[::-1]),
                                      lambda x: jnp.floor_divide(x, 0.3), jnp.sinc],
                         ids=["mod", "fmod", "floor_divide", "sinc"])
def test_float_remainders_are_planned_on_webassembly(function):
    from jaxort import _jax_js
    backend = object.__new__(_jax_js.JaxJsBackend)
    backend.device, backend.devices = "webgpu", ["wasm", "webgpu"]
    plan = make(function, np.linspace(-2.0, 2.0, 6, dtype=np.float32))[1]
    assert any(step.op == "Mod" and step.dtype.kind == "f" for step in plan.steps)
    assert backend._choose_device(plan) == "wasm"
    integers = make(lambda x: jnp.mod(x, 3), np.arange(6, dtype=np.int32))[1]
    assert backend._choose_device(integers) == "webgpu"
