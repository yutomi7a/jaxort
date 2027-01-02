"""Run jaxort with the same stack as the browser (Pyodide + jax-js) and compare with snapshots of its results.

Requires Node.js 22+ and `pnpm install` in tests/web. Skipped otherwise, unless JAXORT_REQUIRE_NODE is set (as in CI,
where these are the only tests): then the missing tools are an error.
"""
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import zipfile

import numpy
import pytest

from jaxort._jax_js import JAX_JS_FILES, JAX_JS_VERSION

WEB = pathlib.Path(__file__).parent / "web"
ROOT = WEB.parent.parent
# Skip the whole module unless Node.js and the JavaScript dependencies are available.
_MISSING = shutil.which("node") is None or not (WEB / "node_modules" / "pyodide").exists()
if _MISSING and os.environ.get("JAXORT_REQUIRE_NODE"):
    raise RuntimeError("JAXORT_REQUIRE_NODE is set, but Node.js or tests/web/node_modules is missing")
pytestmark = pytest.mark.skipif(_MISSING, reason="Node.js or tests/web/node_modules is missing")


# The scripts print their results as JSON on the last line of stdout.
def _last_json(output):
    return json.loads(output.strip().splitlines()[-1])


def _jspi_flags():
    """Node.js 22 needs a flag to enable JSPI; newer versions reject it as an unknown option."""
    flag = "--experimental-wasm-jspi"
    accepted = subprocess.run(["node", flag, "-e", ""], capture_output=True, check=False).returncode == 0
    return [flag] if accepted else []


FETCH_CHECK = """
import {{ fetchVerified }} from {module};
const url = "data:application/octet-stream;base64," + Buffer.from("jaxort").toString("base64");
const bytes = await fetchVerified(url, {good});
console.log(Buffer.from(bytes).toString());
try {{ await fetchVerified(url, {bad}); console.log("accepted"); }} catch (error) {{ console.log(error.message); }}
"""


def test_fetch_verified_rejects_a_changed_file():
    good = hashlib.sha256(b"jaxort").hexdigest()
    bad = hashlib.sha256(b"jaxort, changed").hexdigest()
    module = json.dumps((WEB / "fetch_verified.mjs").as_uri())
    result = subprocess.run(
        ["node", "--input-type=module", "-e", FETCH_CHECK.format(module=module, good=json.dumps(good), bad=json.dumps(bad))],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    lines = result.stdout.splitlines()
    assert lines[0] == "jaxort"
    assert lines[1].startswith("SHA-256 mismatch") and f"expected {bad}, got {good}" in lines[1]


# Build the wheel once for all scripts.
@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    output = tmp_path_factory.mktemp("wheel")
    subprocess.run(["uv", "build", "-q", "--wheel", "-o", str(output), str(ROOT)], check=True)
    return next(output.glob("jaxort-*.whl"))


# Nothing computes in plain Python since ADR 0002 step b (2026-12-28): each check is compared, exactly, with a snapshot
# of what jax-js gave on WebAssembly (tests/web/expected/). JAXORT_UPDATE_EXPECTED=1 writes the snapshots instead; look
# at their diff before committing it. They were first written on 2026-12-28 with Node.js 26, and agreed then, within
# the tolerances of the comparison they replace, with onnxruntime in plain Python.
EXPECTED = WEB / "expected"


def _expected(script):
    return json.loads((EXPECTED / f"{pathlib.Path(script).stem}.json").read_text())


def _check_snapshot(script, got):
    path = EXPECTED / f"{pathlib.Path(script).stem}.json"
    if os.environ.get("JAXORT_UPDATE_EXPECTED"):
        EXPECTED.mkdir(exist_ok=True)
        path.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
        return
    expected = _expected(script)
    assert got.keys() == expected.keys()
    for name in expected:  # as JSON text, so that a nan equals a nan
        assert json.dumps(got[name]) == json.dumps(expected[name]), name


# check_rsa.py: a real memo model. check_extras.py: jax.random, jax.lax, jax.grad (uint32, Loop, ScatterElements)
# check_array_ops.py: jnp operator functions and array operations
# check_linalg.py: linear algebra (Loops with MatMul) and the scipy.stats distributions, with gradients
# check_custom_vjp.py, check_custom_jvp.py, check_flatten_util.py, check_precision.py, check_dtypes.py,
# check_typeof.py, check_core.py: jax.custom_vjp, custom_jvp, flatten_util.ravel_pytree, lax.Precision, jax.dtypes,
# jax.typeof and jax.core.Tracer (they run on real JAX too, which agreed except for the sign of a few zeros and where
# their docstrings say)
# Everything runs on jax-js: a model it cannot run raises (there is no fallback to onnxruntime-web).
@pytest.mark.parametrize("script", ["check_rsa.py", "check_extras.py", "check_array_ops.py", "check_linalg.py",
                                    "check_custom_vjp.py", "check_custom_jvp.py",
                                    "check_flatten_util.py", "check_precision.py", "check_dtypes.py",
                                    "check_typeof.py", "check_core.py"])
def test_pyodide_matches_snapshot(wheel, script):
    # Run the script in Pyodide; stderr names the backend, which shows what ran.
    web = subprocess.run(  # noqa: PLW1510  (returncode is asserted below)
        ["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(WEB / script)],
        capture_output=True, text=True, timeout=600,
    )
    assert web.returncode == 0, web.stderr[-3000:]
    assert "backend: jax-js" in web.stderr
    _check_snapshot(script, _last_json(web.stdout))


# optax 0.2.9 on jax-js (ADR 0003): adam, adamw, sgd and sgd with momentum each fit a least-squares problem in 30 steps,
# one jitted call each and as one scan. JAXORT_WITH_OPTAX makes the runner install optax's wheel and absl-py's, each
# checked against its SHA-256. On 2027-01-02, real JAX with optax agreed after the 30 steps within 21 float32 ulps (a
# relative 1.6e-6) in the parameters and losses; 83 ulps in a small component of sgd's momentum trace (-0.117, where
# the others are 1.76 and 2.01: an absolute 6.2e-7, 3 to 5 ulps of those).
def test_optax_optimizers_train_on_jax_js(wheel):
    web = subprocess.run(["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(WEB / "check_optax.py")],
                         capture_output=True, text=True, timeout=600, check=False,
                         env={**os.environ, "JAXORT_WITH_OPTAX": "1"})
    assert web.returncode == 0, web.stderr[-3000:]
    assert "backend: jax-js" in web.stderr
    got = _last_json(web.stdout)
    assert sorted(got) == ["adam", "adamw", "sgd", "sgd momentum"]
    for name, trained in got.items():
        assert trained["losses"] == trained["scan losses"], name
        assert trained["params"] == trained["scan params"] and trained["state"] == trained["scan state"], name
        assert trained["losses"][-1] < trained["losses"][0] / 3, name  # from 3.56 to 0.79-1.09
    _check_snapshot("check_optax.py", got)


def _assert_same_edges(got, expected, subnormals):
    """Compare check_edges.py's results: nan, inf and every value, but not the sign of 0, which jax-js does not keep."""
    assert got.keys() == expected.keys()
    for name in expected:
        if name.startswith("integer") or expected[name][:1] in (["True"], ["False"]) or not expected[name]:
            assert got[name] == expected[name], name
            continue
        values, references = numpy.array(got[name], float), numpy.array(expected[name], float)
        if not subnormals:  # either side may have a subnormal where the other has 0 (grad of sinc at 3e38 on WebGPU)
            references[numpy.abs(references) < 2.0**-126] = 0
            values[numpy.abs(values) < 2.0**-126] = 0
        numpy.testing.assert_allclose(values, references, rtol=1e-3, atol=0, err_msg=name)  # printed with 4 digits


def test_jax_js_edge_values(wheel):
    web = subprocess.run(["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(WEB / "check_edges.py")],
                         capture_output=True, text=True, timeout=600, check=False)
    assert web.returncode == 0, web.stderr[-3000:]
    assert 'runs: {"wasm"' in web.stderr
    _check_snapshot("check_edges.py", _last_json(web.stdout))


# jax-js computed a table again for every element of the grid that it was broadcast to: this model took about 100 times
# as long as with the table given as an argument.
def test_jax_js_computes_broadcast_tables_once(wheel):
    web = subprocess.run(["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(WEB / "check_broadcast.py")],
                         capture_output=True, text=True, timeout=600, check=False)
    assert web.returncode == 0, web.stderr[-3000:]
    assert "backend: jax-js" in web.stderr
    _check_snapshot("check_broadcast.py", _last_json(web.stdout))
    (ratio,) = re.findall(r"ratio: ([\d.]+)", web.stderr)
    assert float(ratio) < 3


# jax-js copied the expressions that two values updating each other share, so that compiling 8 leapfrog steps ran out of
# memory; the 30 steps of check_copies.py take a few hundredths of a second.
def test_jax_js_compiles_values_that_update_each_other(wheel):
    web = subprocess.run(["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(WEB / "check_copies.py")],
                         capture_output=True, text=True, timeout=600, check=False)
    assert web.returncode == 0, web.stderr[-3000:]
    assert "backend: jax-js" in web.stderr
    got = _last_json(web.stdout)
    assert got["pair"] == got["pair (NumPy)"]
    _check_snapshot("check_copies.py", got)
    (seconds,) = re.findall(r"first call: ([\d.]+) s", web.stderr)
    assert float(seconds) < 5


def test_onnx_reads_back_what_it_writes():
    # The reader was part of _plan.py until 2027-01-02; it is next to the writer now. Negative integers are 10 bytes.
    from jaxort import _onnx

    body = _onnx.SubGraph([("Neg", ["x"], ["y"], {})], [("x", _onnx.FLOAT, [])], [("y", _onnx.FLOAT, [])])
    attributes = {"axis": -1, "alpha": 0.5, "mode": "linear", "perm": [1, -2, 0], "scales": [0.25, -3.0], "body": body}
    constants = {"table": numpy.array([[-(2**40), 0, 7]], numpy.int64), "scalar": numpy.array(-0.0, numpy.float32),
                 "mask": numpy.array([True, False])}
    data = _onnx.model([("Op", ["a", ""], ["b", "c"], attributes)], list(constants.items()),
                       [("a", _onnx.INT32, ["B", 3])], [("b", _onnx.BOOL, ["B"]), ("c", _onnx.UINT32, [2, 0])])
    model = _onnx.read_model(data)
    ((op_type, inputs, outputs, read),) = model.nodes
    assert (op_type, inputs, outputs) == ("Op", ["a", ""], ["b", "c"])
    assert {name: value for name, value in read.items() if name != "body"} == {
        "axis": -1, "alpha": 0.5, "mode": "linear", "perm": [1, -2, 0], "scales": [0.25, -3.0]}
    assert read["body"] == _onnx.Model([("Neg", ["x"], ["y"], {})], {}, [("x", numpy.dtype("float32"))],
                                       [("y", numpy.dtype("float32"))], {"x": [], "y": []})
    assert model.constants.keys() == constants.keys()
    for name, array in constants.items():
        assert model.constants[name].dtype == array.dtype and model.constants[name].shape == numpy.shape(array)
        assert model.constants[name].tobytes() == numpy.asarray(array).tobytes(), name
    assert model.inputs == [("a", numpy.dtype("int32"))]
    assert model.outputs == [("b", numpy.dtype("bool")), ("c", numpy.dtype("uint32"))]
    assert model.dims == {"a": ["B", 3], "b": ["B"], "c": [2, 0]}


def test_pytree_key_paths_are_those_of_jax():
    # optax needs jax.tree_util's key paths (ADR 0003): its key types to import, tree_leaves_with_path to find the
    # fields of optimizer states, tree_map_with_path to check dtypes. What is asserted here is what JAX 0.12.2 gave for
    # the same calls on 2027-01-02.
    import collections

    import jaxort

    tree_util = jaxort.tree_util
    State = collections.namedtuple("State", ["mu", "nu"])
    tree = {"params": [1.0, (2.0, None)], "state": State(mu=3.0, nu={"b": 4.0, "a": 5.0}), "empty": [], "x": 6.0}
    paths = tree_util.tree_leaves_with_path(tree)
    assert [[repr(key) for key in path] for path, _ in paths] == [
        ["DictKey(key='params')", "SequenceKey(idx=0)"],
        ["DictKey(key='params')", "SequenceKey(idx=1)", "SequenceKey(idx=0)"],
        ["DictKey(key='state')", "GetAttrKey(name='mu')"],
        ["DictKey(key='state')", "GetAttrKey(name='nu')", "DictKey(key='a')"],
        ["DictKey(key='state')", "GetAttrKey(name='nu')", "DictKey(key='b')"],
        ["DictKey(key='x')"]]
    assert [leaf for _, leaf in paths] == [1.0, 2.0, 3.0, 5.0, 4.0, 6.0]
    assert tree_util.tree_flatten_with_path(tree) == (paths, tree_util.tree_structure(tree))
    assert [tree_util.keystr(path) for path, _ in paths] == [
        "['params'][0]", "['params'][1][0]", "['state'].mu", "['state'].nu['a']", "['state'].nu['b']", "['x']"]
    assert [tree_util.keystr(path, simple=True, separator="/") for path, _ in paths] == [
        "params/0", "params/1/0", "state/mu", "state/nu/a", "state/nu/b", "x"]
    mapped = tree_util.tree_map_with_path(lambda path, leaf, other: (tree_util.keystr(path), leaf + other), tree, tree)
    assert mapped["state"].nu == {"a": ("['state'].nu['a']", 10.0), "b": ("['state'].nu['b']", 8.0)}
    assert jaxort.tree.map_with_path(lambda path, leaf: len(path), [1.0, {"a": 2.0}]) == [1, {"a": 2}]
    stopped = jaxort.tree.leaves_with_path(tree, is_leaf=lambda node: isinstance(node, State))
    assert [tree_util.keystr(path) for path, _ in stopped] == ["['params'][0]", "['params'][1][0]", "['state']", "['x']"]
    assert stopped[2][1] is tree["state"]
    assert jaxort.tree.flatten_with_path(1.0)[0] == [((), 1.0)] and tree_util.tree_leaves_with_path(None) == []
    assert (str(tree_util.FlattenedIndexKey(2)), repr(tree_util.FlattenedIndexKey(2))) == (
        "[<flat index 2>]", "FlattenedIndexKey(key=2)")
    assert tree_util.DictKey("a") == tree_util.DictKey("a") and len({tree_util.SequenceKey(0), tree_util.SequenceKey(0)}) == 1
    # a structure that differs is an error, as in tree_map
    with pytest.raises(ValueError, match="pytree structures differ"):
        tree_util.tree_map_with_path(lambda path, leaf, other: leaf, [1.0], (1.0,))


def test_tree_reduce_takes_an_initializer_as_in_jax():
    # optax passes initializer= by keyword (tree_sum, tree_max, tree_min) and by position. jaxort took it only by
    # position, so optax.tree.vdot raised TypeError. What is asserted here is what JAX 0.12.2 gave on 2027-01-02.
    import operator

    import jaxort

    tree = {"b": 2.0, "a": [1.0, (3.0, None)]}
    assert jaxort.tree_util.tree_reduce(operator.add, tree) == 6.0
    assert jaxort.tree.reduce(operator.add, tree, 10.0) == jaxort.tree.reduce(operator.add, tree, initializer=10.0) == 16.0
    assert jaxort.tree.reduce(lambda total, leaf: [*total, leaf], tree, []) == [1.0, 3.0, 2.0]  # sorted keys
    assert jaxort.tree_util.tree_reduce(max, {}, initializer=-1) == -1
    assert jaxort.tree.reduce(lambda count, leaf: count + 1, {"x": [1, 2], "y": 3}, 0,
                              is_leaf=lambda node: isinstance(node, list)) == 2
    assert jaxort.tree_util.tree_reduce(operator.add, [], None) is None  # None is an initializer
    with pytest.raises(TypeError, match="empty iterable with no initial value"):
        jaxort.tree_util.tree_reduce(operator.add, {})


def test_pytree_nodes_can_be_registered_as_in_jax():
    # optax registers a class with register_pytree_node_class at import (ADR 0003). What is asserted here is what JAX
    # 0.12.2 gave for the same calls on 2027-01-02, except that jaxort writes a structure without "PyTreeDef(...)".
    import collections

    import jaxort

    tree_util = jaxort.tree_util

    class Point:
        def __init__(self, x, y):
            self.x, self.y = x, y

    unflattened = []

    def unflatten(aux, children):
        unflattened.append((aux, children))
        return Point(*children)

    tree_util.register_pytree_node(Point, lambda point: ((point.x, point.y), "tag"), unflatten)
    leaves, treedef = tree_util.tree_flatten(Point(1.0, [2.0, None]))
    assert leaves == [1.0, 2.0] and repr(treedef) == "CustomNode(Point[tag], [*, [*, None]])"
    point = tree_util.tree_unflatten(treedef, [5.0, 6.0])
    assert (point.x, point.y, unflattened) == (5.0, [6.0, None], [("tag", (5.0, [6.0, None]))])  # children: a tuple
    assert [tree_util.keystr(path) for path, _ in tree_util.tree_leaves_with_path({"p": Point(1.0, 2.0)})] == [
        "['p'][<flat index 0>]", "['p'][<flat index 1>]"]
    for nodetype in (Point, tuple, dict, type(None)):
        with pytest.raises(ValueError, match=f"Duplicate custom PyTreeDef type registration for {nodetype}"):
            tree_util.register_pytree_node(nodetype, lambda node: ((), None), lambda aux, children: None)

    class Subclass(Point):
        pass

    subclass = Subclass(1.0, 2.0)
    assert tree_util.tree_leaves(subclass) == [subclass]  # a subclass of a registered class is a leaf

    @tree_util.register_pytree_node_class
    class Box:
        def __init__(self, value, name):
            self.value, self.name = value, name

        def tree_flatten(self):
            return (self.value,), self.name

        @classmethod
        def tree_unflatten(cls, aux, children):
            return cls(*children, aux)

    assert Box.__name__ == "Box" and repr(tree_util.tree_structure(Box(1.0, "n"))) == "CustomNode(Box[n], [*])"
    assert tree_util.tree_structure(Box(1.0, "n")) == tree_util.tree_structure(Box(2.0, "n"))
    assert tree_util.tree_structure(Box(1.0, "n")) != tree_util.tree_structure(Box(1.0, "m"))
    assert tree_util.tree_map(lambda leaf: leaf * 2, Box([1.0, 2.0], "n")).value == [2.0, 4.0]

    class Keyed:
        def __init__(self, a, b):
            self.a, self.b = a, b

    tree_util.register_pytree_with_keys(
        Keyed, lambda node: (((tree_util.GetAttrKey("a"), node.a), (tree_util.DictKey("bee"), node.b)), None),
        lambda aux, children: Keyed(*children))
    assert tree_util.tree_leaves(Keyed(1.0, (2.0, 3.0))) == [1.0, 2.0, 3.0]
    assert [tree_util.keystr(path) for path, _ in tree_util.tree_leaves_with_path(Keyed(1.0, (2.0, 3.0)))] == [
        ".a", "['bee'][0]", "['bee'][1]"]

    @tree_util.register_pytree_with_keys_class
    class KeyedClass:
        def __init__(self, a):
            self.a = a

        def tree_flatten_with_keys(self):
            return ((tree_util.GetAttrKey("a"), self.a),), None

        @classmethod
        def tree_unflatten(cls, aux, children):
            return cls(*children)

    assert [tree_util.keystr(path) for path, _ in tree_util.tree_leaves_with_path([KeyedClass(1.0)])] == ["[0].a"]
    leaves, treedef = tree_util.tree_flatten(KeyedClass(4.0))  # flattened by tree_flatten_with_keys, without keys
    assert leaves == [4.0] and tree_util.tree_unflatten(treedef, leaves).a == 4.0
    # a registered namedtuple is flattened by its own functions, not by its fields
    Pair = collections.namedtuple("Pair", "a b")
    tree_util.register_pytree_node(Pair, lambda pair: ((pair.b,), None), lambda aux, children: Pair(0.0, *children))
    assert tree_util.tree_leaves_with_path(Pair(1.0, 2.0)) == [((tree_util.FlattenedIndexKey(0),), 2.0)]

    # aux data that cannot be hashed still gives a structure that can (jit keys its traces by structure)
    class Unhashable:
        pass

    tree_util.register_pytree_node(Unhashable, lambda node: ((1.0,), [1]), lambda aux, children: Unhashable())
    assert hash(tree_util.tree_structure([Unhashable()])) == hash(tree_util.tree_structure([Unhashable()]))
    assert tree_util.tree_leaves(Point(None, 1.0)) == [1.0]


REGISTERED_SCRIPT = """
import json
import numpy as np
import jaxort as jax
import jaxort.numpy as jnp

@jax.tree_util.register_pytree_node_class
class Box:
    def __init__(self, value, name):
        self.value, self.name = value, name
    def tree_flatten(self):
        return (self.value,), self.name
    @classmethod
    def tree_unflatten(cls, name, children):
        return cls(*children, name)

class Point:
    def __init__(self, x, y):
        self.x, self.y = x, y
jax.tree_util.register_pytree_node(Point, lambda point: ((point.x, point.y), None), lambda aux, xy: Point(*xy))

double = jax.jit(lambda box: Box(box.value * 2, box.name + "!"))
traces = jax.STATS["traces"]
doubled = double(Box(np.float32(3.0), "n"))
double(Box(np.float32(4.0), "n"))
double(Box(np.float32(4.0), "m"))  # other aux data: another structure, traced again
traces = jax.STATS["traces"] - traces
gradient = jax.grad(lambda point: point.x * point.y)(Point(np.float32(2.0), np.float32(5.0)))
mapped = jax.vmap(lambda box: box.value.sum())(Box(np.arange(6, dtype=np.float32).reshape(2, 3), "v"))
final, _ = jax.lax.scan(lambda point, x: (Point(point.y, point.x + x), None), Point(np.float32(0.0), np.float32(1.0)),
                        np.arange(1, 4, dtype=np.float32))
print(json.dumps({"doubled": [doubled.value.tolist(), doubled.name], "traces": traces,
                  "gradient": [type(gradient).__name__, gradient.x.tolist(), gradient.y.tolist()],
                  "mapped": mapped.tolist(), "scan": [final.x.tolist(), final.y.tolist()]}))
"""


def test_jax_js_runs_registered_pytree_nodes(wheel, tmp_path):
    # Registered classes as arguments and results of jit, grad, vmap and a scan carry, run on jax-js. JAX 0.12.2 gave
    # the same values on 2027-01-02.
    script = tmp_path / "registered.py"
    script.write_text(REGISTERED_SCRIPT)
    result = subprocess.run(["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(script)],
                            capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr[-3000:]
    assert _last_json(result.stdout) == {"doubled": [6.0, "n!"], "traces": 2, "gradient": ["Point", 5.0, 2.0],
                                         "mapped": [3.0, 12.0], "scan": [3.0, 4.0]}


def test_plan_stores_no_value_of_a_chain():
    # A scan whose steps form one chain copies nothing in jax-js, and jax-js stores the inputs of the Concat of its
    # ys itself. Storing its 1,000 states as well made a run take 154 ms instead of 13 ms.
    import jaxort
    import jaxort.numpy as jnp
    from jaxort import _onnx, _plan

    def scan(noise):
        return jaxort.lax.scan(lambda state, value: (0.9 * state + jnp.tanh(value),) * 2, noise[0], noise)[1]

    noise = numpy.zeros(1000, numpy.float32)
    plan = _plan.factor_sums(_plan.make_plan(_onnx.read_model(jaxort.jit(scan).export_onnx(noise)), {"x0": (1, 1000)}))
    assert len(plan.steps) > 8000
    assert _plan.stored_values(plan.steps) == []


# WebGPU needs a real browser and a GPU, which CI does not have. On a GPU, jax-js's isnan was False for nan, and the 0 / 0
# of a normalization became 3.4e38.
@pytest.mark.skipif(not os.environ.get("JAXORT_TEST_FIREFOX"), reason="set JAXORT_TEST_FIREFOX=1 to test WebGPU in Firefox")
def test_webgpu_edge_values(wheel):
    web = subprocess.run(["node", str(WEB / "run_firefox.mjs"), str(wheel), str(WEB / "check_edges.py"), "webgpu"],
                         capture_output=True, text=True, timeout=120, check=False)
    assert web.returncode == 0, web.stderr[-3000:]
    assert 'runs: {"webgpu"' in web.stderr
    # WebGPU sums in float32 and flushes subnormals: compared with the WebAssembly snapshot within the printed digits.
    _assert_same_edges(_last_json(web.stdout), _expected("check_edges.py"), subnormals=False)


def test_jax_js_files_are_those_of_the_npm_release():
    directory = WEB / "node_modules" / "@jax-js" / "jax"
    assert json.loads((directory / "package.json").read_text())["version"] == JAX_JS_VERSION
    assert {name: hashlib.sha256((directory / "dist" / name).read_bytes()).hexdigest() for name in JAX_JS_FILES} == JAX_JS_FILES


# The JavaScript of the backend is a file of the package since 2027-01-02, no longer a string in _jax_js.py: check its
# syntax here, where a mistake would otherwise show only when Pyodide runs it, and that the wheel carries it.
def test_jax_js_helpers_are_valid_javascript_in_the_wheel(wheel):
    source = ROOT / "src" / "jaxort" / "_jax_js_helpers.js"
    checked = subprocess.run(["node", "--check", str(source)], capture_output=True, text=True, check=False)
    assert checked.returncode == 0, checked.stderr
    with zipfile.ZipFile(wheel) as archive:
        assert archive.read("jaxort/_jax_js_helpers.js") == source.read_bytes()


# The runner used to call process.exit while writes to a pipe were still queued, so only the first 64 KB of
# stdout reached the caller. Check that long lines, many lines and stderr all arrive through pipes.
def test_runner_flushes_large_output(wheel, tmp_path):
    script = tmp_path / "large_output.py"
    script.write_text('import sys\nprint("A" * 200_000)\nfor index in range(20_000):\n    print(f"line {index:05d}")\n'
                      'sys.stderr.write("E" * 100_000 + "\\n")\nprint("END")\n')
    result = subprocess.run(["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(script)],
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-3000:]
    lines = result.stdout.splitlines()
    assert lines[0] == "A" * 200_000 and lines[1:-1] == [f"line {index:05d}" for index in range(20_000)] and lines[-1] == "END"
    assert "E" * 100_000 in result.stderr


# A backend downloads each file of jax-js once and checks it; jax-js downloads nothing itself.
LAZY_SCRIPT = """
import json
import __main__
import numpy as np
import jaxort
from jaxort import _jax_js

jaxort.set_backend(_jax_js.JaxJsBackend(__main__.FILES_URL))
print(json.dumps(jaxort.jit(lambda value: value * 2.0 + 1.0)(np.array([0.0, -0.0, 3.5], np.float32)).tolist()))
"""


def test_web_downloads_only_the_checked_files(wheel, tmp_path):
    script = tmp_path / "lazy_check.py"
    script.write_text(LAZY_SCRIPT)
    result = subprocess.run(["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(script)],
                            capture_output=True, text=True, timeout=600, env={**os.environ, "JAXORT_LOG_REQUESTS": "1"})
    assert result.returncode == 0, result.stderr[-3000:]
    assert _last_json(result.stdout) == [1.0, 1.0, 8.0]
    served = [line.removeprefix("served: ") for line in result.stderr.splitlines() if line.startswith("served: ")]
    # Once for init_jax_js in the runner and once for the backend above.
    assert sorted(served) == sorted(list(JAX_JS_FILES) * 2)


# Without an init function, Pyodide computes on jax-js, which is loaded at the first computation through run_sync, and
# downloads nothing else. A model that jax-js cannot run raises NotImplementedError with the reason (ADR 0002, step c):
# one whose plan is refused here, and a loop too long to unroll.
DEFAULT_SCRIPT = """
import json
import __main__
import numpy as np
import jaxort

backend = jaxort.get_backend()
backend.url = __main__.FILES_URL  # the files served by the runner, not jsDelivr
ready_before = backend.ready
value = jaxort.jit(lambda value: value * 2.0 + 1.0)(np.array([0.0, 3.5], np.float32)).tolist()

def error(function, *args):
    try:
        function(*args)
    except NotImplementedError as raised:
        return str(raised)
    return None

from jaxort import _plan
plan = _plan.make_plan
def refuse(model, shapes):
    raise _plan.Unsupported("a model that jax-js cannot run")
_plan.make_plan = refuse
refused = error(jaxort.jit(lambda value: value * 3.0), np.float32(1.5))
_plan.make_plan = plan
long_loop = error(jaxort.jit(lambda value: jaxort.lax.fori_loop(0, 30_000, lambda index, carry: carry * 0.5, value)),
                  np.float32(1.5))
again = jaxort.jit(lambda value: value - 1.0)(np.float32(2.0)).tolist()
print(json.dumps({"name": backend.name, "ready_before": ready_before, "ready": backend.ready, "value": value,
                  "refused": refused, "long_loop": long_loop, "again": again, "runs": dict(backend.runs),
                  "stats": dict(jaxort.STATS)}))
"""


def test_web_default_backend_is_jax_js(wheel, tmp_path):
    script = tmp_path / "default_check.py"
    script.write_text(DEFAULT_SCRIPT)
    result = subprocess.run(["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(script)],
                            capture_output=True, text=True, timeout=600,
                            env={**os.environ, "JAXORT_BACKEND": "none", "JAXORT_LOG_REQUESTS": "1"})
    assert result.returncode == 0, result.stderr[-3000:]
    report = _last_json(result.stdout)
    assert report["name"] == "jax-js" and not report["ready_before"] and report["ready"]
    assert report["value"] == [1.0, 8.0] and report["again"] == 1.0
    assert report["refused"] == "jaxort cannot run this computation on jax-js: a model that jax-js cannot run"
    assert report["long_loop"].startswith("jaxort cannot run this computation on jax-js: a Loop too long to unroll (30000 "
                                          "iterations of ")
    assert report["runs"] == {"wasm": 2}
    # a refused model compiles no program; "programs" was called "sessions" before
    assert report["stats"].keys() == {"traces", "nodes", "bytes", "programs", "runs"}
    assert report["stats"]["programs"] == 2
    served = [line.removeprefix("served: ") for line in result.stderr.splitlines() if line.startswith("served: ")]
    assert sorted(served) == sorted(JAX_JS_FILES)


PLAIN_PYTHON_SCRIPT = """
import jaxort
try:
    jaxort.jit(lambda value: value * 2)(1.0)
except RuntimeError as error:
    print("RuntimeError:", error)
"""


def test_plain_python_has_no_backend(tmp_path):
    # jaxort computes only in Pyodide, on jax-js: outside it the first computation raises, and jaxort does not import
    # onnxruntime, even where a module of that name could be imported (ADR 0002, 2027-01-01).
    (tmp_path / "onnxruntime.py").write_text("raise AssertionError('jaxort imported onnxruntime')\n")
    result = subprocess.run([sys.executable, "-c", PLAIN_PYTHON_SCRIPT], capture_output=True, text=True, timeout=120,
                            env={**os.environ, "PYTHONPATH": str(tmp_path)}, check=False)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.startswith("RuntimeError: jaxort computes only in Pyodide, on jax-js")


EXPORT_SCRIPT = """
import numpy as np
import jaxort
import jaxort.numpy as jnp

f = jaxort.jit(lambda a: jnp.exp(a) * 2)
model = f.export_onnx(np.float32(1.0))
print(type(model).__name__, model[:2].hex(), b"Exp" in model, jaxort.STATS["traces"])
try:
    f(np.float32(1.0))
except RuntimeError as error:
    print("RuntimeError:", error)
"""


def test_plain_python_exports_without_a_backend(tmp_path):
    # Exporting only records and serializes the model, so it works where no backend computes it: the model is loaded
    # on a backend at its first run, which is where plain Python raises.
    (tmp_path / "onnxruntime.py").write_text("raise AssertionError('jaxort imported onnxruntime')\n")
    result = subprocess.run([sys.executable, "-c", EXPORT_SCRIPT], capture_output=True, text=True, timeout=120,
                            env={**os.environ, "PYTHONPATH": str(tmp_path)}, check=False)
    assert result.returncode == 0, result.stderr[-3000:]
    exported, error = result.stdout.splitlines()
    assert exported == "bytes 0809 True 1"  # field 1 of a ModelProto, ir_version, is 9
    assert error.startswith("RuntimeError: jaxort computes only in Pyodide, on jax-js")


@pytest.mark.parametrize("changed", list(JAX_JS_FILES))
def test_web_rejects_a_changed_file(wheel, tmp_path, changed):
    dist = WEB / "node_modules" / "@jax-js" / "jax" / "dist"
    served = tmp_path / "dist"
    served.mkdir()
    for name in JAX_JS_FILES:
        data = (dist / name).read_bytes()
        (served / name).write_bytes(data + b"\n" if name == changed else data)
    script = tmp_path / "unreached.py"
    script.write_text('print("unreached")\n')
    result = subprocess.run(["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(script)],
                            capture_output=True, text=True, timeout=600, env={**os.environ, "JAXORT_JS_DIR": str(served)})
    assert result.returncode != 0
    assert "unreached" not in result.stdout
    actual = hashlib.sha256((served / changed).read_bytes()).hexdigest()
    assert re.search(rf"RuntimeError: SHA-256 mismatch for http://127\.0\.0\.1:\d+/{re.escape(changed)}: "
                     rf"expected {JAX_JS_FILES[changed]}, got {actual}\.", result.stderr), result.stderr[-3000:]
