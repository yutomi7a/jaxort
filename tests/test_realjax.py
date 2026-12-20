"""jaxort.realjax: real JAX on a stand-in jaxlib, compared with real JAX on real jaxlib.

Each side runs in its own process, because the stand-in must be installed before anything imports `jax`. On CPython
the compiled parts come from the installed jaxlib (tests/realjax/native_from_jaxlib.py), so these tests check the
Python side of jaxort.realjax; tests/web checks the WebAssembly build.
"""
import json
import pathlib
import subprocess
import sys

import numpy
import pytest

HERE = pathlib.Path(__file__).parent / "realjax"

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.skipif(jax.__version__ != "0.12.1", reason="jaxort.realjax follows jax 0.12.1 only")

# Prepended to a script to run it on jaxort.realjax instead of real jaxlib.
_INSTALL = f"""
import runpy, sys
sys.path.insert(0, {str(HERE)!r})
from native_from_jaxlib import native
import jaxort.realjax
jaxort.realjax.install(native)
assert type(sys.modules["jaxlib"]).__name__ == "StubModule"
"""


def _run(script: str, *, realjax: bool) -> dict:
    code = (_INSTALL if realjax else "import runpy\n") + f"runpy.run_path({str(HERE / script)!r})"
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, check=False)
    assert process.returncode == 0, process.stderr[-3000:]
    return json.loads(process.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def traced():
    return _run("trace_cases.py", realjax=False), _run("trace_cases.py", realjax=True)


@pytest.mark.parametrize("case", ["grad", "vmap_grad", "categorical", "split_uniform", "scan", "control_flow",
                                  "jit_kwargs", "static_argnums", "static_argnames",
                                  "x64", "python_scalars"])
def test_jaxpr_matches_jax(traced, case):
    expected, got = traced
    assert got[case] == expected[case]


@pytest.mark.parametrize("case", ["static_traced", "static_unhashable"])
def test_unhashable_static_argument_raises_like_jax(traced, case):
    # The same exception type; the message is jaxort's own.
    for results in traced:
        assert results[case].startswith("ValueError: ")
        assert "hashable" in results[case]


class _Incomparable:
    def __hash__(self):
        return 0

    def __eq__(self, other):
        raise RuntimeError("no equality")


@pytest.mark.parametrize(("first", "second"), [
    (1, 1), (1, 2), (1, 1.0), (1, True), (0.0, -0.0), (numpy.nan, numpy.nan), ("a", "a"), ((1, 2), (1, 2)),
    ((1,), (1.0,)), (None, None), (numpy.float32(1), 1.0), (_Incomparable(), _Incomparable()),
], ids=str)
def test_static_arguments_compare_like_jaxlib(first, second):
    from jaxlib import _jax

    from jaxort.realjax import _jaxlib

    def compare(parse_arguments, *, keyword):
        def signature(value):
            args, kwargs, names = ([2.0], [value], ("n",)) if keyword else ([2.0, value], [], ())
            return parse_arguments(args, kwargs, names, () if keyword else (1,), ("n",) if keyword else (),
                                   jax.tree_util.default_registry)[0]

        left, right = signature(first), signature(second)
        try:
            equal = left == right
        except ValueError:
            return "ValueError"
        if equal:
            assert hash(left) == hash(right)
        return equal

    for keyword in (False, True):
        assert compare(_jaxlib.parse_arguments, keyword=keyword) == compare(_jax.jax_jit.parse_arguments,
                                                                            keyword=keyword)


def test_install_after_jax_import_raises():
    code = "import jax, jaxort.realjax\ntry:\n    jaxort.realjax.install(object())\nexcept RuntimeError as e:\n    print(e)"
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "must run before" in process.stdout


def test_native_without_canonicalize_raises():
    code = ("import types, jaxort.realjax\ntry:\n    jaxort.realjax.install(types.SimpleNamespace(pytree=1))\n"
            "except ImportError as e:\n    print(e)")
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "lacks the submodules" in process.stdout


@pytest.fixture(scope="module")
def computed():
    pytest.importorskip("jax2onnx")
    return _run("run_cases.py", realjax=False), _run("run_cases.py", realjax=True)


def _assert_same(got, expected):
    if isinstance(expected, str):
        assert got == expected
    elif isinstance(expected, list):
        assert isinstance(got, list) and len(got) == len(expected)
        for got_item, expected_item in zip(got, expected, strict=True):
            _assert_same(got_item, expected_item)
    else:
        assert isinstance(got, dict), got
        assert (got["dtype"], got["shape"]) == (expected["dtype"], expected["shape"])
        if expected["dtype"].startswith(("int", "uint", "bool")):
            assert got["value"] == expected["value"]
        else:
            numpy.testing.assert_allclose(got["value"], expected["value"], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("case", ["jit", "grad", "vmap_grad", "eager_ops", "array_methods", "indexing", "random_jit",
                                  "random_eager", "random_prngkey", "key_data", "scan_jit", "fori_loop", "cond",
                                  "logsumexp", "python_float", "asarray_numpy", "device_put", "repr", "repr_weak",
                                  "str"])
def test_results_match_jax(computed, case):
    expected, got = computed
    _assert_same(got[case], expected[case])


def test_memo_matches_jax():
    pytest.importorskip("jax2onnx")
    pytest.importorskip("memo")
    expected, got = _run("memo_cases.py", realjax=False), _run("memo_cases.py", realjax=True)
    assert got.keys() == expected.keys()
    for name in expected:
        numpy.testing.assert_allclose(got[name], expected[name], rtol=1e-5, atol=1e-6, err_msg=name)
