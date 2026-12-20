"""jaxort.realjax: real JAX on a stand-in jaxlib, compared with real JAX on real jaxlib.

Each side runs in its own process, because the stand-in must be installed before anything imports `jax`. On CPython
the compiled parts come from the installed jaxlib (tests/realjax/native_from_jaxlib.py), so these tests check the
Python side of jaxort.realjax; tests/web checks the WebAssembly build.
"""
import json
import pathlib
import subprocess
import sys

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
                                  "jit_kwargs", "static_traced", "static_argnums", "static_argnames",
                                  "static_unhashable", "x64", "python_scalars"])
def test_jaxpr_matches_jax(traced, case):
    expected, got = traced
    assert got[case] == expected[case]


def test_install_after_jax_import_raises():
    code = "import jax, jaxort.realjax\ntry:\n    jaxort.realjax.install(object())\nexcept RuntimeError as e:\n    print(e)"
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "must run before" in process.stdout


def test_native_without_canonicalize_raises():
    code = ("import types, jaxort.realjax\ntry:\n    jaxort.realjax.install(types.SimpleNamespace(pytree=1))\n"
            "except ImportError as e:\n    print(e)")
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "lacks the submodules" in process.stdout

