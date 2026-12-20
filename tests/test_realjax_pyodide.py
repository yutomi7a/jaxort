"""jaxort.realjax in the browser stack: Pyodide 314 + the WebAssembly jaxlib + onnxruntime-web, compared with JAX.

Needs Node.js 22+, `pnpm install` in tests/web_realjax, and the path of a `_jaxlib_wasm` build (see jaxlib_wasm/) in
the JAXLIB_WASM environment variable. Skipped otherwise. Pyodide installs JAX, jax2onnx and onnx from PyPI.
"""
import json
import os
import pathlib
import shutil
import subprocess

import numpy
import pytest
from test_realjax import _assert_same, _run

WEB = pathlib.Path(__file__).parent / "web_realjax"
ROOT = WEB.parent.parent
NATIVE = os.environ.get("JAXLIB_WASM", "")
pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not (WEB / "node_modules" / "pyodide").exists() or not os.path.isfile(NATIVE),
    reason="Node.js, tests/web_realjax/node_modules or JAXLIB_WASM is missing",
)


def _jspi_flags():
    """Node.js 22 needs a flag to enable JSPI; newer versions reject it as an unknown option."""
    flag = "--experimental-wasm-jspi"
    accepted = subprocess.run(["node", flag, "-e", ""], capture_output=True, check=False).returncode == 0
    return [flag] if accepted else []


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    output = tmp_path_factory.mktemp("wheel")
    subprocess.run(["uv", "build", "-q", "--wheel", "-o", str(output), str(ROOT)], check=True)
    return next(output.glob("jaxort-*.whl"))


def _run_web(wheel, script):
    process = subprocess.run(  # noqa: PLW1510  (returncode is asserted below)
        ["node", *_jspi_flags(), str(WEB / "run_realjax.mjs"), str(wheel), NATIVE,
         str(pathlib.Path(__file__).parent / "realjax" / script)],
        capture_output=True, text=True, timeout=900,
    )
    assert process.returncode == 0, process.stderr[-3000:]
    assert "jaxlib is StubModule" in process.stderr
    return json.loads(process.stdout.strip().splitlines()[-1])


def test_run_cases_match_jax(wheel):
    pytest.importorskip("jax2onnx")
    got, expected = _run_web(wheel, "run_cases.py"), _run("run_cases.py", realjax=False)
    assert got.keys() == expected.keys()
    for name in expected:
        _assert_same(got[name], expected[name])


def test_memo_matches_jax(wheel):
    pytest.importorskip("memo")
    got, expected = _run_web(wheel, "memo_cases.py"), _run("memo_cases.py", realjax=False)
    for name in expected:
        numpy.testing.assert_allclose(got[name], expected[name], rtol=1e-5, atol=1e-6, err_msg=name)

