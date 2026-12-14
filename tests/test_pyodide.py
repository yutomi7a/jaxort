"""Run jaxort with the same stack as the browser (Pyodide + onnxruntime-web) and compare with plain Python.

Requires Node.js 22+ and `pnpm install` in tests/web. Skipped otherwise.
"""
import json
import pathlib
import shutil
import subprocess
import sys

import numpy
import pytest

WEB = pathlib.Path(__file__).parent / "web"
ROOT = WEB.parent.parent
# Skip the whole module unless Node.js and the JavaScript dependencies are available.
pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not (WEB / "node_modules" / "pyodide").exists(),
    reason="Node.js or tests/web/node_modules is missing",
)


# The scripts print their results as JSON on the last line of stdout.
def _last_json(output):
    return json.loads(output.strip().splitlines()[-1])


def _jspi_flags():
    """Node.js 22 needs a flag to enable JSPI; newer versions reject it as an unknown option."""
    flag = "--experimental-wasm-jspi"
    accepted = subprocess.run(["node", flag, "-e", ""], capture_output=True, check=False).returncode == 0
    return [flag] if accepted else []


# Build the wheel once for all scripts.
@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    output = tmp_path_factory.mktemp("wheel")
    subprocess.run(["uv", "build", "-q", "--wheel", "-o", str(output), str(ROOT)], check=True)
    return next(output.glob("jaxort-*.whl"))


# check_rsa.py: a real memo model. check_extras.py: jax.random, jax.lax, jax.grad (uint32, Loop, ScatterElements)
# check_array_ops.py: jnp operator functions and array operations
@pytest.mark.parametrize("script", ["check_rsa.py", "check_extras.py", "check_array_ops.py"])
def test_pyodide_matches_cpython(wheel, script):
    # Run the script in Pyodide; stderr names the backend, which shows that onnxruntime-web ran.
    web = subprocess.run(  # noqa: PLW1510  (returncode is asserted below)
        ["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(WEB / script)],
        capture_output=True, text=True, timeout=600,
    )
    assert web.returncode == 0, web.stderr[-3000:]
    assert "backend: onnxruntime-web" in web.stderr
    # Run the same script with CPython and onnxruntime, then compare the results.
    local = subprocess.run(
        [sys.executable, "-c", f"import jaxort, runpy; jaxort.install(); runpy.run_path('{script}')"],
        capture_output=True, text=True, cwd=WEB, check=True,
    )
    got, expected = _last_json(web.stdout), _last_json(local.stdout)
    assert got.keys() == expected.keys()
    for name in expected:
        numpy.testing.assert_allclose(got[name], expected[name], atol=1e-5, err_msg=name)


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
