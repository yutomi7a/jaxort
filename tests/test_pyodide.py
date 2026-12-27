"""Run jaxort with the same stack as the browser (Pyodide + jax-js / onnxruntime-web) and compare with plain Python.

Requires Node.js 22+ and `pnpm install` in tests/web. Skipped otherwise.
"""
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tomllib

import numpy
import pytest

from jaxort._jax_js import JAX_JS_FILES, JAX_JS_VERSION
from jaxort._runtime import ORT_FILES, ORT_VERSION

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


# The runner used to install memo-lang with micropip, which takes whatever PyPI serves for "memo-lang==1.3.3" with no
# hash written anywhere. It now downloads one wheel and checks its SHA-256; the two must be the ones uv.lock records.
def test_runner_pins_memo_lang_as_uv_lock():
    runner = (WEB / "run_pyodide.mjs").read_text()
    block = re.search(r"const MEMO_LANG_WHEEL = \{(.*?)\};", runner, re.DOTALL)
    assert block is not None
    url = re.search(r'url: "([^"]+)"', block.group(1))
    sha256 = re.search(r'sha256: "([0-9a-f]{64})"', block.group(1))
    assert url is not None and sha256 is not None
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    (memo,) = [package for package in lock["package"] if package["name"] == "memo-lang"]
    assert {"url": url.group(1), "hash": f"sha256:{sha256.group(1)}"} in [
        {"url": wheel["url"], "hash": wheel["hash"]} for wheel in memo["wheels"]
    ]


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


# Run a script with CPython and onnxruntime, for the results to compare with.
def _run_cpython(script):
    local = subprocess.run(
        [sys.executable, "-c", f"import jaxort, runpy; jaxort.install(); runpy.run_path('{script}')"],
        capture_output=True, text=True, cwd=WEB, check=True,
    )
    return _last_json(local.stdout)


# check_rsa.py: a real memo model. check_extras.py: jax.random, jax.lax, jax.grad (uint32, Loop, ScatterElements)
# check_array_ops.py: jnp operator functions and array operations
# check_linalg.py: linear algebra (Loops with MatMul) and the scipy.stats distributions, with gradients
# On jax-js, the models it cannot run (Loops among them) fall back to onnxruntime-web.
@pytest.mark.parametrize("backend", ["onnxruntime-web", "jax-js"])
@pytest.mark.parametrize("script", ["check_rsa.py", "check_extras.py", "check_array_ops.py", "check_linalg.py"])
def test_pyodide_matches_cpython(wheel, script, backend):
    # Run the script in Pyodide; stderr names the backend, which shows what ran.
    web = subprocess.run(  # noqa: PLW1510  (returncode is asserted below)
        ["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(WEB / script)],
        capture_output=True, text=True, timeout=600, env={**os.environ, "JAXORT_BACKEND": backend},
    )
    assert web.returncode == 0, web.stderr[-3000:]
    assert f"backend: {backend}" in web.stderr
    got, expected = _last_json(web.stdout), _run_cpython(script)
    assert got.keys() == expected.keys()
    # jax-js divides by multiplying by the reciprocal, which may be an ulp off.
    rtol = 1e-7 if backend == "onnxruntime-web" else 3e-7
    for name in expected:
        numpy.testing.assert_allclose(got[name], expected[name], atol=1e-5, rtol=rtol, err_msg=name)


def _assert_same_edges(got, expected, subnormals):
    """Compare check_edges.py's results: nan, inf and every value, but not the sign of 0, which jax-js does not keep."""
    assert got.keys() == expected.keys()
    for name in expected:
        if name.startswith("integer") or expected[name][:1] in (["True"], ["False"]) or not expected[name]:
            assert got[name] == expected[name], name
            continue
        values, references = numpy.array(got[name], float), numpy.array(expected[name], float)
        if not subnormals:
            references[numpy.abs(references) < 2.0**-126] = 0
        numpy.testing.assert_allclose(values, references, rtol=1e-3, atol=0, err_msg=name)  # printed with 4 digits


def test_jax_js_edge_values(wheel):
    web = subprocess.run(["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(WEB / "check_edges.py")],
                         capture_output=True, text=True, timeout=600, env={**os.environ, "JAXORT_BACKEND": "jax-js"}, check=False)
    assert web.returncode == 0, web.stderr[-3000:]
    assert "fallbacks: {}" in web.stderr  # all of it ran on jax-js
    _assert_same_edges(_last_json(web.stdout), _run_cpython("check_edges.py"), subnormals=True)


# jax-js computed a table again for every element of the grid that it was broadcast to: this model took about 100 times
# as long as with the table given as an argument.
def test_jax_js_computes_broadcast_tables_once(wheel):
    web = subprocess.run(["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(WEB / "check_broadcast.py")],
                         capture_output=True, text=True, timeout=600, env={**os.environ, "JAXORT_BACKEND": "jax-js"}, check=False)
    assert web.returncode == 0, web.stderr[-3000:]
    assert "backend: jax-js" in web.stderr
    got, expected = _last_json(web.stdout), _run_cpython("check_broadcast.py")
    assert got.keys() == expected.keys()
    for name in expected:  # nan and inf must be the same; 3e38 - 3e38 + 1 depends on the order of the additions
        atol = 1e32 if name == "special" else 1e-6
        numpy.testing.assert_allclose(got[name], expected[name], rtol=1e-5, atol=atol, err_msg=name)
    (ratio,) = re.findall(r"ratio: ([\d.]+)", web.stderr)
    assert float(ratio) < 3


# WebGPU needs a real browser and a GPU, which CI does not have. On a GPU, jax-js's isnan was False for nan, and the 0 / 0
# of a normalization became 3.4e38.
@pytest.mark.skipif(not os.environ.get("JAXORT_TEST_FIREFOX"), reason="set JAXORT_TEST_FIREFOX=1 to test WebGPU in Firefox")
def test_webgpu_edge_values(wheel):
    web = subprocess.run(["node", str(WEB / "run_firefox.mjs"), str(wheel), str(WEB / "check_edges.py"), "webgpu"],
                         capture_output=True, text=True, timeout=120, check=False)
    assert web.returncode == 0, web.stderr[-3000:]
    assert 'runs: {"webgpu"' in web.stderr and "fallbacks: {}" in web.stderr
    _assert_same_edges(_last_json(web.stdout), _run_cpython("check_edges.py"), subnormals=False)


def test_jax_js_files_are_those_of_the_npm_release():
    directory = WEB / "node_modules" / "@jax-js" / "jax"
    assert json.loads((directory / "package.json").read_text())["version"] == JAX_JS_VERSION
    assert {name: hashlib.sha256((directory / "dist" / name).read_bytes()).hexdigest() for name in JAX_JS_FILES} == JAX_JS_FILES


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


# onnxruntime-web used to keep every session (and its model in WebAssembly memory) for the life of the page:
# 1500 dropped models left 1501 sessions. At most MAX_SESSIONS now stay live, as on onnxruntime, also for one function
# traced for many shapes; an evicted model is loaded again when it runs.
SESSIONS_SCRIPT = """
import gc, json
import numpy as np
import jaxort
from js import globalThis

backend = jaxort.get_backend()
backend.MAX_SESSIONS = 8
def js_sessions():
    return len(globalThis.Object.keys(globalThis.__jaxort.sessions))

held = jaxort.jit(lambda value: value * 7.5 - 1)
results = [float(held(np.float32(2.0)))]
for index in range(100):
    results.append(float(jaxort.jit(lambda value, index=index: value * index + 1)(np.float32(2.0))))
gc.collect()
live = js_sessions()
before = jaxort.STATS["sessions"]
results += [float(held(np.float32(4.0))), float(jaxort.jit(lambda value: value * 7.5 - 1)(np.float32(0.0)))]
shared = jaxort.STATS["sessions"] - before
for _ in range(5):
    results.append(jaxort.vmap(lambda value: value * 3 + 0.25)(np.array([1.0, 2.0], np.float32)).tolist())
    gc.collect()
vmap = jaxort.STATS["sessions"] - before - shared
shaped = jaxort.jit(lambda value: value * 2.0 + 1.0)
shapes_ok = all(shaped(np.arange(size, dtype=np.float32)).tolist() == (np.arange(size) * 2.0 + 1.0).tolist()
                for size in range(1, 41))
gc.collect()
print(json.dumps({"live": live, "shared": shared, "vmap": vmap, "results": results, "shapes_ok": shapes_ok,
                  "live_after_shapes": js_sessions()}))
"""


def test_web_sessions_released(wheel, tmp_path):
    script = tmp_path / "sessions_check.py"
    script.write_text(SESSIONS_SCRIPT)
    result = subprocess.run(["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(script)],
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-3000:]
    report = _last_json(result.stdout)
    assert report["live"] <= 8
    assert report["shared"] == 1  # the held function loads its evicted model again, and an identical model shares it
    assert report["vmap"] <= 1  # eager vmap re-traces each call but reuses the live session
    assert report["shapes_ok"] and report["live_after_shapes"] <= 8  # one function on 40 shapes
    assert report["results"][:101] == [14.0] + [2.0 * index + 1 for index in range(100)]
    assert report["results"][101:103] == [29.0, -1.0]
    assert report["results"][103:] == [[3.25, 6.25]] * 5


# onnxruntime-web used to be imported straight from its URL, with nothing checking what was served there. jaxort now
# downloads each file once, checks its SHA-256 and runs onnxruntime-web from the checked bytes.
def test_ort_files_are_those_of_the_npm_release():
    # pnpm checks node_modules against pnpm-lock.yaml, so these are the files npm publishes for ORT_VERSION.
    package = json.loads((WEB / "node_modules" / "onnxruntime-web" / "package.json").read_text())
    assert package["version"] == ORT_VERSION
    dist = WEB / "node_modules" / "onnxruntime-web" / "dist"
    assert {name: hashlib.sha256((dist / name).read_bytes()).hexdigest() for name in ORT_FILES} == ORT_FILES


# A backend made without init_web loads onnxruntime-web at its first computation, through run_sync.
LAZY_SCRIPT = """
import json
import __main__
import numpy as np
import jaxort
from jaxort import _runtime

jaxort.set_backend(_runtime.WebBackend(__main__.ORT_URL))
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
    # Once for init_web in the runner and once for the backend above; onnxruntime-web downloads nothing itself.
    assert sorted(served) == sorted(list(ORT_FILES) * 2)



# Without an init function, Pyodide computes on jax-js, which is loaded at the first computation through run_sync, and
# loads onnxruntime-web only for a model jax-js cannot run (here one whose plan is refused). Each file is downloaded once.
DEFAULT_SCRIPT = """
import json
import __main__
import numpy as np
import jaxort

backend = jaxort.get_backend()
backend.url = backend.ort_url = __main__.ORT_URL  # the files served by the runner, not jsDelivr
ready_before = backend.ready
value = jaxort.jit(lambda value: value * 2.0 + 1.0)(np.array([0.0, 3.5], np.float32)).tolist()
from jaxort import _plan
plan = _plan.make_plan
def refuse(model, shapes):
    raise _plan.Unsupported("a model that jax-js cannot run")
_plan.make_plan = refuse
loop = float(jaxort.jit(lambda value: jaxort.lax.while_loop(lambda carry: carry < 10.0, lambda carry: carry * 2.0, value))(
    np.float32(1.5)))
_plan.make_plan = plan
again = jaxort.jit(lambda value: value - 1.0)(np.float32(2.0)).tolist()
print(json.dumps({"name": backend.name, "ready_before": ready_before, "ready": backend.ready, "value": value,
                  "loop": loop, "again": again, "runs": dict(backend.runs)}))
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
    assert report["value"] == [1.0, 8.0] and report["loop"] == 12.0 and report["again"] == 1.0
    assert report["runs"] == {"wasm": 2, "onnxruntime-web": 1}
    served = [line.removeprefix("served: ") for line in result.stderr.splitlines() if line.startswith("served: ")]
    assert sorted(served) == sorted([*JAX_JS_FILES, *ORT_FILES])

@pytest.mark.parametrize("changed", list(ORT_FILES))
def test_web_rejects_a_changed_file(wheel, tmp_path, changed):
    dist = WEB / "node_modules" / "onnxruntime-web" / "dist"
    served = tmp_path / "dist"
    served.mkdir()
    for name in ORT_FILES:
        data = (dist / name).read_bytes()
        (served / name).write_bytes(data + b"\n" if name == changed else data)
    script = tmp_path / "unreached.py"
    script.write_text('print("unreached")\n')
    result = subprocess.run(["node", *_jspi_flags(), str(WEB / "run_pyodide.mjs"), str(wheel), str(script)],
                            capture_output=True, text=True, timeout=600, env={**os.environ, "JAXORT_ORT_DIR": str(served)})
    assert result.returncode != 0
    assert "unreached" not in result.stdout
    actual = hashlib.sha256((served / changed).read_bytes()).hexdigest()
    assert re.search(rf"RuntimeError: SHA-256 mismatch for http://127\.0\.0\.1:\d+/{re.escape(changed)}: "
                     rf"expected {ORT_FILES[changed]}, got {actual}\.", result.stderr), result.stderr[-3000:]
