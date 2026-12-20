// Run a script on real JAX in Pyodide: jaxort.realjax with the WebAssembly jaxlib, computing on onnxruntime-web.
// Usage: node [--experimental-wasm-jspi] run_realjax.mjs <jaxort wheel> <_jaxlib_wasm .so> <Python script>
// The script's directory is put on sys.path, so it can import the modules next to it.
import { loadPyodide } from "pyodide";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const [wheel, native, script] = process.argv.slice(2).map((file) => path.resolve(file));
const pyodide = await loadPyodide({ stdout: (text) => console.log(text), stderr: (text) => console.error(text) });
// JAX, jax2onnx and onnx need these Pyodide packages; the rest comes from PyPI below.
await pyodide.loadPackage(["numpy", "ml-dtypes", "micropip", "protobuf", "sympy", "packaging", "typing-extensions"],
                          { messageCallback: () => {} });
pyodide.FS.mkdirTree("/wheels");
pyodide.FS.mkdirTree("/jaxlib_wasm");
pyodide.FS.writeFile("/wheels/" + path.basename(wheel), fs.readFileSync(wheel));
pyodide.FS.writeFile("/jaxlib_wasm/" + path.basename(native), fs.readFileSync(native));
// The script's folder and its parent's web/ folder (memo models) as they are on disk.
pyodide.FS.mkdirTree("/scripts");
for (const fileName of fs.readdirSync(path.dirname(script))) {
  if (fileName.endsWith(".py")) pyodide.FS.writeFile("/scripts/" + fileName, fs.readFileSync(path.join(path.dirname(script), fileName)));
}
pyodide.FS.mkdirTree("/web");
for (const fileName of fs.readdirSync(path.join(here, "..", "web"))) {
  if (fileName.endsWith(".py")) pyodide.FS.writeFile("/web/" + fileName, fs.readFileSync(path.join(here, "..", "web", fileName)));
}
pyodide.globals.set("ORT_URL", "file://" + path.join(here, "node_modules/onnxruntime-web/dist") + "/");
await pyodide.runPythonAsync(`
import micropip
await micropip.install("emfs:/wheels/${path.basename(wheel)}")
# jax pins jaxlib, which has no Pyodide build, and memo-lang depends on jax: install without dependencies.
await micropip.install(["jax==0.12.1", "opt_einsum==3.4.0", "jax2onnx==0.20.0", "onnx==1.23.2", "onnx_ir==1.2.0",
                        "memo-lang==1.3.3"], deps=False)
import sys
sys.path.insert(0, "/jaxlib_wasm")
import jaxort
from jaxort import _runtime
from jaxort.realjax import _execute
backend = _runtime.WebBackend(ORT_URL)
await backend.init()
jaxort.set_backend(backend)
`);
// Installing imports jax2onnx, whose import runs a few computations: they wait for onnxruntime-web with run_sync,
// so install and run the script through callPromising.
const main = pyodide.runPython(`
def _main():
    import runpy, sys, time, traceback
    try:
        start = time.time()
        import jaxort.realjax
        jaxort.realjax.install()
        sys.stderr.write(f"realjax installed in {time.time() - start:.1f}s; jaxlib is {type(sys.modules['jaxlib']).__name__}\\n")
        sys.path.insert(0, "/scripts")
        runpy.run_path("/scripts/${path.basename(script)}", run_name="__main__")
    except BaseException:
        traceback.print_exc()
        return 1
    return 0
_main`);
const exitCode = await main.callPromising();
await Promise.all([process.stdout, process.stderr].map((stream) => new Promise((resolve) => stream.write("", resolve))));
process.exit(exitCode);
