// Install the jaxort wheel into Pyodide and compute a real memo-lang model with onnxruntime-web.
// Usage: node --experimental-wasm-jspi run_pyodide.mjs <jaxort wheel> <Python script>
// (Pyodide's run_sync uses JSPI, so Node.js 22 needs --experimental-wasm-jspi)
import { loadPyodide } from "pyodide";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const [wheel, script] = process.argv.slice(2);
const py = await loadPyodide({ stdout: (s) => console.log(s), stderr: (s) => console.error(s) });
await py.loadPackage(["numpy", "micropip"], { messageCallback: () => {} });
const name = path.basename(wheel);
py.FS.writeFile("/tmp/" + name, fs.readFileSync(wheel));
// Copy every .py next to the script into /tmp (for models the script imports)
for (const f of fs.readdirSync(path.dirname(script))) {
  if (f.endsWith(".py")) py.FS.writeFile("/tmp/" + f, fs.readFileSync(path.join(path.dirname(script), f)));
}
const mod = path.basename(script, ".py");
py.globals.set("ORT_URL", "file://" + path.join(here, "node_modules/onnxruntime-web/dist") + "/");
await py.runPythonAsync(`
import micropip
await micropip.install("emfs:/tmp/${name}")
await micropip.install("memo-lang==1.3.3", deps=False)  # memo-lang declares a dependency on jax, hence deps=False
import jaxort
await jaxort.init_web(ORT_URL)
jaxort.install()
`);
// Model calls wait for onnxruntime-web via run_sync, so call through callPromising
const main = py.runPython(`
def _main():
    import sys, traceback
    sys.path.insert(0, "/tmp")
    try:
        __import__("${mod}")
    except BaseException:
        traceback.print_exc()
        return 1
    return 0
_main`);
process.exit(await main.callPromising());
