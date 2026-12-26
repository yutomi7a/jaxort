// Install the jaxort wheel into Pyodide and compute a real memo-lang model with onnxruntime-web.
// Usage: node [--experimental-wasm-jspi] run_pyodide.mjs <jaxort wheel> <Python script>
// (Pyodide's run_sync uses JSPI. Node.js 22 needs the flag to enable it; Node.js 26 rejects the flag)
import { loadPyodide } from "pyodide";
import fs from "node:fs";
import http from "node:http";
import module from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { fetchVerified } from "./fetch_verified.mjs";

// memo-lang's wheel, as uv.lock records it (tests/test_pyodide.py checks that the two agree).
const MEMO_LANG_WHEEL = {
  url: "https://files.pythonhosted.org/packages/5f/e0/3ee89b4e67dbfed0bbe8847049902634fb451c8e6cde04431426ca41eadc/memo_lang-1.3.3-py3-none-any.whl",
  sha256: "7048f4a7cfb7b1926ec4760598528cf7211d3abfc2798ef617f94195d0c167f9",
};

// Command-line arguments: the wheel to install and the Python script to run.
const here = path.dirname(fileURLToPath(import.meta.url));
const [wheel, script] = process.argv.slice(2);
// Forward Python's stdout and stderr to the Node.js process.
const pyodide = await loadPyodide({ stdout: (text) => console.log(text), stderr: (text) => console.error(text) });
await pyodide.loadPackage(["numpy", "micropip"], { messageCallback: () => {} });
// Copy the wheel into Pyodide's in-memory file system.
const name = path.basename(wheel);
pyodide.FS.writeFile("/tmp/" + name, fs.readFileSync(wheel));
// Copy every .py next to the script into /tmp (for models the script imports)
for (const fileName of fs.readdirSync(path.dirname(script))) {
  if (fileName.endsWith(".py")) pyodide.FS.writeFile("/tmp/" + fileName, fs.readFileSync(path.join(path.dirname(script), fileName)));
}
const moduleName = path.basename(script, ".py");
// Download memo-lang here rather than with micropip, which would take whatever PyPI serves.
const memoName = path.basename(new URL(MEMO_LANG_WHEEL.url).pathname);
pyodide.FS.writeFile("/tmp/" + memoName, await fetchVerified(MEMO_LANG_WHEEL.url, MEMO_LANG_WHEEL.sha256));
// Serve onnxruntime-web from node_modules instead of the CDN, over HTTP because jaxort downloads it with fetch, which
// Node.js does not implement for file: URLs. JAXORT_ORT_DIR serves another directory and
// JAXORT_LOG_REQUESTS names each file served on stderr (for the tests of the SHA-256 check).
// JAXORT_BACKEND=jax-js runs the script on jax-js (its files are served from the same URL) instead of onnxruntime-web,
// and JAXORT_BACKEND=none calls no init function, so that the script runs on the backend jaxort makes by default.
const ortDir = process.env.JAXORT_ORT_DIR ?? path.join(here, "node_modules/onnxruntime-web/dist");
const jaxJsDir = path.join(here, "node_modules/@jax-js/jax/dist");
// onnxruntime-web defines a global Worker on Node.js, which has none. jax-js looks for one whenever it compiles, and
// takes its appearance to mean that its memory is shared, which it is not. Browsers have a Worker from the start.
if (["jax-js", "none"].includes(process.env.JAXORT_BACKEND)) Object.defineProperty(globalThis, "Worker", { get: () => undefined, set: () => {} });
const server = http.createServer((request, response) => {
  const fileName = path.basename(new URL(request.url, "http://localhost").pathname);
  const file = [ortDir, jaxJsDir].map((directory) => path.join(directory, fileName)).find((name) => fs.existsSync(name)) ?? fileName;
  if (process.env.JAXORT_LOG_REQUESTS) console.error("served: " + path.basename(file));
  if (!fs.existsSync(file)) return response.writeHead(404).end();
  response.writeHead(200).end(fs.readFileSync(file));
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
server.unref();  // the server does not keep the process alive
pyodide.globals.set("ORT_URL", `http://127.0.0.1:${server.address().port}/`);
// jaxort imports Emscripten's module from a data: URL, with import.meta.url replaced by the http: URL it came from.
// On Node.js, that module calls createRequire(import.meta.url), which takes only file paths. Browsers never run this.
const createRequire = module.createRequire;
module.createRequire = (filename) => createRequire(String(filename).startsWith("http:") ? import.meta.url : filename);
module.syncBuiltinESMExports();
// Writes to a pipe are asynchronous in Node.js, and process.exit drops what is still queued: output read
// through a pipe (as pytest does) stopped after 64 KB. A write's callback runs once everything before it
// has been flushed, so wait for an empty write to each stream before exiting.
const exit = async (code) => {
  await Promise.all([process.stdout, process.stderr].map((stream) => new Promise((resolve) => stream.write("", resolve))));
  process.exit(code);
};
// An error in the setup (such as a file of onnxruntime-web that fails its check) is reported the same way: thrown
// from the top level, it was printed while Node.js exited, and through a pipe only its first line arrived.
try {
  await pyodide.runPythonAsync(`
import micropip
await micropip.install("emfs:/tmp/${name}")
await micropip.install("emfs:/tmp/${memoName}", deps=False)  # memo-lang declares a dependency on jax, hence deps=False
import jaxort
${{ "jax-js": "await jaxort.init_jax_js(ORT_URL, ort_url=ORT_URL)", none: "" }[process.env.JAXORT_BACKEND] ?? "await jaxort.init_web(ORT_URL)"}
jaxort.install()
`);
} catch (error) {
  console.error(error.message);
  await exit(1);
}
// Model calls wait for onnxruntime-web via run_sync, so call through callPromising
// Import the script as a module; the return value becomes the process exit code.
const main = pyodide.runPython(`
def _main():
    import sys, traceback
    sys.path.insert(0, "/tmp")
    try:
        __import__("${moduleName}")
    except BaseException:
        traceback.print_exc()
        return 1
    return 0
_main`);
await exit(await main.callPromising());
