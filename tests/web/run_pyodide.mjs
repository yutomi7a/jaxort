// Install the jaxort wheel into Pyodide and run a Python script on it, computing on jax-js.
// Usage: node [--experimental-wasm-jspi] run_pyodide.mjs <jaxort wheel> <Python script>
// (Pyodide's run_sync uses JSPI. Node.js 22 needs the flag to enable it; Node.js 26 rejects the flag)
// JAXORT_WITH_OPTAX=1 installs optax too (after jaxort.install(), the script can import it).
import { loadPyodide } from "pyodide";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { fetchVerified } from "./fetch_verified.mjs";

// memo-lang's wheel, checked against its SHA-256 before it is installed.
const MEMO_LANG_WHEEL = {
  url: "https://files.pythonhosted.org/packages/5f/e0/3ee89b4e67dbfed0bbe8847049902634fb451c8e6cde04431426ca41eadc/memo_lang-1.3.3-py3-none-any.whl",
  sha256: "7048f4a7cfb7b1926ec4760598528cf7211d3abfc2798ef617f94195d0c167f9",
};
// optax and absl-py, which optax imports, checked the same way; only with JAXORT_WITH_OPTAX, since the other scripts
// need neither. optax declares dependencies on jax and jaxlib, hence deps=False below.
const OPTAX_WHEELS = [
  {
    url: "https://files.pythonhosted.org/packages/b3/7d/01e62f59e4166af1be6238d9f2b7f3453630c51b8044b412d05b5606532a/absl_py-2.5.1-py3-none-any.whl",
    sha256: "721200f2f0e9960f2ca9dc3a2a706b201f5f75d812c158f059cbbe29eeafbdb8",
  },
  {
    url: "https://files.pythonhosted.org/packages/07/18/3ebc9263daccd4c41a5d90785f467eb24d450355f8c7089906d154677797/optax-0.2.9-py3-none-any.whl",
    sha256: "ec037b3975685e2550f9cc4994feda1492162ff9b812a0ea5face18c8fdf2948",
  },
];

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
// Download memo-lang (and optax) here rather than with micropip, which would take whatever PyPI serves.
const thirdParty = [MEMO_LANG_WHEEL, ...(process.env.JAXORT_WITH_OPTAX ? OPTAX_WHEELS : [])];
const thirdPartyNames = [];
for (const { url, sha256 } of thirdParty) {
  const fileName = path.basename(new URL(url).pathname);
  pyodide.FS.writeFile("/tmp/" + fileName, await fetchVerified(url, sha256));
  thirdPartyNames.push(fileName);
}
// Serve jax-js from node_modules instead of the CDN, over HTTP because jaxort downloads it with fetch, which Node.js
// does not implement for file: URLs. JAXORT_JS_DIR serves another directory and JAXORT_LOG_REQUESTS names each file
// served on stderr (for the tests of the SHA-256 check). JAXORT_BACKEND=none calls no init function, so that the
// script loads jax-js at its first computation, as jaxort does by default.
const jaxJsDir = process.env.JAXORT_JS_DIR ?? path.join(here, "node_modules/@jax-js/jax/dist");
const server = http.createServer((request, response) => {
  const fileName = path.basename(new URL(request.url, "http://localhost").pathname);
  const file = path.join(jaxJsDir, fileName);
  if (process.env.JAXORT_LOG_REQUESTS) console.error("served: " + fileName);
  if (!fs.existsSync(file)) return response.writeHead(404).end();
  response.writeHead(200).end(fs.readFileSync(file));
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
server.unref();  // the server does not keep the process alive
pyodide.globals.set("FILES_URL", `http://127.0.0.1:${server.address().port}/`);
// Writes to a pipe are asynchronous in Node.js, and process.exit drops what is still queued: output read
// through a pipe (as pytest does) stopped after 64 KB. A write's callback runs once everything before it
// has been flushed, so wait for an empty write to each stream before exiting.
const exit = async (code) => {
  await Promise.all([process.stdout, process.stderr].map((stream) => new Promise((resolve) => stream.write("", resolve))));
  process.exit(code);
};
// An error in the setup (such as a file of jax-js that fails its check) is reported the same way: thrown
// from the top level, it was printed while Node.js exited, and through a pipe only its first line arrived.
try {
  await pyodide.runPythonAsync(`
import micropip
await micropip.install("emfs:/tmp/${name}")
for _name in ${JSON.stringify(thirdPartyNames)}:  # they declare dependencies on jax, hence deps=False
    await micropip.install("emfs:/tmp/" + _name, deps=False)
import jaxort
${process.env.JAXORT_BACKEND === "none" ? "" : "await jaxort.init_jax_js(FILES_URL)"}
jaxort.install()
`);
} catch (error) {
  console.error(error.message);
  await exit(1);
}
// Model calls wait for jax-js via run_sync, so call through callPromising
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
