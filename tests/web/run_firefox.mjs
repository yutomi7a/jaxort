// Run a Python script on jaxort in Pyodide in a headless Firefox, which has WebGPU (Node.js has none).
// Usage: node run_firefox.mjs <jaxort wheel> <Python script> [device: auto | wasm | webgpu | onnxruntime-web]
// Output goes to stdout and stderr, as in run_pyodide.mjs. It needs a Firefox with WebAssembly JSPI (153 or newer).
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const [wheel, script, device = "webgpu"] = process.argv.slice(2);
const modules = path.join(here, "node_modules");
// Everything is served from node_modules or next to the script; the wheels of NumPy and micropip are those that
// run_pyodide.mjs left in Pyodide's directory (Pyodide checks their SHA-256).
const directories = ["pyodide", "onnxruntime-web/dist", "@jax-js/jax/dist"].map((name) => path.join(modules, name));
// Every .py next to the script, for models that it imports.
const scripts = fs.readdirSync(path.dirname(script)).filter((name) => name.endsWith(".py"));
directories.push(path.dirname(script));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const wheelName = path.basename(wheel), moduleName = path.basename(script, ".py");
const start = device === "onnxruntime-web" ? "init_web(URL)" : `init_jax_js(URL, "${device}", ort_url=URL)`;
const page = `<!doctype html><script type="module">
const send = (stream, text) => fetch("/" + stream, { method: "POST", body: text + "\\n" });
let pending = Promise.resolve();
const print = (stream) => (text) => { pending = pending.then(() => send(stream, text)); };
let code = 1;
try {
  const { loadPyodide } = await import("/pyodide.mjs");
  const pyodide = await loadPyodide({ indexURL: "/", stdout: print("stdout"), stderr: print("stderr") });
  await pyodide.loadPackage(["numpy", "micropip"], { messageCallback: () => {} });
  for (const name of ${JSON.stringify(scripts)}) pyodide.FS.writeFile("/tmp/" + name, await (await fetch("/" + name)).text());
  pyodide.globals.set("URL", location.origin + "/");
  code = await pyodide.runPythonAsync(\`
import sys, traceback, micropip
await micropip.install(URL + "${wheelName}")
import jaxort
await jaxort.${start}
jaxort.install()
sys.path.insert(0, "/tmp")
try:
    __import__("${moduleName}")
    code = 0
except BaseException:
    traceback.print_exc()
    code = 1
code\`);
} catch (error) { print("stderr")(String(error.stack ?? error)); }
await pending;
await fetch("/exit", { method: "POST", body: String(code) });
</script>`;

const profile = fs.mkdtempSync(path.join(os.tmpdir(), "jaxort-firefox-"));
const preferences = { "dom.webgpu.enabled": true, "gfx.webgpu.ignore-blocklist": true, "browser.shell.checkDefaultBrowser": false,
  "datareporting.policy.dataSubmissionEnabled": false, "app.update.enabled": false };
fs.writeFileSync(path.join(profile, "user.js"), Object.entries(preferences).map(([name, value]) => `user_pref("${name}", ${value});\n`).join(""));
let firefox;
const finish = (code) => {
  firefox?.once("exit", () => {
    fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
    process.exit(code);
  });
  firefox?.kill();
};
const server = http.createServer((request, response) => {
  const name = path.basename(new URL(request.url, "http://localhost").pathname);
  if (request.method === "POST") {
    const chunks = [];
    request.on("data", (chunk) => chunks.push(chunk));
    request.on("end", () => {
      const text = Buffer.concat(chunks).toString();
      response.end();
      if (name === "exit") finish(Number(text));
      else process[name].write(text);
    });
    return;
  }
  const file = name === wheelName ? wheel
    : directories.map((directory) => path.join(directory, name)).find((candidate) => name && fs.existsSync(candidate));
  if (name === "page.html") return response.writeHead(200, { "content-type": "text/html" }).end(page);
  if (!file) return response.writeHead(404).end();
  response.writeHead(200, { "content-type": TYPES[path.extname(file)] ?? "application/octet-stream" }).end(fs.readFileSync(file));
});
server.listen(0, "127.0.0.1", () => {
  firefox = spawn("firefox", ["--headless", "--no-remote", "--profile", profile, `http://127.0.0.1:${server.address().port}/page.html`], { stdio: "ignore" });
});
setTimeout(() => { console.error("no result from Firefox after 100 s"); finish(1); }, 100_000);
