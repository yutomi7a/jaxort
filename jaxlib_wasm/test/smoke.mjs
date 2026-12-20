// Usage: npm install && node smoke.mjs ../_jaxlib_wasm.cpython-314-wasm32-emscripten.so
import { loadPyodide } from 'pyodide';
import fs from 'fs';
const so = process.argv[2] ?? '../_jaxlib_wasm.cpython-314-wasm32-emscripten.so';
const py = await loadPyodide();
await py.loadPackage(['numpy'], { messageCallback: () => {} });
py.FS.mkdirTree('/lib/jaxlib_wasm');
py.FS.writeFile('/lib/jaxlib_wasm/_jaxlib_wasm.cpython-314-wasm32-emscripten.so', fs.readFileSync(so));
py.runPython("import sys; sys.path.insert(0, '/lib/jaxlib_wasm')");
py.runPython(fs.readFileSync(new URL('smoke.py', import.meta.url), 'utf8'));
