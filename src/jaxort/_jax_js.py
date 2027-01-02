"""Runs models on jax-js (https://github.com/ekzhang/jax-js) in the browser, on WebAssembly or WebGPU.

The backend in Pyodide, loaded at the first computation or ahead of it with `await jaxort.init_jax_js()`. It downloads
about 170 KB (compressed), and it has a WebGPU backend, which is faster for models on large grids.

A model is turned into a plan for the shapes of its inputs (`_plan.py`), and each plan into a function that jax-js
compiles. A model that a plan cannot express raises NotImplementedError, which says why (ADR 0002, step c: there is no
fallback to onnxruntime-web any more).

What jax-js computes differently from JAX:

- WebGPU has no float64, so there the sums that jaxort computes in float64 are computed in float32.
- jax-js divides by multiplying by the reciprocal, so a quotient may be off by one ulp.
- jax-js's sin and cos do not reduce large arguments exactly: from |x| = 1e10 on they are wrong (sin(1e20) = -3.3e27).
- jax-js drops additions of 0 and products with 1, so -0 may become 0 and the reverse.
- Gradients of gathers (ScatterElements) and remainders of floats (Mod) run on WebAssembly, also with
  `device="webgpu"` (see `_choose_device`).
- WGSL lets a GPU assume that there is no nan: jax-js's `isnan` was False for every nan on Firefox with an AMD GPU, and
  memo's 0 / 0 became 3.4e38 instead of 0. nan and inf are therefore recognized by their bits here.
"""
from __future__ import annotations

import base64
import collections
import importlib.resources
import json
import re
import weakref
from collections.abc import Mapping
from typing import Any

import numpy as np

from . import _onnx, _plan, _runtime

# jax-js release that the browser downloads from the CDN, and the SHA-256 of the files of it that jaxort loads.
JAX_JS_VERSION = "0.1.30"
JAX_JS_URL = f"https://cdn.jsdelivr.net/npm/@jax-js/jax@{JAX_JS_VERSION}/dist/"
_RUNTIME, _CORE, _WEBGPU, _INDEX = (
    "rolldown-runtime-D7D4PA-g.js", "backend-VHJoW5ib.js", "webgpu-N3kimH-3.js", "index.js")
JAX_JS_FILES = {
    _RUNTIME: "16a983b80655888fa521be8504570aef2fc3713d1a723ff439beddac3a2428c3",
    _CORE: "225aad8870e47909e20813f20723f26d383513b3e633682c1990d8e3b4172463",
    _WEBGPU: "bdf429013407a71a79dace684eccf34a038867cb80fc43e79c56460064ed8894",
    _INDEX: "f78802b7a4477035476970b8d6fea447bf1c3c482b2f9b25d696ef0aa05c7bfa",
}

# From this many elements in the largest value of a model on, `device="auto"` uses WebGPU. Measured with memo models in
# Firefox on a laptop's integrated GPU: a run costs 1 to 3 ms there however small, and WebAssembly was as fast at
# about 100,000 elements.
WEBGPU_MIN_ELEMENTS = 100_000

# JavaScript installed once as globalThis.__jaxortJaxJs (see the file for what it does). sourceURL names it in errors.
_JS_HELPERS_FILE = "_jax_js_helpers.js"


def _js_helpers() -> str:
    source = importlib.resources.files("jaxort").joinpath(_JS_HELPERS_FILE).read_text(encoding="utf-8")
    return f"{source}\n//# sourceURL=jaxort/{_JS_HELPERS_FILE}\n"


def _module_urls(files: Mapping[str, bytes]) -> tuple[str, str]:
    """data: URLs of jax-js's index and WebGPU modules, whose imports of each other are data: URLs too.

    The core module imports the WebGPU module, which imports the core module, and a data: URL cannot contain itself:
    the first of the two takes the URL from `globalThis.__jaxortJaxJs` when it runs.
    """
    def url(name: str, imports: Mapping[str, str]) -> str:
        source = files[name].decode()
        for imported, target in imports.items():
            source, count = re.subn(rf'(from |import\()"\./{re.escape(imported)}"', rf"\g<1>{target}", source)
            if not count:
                raise RuntimeError(f"{name} of jax-js does not import {imported}")
        source += f"\n//# sourceURL=jax-js/{name}\n"  # what error messages call it, instead of the whole data: URL
        return "data:text/javascript;base64," + base64.b64encode(source.encode()).decode()

    core = url(_CORE, {_WEBGPU: "globalThis.__jaxortJaxJs.webgpuUrl"})
    runtime = url(_RUNTIME, {})
    return url(_INDEX, {_RUNTIME: f'"{runtime}"', _CORE: f'"{core}"'}), url(_WEBGPU, {_CORE: f'"{core}"'})


class _Program:
    """A plan compiled by jax-js. The JavaScript side is released when this is collected."""

    def __init__(self, plan: _plan.Plan, device: str, helpers: Any) -> None:
        from pyodide.ffi import to_js

        self.plan, self.device = plan, device
        shapes = {step.output: step.shape for step in plan.steps}
        computed = [name for name, _ in plan.outputs if name in shapes]
        self.shapes = {name: shapes[name] for name in computed}
        used = {name for step in plan.steps for name in (*step.inputs, *step.attributes.get("constants", ()))}
        self.used = used  # the plan reads no empty input, which jax-js could not make an array of
        steps = json.dumps([[step.op, step.inputs, step.output, step.attributes, step.shape, step.dtype.name]
                       for step in plan.steps])
        constants = [_js_array(name, array) for name, array in plan.constants.items() if name in used]
        stored = [name for name in _plan.stored_values(plan.steps) if name not in self.shapes]
        self.key = helpers.compile(steps, to_js(constants), to_js(computed), to_js(stored), device)
        weakref.finalize(self, helpers.release, self.key)


def _js_array(name: str, array: np.ndarray) -> list[Any]:
    array = np.asarray(array, order="C")
    dtype = array.dtype
    if dtype in (_plan.I64, _plan.U8):  # the plan has checked that the values fit, or may wrap
        array = array.astype(np.int32)
    return [name, dtype.name if dtype == _plan.BOOL else array.dtype.name, list(array.shape), array.tobytes()]


class JaxJsBackend:
    """Browser: runs on jax-js. The backend in Pyodide; jax-js is loaded at the first computation (through run_sync),
    or ahead of it by `jaxort.init_jax_js`."""

    name = "jax-js"
    MAX_PROGRAMS = 64  # live compiled plans (one per model and input shapes), the least recently used evicted

    def __init__(self, url: str = JAX_JS_URL, device: str = "auto") -> None:
        if device not in ("auto", "wasm", "webgpu"):
            raise ValueError(f"device must be 'auto', 'wasm' or 'webgpu', not {device!r}")
        from pyodide.code import run_js

        self.url, self.device = url, device
        self.helpers = run_js(_js_helpers())
        self.devices: list[str] = []  # those that work here, set by `init`
        self.programs: collections.OrderedDict[Any, _Program] = collections.OrderedDict()
        self.runs: collections.Counter[str] = collections.Counter()  # device -> runs
        self.ready = False

    async def init(self) -> None:
        if self.ready:
            return
        from pyodide.ffi import to_js

        files = await _runtime.download_checked(self.url, JAX_JS_FILES, f"jax-js {JAX_JS_VERSION}")
        wanted = ["wasm"] if self.device == "wasm" else ["wasm", "webgpu"]
        self.devices = list(await self.helpers.init(*_module_urls(files), to_js(wanted)))
        if self.device != "auto" and self.device not in self.devices:
            raise RuntimeError(f"jax-js cannot use {self.device} here")
        self.ready = True

    def load(self, data: bytes) -> tuple[str, bytes]:
        return _runtime._key(data), data

    def _choose_device(self, plan: _plan.Plan) -> str:
        # jax-js adds float32 into a scatter with a WGSL function that takes a pointer to storage, which needs the
        # unrestricted_pointer_parameters extension: Firefox rejected the shader. WebAssembly is always loaded.
        # The remainder of floats is exact only in float64, which WebGPU does not have. A Loop reads its condition back
        # each iteration, which a GPU can only do asynchronously. Their bodies are WebAssembly's too.
        if any(step.op in ("ScatterElements", "Loop") or step.op == "Mod" and step.dtype.kind == "f" for step in plan.steps):
            return "wasm"
        if self.device != "auto":
            return self.device
        return "webgpu" if "webgpu" in self.devices and plan.largest >= WEBGPU_MIN_ELEMENTS else "wasm"

    def _program(self, key: tuple[str, bytes], feeds: Mapping[str, np.ndarray]) -> _Program:
        """The compiled plan for the shapes of `feeds`; NotImplementedError if jax-js cannot run the model."""
        model_hash, data = key
        cache_key = (model_hash, *((name, array.shape) for name, array in feeds.items()))
        if cache_key in self.programs:
            self.programs.move_to_end(cache_key)
            return self.programs[cache_key]
        if not self.ready:  # the default backend, made without init_jax_js: load jax-js now
            from pyodide.ffi import run_sync

            run_sync(self.init())
        try:
            plan = _plan.make_plan(_onnx.read_model(data), {name: array.shape for name, array in feeds.items()})
            device = self._choose_device(plan)
            if device == "wasm":  # WebGPU has no float64, which `factor_sums` needs
                plan = _plan.factor_sums(plan)
            program = _Program(plan, device, self.helpers)
            _runtime.STATS["programs"] += 1
        except _plan.Unsupported as reason:
            raise NotImplementedError(f"jaxort cannot run this computation on jax-js: {reason}") from None
        self.programs[cache_key] = program
        while len(self.programs) > self.MAX_PROGRAMS:
            self.programs.popitem(last=False)
        return program

    def run(self, key: tuple[str, bytes], feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        feeds = {name: np.asarray(array) for name, array in feeds.items()}
        program = self._program(key, feeds)
        self.runs[program.device] += 1
        computed = iter(self._run_program(program, feeds) if program.shapes else ())
        by_name = {name: next(computed) for name in program.shapes}
        return [by_name[name] if name in by_name else program.plan.constants[name].copy()
                for name, _ in program.plan.outputs]

    def _run_program(self, program: _Program, feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        from pyodide.ffi import can_run_sync, run_sync, to_js

        js_feeds = to_js([_js_array(name, array) for name, array in feeds.items() if name in program.used])
        # WebAssembly computes synchronously. A GPU is awaited, or read through a canvas where there is no JSPI.
        if program.device == "webgpu" and can_run_sync():
            outputs = run_sync(self.helpers.run(program.key, js_feeds))
        else:
            outputs = self.helpers.runSync(program.key, js_feeds)
        return [np.frombuffer(item[1].to_bytes(), np.dtype(item[0])).reshape(shape).copy()
                for item, shape in zip(outputs, program.shapes.values(), strict=True)]
