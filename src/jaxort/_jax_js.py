"""Runs models on jax-js (https://github.com/ekzhang/jax-js) in the browser, on WebAssembly or WebGPU.

The default backend in Pyodide, loaded at the first computation or ahead of it with `await jaxort.init_jax_js()`;
`await jaxort.init_web()` chooses onnxruntime-web instead. It downloads about 170 KB (compressed) instead of 3.8 MB,
and it has a WebGPU backend, which is faster for models on large grids.

A model is turned into a plan for the shapes of its inputs (`_plan.py`), and each plan into a function that jax-js
compiles. Models that a plan or jax-js cannot express run on onnxruntime-web instead, which is loaded when the first
of them comes up; `JaxJsBackend.fallbacks` counts them by reason.

What differs from onnxruntime:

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
import json
import re
import weakref
from collections.abc import Mapping
from typing import Any

import numpy as np

from . import _plan, _runtime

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

# JavaScript installed once as globalThis.__jaxortJaxJs. It
# - init: imports jax-js from the checked files and starts its backends; returns the devices that work
# - compile / release: make the jitted function of a plan, and free it
# - run / runSync: run it; `run` awaits the results, `runSync` works without JSPI but reads slowly from a GPU
_JS_HELPERS = """
(() => {
  const helpers = globalThis.__jaxortJaxJs = globalThis.__jaxortJaxJs || { programs: {}, count: 0 };
  let jax, np;
  helpers.init = async (indexUrl, webgpuUrl, devices) => {
    helpers.webgpuUrl = webgpuUrl;  // the core module imports it when the WebGPU backend starts
    jax = helpers.jax = helpers.jax || await import(indexUrl);
    np = jax.numpy;
    const available = await jax.init(...devices);
    return devices.filter((device) => available.includes(device));
  };
  const TYPED = { float32: Float32Array, float64: Float64Array, int32: Int32Array, uint32: Uint32Array };
  // jax-js has no int64 or uint8 (the plan guarantees that int32 does), and WebGPU no float64.
  const dtypeOf = (dtype, device) =>
    dtype === 'int64' || dtype === 'uint8' ? 'int32' : dtype === 'float64' && device === 'webgpu' ? 'float32' : dtype;
  const toArray = (dtype, shape, bytes, device) => {
    const target = dtypeOf(dtype, device);
    const buffer = bytes.slice().buffer;  // a fresh, aligned buffer
    const data = dtype === 'bool' ? Int32Array.from(new Uint8Array(buffer))
      : target === dtype ? new TYPED[dtype](buffer) : Float32Array.from(new Float64Array(buffer));
    return np.array(data, { shape, dtype: target, device });
  };

  const uint = (value) => np.array(new Uint32Array([value]), { shape: [], dtype: 'uint32' });
  const bits = (x) => jax.lax.bitcastConvertType(x, 'uint32');
  const isNan = (x) => x.dtype === 'float32' ? np.greater(np.bitwiseAnd(bits(x), uint(0x7fffffff)), uint(0x7f800000))
    : np.notEqual(x.ref, x);
  const isInf = (x, sign) => x.dtype === 'float32' ? np.equal(bits(x), uint(sign > 0 ? 0x7f800000 : 0xff800000))
    : np.equal(x, sign * Infinity);
  const isFloat = (x) => x.dtype === 'float32' || x.dtype === 'float64';
  // WGSL's max and min return the other operand where one is nan.
  const extremum = (f) => (a, b) => {
    if (a.dtype !== 'float32') return f(a, b);
    const nan = np.logicalOr(isNan(a.ref), isNan(b.ref));
    return np.where(nan, NaN, f(a, b));
  };
  // Integer division towards zero. WebAssembly traps on INT_MIN / -1, where XLA gives INT_MIN, as negation does.
  // jaxort itself never divides by zero.
  const divide = (a, b) => {
    if (a.dtype === 'uint32') return a.div(b);
    const minusOne = np.equal(b.ref, -1);
    return np.where(minusOne.ref, a.ref.neg(), a.div(np.where(minusOne, 1, b)));
  };
  // The remainder with the sign of the dividend (ONNX Mod with fmod = 1), and with the sign of the divisor (fmod = 0).
  // jax-js's own adds the divisor first, which overflows for large ones.
  const truncatedRemainder = (a, b) => a.ref.sub(divide(a, b.ref).mul(b));
  // C's fmod of float32, exactly, as onnxruntime computes it; jaxort makes jnp.mod and remainder from it. a - trunc(a / b) b
  // in float32 was off by 3.6e-6 for fmod(100.7, 0.3), and gave -1024 for fmod(1e10, 3). In float64 instead, |a| is reduced
  // modulo |b| 2^(28 k) for k = 10, ..., 0: each quotient has at most 29 bits, so that its product with |b| (24 bits) and
  // the difference are exact, and a quotient one too large or too small is corrected. 2^280 covers |a| / |b| up to
  // 3.4e38 / 1.4e-45. Under jit, jax-js keeps a number in the code as float32, where 2^280 is inf: multiply by 2^28 instead.
  const floatRemainder = (a, b) => {
    let scaled = np.abs(b.ref).astype('float64');
    for (let step = 0; step < 10; step++) scaled = scaled.mul(2 ** 28);
    let rest = np.abs(a.ref).astype('float64');
    for (let step = 10; step >= 0; step--) {  // scaled = |b| 2^(28 step)
      const reduced = rest.ref.sub(np.floor(rest.div(scaled.ref)).mul(scaled.ref));
      const raised = np.where(np.less(reduced.ref, 0), reduced.ref.add(scaled.ref), reduced);
      rest = np.where(np.greaterEqual(raised.ref, scaled.ref), raised.ref.sub(scaled.ref), raised);
      scaled = scaled.mul(2 ** -28);
    }
    scaled.dispose();
    const result = rest.astype('float32');  // < |b| and a multiple of its last bit: exact in float32
    const invalid = np.logicalOr(np.logicalOr(isNan(a.ref), isNan(b.ref)),
      np.logicalOr(np.logicalOr(isInf(a.ref, 1), isInf(a.ref, -1)), np.equal(b.ref, 0)));  // nan, as C's fmod
    const infiniteDivisor = np.logicalOr(isInf(b.ref, 1), isInf(b, -1));  // fmod(a, inf) = a
    return np.where(invalid, NaN, np.where(infiniteDivisor, a.ref, np.where(np.less(a, 0), result.ref.neg(), result)));
  };
  const remainder = (a, b) => {
    const rest = truncatedRemainder(a, b.ref);
    if (rest.dtype === 'uint32') { b.dispose(); return rest; }
    const adjust = np.logicalAnd(np.notEqual(rest.ref, 0), np.notEqual(np.less(rest.ref, 0), np.less(b.ref, 0)));
    return np.where(adjust, rest.ref.add(b), rest);
  };
  // jax-js computes a * (1 / b). For |b| > 2^126 the reciprocal is subnormal, which a GPU flushes to 0: scale both.
  const quotient = (a, b) => {
    if (a.dtype !== 'float32') return np.divide(a, b);
    const large = np.greater(np.abs(b.ref), 2 ** 64), scale = np.where(large, 2 ** -64, 1);
    return np.divide(a.mul(scale.ref), b.mul(scale));
  };
  // Comparisons with nan are false, on a GPU too.
  const comparison = (f) => ([a, b]) => {
    if (a.dtype !== 'float32') return f(a, b);
    const nan = np.logicalOr(isNan(a.ref), isNan(b.ref));
    return np.logicalAnd(np.logicalNot(nan), f(a, b));
  };
  const reduction = (f) => ([x], { axes }, shape) => f(x, axes).reshape(shape);
  const binary = (f) => ([a, b]) => f(a, b);
  const unary = (f) => ([a]) => f(a);
  // Negative indices count from the end, as in ONNX.
  const wrapIndex = (index, size) => np.where(np.less(index.ref, 0), index.ref.add(size), index);

  // y[i, j, ...] = x[i, ..., indices[i, j, ...], ...] at `axis`: the other coordinates are those of the output.
  const gatherElements = (x, indices, axis) => {
    const shape = indices.shape;
    const args = shape.map((size, dim) => dim === axis ? null : np.broadcastTo(
      np.arange(size).astype('int32').reshape(shape.map((_, own) => own === dim ? size : 1)), shape));
    args[axis] = wrapIndex(indices, x.shape[axis]);
    return x.slice(...args);
  };

  // The inverse and hyperbolic functions from asin, atan, exp, expm1 and log1p, within 3 ulp of float64 on WebAssembly.
  // jax-js's own lose most digits near 0 (sinh, arctanh: (e^x - e^-x) / 2, log((1 + x) / (1 - x))), near 1 (arccos:
  // pi / 2 - asin) or for large values (cosh(89) and arccosh(2e19) are inf, arcsinh(-3057) is -inf).
  // A GPU may drop a nan in the branches of a where: keep it by its bits.
  const keepNan = (f) => (x) => x.dtype === 'float32' ? np.where(isNan(x.ref), NaN, f(x)) : f(x);
  const signed = (x, magnitude) => np.where(np.less(x, 0), magnitude.ref.neg(), magnitude);
  const acos = keepNan((x) => {
    const upper = np.arcsin(np.sqrt(np.subtract(1, x.ref).mul(0.5))).mul(2);  // 2 asin(sqrt((1 - x) / 2)) for x > 1/2
    const lower = np.subtract(Math.PI, np.arcsin(np.sqrt(x.ref.add(1).mul(0.5))).mul(2));  // pi - ... for x < -1/2
    const middle = np.subtract(Math.PI / 2, np.arcsin(x.ref));
    return np.where(np.greater(x.ref, 0.5), upper, np.where(np.less(x, -0.5), lower, middle));
  });
  // With h = e^(|x| / 2), e^|x| / 2 = h (h / 2) does not overflow before the result does (sinh(89) = 2.2e38).
  const sinh = keepNan((x) => {
    const a = np.abs(x.ref), h = np.exp(a.ref.mul(0.5));
    const small = np.expm1(a.ref).sub(np.expm1(a.ref.neg())).mul(0.5);
    const large = h.ref.mul(h.ref.mul(0.5)).sub(np.reciprocal(h.ref.mul(h)).mul(0.5));
    return signed(x, np.where(np.less(a, 1), small, large));
  });
  const cosh = keepNan((x) => {
    const h = np.exp(np.abs(x).mul(0.5));
    return h.ref.mul(h.ref.mul(0.5)).add(np.reciprocal(h.ref.mul(h)).mul(0.5));
  });
  // asinh(a) = log1p(a + a^2 / (1 + sqrt(1 + a^2))), and log(a) + log(2) where a^2 would overflow.
  const asinh = keepNan((x) => {
    const a = np.abs(x.ref), square = a.ref.mul(a.ref);
    const moderate = np.log1p(a.ref.add(square.ref.div(np.sqrt(square.add(1)).add(1))));
    return signed(x, np.where(np.greater(a.ref, 2 ** 28), np.log(a).add(Math.LN2), moderate));
  });
  // acosh(x) = log1p(t + sqrt(t (t + 2))) with t = x - 1, exact near 1; nan below 1.
  const acosh = keepNan((x) => {
    const t = x.ref.sub(1), moderate = np.log1p(t.ref.add(np.sqrt(t.ref.mul(t.add(2)))));
    return np.where(np.less(x.ref, 1), NaN, np.where(np.greater(x.ref, 2 ** 28), np.log(x).add(Math.LN2), moderate));
  });
  const atanh = keepNan((x) => {  // atanh(a) = log1p(2 a / (1 - a)) / 2; nan above 1, where a GPU's log1p was not
    const a = np.abs(x.ref);
    return np.where(np.greater(a.ref, 1), NaN, signed(x, np.log1p(a.ref.mul(2).div(np.subtract(1, a))).mul(0.5)));
  });
  // log sum e^x = m + log sum e^(x - m) with m the maximum, or 0 where it is not finite: all -inf gives log 0 = -inf, and
  // +inf gives log inf = inf, where x - m would be nan. jax-js's own logsumexp is nan for all -inf. A nan is kept by its
  // bits, which a GPU's max may drop.
  const logSumExp = (x, axes) => {
    const nan = np.greater(np.max(isNan(x.ref).astype('int32'), axes, { keepdims: true }), 0);
    const top = np.max(x.ref, axes, { keepdims: true });
    const infinite = np.logicalOr(np.logicalOr(isInf(top.ref, 1), isInf(top.ref, -1)), isNan(top.ref));
    const shift = np.where(infinite, 0, top);
    const result = np.log(np.sum(np.exp(x.sub(shift.ref)), axes, { keepdims: true })).add(shift);
    return np.where(nan, NaN, result);
  };

  const OPS = {
    Reshape: ([x], _, shape) => x.reshape(shape),
    Expand: ([x], _, shape) => np.broadcastTo(x, shape),
    Transpose: ([x], { perm }) => np.transpose(x, perm),
    Concat: (xs, { axis }) => np.concatenate(xs, axis),
    Gather: ([x, index], { axis }) => {
      const size = x.shape[axis];
      return x.slice(...Array(axis).fill([]), wrapIndex(index, size));
    },
    GatherElements: ([x, indices], { axis }) => gatherElements(x, indices, axis),
    // data + the updates added at the indices: the transpose of GatherElements, which jax-js only has as its gradient.
    ScatterElements: ([data, indices, updates], { axis }) => {
      const [gathered, transpose] = jax.vjp((value) => gatherElements(value, indices.ref, axis), [np.zerosLike(data.ref)]);
      gathered.dispose();
      indices.dispose();
      const [scattered] = transpose(updates);
      transpose.dispose();
      return data.add(scattered);
    },
    GatherND: ([x, indices], { batch_dims }) => {
      const outer = indices.shape.slice(0, -1), depth = indices.shape[outer.length];
      const args = [];
      for (let axis = 0; axis < batch_dims; axis++) {
        const own = outer.map((_, other) => other === axis ? x.shape[axis] : 1);
        args.push(np.broadcastTo(np.arange(x.shape[axis]).astype('int32').reshape(own), outer));
      }
      for (let k = 0; k < depth; k++) {
        const index = indices.ref.slice(...Array(outer.length).fill([]), k);
        args.push(wrapIndex(index, x.shape[batch_dims + k]));
      }
      indices.dispose();
      return x.slice(...args);
    },
    MatMul: binary((a, b) => np.matmul(a, b)),
    Where: ([condition, a, b]) => np.where(condition, a, b),
    Cast: ([x], _, shape, dtype) => x.dtype === dtype ? x : dtype === 'bool' ? np.notEqual(x, 0) : x.astype(dtype),
    Add: binary((a, b) => a.add(b)), Sub: binary((a, b) => a.sub(b)), Mul: binary((a, b) => a.mul(b)),
    Div: binary((a, b) => isFloat(a) ? quotient(a, b) : divide(a, b)),
    // Float Mod always has fmod = 1. jaxort's only float64 Mod (in sinc) divides integers by 2, where a - trunc(a / b) b
    // is exact.
    Mod: ([a, b], { fmod = 0 }) => a.dtype === 'float32' ? floatRemainder(a, b)
      : isFloat(a) ? a.ref.sub(np.trunc(np.divide(a, b.ref)).mul(b)) : fmod ? truncatedRemainder(a, b) : remainder(a, b),
    Pow: binary((a, b) => np.power(a, b)),
    Max: binary(extremum((a, b) => np.maximum(a, b))), Min: binary(extremum((a, b) => np.minimum(a, b))),
    Equal: comparison((a, b) => np.equal(a, b)), Less: comparison((a, b) => np.less(a, b)),
    LessOrEqual: comparison((a, b) => np.lessEqual(a, b)), Greater: comparison((a, b) => np.greater(a, b)),
    GreaterOrEqual: comparison((a, b) => np.greaterEqual(a, b)),
    And: binary((a, b) => np.logicalAnd(a, b)), Or: binary((a, b) => np.logicalOr(a, b)),
    Xor: binary((a, b) => np.notEqual(a, b)), Not: unary((a) => np.logicalNot(a)),
    BitwiseAnd: binary((a, b) => np.bitwiseAnd(a, b)), BitwiseOr: binary((a, b) => np.bitwiseOr(a, b)),
    BitwiseXor: binary((a, b) => np.bitwiseXor(a, b)), BitwiseNot: unary((a) => np.invert(a)),
    // jaxort shifts only uint32, by less than 32: jax-js's right shift of int32 differs between WebAssembly and WebGPU.
    BitShift: ([a, b], { direction }) => direction === 'LEFT' ? np.leftShift(a, b) : np.rightShift(a, b),
    IsNaN: unary(isNan),
    IsInf: ([x], { detect_negative = 1, detect_positive = 1 }) =>
      detect_negative && detect_positive ? np.logicalOr(isInf(x.ref, 1), isInf(x, -1)) : isInf(x, detect_positive ? 1 : -1),
    Sign: unary((a) => {
      const sign = np.where(np.greater(a.ref, 0), 1, np.where(np.less(a.ref, 0), -1, a.ref));
      return isFloat(a) ? np.where(isNan(a), NaN, sign) : sign;
    }),
    Neg: unary((a) => a.neg()), Abs: unary((a) => a.dtype === 'float32'
      ? jax.lax.bitcastConvertType(np.bitwiseAnd(bits(a), uint(0x7fffffff)), 'float32') : np.abs(a)), Floor: unary((a) => np.floor(a)),
    Ceil: unary((a) => np.ceil(a)), Round: unary((a) => np.rint(a)), Exp: unary((a) => np.exp(a)),
    Log: unary((a) => np.log(a)), Sqrt: unary((a) => np.sqrt(a)), Sin: unary((a) => np.sin(a)),
    Cos: unary((a) => np.cos(a)), Tan: unary((a) => np.tan(a)), Asin: unary((a) => np.arcsin(a)), Acos: unary(acos),
    Atan: unary((a) => np.arctan(a)), Sinh: unary(sinh), Cosh: unary(cosh), Tanh: unary((a) => np.tanh(a)),
    Asinh: unary(asinh), Acosh: unary(acosh), Atanh: unary(atanh), Reciprocal: unary((a) => np.reciprocal(a)),
    Erf: unary((a) => jax.lax.erf(a)),
    CumSum: ([x], { axis }) => np.cumsum(x, axis),
    // The indices of the k largest or smallest values, the lower index first among equal ones (as in ONNX): jax-js's
    // topK, and its argsort, which is stable, for the smallest.
    TopK: ([x], { axis, k, largest }) => {
      if (largest) {
        const [values, indices] = jax.lax.topK(x, k, axis);
        values.dispose();
        return indices;
      }
      const order = np.moveaxis(np.argsort(x, axis), axis, -1);
      return np.moveaxis(order.slice(...Array(order.ndim - 1).fill([]), [0, k]), -1, axis);
    },
    ReduceSum: reduction((x, axes) => np.sum(x, axes)), ReduceProd: reduction((x, axes) => np.prod(x, axes)),
    ReduceMax: reduction((x, axes) => np.max(x, axes)), ReduceMin: reduction((x, axes) => np.min(x, axes)),
    ReduceLogSumExp: reduction(logSumExp),
    ArgMax: reduction((x, axes) => np.argmax(x, axes[0])), ArgMin: reduction((x, axes) => np.argmin(x, axes[0])),
  };

  // jax-js regroups sums and products with constants, for floats too: (x + 1) - 1 becomes x, which undoes the
  // compensated log1p and expm1 of jaxort (betaln was off by 0.05). It does not look through a change of dtype and back.
  const regrouped = new Set(['Add', 'Sub', 'Mul']);
  const keepRounded = (x) => x.dtype === 'float32' ? jax.lax.bitcastConvertType(bits(x), 'float32') : x;

  // jax-js counts references: every use of a value consumes one, so each use takes a new one with `.ref`.
  // A while loop: its body, compiled on its own, is called from here as long as the condition, read back each
  // iteration, holds. The final carries are a bundle that LoopOutput steps take apart.
  const runLoop = (body, arrays, { carries: count, body_inputs: names }) => {
    let carries = arrays.slice(0, count), condition = arrays[count];
    const free = arrays.slice(count + 1);
    for (let iteration = 0; condition.ref.dataSync()[0]; iteration++) {
      const inputs = [np.array(new Int32Array([iteration]), { shape: [], dtype: 'int32' }), condition, ...carries,
        ...free.map((value) => value.ref)];
      [condition, ...carries] = body(Object.fromEntries(names.map((name, index) => [name, inputs[index]])));
    }
    condition.dispose();
    for (const value of free) value.dispose();
    return { items: carries, get ref() { return this; } };
  };

  // steps: [[op, input names, output name, attributes, shape, dtype]]; constants: [[name, dtype, shape, bytes]].
  // A function of the inputs that returns the arrays of `outputs`, jitted unless the steps hold a Loop: jit cannot read
  // the condition back. Without jit, each value that is not returned is disposed here.
  const build = (steps, outputs, held, device, compiled) => {
    const missing = steps.find(([op]) => !OPS[op] && op !== 'Loop' && op !== 'LoopOutput');
    if (missing) throw new Error(`jaxort has no jax-js version of ${missing[0]}`);
    const constant = new Set(held.map(([name]) => name));
    const bodies = new Map(steps.filter(([op]) => op === 'Loop').map(([, , output, attributes]) =>
      [output, build(attributes.body, attributes.body_outputs, held, device, compiled)]));
    const eager = bodies.size > 0;
    const run = (inputs) => {
      const values = new Map([...held, ...Object.entries(inputs)]), bundles = [];
      for (const [op, names, output, attributes, shape, dtype] of steps) {
        if (op === 'Loop') {
          const bundle = runLoop(bodies.get(output), names.map((name) => values.get(name).ref), attributes);
          bundles.push(bundle);
          values.set(output, bundle);
          continue;
        }
        if (op === 'LoopOutput') {
          const bundle = values.get(names[0]);
          values.set(output, bundle.items[attributes.index]);
          bundle.items[attributes.index] = null;
          continue;
        }
        const target = dtypeOf(dtype, device);
        let result = OPS[op](names.map((name) => values.get(name).ref), attributes, shape, target);
        if (regrouped.has(op) && names.some((name) => constant.has(name))) result = keepRounded(result);
        values.set(output, result.dtype === target ? result : result.astype(target));
      }
      const results = outputs.map((name) => values.get(name).ref);
      if (eager) {
        for (const [name, value] of values) if (!constant.has(name) && !value.items) value.dispose();
        for (const bundle of bundles) for (const item of bundle.items) if (item) item.dispose();
      }
      return results;
    };
    if (eager) return run;
    const jitted = jax.jit(run);
    compiled.push(jitted);
    return jitted;
  };
  // stored: names of values that jax-js must compute once and keep in memory. It fuses steps into one loop, where it would
  // compute them again for every element. It always stores results, so they are returned too, and dropped after the run.
  helpers.compile = (stepsJson, constants, outputs, stored, device) => {
    const held = constants.map(([name, dtype, shape, bytes]) => [name, toArray(dtype, shape, bytes, device)]);
    const compiled = [];
    const call = build(JSON.parse(stepsJson), [...outputs, ...stored], held, device, compiled);
    const key = String(helpers.count++);
    helpers.programs[key] = { call, compiled, held, device, outputCount: outputs.length };
    return key;
  };
  helpers.release = (key) => {
    const program = helpers.programs[key];
    delete helpers.programs[key];
    for (const jitted of program.compiled) jitted.dispose();
    for (const [, array] of program.held) array.dispose();
  };
  const call = (key, feeds) => {
    const program = helpers.programs[key];
    const arrays = program.call(Object.fromEntries(feeds.map(([name, dtype, shape, bytes]) =>
      [name, toArray(dtype, shape, bytes, program.device)])));
    for (const array of arrays.splice(program.outputCount)) array.dispose();
    return arrays;
  };
  // Results as [dtype, bytes]; the plan knows the shapes. jax-js keeps a bool in 4 bytes.
  const result = (dtype, data) => {
    const view = dtype === 'bool' ? Uint8Array.from(data) : data;
    return [dtype, new Uint8Array(view.buffer, view.byteOffset, view.byteLength)];
  };
  helpers.run = async (key, feeds) => {
    const arrays = call(key, feeds), dtypes = arrays.map((array) => array.dtype);
    const data = await Promise.all(arrays.map((array) => array.data()));
    return data.map((item, index) => result(dtypes[index], item));
  };
  helpers.runSync = (key, feeds) => call(key, feeds).map((array) => result(array.dtype, array.dataSync()));
  return helpers;
})()
"""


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
        stored = [name for name in plan.stored if name not in self.shapes]
        self.key = helpers.compile(steps, to_js(constants), to_js(computed), to_js(stored), device)
        weakref.finalize(self, helpers.release, self.key)


def _js_array(name: str, array: np.ndarray) -> list[Any]:
    array = np.asarray(array, order="C")
    dtype = array.dtype
    if dtype in (_plan.I64, _plan.U8):  # the plan has checked that the values fit, or may wrap
        array = array.astype(np.int32)
    return [name, dtype.name if dtype == _plan.BOOL else array.dtype.name, list(array.shape), array.tobytes()]


class JaxJsBackend:
    """Browser: runs on jax-js, and on onnxruntime-web what jax-js cannot run. The default in Pyodide; jax-js is
    loaded at the first computation (through run_sync), or ahead of it by `jaxort.init_jax_js`."""

    name = "jax-js"
    MAX_PROGRAMS = 64  # live compiled plans (one per model and input shapes), the least recently used evicted

    def __init__(self, url: str = JAX_JS_URL, device: str = "auto", ort_url: str = _runtime.ORT_URL) -> None:
        if device not in ("auto", "wasm", "webgpu"):
            raise ValueError(f"device must be 'auto', 'wasm' or 'webgpu', not {device!r}")
        from pyodide.code import run_js

        self.url, self.device, self.ort_url = url, device, ort_url
        self.helpers = run_js(_JS_HELPERS)
        self.devices: list[str] = []  # those that work here, set by `init`
        self.programs: collections.OrderedDict[Any, _Program | None] = collections.OrderedDict()
        self.runs: collections.Counter[str] = collections.Counter()  # device (or "onnxruntime-web") -> runs
        self.fallbacks: collections.Counter[str] = collections.Counter()  # reason -> plans that fell back
        self._fallback: _runtime.WebBackend | None = None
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

    def _program(self, key: tuple[str, bytes], feeds: Mapping[str, np.ndarray]) -> _Program | None:
        """The compiled plan for the shapes of `feeds`, or None if the model has to run on onnxruntime-web."""
        model_hash, data = key
        cache_key = (model_hash, *((name, array.shape) for name, array in feeds.items()))
        if cache_key in self.programs:
            self.programs.move_to_end(cache_key)
            return self.programs[cache_key]
        if not self.ready:  # the default backend, made without init_jax_js: load jax-js now
            from pyodide.ffi import run_sync

            run_sync(self.init())
        try:
            plan = _plan.make_plan(_plan.read_model(data), {name: array.shape for name, array in feeds.items()})
            device = self._choose_device(plan)
            if device == "wasm":  # WebGPU has no float64, which `factor_sums` needs
                plan = _plan.factor_sums(plan)
            program = _Program(plan, device, self.helpers)
            _runtime.STATS["sessions"] += 1
        except _plan.Unsupported as reason:
            self.fallbacks[str(reason)] += 1
            program = None
        self.programs[cache_key] = program
        while len(self.programs) > self.MAX_PROGRAMS:
            self.programs.popitem(last=False)
        return program

    def run(self, key: tuple[str, bytes], feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        feeds = {name: np.asarray(array) for name, array in feeds.items()}
        program = self._program(key, feeds)
        if program is None:
            if self._fallback is None:
                self._fallback = _runtime.WebBackend(self.ort_url)
            self.runs[self._fallback.name] += 1
            return self._fallback.run(self._fallback.load(key[1]), feeds)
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
