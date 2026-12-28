# ONNX export and the runtime

## Exporting a model

`export_onnx(*args)` on a jitted function returns the bytes of the model recorded for that argument signature (tracing
it first if needed).

<!-- jaxort only -->
```python
import numpy as np
import jaxort as jax
import jaxort.numpy as jnp

f = jax.jit(lambda a: jnp.exp(a) * 2)
model = f.export_onnx(np.float32(1.0))     # bytes; write them to a .onnx file
```

- The leaves of the non-static arguments (positional ones first, then keyword ones in sorted order of their names)
  become inputs `x0`, `x1`, ..., each with a leading **batch axis** `B`: an argument of shape `(3,)` is an input of
  shape `(B, 3)`. Feed `B=1` to reproduce a single call.
- Outputs have the batch axis too. Outputs that do not depend on the arguments are constants kept in Python, and are
  **not** part of the model.
- It returns `None` when no output depends on the arguments.
- Models use IR version 9 and opset 18.

Running an exported model without jaxort:

<!-- jaxort only -->
```python
import onnxruntime

session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
output = session.run(None, {"x0": np.array([1.0], np.float32)})[0]     # shape (1,): [2e]
```

This is different in purpose from [jax2onnx](https://github.com/enpasos/jax2onnx), which converts functions running
on real JAX into ONNX models to deploy. jaxort records ONNX in order to *execute* JAX code where JAX is absent.

## Compiled models

In the browser, jax-js compiles a model once for each combination of input shapes it is called with, and identical
model bytes share the compiled program, so code that traces the same model again and again reuses it. At most 64
programs stay live; the least recently used is released and compiled again when it next runs. Set
`jaxort.get_backend().MAX_PROGRAMS` to change it.

In plain Python, onnxruntime sessions are kept the same way: at most 64 (`jaxort.get_backend().MAX_SESSIONS`), each
with its own thread pool (5 threads on a 4-core Linux machine); loading a released one again takes about 0.5 ms for a
small model.

Keep jitted functions and call them again, instead of calling `jax.jit` inside a loop: a new wrapper traces again.

## Counters

`jaxort.STATS` counts, since import: `traces` (models built), `nodes` and `bytes` (their total size), `sessions`
(programs compiled by jax-js, or onnxruntime sessions created) and `runs`.

<!-- jaxort only -->
```python
before = jax.STATS["traces"]
g = jax.jit(lambda a: a + 1)
g(1.0)
g(2.0)
new_traces = jax.STATS["traces"] - before       # 1
```

## Backends

`jaxort.get_backend()` returns the backend in use: onnxruntime in plain Python, jax-js in Pyodide.
`jaxort.set_backend()` replaces it with any object that has:

```text
load(data: bytes) -> key
run(key, feeds: Mapping[str, numpy.ndarray]) -> list[numpy.ndarray]
```

Call it before the first computation; functions that are already traced keep the backend they were loaded on.

## Performance

For jax-js in the browser, see [jax-js and WebGPU](browser.md#jax-js-and-webgpu). In plain Python on onnxruntime
(4-core Linux CPU, measured before 2026-12-28):

- First call (trace, export and session creation): 2–14 ms.
- Later calls: under 0.2 ms for small inputs. Each call copies its inputs (about 0.5 ms per 1M elements).
- At 1M elements, the slowest cases are `grad` (which keeps the forward computation) and a traced `cond` (which
  computes every branch).
- Factorizations loop over rows: on a laptop `cholesky` takes about 0.2 ms at n = 10, 2 ms at n = 100 and 20 ms at
  n = 300; LU-based `solve` and `slogdet` about four times as long.

For small inputs, group work with `jit` and `vmap`. Outside them `jnp` and `jax.random` compute with NumPy, but each
`lax` loop is a model run of its own.
