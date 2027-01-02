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
- It needs no backend, so it works in plain Python too: a model is loaded on the backend only when it first runs.

An exported model is an ordinary ONNX model, which other ONNX tools can load.

This is different in purpose from [jax2onnx](https://github.com/enpasos/jax2onnx), which converts functions running
on real JAX into ONNX models to deploy. jaxort records ONNX in order to *execute* JAX code where JAX is absent.

## Compiled models

In the browser, jax-js compiles a model once for each combination of input shapes it is called with, and identical
model bytes share the compiled program, so code that traces the same model again and again reuses it. At most 64
programs stay live; the least recently used is released and compiled again when it next runs. Set
`jaxort.get_backend().MAX_PROGRAMS` to change it.

Keep jitted functions and call them again, instead of calling `jax.jit` inside a loop: a new wrapper traces again.

## Counters

`jaxort.STATS` counts, since import: `traces` (models built), `nodes` and `bytes` (their total size), `programs`
(compiled by jax-js; a model is compiled again for new input shapes) and `runs`.

<!-- jaxort only -->
```python
before = jax.STATS["traces"]
g = jax.jit(lambda a: a + 1)
g(1.0)
g(2.0)
new_traces = jax.STATS["traces"] - before       # 1
```

## Backends

`jaxort.get_backend()` returns the backend in use: jax-js in Pyodide. Plain Python has none, so there it raises
`RuntimeError`, as does the first computation, unless `set_backend` has installed one.
`jaxort.set_backend()` replaces it with any object that has:

```text
load(data: bytes) -> key
run(key, feeds: Mapping[str, numpy.ndarray]) -> list[numpy.ndarray]
```

Call it before the first computation; models that have already run keep the backend they were loaded on.

## Performance

See [jax-js and WebGPU](browser.md#jax-js-and-webgpu).

For small inputs, group work with `jit` and `vmap`. Outside them `jnp` and `jax.random` compute with NumPy, but each
`lax` loop is a model run of its own.
