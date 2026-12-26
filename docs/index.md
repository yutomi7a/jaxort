# jaxort

**jaxort** (JAX on ONNX Runtime) is a JAX-compatible subset that needs neither JAX nor XLA. It records code written
for [JAX](https://docs.jax.dev/en/latest/) as an [ONNX](https://onnx.ai/) graph and runs the graph on
[onnxruntime](https://onnxruntime.ai/) (in the browser on [jax-js](https://github.com/ekzhang/jax-js), or onnxruntime-web). It is meant for places where JAX cannot
be installed, above all Python in the browser (e.g., Pyodide, marimo's WASM notebooks).

```python
import jaxort as jax
import jaxort.numpy as jnp

@jax.jit
def rms(x):
    return jnp.sqrt(jnp.mean(x ** 2))

value = rms(jnp.array([3.0, 4.0]))           # 3.5355
gradient = jax.grad(rms)(jnp.array([3.0, 4.0]))
```

## Key features

- **JAX's API**: `jit`, `grad`, `vmap`, `lax` control flow, `random`, `nn`, `scipy` and pytrees, under the same names.
- **No source changes for libraries**: `jaxort.install()` makes `import jax` load jaxort.
- **Same random numbers**: the threefry generator is reproduced bit for bit.
- **Small**: it needs only NumPy, plus onnxruntime outside the browser.
- **Inspectable**: most jitted functions can be exported as an ONNX model.

jaxort is a **subset** of JAX. Read [Differences from JAX](user_guide/differences_from_jax.md) before moving existing code
over: a few things behave differently, not only raise "not supported".

## Manuals

### User guide

The right-hand column is the JAX page that teaches the underlying idea.

| jaxort | In the JAX documentation |
|---|---|
| [Getting started](user_guide/getting_started.md) | [JAX 101](https://docs.jax.dev/en/latest/101/index.html) |
| [Arrays and `jax.numpy`](user_guide/arrays.md) | [Arrays and `jax.numpy`](https://docs.jax.dev/en/latest/101/arrays.html) |
| [Transformations: `jit`, `grad`, `vmap`](user_guide/transformations.md) | [Transformations](https://docs.jax.dev/en/latest/101/transformations.html), [JIT compilation](https://docs.jax.dev/en/latest/201/jit.html), [Pytrees](https://docs.jax.dev/en/latest/101/pytrees.html) |
| [Control flow](user_guide/control_flow.md) | [Control flow with `jit`](https://docs.jax.dev/en/latest/201/control-flow.html) |
| [Random numbers](user_guide/random.md) | [Pseudorandom numbers](https://docs.jax.dev/en/latest/101/random.html) |
| [Linear algebra and statistics](user_guide/linalg_and_stats.md) | [`jax.numpy`](https://docs.jax.dev/en/latest/jax.numpy.html), [`jax.scipy`](https://docs.jax.dev/en/latest/jax.scipy.html) |
| [In the browser (Pyodide / marimo)](user_guide/browser.md) | |
| [ONNX export and the runtime](user_guide/onnx_and_runtime.md) | |
| [Differences from JAX](user_guide/differences_from_jax.md) | |

### Reference

- [API reference](reference/api.md)
- [API coverage](reference/coverage.md): every JAX function name jaxort implements, and the ones it does not

### Developer guide

- [Architecture](developer_guide/architecture.md)
- [Contributing](developer_guide/contributing.md)

---

jaxort is an independent project. It is not affiliated with or endorsed by Google, the JAX authors, or the ONNX
and ONNX Runtime projects: it implements JAX's public API so that code written for JAX can run on it.
