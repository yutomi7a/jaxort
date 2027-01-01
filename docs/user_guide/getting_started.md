# Getting started

## Install

Python 3.12 or newer and NumPy 2.0 or newer. jaxort computes in the browser (Pyodide), on jax-js; plain Python is
not supported, except for [exporting ONNX models](onnx_and_runtime.md#exporting-a-model). From a checkout of the
repository, build a wheel and see [In the browser](browser.md):

```sh
uv build --wheel              # dist/jaxort-<version>-py3-none-any.whl
```

## First program

Write JAX code, and import jaxort in place of JAX:

```python
import jaxort as jax
import jaxort.numpy as jnp

def predict(params, x):
    weight, bias = params
    return jnp.tanh(x @ weight + bias)

def loss(params, x, y):
    return jnp.mean((predict(params, x) - y) ** 2)

@jax.jit
def update(params, x, y):
    grads = jax.grad(loss)(params, x, y)
    return jax.tree.map(lambda p, g: p - 0.1 * g, params, grads)

key_w, key_x = jax.random.split(jax.random.key(0))
params = (jax.random.normal(key_w, (3,)), jnp.zeros(()))
x = jax.random.normal(key_x, (32, 3))
y = x @ jnp.array([1.0, -2.0, 0.5])

for step in range(20):
    params = update(params, x, y)
final_loss = loss(params, x, y)
```

The same program runs on real JAX by changing the two imports back.

## What happens when it runs

1. The first call of `update` **traces** it: the Python function runs once, and every operation on values that depend
   on the arguments is recorded as an ONNX node.
2. The graph is turned into an ONNX model, which jax-js compiles for the shapes of the arguments.
3. Later calls with the same pytree structure, shapes and dtypes only run the compiled model. New array values do not
   trace again.

This is JAX's [tracing model](https://docs.jax.dev/en/latest/201/jit.html), with ONNX in place of XLA.

Outside `jit`, `grad` and `vmap`, `jnp` operations are computed immediately with NumPy.

## Running code that does `import jax`

Third-party libraries import `jax` by name. Call `jaxort.install()` before importing them:

<!-- not run -->
```python
import jaxort
jaxort.install()          # from now on, `import jax` loads jaxort

import jax
import jax.numpy as np
from memo import memo     # real memo-lang (pip install memo-lang --no-deps)

jaxort.uninstall()        # restores the previous modules
```

`install()` removes already-imported `jax` and `memo` modules, so that they are imported again on top of jaxort.
Modules that imported `jax` before the call keep their reference to it.

## Next steps

- [Arrays and `jax.numpy`](arrays.md)
- [Transformations](transformations.md)
- [Differences from JAX](differences_from_jax.md)
