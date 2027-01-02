# Architecture

jaxort is about 10,000 lines of Python. It needs only NumPy, and computes in the browser on jax-js, which it loads
there.

## Pipeline

```text
Python function
   │  jit: run it once on placeholder values
   ▼
Graph of ONNX nodes          _trace/   (grad appends the backward pass: _ad/)
   │  serialize
   ▼
ONNX model bytes             _onnx.py
   │  load once per distinct model
   ▼
jax-js program               _plan.py, _jax_js.py
```

1. `jit` traces a function once per combination of argument types.
2. Values that depend on the arguments (`Traced`) are recorded as ONNX nodes. Values that do not (`ConstArray`) are
   computed immediately with NumPy.
3. Every recorded value has a leading batch axis `B`. A single call uses `B=1`; `vmap` folds the mapped axis into `B`
   and runs once.
4. The graph is serialized by a hand-written protobuf writer (IR 9, opset 18), because Pyodide has no `onnx` package.
5. In Pyodide the model runs on jax-js through Pyodide's `run_sync`: `_onnx.py` reads the bytes back, `_plan.py`
   turns the model into a plan for the shapes of its inputs, and `_jax_js.py` has jax-js compile the plan into one
   function (WebAssembly or WebGPU). A model that a plan cannot express raises `NotImplementedError`. Compiled plans
   are cached by the model's bytes and input shapes.

## Module map

| Module | Contents |
|---|---|
| `_trace/_types.py` | type aliases, dtype rules |
| `_trace/_graph.py` | the graph being recorded |
| `_trace/_array.py` | the two array types, `Traced` and `ConstArray` |
| `_trace/_primitives.py` | casts, broadcasting operators, `_with_vjp` |
| `_trace/_transforms.py` | `jit`, `vmap`, `eval_shape` |
| `_trace/_control.py` | the ONNX `Loop` |
| `_trace/_shaping.py`, `_select.py`, `_elementwise.py`, `_arithmetic.py`, `_reductions.py`, `_products.py`, `_indexing.py`, `_assembly.py`, `_sorting.py` | the `jnp` functions |
| `_trace/_special.py` | functions behind `jax.nn` and `jax.scipy.special` |
| `_trace/_namespace.py` | names taken from NumPy |
| `_ad/_values.py` | looking up recorded values; `_sum_to` and the other shape helpers of the rules |
| `_ad/_rules.py` | the gradient rule (VJP) of each ONNX operator |
| `_ad/_loops.py` | differentiation through a `Loop` (`scan`, fixed-count `fori_loop`) |
| `_ad/_backward.py` | the backward pass over the recorded nodes |
| `_ad/_api.py` | `grad`, `value_and_grad`, `jacrev` (`jacobian`, `jacfwd`), `hessian` |
| `_ad/_custom.py` | `custom_vjp` and `custom_jvp`, on `_with_group_vjp`: one rule for all of a function's outputs |
| `_linalg.py` | factorizations as ONNX Loops, each with its own gradient rule |
| `_gamma_grad.py` | the derivative of a Gamma sample with respect to its shape parameter, as ONNX Loops |
| `_onnx.py` | ONNX protobuf writer, and the reader of what it writes (`read_model`, for `_plan.py`) |
| `_plan.py` | a model as steps with known shapes for jax-js (shapes and indices computed ahead with NumPy) |
| `_jax_js.py` | the jax-js backend: downloads and checks jax-js, compiles plans and runs them |
| `_jax_js_helpers.js` | the JavaScript that `_jax_js.py` runs in the page: jax-js versions of the plan's steps |
| `_runtime.py` | the choice of backend, the cache of loaded models, `STATS`, checked downloads |
| `_tree.py` | pytrees |
| `_typeof.py` | `jax.typeof`, with the sharding of one device |
| `numpy.py`, `lax.py`, `random.py`, `nn.py`, `flatten_util.py`, `dtypes.py`, `sharding.py`, `core.py`, `scipy/`, `tree.py`, `tree_util.py`, `typing.py` | the public stand-ins |

## Differentiation

`grad` records the function, then walks the recorded nodes backwards, appending the nodes of the gradient rule of each
ONNX operator. The result is an ordinary graph, so differentiating it again gives second derivatives.

- A `Loop` from `scan` or `fori_loop` is differentiated by recomputing the carry of every iteration and running a
  second loop in reverse.
- Where the graph of an operation would be a poor or impossible thing to differentiate (the factorizations, the
  rejection loop of `random.gamma`), `_with_vjp` attaches an explicit rule to it.

## Design choices with visible effects

- **Traced branches are selects.** `cond` and `switch` on a traced predicate record every branch.
- **Constants are computed early.** Anything independent of the arguments never enters the model. Constant outputs are
  kept in Python and merged with the model's outputs.
- **Integer powers are multiplications**, which matches JAX bit for bit.
