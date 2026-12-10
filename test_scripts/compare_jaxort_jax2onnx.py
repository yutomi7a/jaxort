# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas",
#     "altair",
#     "jax",
#     "jax2onnx==0.19.1",
#     "onnx",
#     "onnxruntime",
#     "jaxort",
# ]
#
# [tool.uv.sources]
# jaxort = { path = "..", editable = true }
# ///
#
# Comparing jaxort with jax2onnx
#
# The same small functions (exp/sum, grad, vmap, loop, cond, grad through a loop, random numbers) are computed with
#   - real JAX
#   - jax2onnx 0.19.1 (converts a JAX jaxpr to ONNX)
#   - jaxort (records the Python execution as ONNX without using JAX, and runs it on onnxruntime)
# and the ONNX node lists and numerical results are shown side by side.
#
# How to run, from the project root (jaxort is installed from this checkout):
#   uvx marimo edit --sandbox test_scripts/compare_jaxort_jax2onnx.py
# or
#   uv run --no-project -p 3.14 --with marimo --with numpy --with pandas --with altair --with jax \
#     --with jax2onnx==0.19.1 --with onnx --with onnxruntime --with-editable . \
#     marimo edit test_scripts/compare_jaxort_jax2onnx.py
#
# It needs real JAX, so it does not run in the browser (WASM).

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Comparing jaxort with jax2onnx

    Both are tools that "turn JAX code into ONNX", but they work in completely different ways.

    | | **jax2onnx** | **jaxort** |
    |---|---|---|
    | In one line | A **converter** that uses real JAX to **export** an ONNX file | A **runtime** that **stands in for** JAX where it is unavailable, building ONNX on the spot and **running** it |
    | Input | A jaxpr made by `jax.make_jaxpr` | The Python execution itself (`jnp.exp` and others are replaced by its own functions) |
    | JAX itself | Required (does not run in the browser) | Not needed (runs in Pyodide) |
    | Building ONNX | The `onnx` package | Hand-written protobuf (`_onnx.py`) |
    | Execution | None (it hands over a file) | Runs on onnxruntime / onnxruntime-web and returns NumPy |

    This notebook computes the same small functions with **real JAX, jax2onnx and jaxort**,
    and compares the ONNX node lists and numerical results. The sections are:

    1. The difference in input (a jaxpr versus the values jaxort records)
    2. How tracing works (`Traced`, `ConstArray` and the batch axis B)
    3. Export and execution
    4. Comparison on the same functions (node lists and numbers)
    5. Random numbers (jax2onnx issue #11 and jaxort's threefry)
    6. Summary
    """)


@app.cell
def _():
    # Imports shared by all cells (marimo passes the returned names to the cells that use them).
    import collections
    from importlib import metadata

    import altair as alt
    import jax
    import jax.numpy as jnp
    import marimo as mo
    import numpy as np
    import onnx
    import onnxruntime as ort
    import pandas as pd
    from jax import lax
    from jax2onnx import to_onnx

    import jaxort
    import jaxort.numpy as jaxort_np  # jaxort's jax.numpy (named jaxort_np to tell it apart from the real jnp)

    ort.set_default_logger_severity(3)  # silence onnxruntime warnings (such as removal of unused initializers)
    return (
        alt,
        collections,
        jax,
        jaxort,
        jnp,
        lax,
        metadata,
        mo,
        np,
        onnx,
        jaxort_np,
        ort,
        pd,
        to_onnx,
    )


@app.cell(hide_code=True)
def _(jax, metadata, mo, onnx, ort):
    mo.md(f"""
    Versions in use: JAX {jax.__version__} / jax2onnx {metadata.version("jax2onnx")} /
    jaxort {metadata.version("jaxort")} / onnx {onnx.__version__} / onnxruntime {ort.__version__}
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The difference in input

    **jax2onnx** first has real JAX trace the function into a **jaxpr** (JAX's intermediate representation).
    It then replaces each jaxpr instruction (primitive) with ONNX nodes, one at a time, through plugins.
    Below is the jaxpr of `jnp.exp(x).sum()`. It has just two instructions, `exp` and `reduce_sum`.
    """)


@app.cell
def _(jax, jnp, np):
    # A jaxpr shows what jax2onnx receives as its input.
    sample_vector = np.linspace(-1, 1, 5, dtype=np.float32)
    jax.make_jaxpr(lambda values: jnp.exp(values).sum())(sample_vector)
    return (sample_vector,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **jaxort** does not use JAX at all. `jaxort.numpy.exp` and the others are jaxort's own functions,
    and each call records ONNX nodes. So "the order in which Python actually ran" becomes the graph as it is.

    For a library that does `import jax` internally, such as memo-lang, call `jaxort.install()` first.
    This swaps `sys.modules["jax"]` and related entries for jaxort, so memo uses jaxort without knowing it
    (this notebook wants real JAX alongside, so it does not call `install()` and uses `import jaxort` directly).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. How tracing works

    Let's look at how values appear inside a function in both.

    - Inside real JAX's `jit`, arguments and constants alike are **tracers**.
    - In jaxort, values fall into two kinds.
        - **`Traced`**: a value that depends on the arguments. It is recorded as ONNX nodes.
        - **`ConstArray`** (constant array): a value that does not depend on the arguments. NumPy computes it on the spot, and it enters ONNX as a constant.

    In memo models the domains and constant tables are computed on the `ConstArray` side, which keeps the ONNX graph small.
    """)


@app.cell
def _(jax, jaxort, jnp, np, jaxort_np, pd):
    # Run a small function under jit and record the type and repr of each intermediate value.
    def _probe(name, array_module, jit):
        seen = []

        def probed(values):
            constant = array_module.arange(3.0)
            for label, item in [("argument values", values), ("constant arange(3.0)", constant), ("values + constant", values + constant), ("constant * 2", constant * 2)]:
                seen.append({"Implementation": name, "Value": label, "Type": type(item).__name__, "repr": repr(item)[:60]})
            return (values + constant).sum()

        jit(probed)(np.ones(3, np.float32))
        return seen

    probe_table = pd.DataFrame(_probe("JAX jit", jnp, jax.jit) + _probe("jaxort jit", jaxort_np, jaxort.jit))
    probe_table  # noqa: B018  (marimo displays the last expression)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    As in `Traced(x0, (3,), float32)`, jaxort's `Traced` is a container holding only an ONNX tensor name, shape and dtype.
    `values + constant` is recorded as a new node (`v2` and so on), while `constant * 2` stays a `ConstArray` computed by NumPy.

    ### The batch axis B

    Every value jaxort records has a leading **batch axis B**. Below are the input and output shapes when the same
    `jnp.exp(x).sum()` is turned into ONNX by both. jax2onnx keeps the shapes as they are; jaxort adds a leading `B`.

    This is why jaxort's `vmap` only has to "fold the mapped axis into B and run once"
    (jax2onnx leaves vmap to JAX and converts the batched jaxpr as it is).
    """)


@app.cell
def _(jax, jaxort, jnp, onnx, jaxort_np, pd, to_onnx, sample_vector):
    # List the name and shape of every model input and output; a symbolic dimension keeps its name.
    def io_shapes(model):
        rows = []
        for kind, value_infos in [("input", model.graph.input), ("output", model.graph.output)]:
            for info in value_infos:
                dims = [dim.dim_param or str(dim.dim_value) for dim in info.type.tensor_type.shape.dim]
                rows.append({"Kind": kind, "Name": info.name, "Shape": "(" + ", ".join(dims) + ")"})
        return rows

    _jax2onnx_model = to_onnx(lambda values: jnp.exp(values).sum(), [jax.ShapeDtypeStruct(sample_vector.shape, sample_vector.dtype)])
    _jaxort_model = onnx.load_from_string(jaxort.jit(lambda values: jaxort_np.exp(values).sum()).export_onnx(sample_vector))
    pd.DataFrame([{"Implementation": "jax2onnx", **row} for row in io_shapes(_jax2onnx_model)]
                 + [{"Implementation": "jaxort", **row} for row in io_shapes(_jaxort_model)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Export and execution

    - **jax2onnx** returns a `ModelProto` of the `onnx` package. It does not run it.
      You save it to a file and load it elsewhere (onnxruntime-web, for example).
    - **jaxort** writes the protobuf bytes by hand without the `onnx` package (Pyodide does not have `onnx`).
      It loads the model into onnxruntime on the spot, runs it, and returns the result as NumPy arrays.
      Later calls with the same argument shapes reuse the recorded session.

    The next cell re-reads jaxort's hand-written bytes with the `onnx` package to check them,
    and shows how `jaxort.STATS` (number of traces and runs) grows with each call.
    """)


@app.cell
def _(jaxort, np, onnx, jaxort_np, pd):
    # Compare STATS before and after three calls to see when jaxort traces again.
    _before = dict(jaxort.STATS)
    _sum_exp = jaxort.jit(lambda values: jaxort_np.exp(values).sum())
    _result1 = _sum_exp(np.array([0.0, 1.0], np.float32))   # 1st call: trace and run
    _result2 = _sum_exp(np.array([2.0, 3.0], np.float32))   # 2nd call: same shape, so run only
    _result3 = _sum_exp(np.zeros(4, np.float32))            # the shape changed, so trace again
    _after = dict(jaxort.STATS)

    _model_bytes = _sum_exp.export_onnx(np.zeros(2, np.float32))
    _model = onnx.load_from_string(_model_bytes)
    onnx.checker.check_model(_model)  # check that the hand-written protobuf is valid ONNX

    pd.DataFrame([
        {"Item": "ONNX size in bytes", "Value": len(_model_bytes)},
        {"Item": "IR version / opset", "Value": f"{_model.ir_version} / {_model.opset_import[0].version}"},
        {"Item": "onnx.checker", "Value": "OK"},
        {"Item": "traces added by 3 calls", "Value": _after["traces"] - _before["traces"]},
        {"Item": "runs added by 3 calls", "Value": _after["runs"] - _before["runs"]},
        {"Item": "results", "Value": f"{float(_result1):.4f}, {float(_result2):.4f}, {float(_result3):.4f}"},
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Comparison on the same functions

    The following functions are written in the same form for JAX (`jnp`, `jax.lax`) and jaxort (`jaxort_np`, `jaxort.lax`) and compared.

    | Name | Content | What to look for |
    |---|---|---|
    | exp/sum | `exp(x).sum()` | Both use only `Exp` and `ReduceSum` |
    | grad | `grad(exp(x).sum())` | jax2onnx converts the jaxpr after JAX has differentiated it. jaxort walks its recorded graph backwards itself |
    | vmap | `vmap(exp(x).sum())` | jaxort adds a `Reshape` that folds the axis into B |
    | loop | `fori_loop` 10 times | Both use an ONNX `Loop` |
    | cond | `cond(x.sum() > 0, exp, neg)` | jax2onnx uses `If`; jaxort computes both branches and selects with `Where` |
    | grad of loop | `grad(fori_loop(...).sum())` | jaxort builds a reverse `Loop` |
    | random | `random.normal(key, (4,))` | Details in section 5 |

    jaxort's numbers come from running the ONNX it built directly on onnxruntime (the same result as calling `jaxort.jit`).
    """)


@app.cell
def _(jax, jaxort, jnp, lax, np, jaxort_np):
    # Inputs and function pairs used by the comparison cells below.
    input_vector = np.linspace(-1, 1, 5, dtype=np.float32)
    input_matrix = np.linspace(-1, 1, 12, dtype=np.float32).reshape(4, 3)
    key0 = np.asarray(jax.random.key_data(jax.random.PRNGKey(0)))

    def _sum_exp_jax(values):
        return jnp.exp(values).sum()

    def _sum_exp_jaxort(values):
        return jaxort_np.exp(values).sum()

    def _loop_jax(values):
        return lax.fori_loop(0, 10, lambda index, state: state * 0.9 + jnp.sin(state), values)

    def _loop_jaxort(values):
        return jaxort.lax.fori_loop(0, 10, lambda index, state: state * 0.9 + jaxort_np.sin(state), values)

    # each case: (JAX version, jaxort version, arguments, jax2onnx opset)
    # only random uses opset 21 (onnxruntime has no RandomNormal for opset 22 and later)
    cases = {
        "exp/sum": (_sum_exp_jax, _sum_exp_jaxort, (input_vector,), None),
        "grad": (jax.grad(_sum_exp_jax), jaxort.grad(_sum_exp_jaxort), (input_vector,), None),
        "vmap": (jax.vmap(_sum_exp_jax), jaxort.vmap(_sum_exp_jaxort), (input_matrix,), None),
        "loop": (_loop_jax, _loop_jaxort, (input_vector,), None),
        "cond": (lambda values: lax.cond(values.sum() > 0, jnp.exp, lambda operand: -operand, values),
                 lambda values: jaxort.lax.cond(values.sum() > 0, jaxort_np.exp, lambda operand: -operand, values), (input_vector,), None),
        "grad of loop": (jax.grad(lambda values: _loop_jax(values).sum()), jaxort.grad(lambda values: _loop_jaxort(values).sum()), (input_vector,), None),
        "random": (lambda key_words: jax.random.normal(jax.random.wrap_key_data(key_words), (4,)),
                 lambda key_words: jaxort.random.normal(key_words, (4,)), (key0,), 21),
    }
    return (cases,)


@app.cell
def _(cases, collections, jax, jaxort, np, onnx, ort, to_onnx):
    def walk(graph, where="main"):
        """List the nodes of an ONNX graph, including those inside Loop and If (subgraphs)."""
        for node in graph.node:
            yield where, node
            for attribute in node.attribute:
                subgraphs = [attribute.g] if attribute.type == onnx.AttributeProto.GRAPH else list(attribute.graphs)
                for subgraph in subgraphs:
                    yield from walk(subgraph, f"{where} › {node.op_type}.{attribute.name}")

    # Run a model on onnxruntime, feeding the arguments in input order.
    def run_onnx(model_bytes, args):
        inference_session = ort.InferenceSession(model_bytes)
        return inference_session.run(None, {info.name: arg for info, arg in zip(inference_session.get_inputs(), args)})[0]

    # For one case: the JAX reference, then each tool's model, size, result or error.
    def compare(name):
        jax_func, jaxort_func, args, opset = cases[name]
        outcome = {"ref": np.asarray(jax.jit(jax_func)(*args))}
        # jax2onnx: export ONNX from real JAX and run it on onnxruntime
        try:
            export_kwargs = {} if opset is None else {"opset": opset}
            exported = to_onnx(jax_func, [jax.ShapeDtypeStruct(arg.shape, arg.dtype) for arg in args], **export_kwargs)
            outcome["jax2onnx"] = {"model": exported, "bytes": len(exported.SerializeToString()),
                               "value": run_onnx(exported.SerializeToString(), args), "error": None}
        except Exception as error:  # noqa: BLE001
            outcome["jax2onnx"] = {"model": None, "bytes": None, "value": None, "error": f"{type(error).__name__}: {error}"}
        # jaxort: take the ONNX recorded on the spot, add the batch axis B=1 and run it on onnxruntime
        try:
            recorded_bytes = jaxort.jit(jaxort_func).export_onnx(*args)
            outcome["jaxort"] = {"model": onnx.load_from_string(recorded_bytes), "bytes": len(recorded_bytes),
                             "value": run_onnx(recorded_bytes, [arg[None] for arg in args])[0], "error": None}
        except Exception as error:  # noqa: BLE001
            outcome["jaxort"] = {"model": None, "bytes": None, "value": None, "error": f"{type(error).__name__}: {error}"}
        return outcome

    results = {name: compare(name) for name in cases}

    # Number of nodes of each op type, including subgraphs.
    def op_counts(model):
        return collections.Counter(node.op_type for _, node in walk(model.graph))

    return op_counts, results, walk


@app.cell
def _(mo, np, op_counts, pd, results):
    # One line of the summary table.
    def _row(name, impl, outcome, expected):
        if outcome["error"]:
            return {"Function": name, "Implementation": impl, "Nodes": None, "Ops": "(export failed)",
                    "Bytes": None, "Max error vs JAX": None, "Notes": outcome["error"][:90]}
        counts = op_counts(outcome["model"])
        max_error = float(np.max(np.abs(np.asarray(outcome["value"], np.float64) - expected)))
        return {"Function": name, "Implementation": impl, "Nodes": sum(counts.values()),
                "Ops": ", ".join(f"{op_type}×{count}" if count > 1 else op_type for op_type, count in sorted(counts.items(), key=lambda entry: -entry[1])),
                "Bytes": outcome["bytes"], "Max error vs JAX": max_error, "Notes": ""}

    summary = pd.DataFrame([
        _row(name, impl, result[impl], np.asarray(result["ref"], np.float64))
        for name, result in results.items() for impl in ("jax2onnx", "jaxort")
    ])
    mo.ui.table(summary, selection=None, page_size=len(summary))
    return (summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Node counts include the subgraphs inside `Loop` and `If`. The chart below shows the same table as bars
    (anything that failed to export has no bar). jaxort has many nodes for random numbers because it builds
    threefry out of uint32 additions, XORs and shifts (section 5).
    """)


@app.cell
def _(alt, cases, summary):
    # Grouped bar chart of node counts per function.
    alt.Chart(summary.dropna(subset=["Nodes"])).mark_bar().encode(
        y=alt.Y("Function:N", sort=list(cases), title=None),
        yOffset=alt.YOffset("Implementation:N"),
        x=alt.X("Nodes:Q", scale=alt.Scale(type="symlog"), title="Nodes (log scale)"),
        color=alt.Color("Implementation:N", title="Implementation",
                        scale=alt.Scale(domain=["jaxort", "jax2onnx"], range=["#4c78a8", "#f58518"])),
        tooltip=["Function", "Implementation", "Nodes", "Ops", "Max error vs JAX"],
    ).properties(width=520, height=320, title="ONNX node counts for the same functions")


@app.cell(hide_code=True)
def _(cases, mo):
    # Dropdown that selects which case the next cell shows.
    case_picker = mo.ui.dropdown(options=list(cases), value="grad", label="Function whose nodes to list")
    mo.md(f"""
    ### Node lists side by side

    {case_picker}
    """)
    return (case_picker,)


@app.cell
def _(case_picker, mo, np, pd, results, walk):
    # The nodes of one model as a table, or the export error.
    def node_table(outcome):
        if outcome["error"]:
            return mo.callout(mo.md(f"Export failed.\n\n`{outcome['error'][:400]}`"), kind="danger")
        rows = [{"Location": where, "op": node.op_type, "Inputs": ", ".join(node.input), "Outputs": ", ".join(node.output)}
                for where, node in walk(outcome["model"].graph)]
        return mo.ui.table(pd.DataFrame(rows), selection=None, page_size=15)

    def value_text(values):
        return "—" if values is None else np.array2string(np.asarray(values), precision=6, suppress_small=True)

    _result = results[case_picker.value]
    mo.vstack([
        mo.md(f"**Result from real JAX**: `{value_text(_result['ref'])}`"),
        mo.hstack([
            mo.vstack([mo.md(f"**jax2onnx** result: `{value_text(_result['jax2onnx']['value'])}`"), node_table(_result["jax2onnx"])]),
            mo.vstack([mo.md(f"**jaxort** result: `{value_text(_result['jaxort']['value'])}`"), node_table(_result["jaxort"])]),
        ], widths="equal", gap=1, align="start"),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Highlights

    - **grad**: jax2onnx converts a jaxpr that JAX has already differentiated (equivalent to `exp(x) * 1`), so it has only `Exp` and `Mul`.
      jaxort first records the original function (`Exp` → `ReduceSum`), then walks that graph backwards and adds
      the reverse of `ReduceSum` (`Expand`) and of `Exp` (`Mul`). The original nodes remain, so there are a few more.
    - **vmap**: jax2onnx converts the `ReduceSum(axis=1)` that JAX batched.
      jaxort folds the `(B, 4, 3)` input into `(B·4, 3)` with `Reshape`, computes once, and restores `(B, 4)`.
    - **loop**: both become a single `Loop` (its contents appear as `Loop.body` in the "Location" column).
    - **cond**: jax2onnx computes only one branch with ONNX `If`. jaxort computes both branches and selects with `Where`.
      This behaves like a vmapped JAX `cond`: it computes in one run even if the B points take different branches.
    - **grad of loop**: jax2onnx 0.19.1 cannot export the derivative of `fori_loop` (even with `lax.scan` it stops with
      "Reverse scan is not supported"). jaxort sends gradients through a reverse `Loop`, recomputing each iteration's values.
      Both can export "a derivative used inside a loop", as in HMC leapfrog, but only jaxort can export "the derivative of a whole loop".
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Random numbers

    JAX random numbers are determined by the **key**. The same key always gives the same values; a different key gives different ones.

    - **jax2onnx 0.19.1** replaces `jax.random.normal` with the ONNX `RandomNormal` op.
      That op takes no key, so it **ignores the key** and returns onnxruntime's own random numbers ([issue #11](https://github.com/enpasos/jax2onnx/issues/11)).
      Also, onnxruntime has no `RandomNormal` for opset 22 and later, so this notebook exports with opset 21.
    - **jaxort** builds the same **threefry2x32** as JAX from uint32 additions, XORs and shifts, so it produces the same random stream.
      `bits`, `uniform` and the like match bit for bit; `normal` can differ by up to about 2e-5 because of rounding in the inverse error function.

    Change the seed with the slider below to compare the three implementations on the same key.
    """)


@app.cell(hide_code=True)
def _(mo):
    seed = mo.ui.slider(0, 100, value=0, label="seed", show_value=True)
    sample_count = mo.ui.slider(50, 1000, step=50, value=300, label="samples", show_value=True)
    mo.hstack([seed, sample_count], justify="start", gap=2)
    return sample_count, seed


@app.cell
def _(jax, jaxort, sample_count, np, ort, seed, to_onnx):
    # Draw the same samples from the same key with JAX, jax2onnx and jaxort.
    _count = sample_count.value
    key = np.asarray(jax.random.key_data(jax.random.PRNGKey(seed.value)))
    _key_spec = [jax.ShapeDtypeStruct((2,), np.uint32)]

    normal_jax = np.asarray(jax.random.normal(jax.random.wrap_key_data(key), (_count,)))
    _model = to_onnx(lambda key_words: jax.random.normal(jax.random.wrap_key_data(key_words), (_count,)), _key_spec, opset=21)
    _inference_session = ort.InferenceSession(_model.SerializeToString())
    normal_j2o = _inference_session.run(None, {_inference_session.get_inputs()[0].name: key})[0]
    normal_jaxort = np.asarray(jaxort.jit(lambda key_words: jaxort.random.normal(key_words, (_count,)))(key))
    j2o_random_ops = sorted({node.op_type for node in _model.graph.node})
    return j2o_random_ops, normal_j2o, normal_jax, normal_jaxort


@app.cell
def _(alt, mo, normal_j2o, normal_jax, normal_jaxort, np, pd):
    # Scatter plots against the JAX values: a correct implementation lies on the diagonal.
    _samples_frame = pd.concat([
        pd.DataFrame({"JAX value": normal_jax, "Implementation value": normal_jaxort, "Implementation": "jaxort"}),
        pd.DataFrame({"JAX value": normal_jax, "Implementation value": normal_j2o, "Implementation": "jax2onnx"}),
    ])
    _diagonal = alt.Chart(pd.DataFrame({"a": [-4, 4]})).mark_line(color="gray", strokeDash=[4, 4]).encode(
        x=alt.X("a:Q", title="JAX value"), y=alt.Y("a:Q", title=None))

    def _panel(impl, color):
        points = alt.Chart(_samples_frame[_samples_frame["Implementation"] == impl]).mark_circle(size=18, opacity=0.6, color=color).encode(
            x=alt.X("JAX value:Q", scale=alt.Scale(domain=[-4, 4])),
            y=alt.Y("Implementation value:Q", scale=alt.Scale(domain=[-4, 4]), title=f"{impl} value"),
            tooltip=["Implementation", "JAX value", "Implementation value"],
        )
        return (_diagonal + points).properties(width=260, height=260, title=impl)

    _chart = alt.hconcat(_panel("jaxort", "#4c78a8"), _panel("jax2onnx", "#f58518")).properties(
        title="Normal samples from the same key: JAX value (horizontal) against each implementation (vertical)")
    mo.vstack([
        _chart,
        mo.md(f"""
        - jaxort: lies on the diagonal (max error vs JAX {np.max(np.abs(normal_jaxort - normal_jax)):.2e})
        - jax2onnx: scattered with no relation to the diagonal (max error vs JAX {np.max(np.abs(normal_j2o - normal_jax)):.2f})
        """),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Confirming that the key is ignored

    The model exported by jax2onnx is given keys three times, in the order key0, key0, key1.
    With JAX, the 1st and 2nd calls would give the same values and only the 3rd would differ.
    """)


@app.cell
def _(j2o_random_ops, jax, jaxort, mo, np, ort, pd, to_onnx):
    # Call one exported model with key0, key0, key1 and show the three implementations.
    _key_spec = [jax.ShapeDtypeStruct((2,), np.uint32)]
    _model = to_onnx(lambda key_words: jax.random.normal(jax.random.wrap_key_data(key_words), (4,)), _key_spec, opset=21)
    _inference_session = ort.InferenceSession(_model.SerializeToString())
    _jaxort_normal = jaxort.jit(lambda key_words: jaxort.random.normal(key_words, (4,)))
    _key0 = np.asarray(jax.random.key_data(jax.random.PRNGKey(0)))
    _key1 = np.asarray(jax.random.key_data(jax.random.PRNGKey(1)))
    _format = lambda values: np.array2string(np.asarray(values), precision=4)
    _rows = []
    for _label, _key in [("1st: key0", _key0), ("2nd: key0", _key0), ("3rd: key1", _key1)]:
        _rows.append({"Call": _label,
                      "jax2onnx (ONNX)": _format(_inference_session.run(None, {_inference_session.get_inputs()[0].name: _key})[0]),
                      "Real JAX": _format(jax.random.normal(jax.random.wrap_key_data(_key), (4,))),
                      "jaxort": _format(_jaxort_normal(_key))})
    mo.vstack([
        mo.md(f"Ops exported by jax2onnx: `{', '.join(j2o_random_ops)}` (the key input is not connected to anything)"),
        pd.DataFrame(_rows),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### jax2onnx also matches if threefry is written by hand

    The problem lies only in jax2onnx's conversion rules for `jax.random`; it is not a limit of ONNX itself.
    If threefry2x32 is written with uint32 ops, as jaxort does, jax2onnx also matches JAX bit for bit.
    Below, `split` → `fold_in` → `bits` is written by hand, exported with jax2onnx and compared with `jax.random`
    (the same content as `test_scripts/threefry_in_jax2onnx.py`, the starting point of a proposal to jax2onnx).
    """)


@app.cell
def _(jax, jnp, lax, np, ort, pd, to_onnx):
    # Hand-written threefry2x32, exported with jax2onnx and compared with jax.random.
    _ROT = ((13, 15, 26, 6), (17, 29, 16, 24))

    def _rotate_left(word, distance):
        return lax.shift_left(word, jnp.uint32(distance)) | lax.shift_right_logical(word, jnp.uint32(32 - distance))

    def threefry(key0, key1, word0, word1):
        key_schedule = [key0, key1, key0 ^ key1 ^ jnp.uint32(0x1BD11BDA)]
        word0 = word0 + key_schedule[0]
        word1 = word1 + key_schedule[1]
        for group in range(5):
            for rotation in _ROT[group % 2]:
                word0 = word0 + word1
                word1 = _rotate_left(word1, rotation)
                word1 = word0 ^ word1
            word0 = word0 + key_schedule[(group + 1) % 3]
            word1 = word1 + key_schedule[(group + 2) % 3] + jnp.uint32(group + 1)
        return word0, word1

    def _bits32(key, count):
        bits0, bits1 = threefry(key[0], key[1], np.zeros((count,), np.uint32), np.arange(count, dtype=np.uint32))
        return bits0 ^ bits1

    def _split2(key):
        bits0, bits1 = threefry(key[0], key[1], np.zeros((2,), np.uint32), np.arange(2, dtype=np.uint32))
        return jnp.stack([bits0, bits1], -1)

    def _fold_in(key, distance):
        bits0, bits1 = threefry(key[0], key[1], np.zeros((1,), np.uint32), np.full((1,), distance, np.uint32))
        return jnp.stack([bits0[0], bits1[0]])

    def _handmade(key):
        return _bits32(_fold_in(_split2(key)[1], 7), 8)

    def _reference(key):
        wrapped_key = jax.random.wrap_key_data(key)
        return jax.random.bits(jax.random.fold_in(jax.random.split(wrapped_key)[1], 7), (8,))

    _model = to_onnx(_handmade, [jax.ShapeDtypeStruct((2,), jnp.uint32)])
    _inference_session = ort.InferenceSession(_model.SerializeToString())
    _rows = []
    for _seed in (0, 1, 42, 2**31 - 1):
        _key_words = np.asarray(jax.random.key_data(jax.random.PRNGKey(_seed)))
        _actual = _inference_session.run(None, {_inference_session.get_inputs()[0].name: _key_words})[0]
        _rows.append({"seed": _seed, "ONNX (hand-written threefry)": str(_actual[:3]) + " …",
                      "jax.random.bits": str(np.asarray(_reference(_key_words))[:3]) + " …",
                      "all 8 match": bool(np.array_equal(_actual, np.asarray(_reference(_key_words))))})
    pd.DataFrame(_rows)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Summary

    | | jax2onnx 0.19.1 | jaxort |
    |---|---|---|
    | What it does | Converts JAX to an ONNX file | Both records and runs, as a substitute for JAX |
    | JAX itself | Required | Not needed (runs in the browser) |
    | Constants | The jaxpr's constants go in as they are | Values independent of the arguments are computed first with NumPy (`ConstArray`) |
    | vmap | Converts the jaxpr batched by JAX | Folds the axis into the batch axis B and runs once |
    | Differentiation | Converts the jaxpr after JAX has differentiated it (not through a whole loop) | Walks the recorded graph backwards itself (also through `fori_loop` / `scan`) |
    | cond | `If` (computes one side) | Computes both and uses `Where` |
    | Random numbers | `RandomNormal` and the like that ignore the key (issue #11) | threefry, the same stream as JAX |
    | Node count | The same or fewer, except for `cond` | More for derivatives (the original function's nodes remain) and random numbers (threefry) |
    | Bytes | Smaller for `grad` and random numbers (though its random numbers ignore the key) | Smaller for `exp/sum`, `vmap`, the loop and `cond` |

    In short: use jax2onnx to **export a fixed model in advance and distribute it**, and
    jaxort to **run code that learners have edited (such as memo models) on the spot in the browser**.
    """)


if __name__ == "__main__":
    app.run()
