# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "altair>=5.4",
#     "jax",
#     "marimo",
#     "numpy",
# ]
# ///
"""marimo notebook that runs the same code on jaxort and on real JAX and compares results and speed.

jaxort runs as its users run it: in Pyodide, on jax-js, here under Node.js with the test runner
(tests/web/run_pyodide.mjs). JAX runs in this Python process. The computations are written once, in
compare_cases.py next to this file. It needs Node.js 22 or newer and `(cd tests/web && pnpm install)`.

From the project root:
    uvx marimo edit --sandbox demo_scripts/compare_jax.py    # edit and run in the browser
    uvx marimo run --sandbox demo_scripts/compare_jax.py     # read-only app
    uv run demo_scripts/compare_jax.py                       # plain script, prints the tables
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="jaxort vs JAX")

with app.setup:
    import json
    import platform
    import subprocess
    import sys
    import tempfile
    from collections.abc import Iterator
    from pathlib import Path
    from typing import Any

    import altair as alt
    import jax
    import jax.scipy.stats  # noqa: F401  (`import jax` alone does not load it)
    import marimo as mo
    import numpy as np

    # This file's directory: mo.notebook_dir() is the working directory when the file runs as a script.
    _file = globals().get("__file__")
    NOTEBOOK_DIRECTORY = (Path(_file).parent if _file else Path(mo.notebook_dir())).resolve()
    REPOSITORY = NOTEBOOK_DIRECTORY.parent
    if str(NOTEBOOK_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(NOTEBOOK_DIRECTORY))
    import compare_cases


@app.function
def jaxort_wheel() -> Path:
    """The jaxort wheel built from this checkout, once per session."""
    if not hasattr(jaxort_wheel, "path"):
        output = Path(tempfile.mkdtemp(prefix="jaxort-wheel-"))
        subprocess.run(["uv", "build", "-q", "--wheel", "-o", str(output), str(REPOSITORY)], check=True)
        jaxort_wheel.path = next(output.glob("jaxort-*.whl"))
    return jaxort_wheel.path


@app.function
def run_on_jax_js(jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """Run the jobs with jaxort in Pyodide on jax-js; returns {"environment": ..., "results": [one per job]}."""
    directory = Path(tempfile.mkdtemp(prefix="jaxort-compare-"))
    (directory / "compare_cases.py").write_text((NOTEBOOK_DIRECTORY / "compare_cases.py").read_text())
    (directory / "compare_request.py").write_text(f"import json\nJOBS = json.loads({json.dumps(jobs)!r})\n")
    (directory / "compare_main.py").write_text(
        "import json, sys\n"
        "import pyodide, jaxort, jaxort._jax_js\n"
        "import compare_cases\n"
        "from compare_request import JOBS\n"
        "environment = {'jaxort': jaxort.__version__, 'jax-js': jaxort._jax_js.JAX_JS_VERSION,\n"
        "               'pyodide': pyodide.__version__, 'python': sys.version.split()[0]}\n"
        "results = [compare_cases.run_job(jaxort, job) for job in JOBS]\n"
        "print(json.dumps({'environment': environment, 'results': results}))\n"
    )
    # Node.js 22 needs a flag for JSPI, which Pyodide's run_sync uses; newer versions reject it.
    flag = "--experimental-wasm-jspi"
    flags = [flag] if subprocess.run(["node", flag, "-e", ""], capture_output=True).returncode == 0 else []
    runner = REPOSITORY / "tests" / "web" / "run_pyodide.mjs"
    process = subprocess.run(["node", *flags, str(runner), str(jaxort_wheel()), str(directory / "compare_main.py")],
                             capture_output=True, text=True, timeout=1800)
    if process.returncode != 0:
        raise RuntimeError(f"Pyodide failed:\n{process.stderr[-2000:]}")
    return json.loads(process.stdout.strip().splitlines()[-1])


@app.function
def ulp_distance(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Number of float32 steps between two arrays (0 where both are NaN, inf where only one is)."""
    def ordered(values: np.ndarray) -> np.ndarray:
        # Reinterpret the bits so that neighbouring floats are neighbouring integers, with -0.0 == +0.0.
        bits = np.asarray(values, np.float32).view(np.int32).astype(np.int64)
        return np.where(bits < 0, -(bits & 0x7FFFFFFF), bits)

    distance = np.abs(ordered(actual) - ordered(expected)).astype(np.float64)
    actual_nan, expected_nan = np.isnan(actual), np.isnan(expected)
    return np.where(actual_nan & expected_nan, 0.0, np.where(actual_nan != expected_nan, np.inf, distance))


@app.function
def compare_results(actual_leaves: list[np.ndarray], expected_leaves: list[np.ndarray]) -> dict[str, Any]:
    """Largest differences between jaxort's result and JAX's (their leaves, in the same order)."""
    pairs = [(np.atleast_1d(actual), np.atleast_1d(expected))
             for actual, expected in zip(actual_leaves, expected_leaves, strict=True)]
    for actual, expected in pairs:
        if (actual.shape, actual.dtype) != (expected.shape, expected.dtype):
            raise ValueError(f"jaxort gave {actual.dtype}{actual.shape}, JAX {expected.dtype}{expected.shape}")
    # float64 so that uint32 differences do not wrap around
    largest = max(float(np.max(np.abs(a.astype(np.float64) - e.astype(np.float64)), initial=0)) for a, e in pairs)
    scale = max(float(np.max(np.abs(e.astype(np.float64)), initial=0)) for _, e in pairs)
    same = sum(int(np.sum(ulp_distance(a, e) == 0 if a.dtype == np.float32 else a == e)) for a, e in pairs)
    return {
        "identical": f"{100 * same / max(sum(a.size for a, _ in pairs), 1):.1f}%",
        "max difference": f"{largest:.1e}" if largest else "0",
        "relative to largest value": f"{largest / scale:.1e}" if largest and scale else "0",
    }


@app.function
def compared_row(jaxort_result: dict[str, Any], jax_result: dict[str, Any], key: str) -> dict[str, Any]:
    """compare_results of two job results, or the error either one raised."""
    for library, result in (("jaxort", jaxort_result), ("JAX", jax_result)):
        if "error" in result:
            return {"identical": f"{library}: {result['error']}", "max difference": "", "relative to largest value": ""}
    if key == "leaves":
        actual = [compare_cases.decode(leaf) for leaf in jaxort_result["leaves"]]
        expected = [compare_cases.decode(leaf) for leaf in jax_result["leaves"]]
    else:
        actual, expected = [compare_cases.decode(jaxort_result[key])], [compare_cases.decode(jax_result[key])]
    return compare_results(actual, expected)


@app.function
def show_table(rows: list[dict[str, Any]], wrapped_columns: list[str] | None = None) -> Any:
    """A table in the notebook; plain text when the file runs as a script, which has no page to show."""
    if mo.app_meta().mode != "script":
        return mo.ui.table(rows, selection=None, pagination=False, show_download=False,
                           wrapped_columns=wrapped_columns)
    widths = {name: max(len(name), *(len(str(row[name])) for row in rows)) for name in rows[0]}
    print("\n" + "  ".join(name.ljust(width) for name, width in widths.items()))
    for row in rows:
        print("  ".join(str(row[name]).ljust(width) for name, width in widths.items()))
    return None


@app.cell
def _():
    # Sections 1, 2 and 5 need one run in Pyodide, made here; sections 3 and 4 make their own.
    arguments = compare_cases.case_arguments()
    case_jobs = [{"kind": "case", "name": name, "gradient": gradient,
                  "args": [compare_cases.encode(argument) for argument in arguments[name]]}
                 for name, (_, differentiable) in compare_cases.CASES.items()
                 for gradient in ((False, True) if differentiable else (False,))]
    # Every function and order on one grid; section 2 shows the part in the chosen range.
    grid = np.linspace(-20, 20, 2001, dtype=np.float32)
    scalar_jobs = [{"kind": "scalar", "name": name, "order": order, "x": compare_cases.encode(grid)}
                   for name in compare_cases.SCALAR_FUNCTIONS for order in compare_cases.ORDERS]
    snippet_jobs = [{"kind": "snippet", "name": name} for name in compare_cases.SNIPPETS]
    with mo.status.spinner("Running jaxort in Pyodide on jax-js..."):
        first_run = run_on_jax_js(case_jobs + scalar_jobs + snippet_jobs)
    environment = first_run["environment"]
    _results = iter(first_run["results"])
    case_results = [next(_results) for _ in case_jobs]
    scalar_results = [next(_results) for _ in scalar_jobs]
    snippet_results = [next(_results) for _ in snippet_jobs]
    return (
        case_jobs,
        case_results,
        environment,
        grid,
        scalar_jobs,
        scalar_results,
        snippet_jobs,
        snippet_results,
    )


@app.cell(hide_code=True)
def _(environment):
    mo.md(f"""
    # jaxort vs JAX

    Every function below is written once (`compare_cases.py`) and takes the library as an argument, so `jax` and
    `jaxort` run the same source. JAX compiles it with XLA in this Python process. jaxort records it as an ONNX graph
    and runs that on jax-js, in Pyodide under Node.js, as it runs in the browser.

    1. [Do the results agree?](#1-do-the-results-agree)
    2. [One function up close](#2-one-function-up-close)
    3. [Do the same keys give the same random numbers?](#3-do-the-same-keys-give-the-same-random-numbers)
    4. [How fast is it?](#4-how-fast-is-it)
    5. [Where the two differ](#5-where-the-two-differ)

    jaxort {environment["jaxort"]} on jax-js {environment["jax-js"]} (Pyodide {environment["pyodide"]}, Python
    {environment["python"]}); JAX {jax.__version__} on {jax.default_backend()}, Python
    {platform.python_version()}, {platform.system()} {platform.machine()}
    """)


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Do the results agree?

    Each case runs under `jit` in both libraries, then `grad` of its sum with respect to the first argument.
    *Identical* is the share of output numbers with exactly the same value. Small differences are expected: the two
    use different kernels for `exp`, `tanh`, ..., and XLA sometimes fuses `a * b + c` into one operation. A case that
    jaxort cannot run on jax-js shows its error.
    """)


@app.cell
def _(case_jobs, case_results):
    def _rows() -> Iterator[dict[str, Any]]:
        for job, result in zip(case_jobs, case_results, strict=True):
            expected = compare_cases.run_job(jax, job)
            yield {"case": job["name"], "output": "gradient" if job["gradient"] else "value",
                   **compared_row(result, expected, "leaves")}

    show_table(list(_rows()), wrapped_columns=["identical"])


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. One function up close

    Pick a function and a range. The left chart draws both libraries on top of each other; the right one shows what is
    left when JAX's result is subtracted from jaxort's. jaxort computed every function and order once, on 2,001 points
    from -20 to 20; add your own to `SCALAR_FUNCTIONS` in `compare_cases.py`.
    """)


@app.cell
def _():
    function_choice = mo.ui.dropdown(list(compare_cases.SCALAR_FUNCTIONS), value="sin(x) · exp(-x² / 10)",
                                     label="Function")
    order_choice = mo.ui.radio(compare_cases.ORDERS, value="value", inline=True, label="Show")
    range_choice = mo.ui.range_slider(-20, 20, step=1, value=[-8, 8], show_value=True, label="Range of x")
    mo.hstack([function_choice, order_choice, range_choice], justify="start", gap=2, wrap=True)
    return function_choice, order_choice, range_choice


@app.cell
def _():
    # Categorical slots 1 and 2 of one palette, stepped separately for light and dark backgrounds.
    _dark = mo.app_meta().theme == "dark"
    library_colors = alt.Scale(domain=["JAX", "jaxort"],
                               range=["#338ced", "#e76624"] if _dark else ["#257de0", "#f47230"])
    single_color = "#338ced" if _dark else "#257de0"
    return library_colors, single_color


@app.cell
def _(
    function_choice,
    grid,
    library_colors,
    order_choice,
    range_choice,
    scalar_jobs,
    scalar_results,
    single_color,
):
    _index = next(position for position, job in enumerate(scalar_jobs)
                  if (job["name"], job["order"]) == (function_choice.value, order_choice.value))
    _low, _high = range_choice.value
    _inside = (grid >= _low) & (grid <= _high)
    _x = grid[_inside]
    if "error" in scalar_results[_index]:
        _output = mo.md(f"jaxort: `{scalar_results[_index]['error']}`")
    else:
        _theirs = compare_cases.run_scalar(jax, function_choice.value, order_choice.value, _x)
        _ours = compare_cases.decode(scalar_results[_index]["array"])[_inside]
        _results = {"JAX": _theirs, "jaxort": _ours}
        _curves = [{"x": float(x), "result": float(y), "library": name}
                   for name, values in _results.items() for x, y in zip(_x, values, strict=True)]
        _differences = [{"x": float(x), "difference": float(ours) - float(theirs)}
                        for x, ours, theirs in zip(_x, _ours, _theirs, strict=True)]

        # JAX is a wide pale band with jaxort as a thin line inside it, so both stay visible where they coincide.
        _curve_chart = alt.Chart(alt.Data(values=_curves)).encode(
            x=alt.X("x:Q", title="x"),
            y=alt.Y("result:Q", title=order_choice.value),
            color=alt.Color("library:N", scale=library_colors, legend=alt.Legend(title=None, orient="top")),
            strokeWidth=alt.StrokeWidth("library:N", legend=None,
                                        scale=alt.Scale(domain=["JAX", "jaxort"], range=[8, 2])),
            opacity=alt.Opacity("library:N", legend=None, scale=alt.Scale(domain=["JAX", "jaxort"], range=[0.4, 1])),
            tooltip=["library:N", alt.Tooltip("x:Q", format=".3f"), alt.Tooltip("result:Q", format=".7g")],
        ).properties(width=330, height=240, title=function_choice.value).mark_line()
        _difference_chart = alt.Chart(alt.Data(values=_differences)).encode(
            x=alt.X("x:Q", title="x"),
            y=alt.Y("difference:Q", title="difference", axis=alt.Axis(format=".0e")),
            tooltip=[alt.Tooltip("x:Q", format=".3f"), alt.Tooltip("difference:Q", format=".2e")],
        ).properties(width=330, height=240, title="jaxort − JAX").mark_circle(size=40, color=single_color)
        _output = mo.hstack([_curve_chart, _difference_chart], justify="start", wrap=True)
    _output


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Do the same keys give the same random numbers?

    jaxort implements JAX's threefry generator, so a seed should reproduce JAX's draws. The integer samplers and
    `uniform` are expected to be identical; the others go through `log`, `erfinv`, ... and differ by rounding. A new
    seed or count runs jaxort in Pyodide again, which takes a few seconds.
    """)


@app.cell
def _():
    seed_choice = mo.ui.number(start=0, stop=2**31 - 1, step=1, value=0, label="Seed")
    draws_choice = mo.ui.dropdown({"1,000": 1_000, "10,000": 10_000, "100,000": 100_000}, value="10,000",
                                  label="Draws per sampler")
    mo.hstack([seed_choice, draws_choice], justify="start", gap=2)
    return draws_choice, seed_choice


@app.cell
def _(draws_choice, seed_choice):
    _jobs = [{"kind": "sampler", "name": name, "seed": int(seed_choice.value), "count": draws_choice.value}
             for name in compare_cases.SAMPLERS]
    with mo.status.spinner("Drawing in Pyodide on jax-js..."):
        _results = run_on_jax_js(_jobs)["results"]
    show_table([{"sampler": job["name"], **compared_row(result, compare_cases.run_job(jax, job), "array")}
                for job, result in zip(_jobs, _results, strict=True)], wrapped_columns=["identical"])


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. How fast is it?

    *Per call* is the median time of a call that is already compiled. *First call* adds tracing and compilation: XLA for
    JAX, building the ONNX model and compiling it with jax-js for jaxort. jaxort is timed inside Pyodide under Node.js,
    on single-threaded WebAssembly (Node.js has no WebGPU), JAX on this machine's CPU with its default threads, and its
    calls are waited for with `block_until_ready`.

    The numbers are for this machine and move a little between runs. A browser runs jax-js much as Node.js does, and
    on WebGPU for large arrays where it has one (see the browser guide).
    """)


@app.cell
def _():
    measure_again = mo.ui.button(label="Measure again")
    measure_again
    return (measure_again,)


@app.cell
def _(measure_again):
    measure_again  # re-run this cell when the button is pressed

    def _measure() -> list[dict[str, Any]]:
        sizes = [(name, size) for name, (_, workload_sizes, _) in compare_cases.WORKLOADS.items()
                 for size in workload_sizes]
        # The first job starts jax-js before the clock runs for the others, as the first JAX call does here.
        jobs = [{"kind": "timing", "name": "elementwise math", "size": 10}]
        jobs += [{"kind": "timing", "name": name, "size": size} for name, size in sizes]
        ours = run_on_jax_js(jobs)["results"][1:]
        compare_cases.time_workload(jax, "elementwise math", 10)
        theirs = [compare_cases.run_job(jax, job) for job in jobs[1:]]
        return [{"workload": name, "size": size, "size label": compare_cases.WORKLOADS[name][0], "library": library,
                 **result}
                for library, results in (("JAX", theirs), ("jaxort", ours))
                for (name, size), result in zip(sizes, results, strict=True)]

    with mo.status.spinner("Timing both libraries..."):
        timings = _measure()
    return (timings,)


@app.cell
def _(library_colors, timings):
    def _panel(name: str) -> Any:
        size_label, sizes, _ = compare_cases.WORKLOADS[name]
        rows = [row for row in timings if row["workload"] == name and "error" not in row]
        return alt.Chart(alt.Data(values=rows)).encode(
            x=alt.X("size:Q", title=size_label, scale=alt.Scale(type="log"),
                    axis=alt.Axis(values=list(sizes), format="~s", grid=False)),
            y=alt.Y("per call:Q", title="ms per call", scale=alt.Scale(type="log"),
                    axis=alt.Axis(format="~g", tickCount=4)),
            color=alt.Color("library:N", scale=library_colors, legend=alt.Legend(title=None, orient="top")),
            tooltip=["library:N", alt.Tooltip("size:Q", title=size_label, format=","),
                     alt.Tooltip("per call:Q", title="ms per call", format=".3g"),
                     alt.Tooltip("first call:Q", title="ms first call", format=".3g")],
        ).properties(width=200, height=150, title=name).mark_line(
            strokeWidth=2, point=alt.OverlayMarkDef(size=64, filled=True),
        )

    mo.vstack([
        mo.md("### Time per call (both axes logarithmic, lower is faster)"),
        alt.concat(*(_panel(name) for name in compare_cases.WORKLOADS), columns=3).resolve_scale(
            x="independent", y="independent"),
    ])


@app.cell
def _(timings):
    def _milliseconds(row: dict[str, Any], key: str) -> str:
        return row["error"] if "error" in row else f"{row[key]:.3g}"

    def _rows() -> Iterator[dict[str, Any]]:
        by_library = {(row["workload"], row["size"], row["library"]): row for row in timings}
        for (workload, size, library), theirs in by_library.items():
            if library == "JAX":
                ours = by_library[workload, size, "jaxort"]
                ratio = "" if "error" in ours or "error" in theirs else ours["per call"] / theirs["per call"]
                yield {
                    "workload": workload,
                    "size": f"{size:,} {theirs['size label']}",
                    "JAX (ms)": _milliseconds(theirs, "per call"),
                    "jaxort (ms)": _milliseconds(ours, "per call"),
                    "jaxort / JAX": ratio if ratio == "" else f"{ratio:.0f}×" if ratio >= 10 else f"{ratio:.1f}×",
                    "JAX first (ms)": _milliseconds(theirs, "first call"),
                    "jaxort first (ms)": _milliseconds(ours, "first call"),
                }

    show_table(list(_rows()))


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Where the two differ

    jaxort is a subset of JAX. These snippets behave differently on purpose or because something is missing; the
    results are computed live. `docs/user_guide/differences_from_jax.md` has the full list.
    """)


@app.cell
def _(snippet_jobs, snippet_results):
    def _outcome(result: dict[str, Any]) -> str:
        return result.get("text", result.get("error", ""))

    show_table([{"code, with x = [-1, 2, -3, 4]": job["name"], "JAX": _outcome(compare_cases.run_job(jax, job)),
                 "jaxort": _outcome(result)} for job, result in zip(snippet_jobs, snippet_results, strict=True)],
               wrapped_columns=["JAX", "jaxort"])


if __name__ == "__main__":
    app.run()
