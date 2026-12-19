# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "altair>=5.4",
#     "jax",
#     "jaxort",
#     "marimo",
#     "numpy",
#     "onnxruntime",
# ]
#
# [tool.uv.sources]
# jaxort = { path = "..", editable = true }
# ///
"""marimo notebook that runs the same code on jaxort and on real JAX and compares results and speed.

From the project root:
    uvx marimo edit --sandbox demo_scripts/compare_jax.py    # edit and run in the browser
    uvx marimo run --sandbox demo_scripts/compare_jax.py     # read-only app
    uv run demo_scripts/compare_jax.py                       # plain script, prints the tables
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="jaxort vs JAX")

with app.setup:
    import platform
    import statistics
    import time
    from collections.abc import Callable, Iterator
    from dataclasses import dataclass
    from types import ModuleType
    from typing import Any

    import altair as alt
    import jax
    import jax.scipy.stats  # noqa: F401  (`import jax` alone does not load it)
    import marimo as mo
    import numpy as np
    import onnxruntime

    import jaxort


@app.cell(hide_code=True)
def _():
    mo.md(f"""
    # jaxort vs JAX

    Every function below is written once and takes the library as an argument, so `jax` and `jaxort` run the
    same source. JAX compiles it with XLA; jaxort records it as an ONNX graph and runs that on onnxruntime.

    1. [Do the results agree?](#1-do-the-results-agree)
    2. [One function up close](#2-one-function-up-close)
    3. [Do the same keys give the same random numbers?](#3-do-the-same-keys-give-the-same-random-numbers)
    4. [How fast is it?](#4-how-fast-is-it)
    5. [Where the two differ](#5-where-the-two-differ)

    jaxort {jaxort.__version__} on onnxruntime {onnxruntime.__version__}, JAX {jax.__version__} on
    {jax.default_backend()}, Python {platform.python_version()}, {platform.system()} {platform.machine()}
    """)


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
def compare_results(actual_tree: Any, expected_tree: Any) -> dict[str, Any]:
    """Largest differences between a jaxort result and a JAX result (both pytrees)."""
    actual_leaves = [np.atleast_1d(np.asarray(leaf)) for leaf in jax.tree.leaves(actual_tree)]
    expected_leaves = [np.atleast_1d(np.asarray(leaf)) for leaf in jax.tree.leaves(expected_tree)]
    pairs = list(zip(actual_leaves, expected_leaves, strict=True))
    for actual, expected in pairs:
        if (actual.shape, actual.dtype) != (expected.shape, expected.dtype):
            raise ValueError(f"jaxort gave {actual.dtype}{actual.shape}, JAX {expected.dtype}{expected.shape}")
    # float64 so that uint32 differences do not wrap around
    largest = max(float(np.max(np.abs(a.astype(np.float64) - e.astype(np.float64)))) for a, e in pairs)
    scale = max(float(np.max(np.abs(e.astype(np.float64)))) for _, e in pairs)
    same = sum(int(np.sum(ulp_distance(a, e) == 0 if a.dtype == np.float32 else a == e)) for a, e in pairs)
    return {
        "identical": f"{100 * same / sum(a.size for a, _ in pairs):.1f}%",
        "max difference": f"{largest:.1e}" if largest else "0",
        "relative to largest value": f"{largest / scale:.1e}" if largest and scale else "0",
    }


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


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Do the results agree?

    Each case runs under `jit` in both libraries, then `grad` of its sum with respect to the first argument.
    *Identical* is the share of output numbers with exactly the same value. Small differences are expected: the two
    runtimes use different kernels for `exp`, `tanh`, ..., and XLA sometimes fuses `a * b + c` into one operation.
    """)


@app.class_definition
@dataclass(frozen=True)
class Case:
    """A computation to compare. `build(library)` returns the function, with `library` being jax or jaxort."""

    name: str
    build: Callable[[Any], Callable[..., Any]]
    args: tuple[np.ndarray, ...]
    differentiable: bool = True


@app.cell
def _():
    def elementwise(library: Any) -> Callable[..., Any]:
        jnp = library.numpy
        return lambda x: jnp.tanh(x) * jnp.exp(-(x**2) / 8) + jnp.log1p(jnp.abs(x))

    def mlp(library: Any) -> Callable[..., Any]:
        jnp = library.numpy
        return lambda weights, inputs: library.nn.log_softmax(jnp.tanh(inputs @ weights) @ weights.T, axis=-1)

    def gaussian_log_density(library: Any) -> Callable[..., Any]:
        logpdf = library.scipy.stats.multivariate_normal.logpdf
        return lambda mean, points, cov: logpdf(points, mean, cov)

    def linear_solve(library: Any) -> Callable[..., Any]:
        return lambda matrix, rhs: library.numpy.linalg.solve(matrix, rhs)

    # One ONNX Loop that calls grad in every iteration.
    def leapfrog(library: Any) -> Callable[..., Any]:
        jnp = library.numpy

        def simulate(position: Any, momentum: Any) -> Any:
            force = library.grad(lambda q: -jnp.sum(q**2 / 2 + jnp.cos(q)))

            def step(_index: Any, state: Any) -> Any:
                q, p = state
                p = p + 0.05 * force(q)
                q = q + 0.1 * p
                return q, p + 0.05 * force(q)

            return library.lax.fori_loop(0, 50, step, (position, momentum))[0]

        return simulate

    def logistic_loss(library: Any) -> Callable[..., Any]:
        jnp = library.numpy
        return lambda weights, inputs, labels: jnp.mean(library.nn.softplus(-labels * (inputs @ weights)))

    # Gradient descent inside lax.scan; returns the trained weights.
    def training(library: Any) -> Callable[..., Any]:
        loss = logistic_loss(library)

        def train(weights: Any, inputs: Any, labels: Any) -> Any:
            def step(current: Any, _: Any) -> Any:
                value, gradient = library.value_and_grad(loss)(current, inputs, labels)
                return current - 0.5 * gradient, value

            return library.lax.scan(step, weights, None, length=200)[0]

        return train

    def hessian(library: Any) -> Callable[..., Any]:
        return library.hessian(logistic_loss(library))

    # Newton's method for the square root, stopping when the step is small.
    def newton_sqrt(library: Any) -> Callable[..., Any]:
        jnp = library.numpy

        def root(a: Any) -> Any:
            def unfinished(state: Any) -> Any:
                previous, current = state
                return jnp.abs(previous - current) > 1e-5 * current

            return library.lax.while_loop(unfinished, lambda state: (state[1], (state[1] + a / state[1]) / 2),
                                          (a, (a + 1) / 2))[1]

        return library.vmap(root)

    _generator = np.random.default_rng(0)

    def _normal(*shape: int) -> np.ndarray:
        return _generator.normal(size=shape).astype(np.float32)

    _square = _normal(8, 8)
    _inputs = _normal(200, 5)
    _labels = np.sign(_inputs @ _normal(5) + _normal(200)).astype(np.float32)

    cases = [
        Case("elementwise math", elementwise, (np.linspace(-6, 6, 1001, dtype=np.float32),)),
        Case("two-layer network", mlp, (_normal(16, 32), _normal(64, 16))),
        Case("multivariate normal log density", gaussian_log_density,
             (_normal(8), _normal(100, 8), _square @ _square.T + 8 * np.eye(8, dtype=np.float32))),
        Case("linalg.solve", linear_solve, (_square + 8 * np.eye(8, dtype=np.float32), _normal(8))),
        Case("50 leapfrog steps (fori_loop)", leapfrog, (_normal(10), _normal(10))),
        Case("200 training steps (scan)", training, (np.zeros(5, np.float32), _inputs, _labels)),
        Case("hessian of a logistic loss", hessian, (_normal(5), _inputs, _labels), differentiable=False),
        Case("Newton's method (while_loop, vmap)", newton_sqrt,
             (np.geomspace(0.01, 1e4, 200, dtype=np.float32),), differentiable=False),
    ]
    return (cases,)


@app.cell
def _(cases):
    def _run(library: Any, case: Case, gradient: bool) -> Any:
        function = case.build(library)
        if gradient:
            function = library.grad(lambda *args, value=function: library.numpy.sum(value(*args)))
        return library.jit(function)(*case.args)

    def _rows() -> Iterator[dict[str, Any]]:
        for case in cases:
            for gradient in (False, True) if case.differentiable else (False,):
                result = compare_results(_run(jaxort, case, gradient), _run(jax, case, gradient))
                yield {"case": case.name, "output": "gradient" if gradient else "value", **result}

    show_table(list(_rows()))


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. One function up close

    Pick a function and a range. The left chart draws both libraries on top of each other; the right one shows what is
    left when JAX's result is subtracted from jaxort's.
    """)


@app.cell
def _():
    # Add your own here: each entry takes the library and the (traced) input.
    scalar_functions = {
        "tanh(x)": lambda library, x: library.numpy.tanh(x),
        "sin(x) · exp(-x² / 10)": lambda library, x: library.numpy.sin(x) * library.numpy.exp(-(x**2) / 10),
        "softplus(x)": lambda library, x: library.nn.softplus(x),
        "erf(x)": lambda library, x: library.scipy.special.erf(x),
        "gammaln(|x| + 0.1)": lambda library, x: library.scipy.special.gammaln(library.numpy.abs(x) + 0.1),
        "normal log density": lambda library, x: library.scipy.stats.norm.logpdf(x),
        "x³ / (1 + x²)": lambda library, x: x**3 / (1 + x**2),
    }
    function_choice = mo.ui.dropdown(list(scalar_functions), value="sin(x) · exp(-x² / 10)", label="Function")
    order_choice = mo.ui.radio(["value", "gradient", "second derivative"], value="value", inline=True, label="Show")
    range_choice = mo.ui.range_slider(-20, 20, step=1, value=[-8, 8], show_value=True, label="Range of x")
    mo.hstack([function_choice, order_choice, range_choice], justify="start", gap=2, wrap=True)
    return function_choice, order_choice, range_choice, scalar_functions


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
    library_colors,
    order_choice,
    range_choice,
    scalar_functions,
    single_color,
):
    def _evaluate(library: Any, x: np.ndarray) -> np.ndarray:
        def function(value: Any) -> Any:
            return scalar_functions[function_choice.value](library, value)

        for _ in range(["value", "gradient", "second derivative"].index(order_choice.value)):
            function = library.grad(function)
        return np.asarray(library.jit(library.vmap(function))(x))

    _low, _high = range_choice.value
    _x = np.linspace(_low, _high, 401, dtype=np.float32)
    _results = {"JAX": _evaluate(jax, _x), "jaxort": _evaluate(jaxort, _x)}
    _curves = [{"x": float(x), "result": float(y), "library": name}
               for name, values in _results.items() for x, y in zip(_x, values, strict=True)]
    _differences = [{"x": float(x), "difference": float(ours) - float(theirs)}
                    for x, ours, theirs in zip(_x, _results["jaxort"], _results["JAX"], strict=True)]

    # JAX is a wide pale band with jaxort as a thin line inside it, so both stay visible where they coincide.
    _curve_chart = alt.Chart(alt.Data(values=_curves)).encode(
        x=alt.X("x:Q", title="x"),
        y=alt.Y("result:Q", title=order_choice.value),
        color=alt.Color("library:N", scale=library_colors, legend=alt.Legend(title=None, orient="top")),
        strokeWidth=alt.StrokeWidth("library:N", legend=None, scale=alt.Scale(domain=["JAX", "jaxort"], range=[8, 2])),
        opacity=alt.Opacity("library:N", legend=None, scale=alt.Scale(domain=["JAX", "jaxort"], range=[0.4, 1])),
        tooltip=["library:N", alt.Tooltip("x:Q", format=".3f"), alt.Tooltip("result:Q", format=".7g")],
    ).properties(width=330, height=240, title=function_choice.value).mark_line()
    _difference_chart = alt.Chart(alt.Data(values=_differences)).encode(
        x=alt.X("x:Q", title="x"),
        y=alt.Y("difference:Q", title="difference", axis=alt.Axis(format=".0e")),
        tooltip=[alt.Tooltip("x:Q", format=".3f"), alt.Tooltip("difference:Q", format=".2e")],
    ).properties(width=330, height=240, title="jaxort − JAX").mark_circle(size=40, color=single_color)

    mo.hstack([_curve_chart, _difference_chart], justify="start", wrap=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Do the same keys give the same random numbers?

    jaxort implements JAX's threefry generator, so a seed should reproduce JAX's draws. The integer samplers and
    `uniform` are expected to be identical; the others go through `log`, `erfinv`, ... and differ by rounding.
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
    _count = draws_choice.value
    _samplers: dict[str, Callable[[Any, Any], Any]] = {
        "bits": lambda random, key: random.bits(key, (_count,)),
        "randint(0, 1000)": lambda random, key: random.randint(key, (_count,), 0, 1000),
        "permutation": lambda random, key: random.permutation(key, _count),
        "bernoulli(0.3)": lambda random, key: random.bernoulli(key, 0.3, (_count,)),
        "uniform": lambda random, key: random.uniform(key, (_count,)),
        "normal": lambda random, key: random.normal(key, (_count,)),
        "exponential": lambda random, key: random.exponential(key, (_count,)),
        "gumbel": lambda random, key: random.gumbel(key, (_count,)),
        "gamma(2.5)": lambda random, key: random.gamma(key, 2.5, (_count,)),
        "beta(2, 5)": lambda random, key: random.beta(key, 2.0, 5.0, (_count,)),
        "poisson(4)": lambda random, key: random.poisson(key, 4.0, (_count,)),
    }

    def _draw(library: Any, sampler: Callable[[Any, Any], Any]) -> Any:
        return library.jit(lambda key: sampler(library.random, key))(library.random.PRNGKey(seed_choice.value))

    show_table([{"sampler": name, **compare_results(_draw(jaxort, sampler), _draw(jax, sampler))}
                for name, sampler in _samplers.items()])


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. How fast is it?

    *Per call* is the median time of a call that is already compiled. *First call* adds tracing and compilation: XLA for
    JAX, building the ONNX model and its session for jaxort. Caches are cleared before each first call. Both run on the
    CPU with their default thread settings, and JAX's calls are waited for with `block_until_ready`.

    The numbers are for this machine and move a little between runs. In the browser jaxort runs on single-threaded
    WebAssembly instead, so do not read these as browser timings.
    """)


@app.class_definition
@dataclass(frozen=True)
class Workload:
    """A computation to time at several sizes. `build(library, size)` returns the function and its NumPy arguments."""

    name: str
    size_label: str
    sizes: tuple[int, ...]
    build: Callable[[Any, int], tuple[Callable[..., Any], tuple[np.ndarray, ...]]]


@app.cell
def _():
    def _vector(size: int) -> np.ndarray:
        return np.random.default_rng(0).normal(size=size).astype(np.float32)

    def _elementwise(library: Any, size: int) -> Any:
        jnp = library.numpy
        return lambda x: jnp.tanh(x) * jnp.exp(-(x**2)) + jnp.sin(x), (_vector(size),)

    def _gradient(library: Any, size: int) -> Any:
        function, args = _elementwise(library, size)
        return library.grad(lambda x: library.numpy.sum(function(x))), args

    def _matmul(library: Any, size: int) -> Any:
        matrix = _vector(size * size).reshape(size, size)
        return lambda a, b: a @ b, (matrix, matrix.T)

    def _cholesky(library: Any, size: int) -> Any:
        matrix = _vector(size * size).reshape(size, size)
        return library.numpy.linalg.cholesky, (matrix @ matrix.T / size + np.eye(size, dtype=np.float32),)

    def _normal_draws(library: Any, size: int) -> Any:
        return lambda key: library.random.normal(key, (size,)), (np.array([0, 1], np.uint32),)

    def _recurrence(library: Any, size: int) -> Any:
        def scan(noise: Any) -> Any:
            def step(state: Any, value: Any) -> Any:
                state = 0.9 * state + library.numpy.tanh(value)
                return state, state

            return library.lax.scan(step, noise[0], noise)[1]

        return scan, (_vector(size),)

    workloads = [
        Workload("elementwise math", "elements", (100, 10_000, 1_000_000), _elementwise),
        Workload("its gradient", "elements", (100, 10_000, 1_000_000), _gradient),
        Workload("random.normal", "draws", (100, 10_000, 1_000_000), _normal_draws),
        Workload("matrix product", "rows", (10, 100, 1_000), _matmul),
        Workload("cholesky", "rows", (10, 50, 200), _cholesky),
        Workload("scan", "steps", (10, 100, 1_000), _recurrence),
    ]
    return (workloads,)


@app.function
def time_workload(library: ModuleType, workload: Workload, size: int) -> dict[str, float]:
    """Milliseconds of the first call and of a typical later call."""
    def wait(result: Any) -> None:
        # JAX returns before the work is done; jaxort's calls are synchronous.
        if library is jax:
            jax.block_until_ready(result)

    # Otherwise an earlier run of the same model would make the "first" call cheap.
    if library is jax:
        jax.clear_caches()
    else:
        jaxort.set_backend(type(jaxort.get_backend())())

    function, numpy_args = workload.build(library, size)
    args = tuple(library.numpy.asarray(arg) for arg in numpy_args)
    wait(args)
    compiled = library.jit(function)

    def timed_call() -> float:
        start = time.perf_counter()
        wait(compiled(*args))
        return 1e3 * (time.perf_counter() - start)

    first = timed_call()
    timed_call()  # warm up
    # At least 5 calls, then as many as fit in 0.1 s.
    samples: list[float] = []
    while len(samples) < 5 or (sum(samples) < 100 and len(samples) < 1000):
        samples.append(timed_call())
    return {"first call": first, "per call": statistics.median(samples)}


@app.cell
def _():
    measure_again = mo.ui.button(label="Measure again")
    measure_again
    return (measure_again,)


@app.cell
def _(measure_again, workloads):
    measure_again  # re-run this cell when the button is pressed

    def _measure() -> list[dict[str, Any]]:
        libraries = {"JAX": jax, "jaxort": jaxort}
        for library in libraries.values():  # start both runtimes before the clock runs
            time_workload(library, workloads[0], 10)
        # One library after the other, so that onnxruntime's idle threads do not slow JAX down.
        return [{"workload": workload.name, "size": size, "size label": workload.size_label, "library": name,
                 **time_workload(library, workload, size)}
                for name, library in libraries.items() for workload in workloads for size in workload.sizes]

    with mo.status.spinner("Timing both libraries..."):
        timings = _measure()
    return (timings,)


@app.cell
def _(library_colors, timings, workloads):
    def _panel(workload: Workload) -> Any:
        rows = [row for row in timings if row["workload"] == workload.name]
        return alt.Chart(alt.Data(values=rows)).encode(
            x=alt.X("size:Q", title=workload.size_label, scale=alt.Scale(type="log"),
                    axis=alt.Axis(values=list(workload.sizes), format="~s", grid=False)),
            y=alt.Y("per call:Q", title="ms per call", scale=alt.Scale(type="log"), axis=alt.Axis(format="~g", tickCount=4)),
            color=alt.Color("library:N", scale=library_colors, legend=alt.Legend(title=None, orient="top")),
            tooltip=["library:N", alt.Tooltip("size:Q", title=workload.size_label, format=","),
                     alt.Tooltip("per call:Q", title="ms per call", format=".3g"),
                     alt.Tooltip("first call:Q", title="ms first call", format=".3g")],
        ).properties(width=200, height=150, title=workload.name).mark_line(
            strokeWidth=2, point=alt.OverlayMarkDef(size=64, filled=True),
        )

    mo.vstack([
        mo.md("### Time per call (both axes logarithmic, lower is faster)"),
        alt.concat(*(_panel(workload) for workload in workloads), columns=3).resolve_scale(x="independent", y="independent"),
    ])


@app.cell
def _(timings):
    def _rows() -> Iterator[dict[str, Any]]:
        by_library = {(row["workload"], row["size"], row["library"]): row for row in timings}
        for (workload, size, library), theirs in by_library.items():
            if library == "JAX":
                ours = by_library[workload, size, "jaxort"]
                ratio = ours["per call"] / theirs["per call"]
                yield {
                    "workload": workload,
                    "size": f"{size:,} {theirs['size label']}",
                    "JAX (ms)": f"{theirs['per call']:.3g}",
                    "jaxort (ms)": f"{ours['per call']:.3g}",
                    "jaxort / JAX": f"{ratio:.0f}×" if ratio >= 10 else f"{ratio:.1f}×",
                    "JAX first (ms)": f"{theirs['first call']:.3g}",
                    "jaxort first (ms)": f"{ours['first call']:.3g}",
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
def _():
    _x = np.array([-1, 2, -3, 4], np.float32)

    def _assign(library: Any) -> Any:
        result = library.jit(lambda x: x + 1)(_x)
        result[0] = 100
        return result

    _snippets: dict[str, Callable[[Any], Any]] = {
        "jit(lambda x: x[x > 0])(x)": lambda library: library.jit(lambda x: x[x > 0])(_x),
        "jit(lambda x, i: x[i])(x, 10)": lambda library: library.jit(lambda x, i: x[i])(_x, np.int32(10)),
        "y = jit(f)(x); y[0] = 100": _assign,
        "jit(lambda x: x * 2)(1e-40)": lambda library: library.jit(lambda x: x * 2)(np.float32(1e-40)),
        "jit(jnp.sort)(x)": lambda library: library.jit(lambda x: library.numpy.sort(x))(_x),
        "jax.vjp(jnp.sin, x)[0]": lambda library: library.vjp(library.numpy.sin, _x)[0],
    }

    def _outcome(snippet: Callable[[Any], Any], library: Any) -> str:
        try:
            return np.array2string(np.asarray(snippet(library)), precision=4)
        except Exception as error:  # noqa: BLE001  (the error is the result being shown)
            return f"{type(error).__name__}: {str(error).strip().splitlines()[0][:90]}"

    show_table([{"code, with x = [-1, 2, -3, 4]": code, "JAX": _outcome(snippet, jax),
                 "jaxort": _outcome(snippet, jaxort)} for code, snippet in _snippets.items()],
               wrapped_columns=["JAX", "jaxort"])


if __name__ == "__main__":
    app.run()
