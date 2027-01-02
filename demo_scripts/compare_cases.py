"""The computations that compare_jax.py compares, written once for both libraries.

Every function takes `library`, which is `jax` (real JAX, in CPython) or `jaxort` (in Pyodide, on jax-js), so both
run the same source. A computation is named by a job, a dict such as {"kind": "case", "name": ..., "gradient": True};
`run_job(library, job)` runs it and returns its result as JSON, with arrays encoded bit for bit. compare_jax.py runs
the jobs with JAX itself, and in Pyodide with jaxort, where this module is imported by a script next to it.
"""
from __future__ import annotations

import base64
import collections
import statistics
import time
from collections.abc import Callable
from typing import Any

import numpy as np


def encode(value: Any) -> dict[str, Any]:
    """An array as JSON, with its exact bytes."""
    array = np.ascontiguousarray(np.asarray(value))
    return {"dtype": str(array.dtype), "shape": list(array.shape), "data": base64.b64encode(array.tobytes()).decode()}


def decode(encoded: dict[str, Any]) -> np.ndarray:
    data = base64.b64decode(encoded["data"])
    return np.frombuffer(data, np.dtype(encoded["dtype"])).reshape(encoded["shape"]).copy()


def error_text(error: BaseException) -> str:
    lines = str(error).strip().splitlines()
    return f"{type(error).__name__}: {lines[0][:100] if lines else ''}"


# 1. Cases compared under jit, and the gradient of their sum with respect to the first argument.

def _elementwise(library: Any) -> Callable[..., Any]:
    jnp = library.numpy
    return lambda x: jnp.tanh(x) * jnp.exp(-(x**2) / 8) + jnp.log1p(jnp.abs(x))


def _mlp(library: Any) -> Callable[..., Any]:
    jnp = library.numpy
    return lambda weights, inputs: library.nn.log_softmax(jnp.tanh(inputs @ weights) @ weights.T, axis=-1)


def _gaussian_log_density(library: Any) -> Callable[..., Any]:
    logpdf = library.scipy.stats.multivariate_normal.logpdf
    return lambda mean, points, cov: logpdf(points, mean, cov)


def _linear_solve(library: Any) -> Callable[..., Any]:
    return lambda matrix, rhs: library.numpy.linalg.solve(matrix, rhs)


# One loop that calls grad in every iteration. jax-js copied the expressions that p and q share, so that compiling
# this loop unrolled ran out of memory at 8 steps, until jaxort stored values to prevent it (2027-01-01); section 4
# times it at more steps.
def _leapfrog(library: Any, steps: int = 5) -> Callable[..., Any]:
    jnp = library.numpy

    def simulate(position: Any, momentum: Any) -> Any:
        force = library.grad(lambda q: -jnp.sum(q**2 / 2 + jnp.cos(q)))

        def step(_index: Any, state: Any) -> Any:
            q, p = state
            p = p + 0.05 * force(q)
            q = q + 0.1 * p
            return q, p + 0.05 * force(q)

        return library.lax.fori_loop(0, steps, step, (position, momentum))[0]

    return simulate


def _logistic_loss(library: Any) -> Callable[..., Any]:
    jnp = library.numpy
    return lambda weights, inputs, labels: jnp.mean(library.nn.softplus(-labels * (inputs @ weights)))


# Gradient descent inside lax.scan; returns the trained weights. 20 steps: the gradient of 50 is more than jax-js may
# unroll.
def _training(library: Any) -> Callable[..., Any]:
    loss = _logistic_loss(library)

    def train(weights: Any, inputs: Any, labels: Any) -> Any:
        def step(current: Any, _: Any) -> Any:
            value, gradient = library.value_and_grad(loss)(current, inputs, labels)
            return current - 0.5 * gradient, value

        return library.lax.scan(step, weights, None, length=20)[0]

    return train


def _hessian(library: Any) -> Callable[..., Any]:
    return library.hessian(_logistic_loss(library))


# Newton's method for the square root, stopping when the step is small.
def _newton_sqrt(library: Any) -> Callable[..., Any]:
    jnp = library.numpy

    def root(a: Any) -> Any:
        def unfinished(state: Any) -> Any:
            previous, current = state
            return jnp.abs(previous - current) > 1e-5 * current

        return library.lax.while_loop(unfinished, lambda state: (state[1], (state[1] + a / state[1]) / 2),
                                      (a, (a + 1) / 2))[1]

    return library.vmap(root)


# name -> (builder, whether the gradient is compared too)
CASES: dict[str, tuple[Callable[[Any], Callable[..., Any]], bool]] = {
    "elementwise math": (_elementwise, True),
    "two-layer network": (_mlp, True),
    "multivariate normal log density": (_gaussian_log_density, True),
    "linalg.solve": (_linear_solve, True),
    "5 leapfrog steps (fori_loop)": (_leapfrog, True),
    "20 training steps (scan)": (_training, True),
    "hessian of a logistic loss": (_hessian, False),
    "Newton's method (while_loop, vmap)": (_newton_sqrt, False),
}


def case_arguments() -> dict[str, list[np.ndarray]]:
    """The arguments of each case, made in CPython and sent to Pyodide with the jobs."""
    generator = np.random.default_rng(0)

    def normal(*shape: int) -> np.ndarray:
        return generator.normal(size=shape).astype(np.float32)

    square = normal(8, 8)
    inputs = normal(200, 5)
    labels = np.sign(inputs @ normal(5) + normal(200)).astype(np.float32)
    identity = np.eye(8, dtype=np.float32)
    return {
        "elementwise math": [np.linspace(-6, 6, 1001, dtype=np.float32)],
        "two-layer network": [normal(16, 32), normal(64, 16)],
        "multivariate normal log density": [normal(8), normal(100, 8), square @ square.T + 8 * identity],
        "linalg.solve": [square + 8 * identity, normal(8)],
        "5 leapfrog steps (fori_loop)": [normal(10), normal(10)],
        "20 training steps (scan)": [np.zeros(5, np.float32), inputs, labels],
        "hessian of a logistic loss": [normal(5), inputs, labels],
        "Newton's method (while_loop, vmap)": [np.geomspace(0.01, 1e4, 200, dtype=np.float32)],
    }


def run_case(library: Any, name: str, args: list[np.ndarray], gradient: bool) -> list[np.ndarray]:
    function = CASES[name][0](library)
    if gradient:
        function = library.grad(lambda *values, inner=function: library.numpy.sum(inner(*values)))
    return [np.asarray(leaf) for leaf in library.tree.leaves(library.jit(function)(*args))]


# 2. Scalar functions drawn over a range; each takes the library and the (traced) input.

SCALAR_FUNCTIONS: dict[str, Callable[[Any, Any], Any]] = {
    "tanh(x)": lambda library, x: library.numpy.tanh(x),
    "sin(x) · exp(-x² / 10)": lambda library, x: library.numpy.sin(x) * library.numpy.exp(-(x**2) / 10),
    "softplus(x)": lambda library, x: library.nn.softplus(x),
    "erf(x)": lambda library, x: library.scipy.special.erf(x),
    "gammaln(|x| + 0.1)": lambda library, x: library.scipy.special.gammaln(library.numpy.abs(x) + 0.1),
    "normal log density": lambda library, x: library.scipy.stats.norm.logpdf(x),
    "x³ / (1 + x²)": lambda library, x: x**3 / (1 + x**2),
}
ORDERS = ["value", "gradient", "second derivative"]


def run_scalar(library: Any, name: str, order: str, x: np.ndarray) -> np.ndarray:
    def function(value: Any) -> Any:
        return SCALAR_FUNCTIONS[name](library, value)

    for _ in range(ORDERS.index(order)):
        function = library.grad(function)
    return np.asarray(library.jit(library.vmap(function))(x))


# 3. Samplers, drawn from the same key.

SAMPLERS: dict[str, Callable[[Any, Any, int], Any]] = {
    "bits": lambda random, key, count: random.bits(key, (count,)),
    "randint(0, 1000)": lambda random, key, count: random.randint(key, (count,), 0, 1000),
    "permutation": lambda random, key, count: random.permutation(key, count),
    "bernoulli(0.3)": lambda random, key, count: random.bernoulli(key, 0.3, (count,)),
    "uniform": lambda random, key, count: random.uniform(key, (count,)),
    "normal": lambda random, key, count: random.normal(key, (count,)),
    "exponential": lambda random, key, count: random.exponential(key, (count,)),
    "gumbel": lambda random, key, count: random.gumbel(key, (count,)),
    "gamma(2.5)": lambda random, key, count: random.gamma(key, 2.5, (count,)),
    "beta(2, 5)": lambda random, key, count: random.beta(key, 2.0, 5.0, (count,)),
    "poisson(4)": lambda random, key, count: random.poisson(key, 4.0, (count,)),
}


def run_sampler(library: Any, name: str, seed: int, count: int) -> np.ndarray:
    sampler = SAMPLERS[name]
    return np.asarray(library.jit(lambda key: sampler(library.random, key, count))(library.random.PRNGKey(seed)))


# 4. Workloads timed at several sizes; each builder returns the function and its NumPy arguments.

def _vector(size: int) -> np.ndarray:
    return np.random.default_rng(0).normal(size=size).astype(np.float32)


def _elementwise_workload(library: Any, size: int) -> tuple[Callable[..., Any], tuple[np.ndarray, ...]]:
    jnp = library.numpy
    return lambda x: jnp.tanh(x) * jnp.exp(-(x**2)) + jnp.sin(x), (_vector(size),)


def _gradient_workload(library: Any, size: int) -> tuple[Callable[..., Any], tuple[np.ndarray, ...]]:
    function, args = _elementwise_workload(library, size)
    return library.grad(lambda x: library.numpy.sum(function(x))), args


def _matmul_workload(library: Any, size: int) -> tuple[Callable[..., Any], tuple[np.ndarray, ...]]:
    matrix = _vector(size * size).reshape(size, size)
    return lambda a, b: a @ b, (matrix, matrix.T)


def _cholesky_workload(library: Any, size: int) -> tuple[Callable[..., Any], tuple[np.ndarray, ...]]:
    matrix = _vector(size * size).reshape(size, size)
    return library.numpy.linalg.cholesky, (matrix @ matrix.T / size + np.eye(size, dtype=np.float32),)


def _normal_workload(library: Any, size: int) -> tuple[Callable[..., Any], tuple[np.ndarray, ...]]:
    return lambda key: library.random.normal(key, (size,)), (np.array([0, 1], np.uint32),)


def _recurrence_workload(library: Any, size: int) -> tuple[Callable[..., Any], tuple[np.ndarray, ...]]:
    def scan(noise: Any) -> Any:
        def step(state: Any, value: Any) -> Any:
            state = 0.9 * state + library.numpy.tanh(value)
            return state, state

        return library.lax.scan(step, noise[0], noise)[1]

    return scan, (_vector(size),)


def _leapfrog_workload(library: Any, size: int) -> tuple[Callable[..., Any], tuple[np.ndarray, ...]]:
    return _leapfrog(library, size), (_vector(10), -_vector(10))


# name -> (label of the size, sizes, builder)
WORKLOADS: dict[str, tuple[str, tuple[int, ...], Callable[[Any, int], Any]]] = {
    "elementwise math": ("elements", (100, 10_000, 1_000_000), _elementwise_workload),
    "its gradient": ("elements", (100, 10_000, 1_000_000), _gradient_workload),
    "random.normal": ("draws", (100, 10_000, 1_000_000), _normal_workload),
    "matrix product": ("rows", (10, 100, 1_000), _matmul_workload),
    "cholesky": ("rows", (10, 50, 200), _cholesky_workload),
    "scan": ("steps", (10, 100, 1_000), _recurrence_workload),
    # 400 steps of 72 operations are more than jaxort unrolls.
    "leapfrog (fori_loop, grad)": ("steps", (10, 50, 200), _leapfrog_workload),
}


def time_workload(library: Any, name: str, size: int) -> dict[str, float]:
    """Milliseconds of the first call (tracing and compiling included) and of a typical later call."""
    wait = getattr(library, "block_until_ready", None) or (lambda result: result)  # jaxort's calls are synchronous
    if hasattr(library, "clear_caches"):  # otherwise an earlier run of the same model would make the first call cheap
        library.clear_caches()
    function, numpy_args = WORKLOADS[name][2](library, size)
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


# 5. Snippets that behave differently; each gives what it printed, or the error it raised.

SNIPPET_INPUT = np.array([-1, 2, -3, 4], np.float32)


def _assign(library: Any) -> Any:
    result = library.jit(lambda x: x + 1)(SNIPPET_INPUT)
    result[0] = 100
    return result


def _is_array_when_traced(library: Any) -> Any:
    seen: list[bool] = []
    library.jit(lambda x: (seen.append(isinstance(x, library.Array)), x)[1])(SNIPPET_INPUT)
    return seen[0]


def _seen_inside_jit(library: Any, function: Callable[[], Any]) -> Any:
    """What `function` gives while jit traces."""
    seen: list[Any] = []
    library.jit(lambda x: (seen.append(function()), x)[1])(SNIPPET_INPUT)
    return seen[0]


class _ListSubclass(list):
    pass


def _custom_jvp_value(library: Any) -> Any:
    double = library.custom_jvp(lambda x: x * 2)
    double.defjvp(lambda primals, tangents: (primals[0] * 5, tangents[0] * 3))  # a rule whose output is not f's
    return library.value_and_grad(double)(np.float32(1.0))[0]


def _custom_vjp_value(library: Any) -> Any:
    double = library.custom_vjp(lambda x: x * 2)
    double.defvjp(lambda x: (x * 5, None), lambda residuals, g: (g * 3,))  # a fwd whose output is not f's
    return library.jit(double)(np.float32(1.0))


SNIPPETS: dict[str, Callable[[Any], Any]] = {
    "jit(lambda x: x[x > 0])(x)": lambda library: library.jit(lambda x: x[x > 0])(SNIPPET_INPUT),
    "y = jit(f)(x); y[0] = 100": _assign,
    "jit(lambda x: x * 2)(1e-40)": lambda library: library.jit(lambda x: x * 2)(np.float32(1e-40)),
    "isinstance(x, jax.Array) inside jit": _is_array_when_traced,
    "jax.vjp(jnp.sin, x)[0]": lambda library: library.vjp(library.numpy.sin, SNIPPET_INPUT)[0],
    # Silent differences: no error, another result.
    # jaxort keeps no weak types for traced values: a Python int passed to jit is a strong int32.
    "jit(lambda i, u: i + u)(2, np.uint32(3)).dtype": lambda library: str(
        library.jit(lambda i, u: i + u)(2, np.uint32(3)).dtype),
    # jaxort computes what depends on no argument right away, as a constant.
    "isinstance(jnp.ones(3), jax.core.Tracer) inside jit": lambda library: _seen_inside_jit(
        library, lambda: isinstance(library.numpy.ones(3), library.core.Tracer)),
    "jnp.asarray(np.int8([1])).dtype": lambda library: str(library.numpy.asarray(np.array([1], np.int8)).dtype),
    # JAX registers OrderedDict (insertion order) and treats other subclasses of list and dict as leaves.
    "jax.tree.leaves(OrderedDict(b=1.0, a=2.0))": lambda library: library.tree.leaves(
        collections.OrderedDict([("b", 1.0), ("a", 2.0)])),
    "len(jax.tree.leaves(ListSubclass([1.0, 2.0])))": lambda library: len(
        library.tree.leaves(_ListSubclass([1.0, 2.0]))),
    "jax.random.key(0).dtype": lambda library: str(library.random.key(0).dtype),  # jaxort has no typed keys
    # A rule whose output is not the function's: JAX and jaxort take it at different times.
    "value_and_grad(f)(1.0)[0], f a custom_jvp of 2x whose rule gives 5x": _custom_jvp_value,
    "jit(f)(1.0), f a custom_vjp of 2x whose fwd gives 5x": _custom_vjp_value,
    # A traced lax.cond computes both branches, and the untaken one's infinite derivative becomes NaN.
    "grad(lambda v: lax.cond(v > 0, lambda w: w, lambda w: jnp.sqrt(-w), v))(1.0)": lambda library: library.grad(
        lambda v: library.lax.cond(v > 0, lambda w: w, lambda w: library.numpy.sqrt(-w), v))(np.float32(1.0)),
    # jax-js does not keep the sign of some zeros.
    "jit(lambda v: jnp.concatenate([v, v]))(np.float32([-0.0]))": lambda library: library.jit(
        lambda v: library.numpy.concatenate([v, v]))(np.array([-0.0], np.float32)),
    # Missing in jaxort: errors.
    "jnp.dot(x, x, precision='F32_F32_F32')": lambda library: library.numpy.dot(
        SNIPPET_INPUT, SNIPPET_INPUT, precision="F32_F32_F32"),
    "jnp.ones(2, jnp.bfloat16)": lambda library: library.numpy.ones(2, library.numpy.bfloat16),
    "jit(lambda a: jnp.dot(a, a))(np.ones((2, 2, 2))).shape": lambda library: library.jit(
        lambda a: library.numpy.dot(a, a))(np.ones((2, 2, 2), np.float32)).shape,
}


def run_snippet(library: Any, name: str) -> str:
    return np.array2string(np.asarray(SNIPPETS[name](library)), precision=4)


def run_job(library: Any, job: dict[str, Any]) -> dict[str, Any]:
    """Run one job with the library; the result is JSON, with {"error": ...} if it raised."""
    kind = job["kind"]
    try:
        if kind == "case":
            args = [decode(arg) for arg in job["args"]]
            return {"leaves": [encode(leaf) for leaf in run_case(library, job["name"], args, job["gradient"])]}
        if kind == "scalar":
            return {"array": encode(run_scalar(library, job["name"], job["order"], decode(job["x"])))}
        if kind == "sampler":
            return {"array": encode(run_sampler(library, job["name"], job["seed"], job["count"]))}
        if kind == "timing":
            return time_workload(library, job["name"], job["size"])
        if kind == "snippet":
            return {"text": run_snippet(library, job["name"])}
        raise ValueError(f"unknown job kind {kind!r}")
    except Exception as error:  # noqa: BLE001  (the error is the result being shown)
        return {"error": error_text(error)}
