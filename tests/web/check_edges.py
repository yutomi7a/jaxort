"""Edge values through the operators that memo models use: 0, -0, tiny and huge values, inf, -inf and nan.

Run in Pyodide and compared with tests/web/expected/ (on WebGPU too). Values are printed as text, so that nan, inf and -0 are compared too.
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy
from jaxort import _trace as jaxort_core  # its private helpers, for TopK
from jaxort import random as jaxort_random

sys.stderr.write(f"backend: {jax.get_backend().name}\n")

EDGES = numpy.array([0.0, -0.0, 1e-30, 1.0, -1.0, 2.5, -3.5, 80.0, 1e30, -1e30, 3e38, numpy.inf, -numpy.inf, numpy.nan], numpy.float32)
LEFT, RIGHT = (grid.ravel() for grid in numpy.meshgrid(EDGES, EDGES, indexing="ij"))
INTS = numpy.array([0, 1, -1, 7, -7, 2**31 - 1, -2**31], numpy.int32)
INT_LEFT, INT_RIGHT = (grid.ravel() for grid in numpy.meshgrid(INTS, INTS, indexing="ij"))
# Large enough for `device="auto"` to choose WebGPU, where there is one. The columns 0 and 5 add up to 0.
LARGE = (numpy.arange(200_000, dtype=numpy.float32) % 997).reshape(1000, 200) * (numpy.arange(200) % 5 != 0)


def normalize(values, axis):
    """What memo does with probabilities: 0 / 0 is nan, which nan_to_num turns into 0."""
    return jnp.nan_to_num(values / values.sum(axis=axis, keepdims=True))


def text(value):
    array = numpy.asarray(value)
    return [f"{item:.4g}" if array.dtype.kind == "f" else str(item) for item in array.ravel().tolist()]


unary = {"nan_to_num": jnp.nan_to_num, "isnan": jnp.isnan, "isinf": jnp.isinf, "isposinf": jnp.isposinf, "exp": jnp.exp,
         "log": jnp.log, "abs": jnp.abs, "sign": jnp.sign, "round": jnp.round, "floor": jnp.floor, "sqrt": jnp.sqrt,
         "arcsin": jnp.arcsin, "arccos": jnp.arccos, "arctan": jnp.arctan, "sinh": jnp.sinh,
         "cosh": jnp.cosh, "arcsinh": jnp.arcsinh, "arccosh": jnp.arccosh, "arctanh": jnp.arctanh, "sinc": jnp.sinc}
binary = {"divide": jnp.divide, "add": jnp.add, "multiply": jnp.multiply, "maximum": jnp.maximum, "minimum": jnp.minimum,
          "equal": jnp.equal, "less": jnp.less, "arctan2": jnp.arctan2, "mod": jnp.mod, "fmod": jnp.fmod,
          "floor_divide": jnp.floor_divide,
          "less_equal": jnp.less_equal, "greater": jnp.greater, "greater_equal": jnp.greater_equal, "where": lambda a, b: jnp.where(a > b, a, b)}
integer = {"floor_divide": jnp.floor_divide, "remainder": jnp.remainder, "fmod": jnp.fmod, "add": jnp.add, "multiply": jnp.multiply,
           "less": jnp.less, "left_shift": jnp.left_shift, "right_shift": jnp.right_shift}
LOGSUMEXP_ROWS = numpy.array([[1, 2, 3], [1000, 1000, 999], [-numpy.inf] * 3, [-numpy.inf, 0, 1], [numpy.inf, 0, 1],
                              [numpy.inf, -numpy.inf, 0], [numpy.nan, 0, 1], [numpy.inf, numpy.inf, 0], [-1e30] * 3,
                              [3e38, 3e38, 0]], numpy.float32)
REMAINDER_PAIRS = tuple((numpy.random.default_rng(seed).uniform(-1, 1, 2000)
                         * 2.0 ** numpy.random.default_rng(seed + 1).integers(-149, 128, 2000)).astype(numpy.float32)
                        for seed in (0, 2))


def exact_fmod(a, b):
    """Whether each fmod agrees with NumPy's bit for bit (nan where NumPy is nan)."""
    got, expected = numpy.asarray(jax.jit(jnp.fmod)(a, b)), numpy.fmod(a, b)
    return (got == expected) | (numpy.isnan(got) & numpy.isnan(expected))


TIES = numpy.array([[3.0, -1.0, 3.0, -0.0, 0.0, -1.0, 3.0, -numpy.inf, -1.0], [2.0] * 9], numpy.float32)
MODERATE = numpy.array([1e-7, 1e-4, 0.1, 0.5, 0.9, 0.999, 1.001, 1.5, 3.0, 20.0, 88.0, 3000.0, 1e20], numpy.float32)
MODERATE = numpy.concatenate([MODERATE, -MODERATE])
# Where e^-x overflows (x < -88.7), where sigma is subnormal (down to -103.3) or 0, and where 1 - sigma is 0 in float32.
SIGMOID_POINTS = numpy.concatenate([EDGES, MODERATE,
                                    numpy.array([-104, -100, -89, -50, -17, -15, 17, 40], numpy.float32)])
SINC_POINTS = numpy.concatenate([EDGES, MODERATE])
# Shifts by amounts outside [0, 32) too (the grid has -1, 2**31 - 1, ...); uint32 shifts are what threefry uses.
UINTS = INTS.view(numpy.uint32)
UINT_LEFT, UINT_RIGHT = INT_LEFT.view(numpy.uint32), INT_RIGHT.view(numpy.uint32)
results = {
    **{f"unary {name}": text(jax.jit(f)(EDGES)) for name, f in unary.items()},
    **{f"binary {name}": text(jax.jit(f)(LEFT, RIGHT)) for name, f in binary.items()},
    **{f"integer {name}": text(jax.jit(f)(INT_LEFT, INT_RIGHT)) for name, f in integer.items()},
    # jax-js's sin and cos, and so tan, are wrong from |x| = 1e10 on (see the browser guide), a GPU's from less.
    "tan": text(jax.jit(jnp.tan)(numpy.where(numpy.abs(EDGES) <= 80, EDGES, 1.0))),
    # Moderate values, where jax-js's own sinh, arctanh, ... lost most digits (sinh(1e-7), arctanh(1e-7)) or overflowed
    # (cosh(88), arccosh(1e20)).
    **{f"accurate {name}": text(jax.jit(f)(MODERATE)) for name, f in unary.items() if name.startswith(("arc", "sinh", "cosh"))},
    # logsumexp of rows with -inf only, +inf, both, nan, and values too large for exp; softmax divides by it.
    "logsumexp": text(jax.jit(lambda x: jax.scipy.special.logsumexp(x, axis=1))(LOGSUMEXP_ROWS)),
    "softmax": text(jax.jit(lambda x: jax.nn.softmax(x, axis=1))(LOGSUMEXP_ROWS)),
    "logsumexp of all": text(jax.jit(jax.scipy.special.logsumexp)(EDGES[:11])),
    # erfc keeps its relative accuracy in the right tail (erfc(9) = 4.1e-37), where 1 - erf(x) is 0.
    "erfc": text(jax.jit(jax.scipy.special.erfc)(numpy.concatenate([EDGES, MODERATE[MODERATE < 10], [9.0, -9.0]]))),
    "grad of erfc": text(jax.jit(jax.vmap(jax.grad(jax.scipy.special.erfc)))(numpy.concatenate([EDGES, MODERATE]))),
    # One ONNX Sigmoid, jax-js's jax.nn.sigmoid (1 / (1 + e^-x)); its gradient is sigma (1 - sigma) of the result.
    "sigmoid": text(jax.jit(jax.nn.sigmoid)(SIGMOID_POINTS)),
    "grad of sigmoid": text(jax.jit(jax.vmap(jax.grad(jax.nn.sigmoid)))(SIGMOID_POINTS)),
    # x ** -n is 1 / x^n, with its gradient and second derivative.
    "power -3": text(jax.jit(lambda x: x ** -3)(EDGES)),
    "grad of power -3": text(jax.jit(jax.vmap(jax.grad(lambda x: x ** -3)))(EDGES)),
    "second derivative of power -2": text(jax.jit(jax.vmap(jax.grad(jax.grad(lambda x: x ** -2))))(EDGES)),
    "grad of sinc": text(jax.jit(jax.vmap(jax.grad(jnp.sinc)))(SINC_POINTS)),
    "second derivative of sinc": text(jax.jit(jax.vmap(jax.grad(jax.grad(jnp.sinc))))(SINC_POINTS)),
    # Broadcasting to a shape with a 0 in it: no values, but the shape.
    "broadcast to empty": text(jax.jit(lambda x: jnp.concatenate([
        jnp.array(jnp.broadcast_to(x[:3], (0, 3)).shape, float), jnp.broadcast_to(x[0], (2, 0)).sum(axis=1)]))(EDGES)),
    # alpha < 1 boosts a sample of Gamma(alpha + 1) by u^(1 / alpha), in log space for loggamma.
    "loggamma": text(jax.jit(lambda key: jax.random.loggamma(key, jnp.array([0.1, 0.5, 0.99, 1.0, 2.5, 30.0]), (2, 6)))(
        jax.random.PRNGKey(3))),
    # fmod of float32 is exact, as onnxruntime's: pairs over the whole range, compared with NumPy here and on CPython.
    "integer fmod is exact": text(exact_fmod(*REMAINDER_PAIRS)),
    # Empty arrays: inside a model, as an argument and as a result. jaxort's cumprod pads with empty pieces.
    "empty sum": text(jax.jit(lambda x: jnp.sum(x[:0]))(EDGES)),
    "empty mean": text(jax.jit(lambda x: jnp.mean(x[:0]))(EDGES)),
    "empty max with initial": text(jax.jit(lambda x: jnp.max(x[:0], initial=-2.0))(EDGES)),
    "integer empty max with initial": text(jax.jit(lambda x: jnp.max(x[:0], initial=3))(INTS)),
    "integer empty sum of rows": text(jax.jit(lambda x: x[:0].reshape(0, 7).sum(axis=0))(INTS)),
    "empty concatenate": text(jax.jit(lambda x: jnp.concatenate([x[:0], x, x[3:3]]))(EDGES)),
    "empty product": text(jax.jit(lambda x: x[:0].reshape(2, 0) @ x[:0].reshape(0, 3) + x[:3])(EDGES)),
    "empty result": text(jax.jit(lambda x: x[:0] * 2)(EDGES)),
    "empty argument": text(jax.jit(lambda x, y: jnp.sum(x) + y.sum())(EDGES[:0], EDGES[:3])),
    "cumprod": text(jax.jit(jnp.cumprod)(EDGES[:9])),
    "max with nan": text(jax.jit(lambda x: jnp.max(x, axis=1))(EDGES.reshape(2, 7))),
    "min with nan": text(jax.jit(lambda x: jnp.min(x, axis=1))(EDGES.reshape(2, 7))),
    # The index of the first nan, as in JAX. Without the check in _arg_reduce, jax-js gave the length of the axis on
    # WebAssembly (an index out of range) and arbitrary indices on WebGPU.
    "argmax with nan": text(jax.jit(lambda x: jnp.concatenate([jnp.argmax(x, axis=1), jnp.argmax(x)[None]]))(
        EDGES.reshape(2, 7))),
    "argmin with nan": text(jax.jit(lambda x: jnp.concatenate([jnp.argmin(x, axis=0), jnp.argmin(x[::-1])[None]]))(
        EDGES.reshape(2, 7))),
    "integer sum wraps": text(jax.jit(jnp.sum)(INTS)),
    "integer cumsum wraps": text(jax.jit(jnp.cumsum)(INTS)),
    "cumsum": text(jax.jit(lambda x: jnp.cumsum(x.reshape(2, 7), axis=1))(EDGES)),
    "cumsum of bools": text(jax.jit(lambda x: jnp.cumsum(x > 0))(EDGES)),
    # Traced indices, negative and out of range among them (filled with nan, or clipped).
    "take_along_axis": text(jax.jit(lambda x, i: jnp.take_along_axis(x.reshape(2, 7), i, axis=1))(EDGES, INTS.reshape(1, 7) % 9 - 1)),
    "take_along_axis clipped": text(jax.jit(lambda x, i: jnp.take_along_axis(x.reshape(2, 7), i.reshape(1, 7), axis=1, mode="clip"))(EDGES, INTS)),
    "integer take": text(jax.jit(lambda x, i: jnp.take(x, i % 7, axis=0))(INTS, INTS[::-1])),
    # Gradients add the cotangents of repeated indices. Powers of 2 add up exactly in any order (WebGPU adds atomically).
    "grad take_along_axis": text(jax.jit(jax.grad(lambda x, i: (jnp.take_along_axis(x.reshape(2, 7), i, axis=1)
                                                               * 2.0 ** jnp.arange(7)).sum()))(EDGES, INTS.reshape(1, 7) % 9 - 1)),
    "grad of a row": text(jax.jit(jax.grad(lambda x: (x.reshape(2, 7)[1] * jnp.arange(7)).sum()))(EDGES)),
    "integer uint32 left_shift": text(jax.jit(jnp.left_shift)(UINT_LEFT, UINT_RIGHT)),
    "integer uint32 right_shift": text(jax.jit(jnp.right_shift)(UINT_LEFT, UINT_RIGHT)),
    "integer invert": text(jax.jit(jnp.invert)(INTS)),
    "integer uint32 invert": text(jax.jit(jnp.invert)(UINTS)),
    # uint32 is reduced as it is (until 2026-12-28 it was widened to int64, and shifted into int32 for max and argmax).
    **{f"integer uint32 {name}": text(jax.jit(getattr(jnp, name))(UINTS))
       for name in ("sum", "prod", "max", "min", "argmax", "argmin", "cumsum")},
    # uint32 indices from 2^31 on, which are negative as int32: clipped, filled with nan or dropped.
    "uint32 index": text(jax.jit(lambda x, i: x[i])(EDGES, UINTS)),
    "uint32 take": text(jax.jit(lambda x, i: jnp.take(x, i))(EDGES, UINTS)),
    "uint32 take_along_axis": text(jax.jit(lambda x, i: jnp.take_along_axis(x, i, axis=0))(EDGES, UINTS)),
    "uint32 at set": text(jax.jit(lambda x, i: x.at[i].set(5.0))(EDGES, UINTS)),
    # x.at[i].add: repeated indices add up, indices out of range are dropped (powers of 2 add up exactly in any order).
    "at add": text(jax.jit(lambda x, i: x.at[i % 9 - 1].add(2.0 ** jnp.arange(7)))(EDGES, INTS)),
    "grad at add": text(jax.jit(jax.grad(lambda v, i: (jnp.zeros(14).at[i % 9 - 1].add(v) * jnp.arange(14)).sum()))(
        2.0 ** jnp.arange(7), INTS)),
    "integer at add": text(jax.jit(lambda x, i: x.at[i % 9 - 1].add(x))(INTS, INTS)),
    # Traced starts, negative and out of range among them: counted from the end once, then clamped so that the block fits.
    "dynamic_slice": text(jax.jit(lambda x, i: jnp.stack([jax.lax.dynamic_slice(x.reshape(2, 7), (i[k], i[6 - k]), (1, 3))
                                                         for k in range(7)]))(EDGES, INTS)),
    # TopK: the lower index first among equal values, largest and smallest; the stable sort of uint32 keys (permutation)
    # with equal keys at 0, 2^31 and 2^32 - 1.
    "integer top k": text(jax.jit(lambda x: jaxort_core._top_k_indices(x, 5, largest=True))(TIES)),
    "integer bottom k": text(jax.jit(lambda x: jaxort_core._top_k_indices(x, 5, largest=False))(TIES)),
    "integer sort of uint32 keys": text(jax.jit(jaxort_random._stable_argsort_u32)(numpy.concatenate([UINTS, UINTS[::-1]]))),
    # Sorts: nan last (first when descending), -0 and 0 equal, equal values in their order; integers and uint32 above
    # 2^31; gradients follow the values.
    "sort": text(jax.jit(jnp.sort)(numpy.concatenate([EDGES, -EDGES[::-1]]))),
    "sort descending": text(jax.jit(lambda x: jnp.sort(x, descending=True))(numpy.concatenate([EDGES, -EDGES[::-1]]))),
    "integer argsort": text(jax.jit(jnp.argsort)(numpy.concatenate([EDGES, -EDGES[::-1]]))),
    "integer argsort descending": text(jax.jit(lambda x: jnp.argsort(x, descending=True))(
        numpy.concatenate([EDGES, -EDGES[::-1]]))),
    "integer argsort along axis 0": text(jax.jit(lambda x: jnp.argsort(x, axis=0))(TIES)),
    "integer sort of int32": text(jax.jit(jnp.sort)(INT_LEFT)),
    "integer sort of uint32": text(jax.jit(jnp.sort)(UINTS)),
    "integer sort of bool": text(jax.jit(jnp.sort)(EDGES > 0)),
    "grad of sort": text(jax.jit(jax.grad(lambda x: (jnp.sort(x) * jnp.arange(9.0)).sum()))(TIES[0])),
    "integer permutation": text(jax.jit(lambda key: jax.random.permutation(key, 9))(jax.random.PRNGKey(7))),
    "integer shuffle": text(jax.jit(lambda key: jax.random.permutation(key, INTS.reshape(1, 7), axis=1, independent=True))(
        jax.random.PRNGKey(7))),
    "integer choice without replacement": text(jax.jit(lambda key: jax.random.choice(
        key, 7, (4,), replace=False, p=jnp.array([0.1, 0.3, 0.0, 0.2, 0.1, 0.2, 0.1])))(jax.random.PRNGKey(7))),
    # uint32 is selected in int64 (onnxruntime has no uint32 Where), and uint32 // 0 selects 2^32 - 1.
    "integer uint32 where": text(jax.jit(lambda u, v: jnp.where(u > v, u, 3))(UINT_LEFT, UINT_RIGHT)),
    "integer uint32 floor_divide": text(jax.jit(jnp.floor_divide)(UINT_LEFT, UINT_RIGHT)),
    "integer uint32 remainder": text(jax.jit(jnp.remainder)(UINT_LEFT, UINT_RIGHT)),
    "integer uint32 lax div": text(jax.jit(jax.lax.div)(UINT_LEFT, numpy.where(UINT_RIGHT == 0, numpy.uint32(1), UINT_RIGHT))),
    # Traced indices on two axes, negative and out of range among them: the flat index is computed from clamped ones.
    "at set on two axes": text(jax.jit(lambda x, i: jnp.stack([x.reshape(2, 7).at[i[k] % 3, i[6 - k] % 9 - 1].set(5.0)
                                                              for k in range(7)]))(EDGES, INTS)),
    "grad on two axes": text(jax.jit(jax.grad(lambda x, i, j: (x.reshape(2, 7)[i, j] * 3.0)))(EDGES, INTS[3], INTS[4])),
    # Loops with a known number of iterations are unrolled on jax-js.
    "fori_loop": text(jax.jit(lambda x: jax.lax.fori_loop(0, 5, lambda i, value: value * 0.5 + i, x))(EDGES)),
    "scan": text(jax.jit(lambda x: jnp.concatenate([part.ravel() for part in jax.lax.scan(
        lambda carry, value: (carry + value, carry * value), jnp.zeros(2), x.reshape(7, 2))]))(EDGES)),
    "nested loops": text(jax.jit(lambda x: jax.lax.fori_loop(0, 3, lambda i, value: jax.lax.fori_loop(
        0, 2, lambda j, inner: inner * 0.5 + i - j, value), x))(EDGES)),
    "scan of no steps": text(jax.jit(lambda x: jax.lax.scan(lambda carry, value: (carry + value, value), x[:2], x[:0].reshape(0, 2))[0])(EDGES)),
    "grad through scan": text(jax.jit(jax.grad(lambda x: jax.lax.scan(lambda carry, value: (jnp.sin(carry) * value, carry), 1.0,
                                                                      x)[0]))(MODERATE[:6])),
    "map": text(jax.jit(lambda x: jax.lax.map(lambda row: row.sum() * row, x.reshape(2, 7)))(EDGES)),
    # While loops are called from JavaScript on WebAssembly.
    "while_loop": text(jax.jit(lambda x: jax.lax.while_loop(lambda v: v.sum() < 100, lambda v: v * 2 + 1, x))(EDGES[3:6])),
    "while_loop with an outer value": text(jax.jit(lambda x, s: jax.lax.while_loop(lambda v: v[0] < s, lambda v: v + s * 0.25, x))(
        EDGES[3:6], EDGES[7])),
    "while_loop of no iterations": text(jax.jit(lambda x: jax.lax.while_loop(lambda v: v.sum() < 0, lambda v: v * 2, x))(EDGES[3:6])),
    "vmap of while_loop": text(jax.vmap(lambda v: jax.lax.while_loop(lambda c: c < 10, lambda c: c * 2, v))(EDGES[[3, 5, 7]])),
    "gamma": text(jax.jit(lambda key: jax.random.gamma(key, jnp.array([0.3, 2.5, 40.0]), (2, 3)))(jax.random.PRNGKey(7))),
    "beta": text(jax.jit(lambda key: jax.random.beta(key, 2.0, 3.0, (4,)))(jax.random.PRNGKey(7))),
    "dirichlet": text(jax.jit(lambda key: jax.random.dirichlet(key, jnp.array([1.0, 2.0, 3.0])))(jax.random.PRNGKey(7))),
    "integer poisson": text(jax.jit(lambda key: jax.random.poisson(key, jnp.array([0.5, 3.0, 30.0, 300.0]), (2, 4)))(
        jax.random.PRNGKey(7))),
    "integer random bits": text(jax.jit(lambda key: jax.random.bits(jax.random.split(key)[1], (5,)))(jax.random.PRNGKey(7))),
    "random uniform": text(jax.jit(lambda key: jax.random.uniform(key, (5,)))(jax.random.PRNGKey(7))),
    "0 / 0": text(jax.jit(lambda x: normalize(x, 0))(numpy.array([[0, 1], [0, 3]], numpy.float32))),
    "0 / 0, large": text(jax.jit(lambda x: normalize(x, 0).sum(axis=0))(LARGE)),
}
backend = jax.get_backend()
if hasattr(backend, "runs"):
    sys.stderr.write(f"runs: {json.dumps(dict(backend.runs))}\n")
print(json.dumps(results))
