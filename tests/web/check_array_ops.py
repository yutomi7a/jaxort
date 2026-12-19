"""Script that runs the jnp operator functions and array operations in both Pyodide and plain Python so their outputs can be compared.

onnxruntime-web may not implement every op and dtype that desktop onnxruntime does, so each function is run under jit and
vmap (and grad / hessian where it is differentiable).
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy

# The test checks this line to be sure which backend ran.
sys.stderr.write(f"backend: {jax.get_backend().name}\n")  # ty: ignore[missing-attribute]  (`jax` is jaxort here)

floats = numpy.array([[0.5, -1.5, 2.0], [3.0, 0.25, -2.0]], numpy.float32)
other = numpy.array([[1.5, 2.0, -0.5], [3.0, -4.0, 0.75]], numpy.float32)
ints = numpy.array([[-7, -6, -1], [0, 5, 7]], numpy.int32)
divisors = numpy.array([[2, -3, 4], [-5, -2, 7]], numpy.int32)
keys = numpy.array([[1, 2, 1024], [3, 4, 5]], numpy.uint32)

# name -> (function, input)
cases: dict[str, tuple] = {}
# `name=name` binds the current name; a plain closure would see only the last one.
for name in ("add", "subtract", "multiply", "divide", "floor_divide", "mod", "pow", "equal", "not_equal", "less",
             "less_equal", "greater", "greater_equal", "logical_and", "logical_or", "logical_xor"):
    cases[name] = (lambda x, name=name: getattr(jnp, name)(x, other), floats)
for name in ("floor_divide", "mod", "bitwise_and", "bitwise_or", "bitwise_xor"):
    cases["int_" + name] = (lambda x, name=name: getattr(jnp, name)(x, divisors), ints)
cases.update({
    "unary": (lambda x: (jnp.invert(x), jnp.absolute(x), jnp.positive(x)), ints),
    "shifts": (lambda x: (jnp.left_shift(x, numpy.uint32(3)), jnp.right_shift(x, numpy.uint32(1))), keys),
    "classify": (lambda x: (jnp.isnan(jnp.log(x)), jnp.isinf(1 / (x - x)), jnp.isfinite(x)), floats),
    "bool_where": (lambda x: jnp.where(x > 0, x > 1, x < -1), floats),
    "prod": (lambda x: (jnp.prod(x), jnp.prod(x, axis=0)), floats),
    "prod_int": (lambda x: jnp.prod(x, axis=1), ints),
    "full": (lambda x: (jnp.full((2, 3), x[0]), jnp.full_like(x, 7), jnp.linspace(x[0], x[1], 4)), floats),
    "rearrange": (lambda x: (jnp.ravel(x), jnp.flip(x), jnp.roll(x, 2), jnp.repeat(x, 2, axis=1), jnp.tile(x, (2, 2)),
                             jnp.split(x, 3, axis=1)), floats),
    "take": (lambda x: tuple(jnp.take(x, numpy.array([-4, 1, 3]), axis=1, mode=mode) for mode in ("fill", "clip", "wrap")), floats),
    "take_traced": (lambda x: (jnp.take(x, jnp.argmax(x, axis=1), axis=1), jnp.roll(x, jnp.argmax(x))), floats),
    "pad": (lambda x: (jnp.pad(x, 1, constant_values=3), jnp.pad(x, 1, mode="reflect")), floats),
    "matmul": (lambda x: (x @ x.T, jnp.dot(x.T, x), x @ jnp.ones((x.shape[1], 2))), floats),
    "triangles": (lambda x: (jnp.diag(x), jnp.diag(x[0]), jnp.tril(x), jnp.triu(x, 1), jnp.diff(x, n=2)), floats),
})
# Cases that are also checked with grad.
# Integer dtypes need other kernels than floats (Pow and Where in int64 for uint32, division by zero).
cases.update({
    "int_power": (lambda x: (x ** 2, x ** 40, x ** x, jnp.power(2, jnp.abs(x))), ints),
    "uint_ops": (lambda x: (x ** 2, jnp.where(x > 2, x, 0), jnp.negative(x), x // (x % 2), x % 0, x < jnp.int32(-1)), keys),
    "int_zero_division": (lambda x: (x // 0, x % 0, x // (x > 0), x % (x > 0)), ints),
    "wide_reductions": (lambda x: (jnp.sum(x), jnp.prod(x, axis=0), jnp.max(x), jnp.min(x, axis=1), jnp.argmax(x), jnp.cumsum(x),
                                   jnp.dot(x, x[0]), jnp.max(x > 2), jnp.argmin(x > 2), jnp.cumsum(x > 2)), keys),
    # values above int32, where kernels can truncate
    "large_values": (lambda x: (jnp.max(x), jnp.min(x, axis=0), jnp.argmax(x), jnp.maximum(x, jnp.int32(5)), jnp.minimum(x, jnp.int32(5)),
                                x > jnp.int32(-1), x // jnp.int32(3), x % jnp.int32(3), jnp.sum(x), jnp.sum(jnp.full((3,), 2 ** 30) * (x[0, :3] * 0 + 1)),
                                x[0, :3] ** 40), numpy.tile(keys * numpy.uint32(1000003) << 12, (1, 11))),
    "float_division": (lambda x: (x // 0.75, x % 0.75, x % -0.75, jax.lax.rem(x, jnp.float32(0.75)), jax.lax.div(jnp.int32(7), jnp.round(x).astype(jnp.int32)),
                                  jax.lax.rem(jnp.int32(-7), jnp.round(x).astype(jnp.int32))), floats),
    "bool_ops": (lambda x: (jnp.add(x > 0, x > 1), jnp.multiply(x > 0, x > 1), jnp.maximum(x > 0, x > 1), (x > 0) + 1,
                            jnp.less(x > 0, x > 1), jnp.square(x > 0)), floats),
})
differentiable = ("float_division", "pow", "prod", "full", "rearrange", "take", "take_traced", "pad", "triangles", "matmul")


# A scalar function of all outputs, so that grad can be applied.
def loss(func, x):
    # nan_to_num: take's default mode fills out-of-bounds positions with NaN
    return sum(jnp.sum(jnp.nan_to_num(leaf) ** 2) for leaf in jax.tree_util.tree_leaves(func(x)))


results = {}


# Store every output leaf, rounded, under a unique "case:mode:position" key.
def record(name, tree):
    for position, leaf in enumerate(jax.tree_util.tree_leaves(tree)):
        results[f"{name}:{position}"] = numpy.asarray(leaf, dtype=float).round(5).tolist()


# Run each case under jit and vmap (and grad), then print everything as one JSON line.
for name, (func, value) in cases.items():
    record(f"{name}:jit", jax.jit(func)(value))
    record(f"{name}:vmap", jax.vmap(func)(numpy.stack([value, value[::-1]])))
    if name in differentiable:
        record(f"{name}:grad", jax.grad(lambda x, func=func: loss(func, x))(value))
record("take:hessian", jax.hessian(lambda x: jnp.sum(jnp.take(x, numpy.array([0, 0, 2])) ** 3))(floats[0]))
record("prod:hessian", jax.hessian(jnp.prod)(floats[0]))
# float32 sums are computed in float64, so that the error does not grow with the element count.
many = numpy.full(10**6, 0.1, numpy.float32)
record("large_sum:jit", jax.jit(lambda x: (jnp.sum(x), jnp.mean(x), jnp.sum(x.reshape(2, -1), axis=1)))(many))
record("large_sum:grad", jax.grad(lambda scale: jnp.sum(scale * many))(numpy.float32(1.0)))
print(json.dumps(results))
