"""jax.custom_jvp (optax defines derivatives with it, ADR 0003), compared with tests/web/expected/.

It runs unchanged on real JAX, which gave the same results on 2027-01-02. jaxort differentiates in reverse mode only, so
the rules are used through grad. Apart from log1pexp, the functions are polynomials, so that the values are exact.
"""
import functools
import json
import sys

import jax
import jax.numpy as jnp
import numpy

# real JAX has no get_backend
sys.stderr.write(f"backend: {jax.get_backend().name if hasattr(jax, 'get_backend') else jax.default_backend()}\n")

edges = numpy.array([0.0, -0.0, 1e-30, 1.5, -2.0, 100.0, -100.0, numpy.inf, -numpy.inf, numpy.nan], numpy.float32)


# JAX's example: the chain rule through log(1 + exp(x)) gives nan from x = 89 on (inf / inf), the rule gives 1.
@jax.custom_jvp
def log1pexp(x):
    return jnp.log(1.0 + jnp.exp(x))


@log1pexp.defjvp
def log1pexp_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    return log1pexp(x), x_dot * (1.0 - 1.0 / (1.0 + jnp.exp(x)))  # the rule calls the function itself


# f(x, y) = x^2 y with a rule that doubles the part of y, so that the results show which one was used.
@jax.custom_jvp
def square_times(x, y):
    return x * x * y


@square_times.defjvp
def square_times_jvp(primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    return x * x * y, 2.0 * x * y * x_dot + 2.0 * x * x * y_dot


# An argument that is not differentiated comes first in the rule.
@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def power(x, n):
    return x**n


power.defjvp(lambda n, primals, tangents: (primals[0] ** n, 10.0 * n * primals[0] ** (n - 1) * tangents[0]))


# Pytrees in and out, one call for both outputs.
@jax.custom_jvp
def pair(params):
    return params["w"] * 2.0, params["w"] + params["b"]


pair.defjvp(lambda primals, tangents: (pair(*primals), (2.0 * tangents[0]["w"], tangents[0]["w"] + 5.0 * tangents[0]["b"])))


# One rule per argument, None for no dependence.
@jax.custom_jvp
def product(x, y):
    return x * y


product.defjvps(lambda x_dot, output, x, y: 10.0 * y * x_dot, None)


# x^3 with its derivative written out, differentiated twice: the rule calls the function, whose own rule then serves.
@jax.custom_jvp
def cube(x):
    return x * x * x


cube.defjvp(lambda primals, tangents: (cube(primals[0]), 3.0 * primals[0] * primals[0] * tangents[0]))


# A rule whose tangent calls another custom_jvp function: the second derivative goes through that function's rule,
# which doubles the chain rule (24 at x = 2, not 12).
@jax.custom_jvp
def doubled_cube(x):
    return x * x * x


doubled_cube.defjvp(lambda primals, tangents: (doubled_cube(primals[0]), 6.0 * primals[0] ** 2 * tangents[0]))


@jax.custom_jvp
def through_doubled_cube(x):
    return doubled_cube(x)


through_doubled_cube.defjvp(lambda primals, tangents: (through_doubled_cube(primals[0]),
                                                       doubled_cube(primals[0]) * tangents[0]))


# An integer argument: its tangent is float0, which the rule leaves alone.
@jax.custom_jvp
def scale_by(x, count):
    return x * count


scale_by.defjvp(lambda primals, tangents: (scale_by(*primals), 2.0 * tangents[0] * primals[1]))


def pair_loss(doubled, shifted):
    return doubled.sum() + 3.0 * shifted.sum()


def error(function, *args):
    try:
        function(*args)
    except Exception as raised:  # noqa: BLE001  (the type is what is compared)
        return type(raised).__name__
    return None


wrong_structure = jax.custom_jvp(lambda x: (x, x))
wrong_structure.defjvp(lambda primals, tangents: ((primals[0], primals[0]), [tangents[0], tangents[0]]))
wrong_shape = jax.custom_jvp(lambda x: x.sum())
wrong_shape.defjvp(lambda primals, tangents: (primals[0].sum(), tangents[0]))
keyword_only = jax.custom_jvp(lambda x, *, scale: x * scale)
keyword_only.defjvp(lambda primals, tangents: (primals[0], tangents[0]))
undefined = jax.custom_jvp(lambda x: x)

weights = numpy.array([1.0, -2.0, 0.5], numpy.float32)
results = {
    "log1pexp grad": jax.vmap(jax.grad(log1pexp))(edges),
    "value": square_times(edges, numpy.float32(2.0)),
    "value (jit)": jax.jit(square_times)(edges, numpy.float32(2.0)),
    "grad x": jax.grad(lambda x: square_times(x, numpy.float32(2.0)).sum())(edges),
    "grad y": jax.grad(lambda y: square_times(weights, y).sum())(numpy.float32(2.0)),
    "grad both (jit)": jax.jit(jax.grad(lambda x, y: square_times(x, y).sum(), argnums=(0, 1)))(weights,
                                                                                                   numpy.float32(3.0)),
    "power": jax.grad(lambda x: power(x, 3).sum())(weights),
    "pair": jax.grad(lambda params: pair_loss(*pair(params)))({"w": weights, "b": numpy.float32(1.0)}),
    "defjvps": jax.grad(lambda x, y: product(x, y), argnums=(0, 1))(numpy.float32(2.0), numpy.float32(3.0)),
    "grad of grad": jax.vmap(jax.grad(jax.grad(cube)))(weights),
    "hessian": jax.hessian(lambda x: cube(x).sum())(weights),
    "vmap of grad": jax.vmap(jax.grad(lambda x: cube(x).sum()))(numpy.stack([weights, 2 * weights])),
    "scan": jax.grad(lambda x: jax.lax.scan(lambda carry, step: (cube(carry) * 0.5 + step, None), x,
                                            numpy.arange(3, dtype=numpy.float32))[0].sum())(weights),
    "inner rule": [jax.grad(through_doubled_cube)(numpy.float32(2.0)),
                   jax.grad(jax.grad(through_doubled_cube))(numpy.float32(2.0))],
    "integer argument": jax.grad(lambda x: scale_by(x, 3).sum())(weights),
    "errors": [error(jax.grad(lambda x: wrong_structure(x)[0]), 1.0), error(jax.grad(wrong_shape), jnp.ones(2)),
               error(keyword_only, 1.0), error(undefined, 1.0), error(jax.grad(undefined), 1.0)],
}
print(json.dumps(jax.tree.map(lambda value: value if isinstance(value, str) or value is None
                              else numpy.asarray(value).tolist(), results)))
