"""jax.custom_vjp (optax defines gradients with it, ADR 0003), compared with tests/web/expected/.

It runs unchanged on real JAX, which gave the same results on 2027-01-02. The functions are polynomials, so that the
values are exact on both.
"""
import functools
import json
import sys

import jax
import jax.numpy as jnp
import numpy

# real JAX has no get_backend
sys.stderr.write(f"backend: {jax.get_backend().name if hasattr(jax, 'get_backend') else jax.default_backend()}\n")

edges = numpy.array([0.0, -0.0, 1e-30, 1.5, -2.0, 3e18, numpy.inf, -numpy.inf, numpy.nan], numpy.float32)


# f(x, y) = x^2 y with its derivatives given by hand; the rule differs from the chain rule (it doubles the one for y)
# so that the results show which one was used.
@jax.custom_vjp
def square_times(x, y):
    return x * x * y


def square_times_fwd(x, y):
    return x * x * y, (x, y)


def square_times_bwd(residuals, g):
    x, y = residuals
    return 2 * x * y * g, jnp.sum(2 * x * x * g)  # y is a scalar here


square_times.defvjp(square_times_fwd, square_times_bwd)


# Arguments that are not differentiated come first in bwd (JAX's clip_gradient example: bwd is not linear in g).
@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1))
def clip_gradient(low, high, x):
    return x


clip_gradient.defvjp(lambda low, high, x: (x, None), lambda low, high, residuals, g: (jnp.clip(g, low, high),))


# As in optax's scale_gradient, fwd calls the function itself, which is then the plain function.
@jax.custom_vjp
def scale_gradient(inputs, scale):
    return inputs


scale_gradient.defvjp(lambda inputs, scale: (scale_gradient(inputs, scale), scale),
                      lambda scale, g: (jax.tree.map(lambda leaf: leaf * scale, g), None))


# Pytrees in and out, and a rule that is not linear in each output's cotangent: it gets both at once.
@jax.custom_vjp
def pair(params):
    return params["w"] * 2.0, params["w"] + params["b"]


pair.defvjp(lambda params: (pair(params), None), lambda residuals, g: ({"w": g[0] * g[1], "b": None},))


# x^3 with its derivative written out, differentiated twice.
@jax.custom_vjp
def cube(x):
    return x * x * x


cube.defvjp(lambda x: (x * x * x, x), lambda x, g: (3.0 * x * x * g,))


@jax.custom_vjp
def scaled(x, scale=2.0):
    return x * scale


scaled.defvjp(lambda x, scale: (x * scale, scale), lambda scale, g: (g * scale * 10.0, None))


def pair_loss(doubled, shifted):
    return doubled.sum() + 3.0 * shifted.sum()


def error(function, *args):
    try:
        function(*args)
    except Exception as raised:  # noqa: BLE001  (the type is what is compared)
        return type(raised).__name__
    return None


wrong_shape = jax.custom_vjp(lambda x: x.sum())
wrong_shape.defvjp(lambda x: (x.sum(), None), lambda residuals, g: (jnp.ones(3),))
wrong_structure = jax.custom_vjp(lambda x: x["a"] * 2.0)
wrong_structure.defvjp(lambda x: (x["a"] * 2.0, None), lambda residuals, g: ([g],))
too_few = jax.custom_vjp(lambda x, y: x * y)
too_few.defvjp(lambda x, y: (x * y, None), lambda residuals, g: (g,))
keyword_only = jax.custom_vjp(lambda x, *, scale: x * scale)
keyword_only.defvjp(lambda x, scale: (x * scale, None), lambda residuals, g: (g, None))
undefined = jax.custom_vjp(lambda x: x)

weights = numpy.array([1.0, -2.0, 0.5], numpy.float32)
results = {
    "value": square_times(edges, numpy.float32(2.0)),
    "value (jit)": jax.jit(square_times)(edges, numpy.float32(2.0)),
    "grad x": jax.grad(lambda x: square_times(x, numpy.float32(2.0)).sum())(edges),
    "grad y": jax.grad(lambda y: square_times(edges[:6], y).sum())(numpy.float32(2.0)),
    "grad both (jit)": jax.jit(jax.grad(lambda x, y: square_times(x, y).sum(), argnums=(0, 1)))(weights,
                                                                                                   numpy.float32(3.0)),
    "clip": jax.grad(lambda x: (clip_gradient(-0.75, 0.75, x) ** 2).sum())(edges),
    "scale": jax.grad(lambda x: (scale_gradient({"a": x}, 0.5)["a"] ** 2).sum())(weights),
    "pair": jax.grad(lambda params: pair_loss(*pair(params)))({"w": weights, "b": numpy.float32(1.0)}),
    "pair one output": jax.grad(lambda params: pair(params)[1].sum())({"w": weights, "b": numpy.float32(1.0)}),
    "grad of grad": jax.vmap(jax.grad(jax.grad(cube)))(weights),
    "hessian": jax.hessian(lambda x: cube(x).sum())(weights),
    "vmap of grad": jax.vmap(jax.grad(lambda x: cube(x).sum()))(numpy.stack([weights, 2 * weights])),
    "scan": jax.grad(lambda x: jax.lax.scan(lambda carry, step: (cube(carry) * 0.5 + step, None), x,
                                            numpy.arange(3, dtype=numpy.float32))[0].sum())(weights),
    "defaults": [scaled(numpy.float32(1.0)), scaled(numpy.float32(1.0), scale=3.0),
                 jax.grad(scaled)(numpy.float32(1.0)), jax.grad(lambda x: scaled(x, scale=3.0))(numpy.float32(1.0))],
    "errors": [error(jax.grad(wrong_shape), jnp.ones(2)), error(jax.grad(wrong_structure), {"a": 1.0}),
               error(jax.grad(too_few), 1.0, 2.0), error(keyword_only, 1.0), error(undefined, 1.0),
               error(jax.grad(undefined), 1.0)],
}
print(json.dumps(jax.tree.map(lambda value: value if isinstance(value, str) or value is None
                              else numpy.asarray(value).tolist(), results)))
