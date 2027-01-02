"""jax.lax.Precision and precision= of the products (optax passes them, ADR 0003), compared with tests/web/expected/.

It runs unchanged on real JAX, which gave the same results on 2027-01-02. On CPU, JAX computes float32 products in
float32 whatever the precision, and so does jax-js: every precision gives the same values.
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy
from jax import lax

# real JAX has no get_backend
sys.stderr.write(f"backend: {jax.get_backend().name if hasattr(jax, 'get_backend') else jax.default_backend()}\n")

Precision = lax.Precision
names = ["highest", "float32", "high", "bfloat16_3x", "tensorfloat32", "default", "bfloat16", "fastest", None]
accepted = [None, "highest", "fastest", Precision.HIGH, Precision.DEFAULT, ("highest", "default"),
            (Precision.HIGH, Precision.HIGHEST)]
rejected = ["bogus", 7, ("highest",), ("highest", "bogus"), (Precision.HIGH, "highest"), (Precision.HIGH, None)]

matrix = numpy.array([[1.5, -2.0, 0.0], [3e-30, 4.0, -0.5]], numpy.float32)
vector = numpy.array([2.0, -1.0, 0.25], numpy.float32)


def products(precision):
    """Each product with this precision, on traced values (jit) and on constants."""
    def run(left, right):
        return [jnp.dot(left, right.T[:, 0], precision=precision), jnp.matmul(left, right.T, precision=precision),
                jnp.vdot(left, right, precision=precision), jnp.tensordot(left, right, 2, precision=precision),
                jnp.inner(left, right, precision=precision), jnp.einsum("ij,kj->ik", left, right, precision=precision)]

    return [numpy.asarray(value).tolist() for value in [*jax.jit(run)(matrix, matrix), *run(matrix, matrix)]]


def error(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except Exception as raised:  # noqa: BLE001  (the type is what is compared)
        return type(raised).__name__
    return None


results = {
    "members": [[member.name, member.value, repr(member), str(member)] for member in Precision],
    "names": [str(Precision(name)) for name in names],
    "not a precision": [error(Precision, "bogus"), error(Precision, 7)],
    "accepted": [products(precision) for precision in accepted],
    "rejected": [[error(function, matrix, matrix.T, precision=precision) for function in (jnp.dot, jnp.matmul)]
                 + [error(jnp.vdot, vector, vector, precision=precision),
                    error(jnp.tensordot, matrix, matrix, 2, precision=precision),
                    error(jnp.einsum, "ij,kj->ik", matrix, matrix, precision=precision)] for precision in rejected],
    # a list cannot be hashed: JAX's jnp.dot and matmul raise ValueError (its tensordot TypeError)
    "list": [error(function, matrix, matrix.T, precision=[Precision.HIGHEST, Precision.DEFAULT])
             for function in (jnp.dot, jnp.matmul)],
    "preferred_element_type": numpy.asarray(jnp.matmul(matrix, matrix.T, preferred_element_type=jnp.float32)).tolist(),
}
print(json.dumps(results))
