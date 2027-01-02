"""jax.typeof and jax.sharding (optax reads the sharding of a value, and names jax.sharding.Sharding in annotations that
Python 3.12 evaluates at import, ADR 0003), compared with tests/web/expected/.

It runs unchanged on real JAX, which gave the same results on 2027-01-02, on one device: there the mesh has no axes,
so optax takes its code for one device.
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy

# real JAX has no get_backend
sys.stderr.write(f"backend: {jax.get_backend().name if hasattr(jax, 'get_backend') else jax.default_backend()}\n")


def describe(value):
    abstract = jax.typeof(value)
    sharding = abstract.sharding
    return [type(abstract).__name__, repr(abstract), str(abstract), abstract.str_short(), list(abstract.shape),
            str(abstract.dtype), bool(abstract.weak_type), abstract.ndim, abstract.size, repr(sharding),
            repr(sharding.spec), list(sharding.spec), repr(sharding.mesh), bool(sharding.mesh.are_all_axes_explicit),
            list(sharding.mesh.axis_names), bool(sharding.mesh.empty)]


def error(function, *args):
    try:
        function(*args)
    except Exception as raised:  # noqa: BLE001  (the type is what is compared)
        return type(raised).__name__
    return None


def vdot(a, b):
    """optax's tree_utils._vdot for JAX 0.7.2 and later, on one device."""
    assert a.shape == b.shape
    if jax.dtypes.issubdtype(a.dtype, jnp.complexfloating):
        a = jnp.conj(a)
    mesh = jax.typeof(a).sharding.mesh
    sharding = None if not mesh.are_all_axes_explicit else "unreachable on one device"
    return jnp.tensordot(a, b, a.ndim, precision=jax.lax.Precision.HIGHEST, out_sharding=sharding)


def sharding_module():
    sharding = jax.typeof(jnp.ones((2, 2))).sharding
    spec = jax.sharding.PartitionSpec
    return [isinstance(sharding, jax.sharding.Sharding), isinstance(sharding, jax.sharding.NamedSharding),
            issubclass(jax.sharding.NamedSharding, jax.sharding.Sharding),
            isinstance(sharding.mesh, jax.sharding.AbstractMesh),
            repr(spec()), repr(spec(None)), repr(spec(None, None)), spec(None, None) == sharding.spec,
            sharding.spec == (None, None), len(spec(None)), list(spec(None, None)), isinstance(spec(), tuple),
            hash(spec(None)) == hash(spec(None)), sharding == jax.typeof(jnp.zeros((2, 2))).sharding,
            sharding == jax.typeof(jnp.zeros(2)).sharding]


seen = []  # what typeof gives while jit traces


def record(vector, matrix, integers, flags):
    seen.extend(describe(value) for value in (vector, matrix, integers, flags, vector * 2.0, matrix.sum()))
    return vector


values = {
    "float32 array": jnp.ones(3), "float64 array": numpy.zeros((2, 2)), "Python float": 1.0, "Python int": 2,
    "Python bool": True, "int32 scalar": numpy.int32(5), "uint32 array": numpy.array([1], numpy.uint32),
    "int32 matrix": jnp.ones((2, 3), jnp.int32), "rank 3": numpy.zeros((1, 2, 3), numpy.float32),
}
matrix = numpy.array([[1.5, -2.0], [0.25, 3.0]], numpy.float32)
jax.jit(record)(numpy.array([1.0, 2.0], numpy.float32), matrix, numpy.array([1, 2], numpy.int32),
                numpy.array([True]))
results = {
    "values": {name: describe(values[name]) for name in sorted(values)},  # in key order, as the snapshots are
    "traced": seen,
    "equal": [jax.typeof(jnp.ones(3)) == jax.typeof(jnp.zeros(3)), jax.typeof(1.0) == jax.typeof(numpy.float32(1.0)),
              jax.typeof(jnp.ones(2)) == jax.typeof(jnp.ones(2, jnp.int32)),
              hash(jax.typeof(jnp.ones(3))) == hash(jax.typeof(jnp.zeros(3))),
              jax.typeof(1.0).sharding == jax.typeof(2.0).sharding],
    "vdot": [numpy.asarray(vdot(matrix, matrix)).tolist(), numpy.asarray(jax.jit(vdot)(matrix, 2 * matrix)).tolist(),
             numpy.asarray(jax.grad(lambda a: vdot(a, a))(matrix)).tolist()],
    "errors": [error(jax.typeof, "a"), error(jax.typeof, [1.0])],
    "sharding module": sharding_module(),
}
print(json.dumps(results))
