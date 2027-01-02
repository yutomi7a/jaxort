"""jax.dtypes, jnp.result_type, jnp.iscomplexobj and isrealobj (optax uses them, ADR 0003), compared with
tests/web/expected/.

It runs unchanged on real JAX, which gave the same results on 2027-01-02. It keeps to the dtypes that jaxort has
(float32, int32, uint32, bool, with float64, int64 and uint64 as their 64-bit forms): jaxort turns the others (int8,
float16, ...) into those five, where JAX keeps them.
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy
from jax import dtypes

# real JAX has no get_backend
sys.stderr.write(f"backend: {jax.get_backend().name if hasattr(jax, 'get_backend') else jax.default_backend()}\n")


def error(function, *args):
    try:
        function(*args)
    except Exception as raised:  # noqa: BLE001  (the type is what is compared)
        return type(raised).__name__
    return None


vector = numpy.array([1.0, 2.0], numpy.float32)
operands = {  # result_type of each, alone and with each other
    "1.0": 1.0, "1": 1, "True": True, "float32 array": vector, "int32 scalar": numpy.int32(1),
    "uint32 scalar": numpy.uint32(1), "bool array": numpy.array([True]), "float64 array": numpy.zeros(2),
    "int64 scalar": numpy.int64(1), "dtype float32": numpy.dtype("float32"), "type int32": numpy.int32,
    "type float": float, "type int": int, "type bool": bool, "string uint32": "uint32",
}


def promoted(*args):
    dtype, weak = dtypes.result_type(*args, return_weak_type_flag=True)
    return [str(dtype), bool(weak), str(jnp.result_type(*args))]


def traced(value):  # jnp.result_type of a traced value, with weak and strong scalars
    return [str(jnp.result_type(value)), str(jnp.result_type(value, 1.0)), str(jnp.result_type(value, 2)),
            str(jnp.result_type(value, numpy.float32(1.0))), str(jnp.result_type(value, numpy.int32(2)))]


seen = []  # the dtypes found while jit traces


def record(floats, integers, flags):
    seen.extend([traced(floats), traced(integers), traced(flags)])
    seen.append([[jnp.iscomplexobj(value), jnp.isrealobj(value)] for value in (floats, integers, flags, floats * 2)])
    return floats


jax.jit(record)(vector, numpy.array([1, 2], numpy.int32), numpy.array([True, False]))
results = {
    # in key order, as the snapshots are
    "alone": {name: promoted(operands[name]) for name in sorted(operands)},
    "pairs": {f"{left} + {right}": promoted(operands[left], operands[right])
              for left in sorted(operands) for right in sorted(operands) if left < right},
    "three": promoted(True, 1, numpy.float32(2.0)),
    "traced": seen,
    "canonicalize_dtype": [str(dtypes.canonicalize_dtype(dtype)) for dtype in
                           ("float64", "float32", "int64", "int32", "uint64", "uint32", "bool", float, int, bool,
                            numpy.float32)],
    "issubdtype": [bool(dtypes.issubdtype(first, second)) for first, second in [
        (numpy.float32, jnp.floating), (numpy.int32, jnp.floating), (float, jnp.floating), (numpy.uint32, jnp.integer),
        (numpy.bool_, jnp.integer), (numpy.float32, jnp.complexfloating), (numpy.uint32, dtypes.prng_key),
        (numpy.float32, dtypes.extended), (dtypes.prng_key, dtypes.extended), (numpy.float32, numpy.float32)]],
    "jnp.issubdtype prng_key": bool(jnp.issubdtype(jax.random.PRNGKey(0).dtype, dtypes.prng_key)),
    "scalar_type_of": [dtypes.scalar_type_of(value).__name__ for value in
                       (vector, numpy.int32(1), numpy.array([True]), 1.0, 2, False)],
    "finfo": [float(dtypes.finfo(numpy.float32).eps), float(dtypes.finfo(numpy.float32).max),
              int(dtypes.iinfo(numpy.int32).min), int(dtypes.iinfo(numpy.uint32).max)],
    "float0": [str(dtypes.float0), dtypes.float0.itemsize],
    "itemsize_bits": [dtypes.itemsize_bits(dtype) for dtype in ("float32", "int32", "bool", "uint32")],
    "TypePromotionError": issubclass(dtypes.TypePromotionError, ValueError),
    "errors": [error(dtypes.result_type), error(dtypes.canonicalize_dtype, "bogus")],
    "complex objects": [[bool(jnp.iscomplexobj(value)), bool(jnp.isrealobj(value))] for value in
                        (1.0, 1j, None, "abc", True, numpy.float32(1), numpy.complex64(1), numpy.ones(2),
                         numpy.ones(2, complex), [1.0, 2j], [1.0, 2.0], (1, 2), jnp.ones(2))],
}
print(json.dumps(results))
