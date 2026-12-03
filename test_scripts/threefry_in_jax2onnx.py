"""A hand-written threefry2x32 exports through jax2onnx and is bit-exact with jax.random."""
import importlib.metadata as md

import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
from _common import op_types, raw_key, session
from jax import lax
from jax2onnx import to_onnx

ROT = ((13, 15, 26, 6), (17, 29, 16, 24))
SPEC = [jax.ShapeDtypeStruct((2,), jnp.uint32)]


def rotl(x, d):
    return lax.shift_left(x, jnp.uint32(d)) | lax.shift_right_logical(x, jnp.uint32(32 - d))


def threefry(k0, k1, x0, x1):
    ks = [k0, k1, k0 ^ k1 ^ jnp.uint32(0x1BD11BDA)]
    x0 = x0 + ks[0]
    x1 = x1 + ks[1]
    for i in range(5):
        for r in ROT[i % 2]:
            x0 = x0 + x1
            x1 = rotl(x1, r)
            x1 = x0 ^ x1
        x0 = x0 + ks[(i + 1) % 3]
        x1 = x1 + ks[(i + 2) % 3] + jnp.uint32(i + 1)
    return x0, x1


def bits32(key, n):
    hi = np.zeros((n,), np.uint32)
    lo = np.arange(n, dtype=np.uint32)
    b0, b1 = threefry(key[0], key[1], hi, lo)
    return b0 ^ b1


def split2(key):
    b0, b1 = threefry(key[0], key[1], np.zeros((2,), np.uint32), np.arange(2, dtype=np.uint32))
    return jnp.stack([b0, b1], -1)


def fold_in(key, d):
    b0, b1 = threefry(key[0], key[1], np.zeros((1,), np.uint32), np.full((1,), d, np.uint32))
    return jnp.stack([b0[0], b1[0]])


def handmade(key):
    return bits32(fold_in(split2(key)[1], 7), 8)


def reference(key):
    k = jax.random.wrap_key_data(key)
    return jax.random.bits(jax.random.fold_in(jax.random.split(k)[1], 7), (8,))


def uniform_jax_style(key):
    """Mantissa trick JAX uses for uniform; needs bitcast_convert_type."""
    b = bits32(key, 4)
    return lax.bitcast_convert_type((b >> 9) | jnp.uint32(0x3F800000), jnp.float32) - 1.0


def check_bit_exact():
    model = to_onnx(handmade, SPEC)  # default opset
    opsets = [o.version for o in model.opset_import if o.domain in ("", "ai.onnx")]
    print("opset", opsets, "ops", op_types(model), "nodes", len(model.graph.node))
    sess, name = session(model.SerializeToString())
    ok = True
    for seed in (0, 1, 42, 2**31 - 1):
        k = raw_key(seed)
        want = np.asarray(reference(k))
        ok &= np.array_equal(sess.run(None, {name: k})[0], want)
        ok &= np.array_equal(np.asarray(handmade(k)), want)
    print("bit-exact vs jax.random (split+fold_in+bits) in jax2onnx/ORT:", ok)


def check_bitcast_uniform():
    k = raw_key(0)
    want = np.asarray(jax.random.uniform(jax.random.wrap_key_data(k), (4,)))
    for opset in (23, 26):
        try:
            sess, name = session(to_onnx(uniform_jax_style, SPEC, opset=opset).SerializeToString())
            match = np.array_equal(sess.run(None, {name: k})[0], want)
            print("bitcast uniform opset", opset, "OK, match:", match)
        except Exception as e:  # noqa: BLE001
            print("bitcast uniform opset", opset, "FAILED:", type(e).__name__, str(e)[:160])


def main():
    print("jax", jax.__version__, "jax2onnx", md.version("jax2onnx"), "ort", ort.__version__,
          "partitionable", jax.config.jax_threefry_partitionable)
    check_bit_exact()
    check_bitcast_uniform()
    # primitives JAX emits for jax.random.normal with a raw key
    print(jax.make_jaxpr(lambda k: jax.random.normal(jax.random.wrap_key_data(k), (4,)))(np.zeros(2, np.uint32)))


if __name__ == "__main__":
    main()
