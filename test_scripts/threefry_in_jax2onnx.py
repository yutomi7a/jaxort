"""A hand-written threefry2x32 exports through jax2onnx and is bit-exact with jax.random."""
from importlib import metadata

import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
from _common import op_types, raw_key, session
from jax import lax
from jax2onnx import to_onnx

# Rotation constants of threefry2x32, and the input signature (one uint32[2] key).
ROT = ((13, 15, 26, 6), (17, 29, 16, 24))
SPEC = [jax.ShapeDtypeStruct((2,), jnp.uint32)]


def rotate_left(word, distance):
    return lax.shift_left(word, jnp.uint32(distance)) | lax.shift_right_logical(word, jnp.uint32(32 - distance))


# 20 mix rounds with the key injected every 4 rounds, as in jax._src.prng.
def threefry(key0, key1, word0, word1):
    key_schedule = [key0, key1, key0 ^ key1 ^ jnp.uint32(0x1BD11BDA)]
    word0 = word0 + key_schedule[0]
    word1 = word1 + key_schedule[1]
    for group in range(5):
        for rotation in ROT[group % 2]:
            word0 = word0 + word1
            word1 = rotate_left(word1, rotation)
            word1 = word0 ^ word1
        word0 = word0 + key_schedule[(group + 1) % 3]
        word1 = word1 + key_schedule[(group + 2) % 3] + jnp.uint32(group + 1)
    return word0, word1


# One 32-bit word per counter: XOR of the two output words.
def bits32(key, count):
    counter_high = np.zeros((count,), np.uint32)
    counter_low = np.arange(count, dtype=np.uint32)
    bits0, bits1 = threefry(key[0], key[1], counter_high, counter_low)
    return bits0 ^ bits1


# Two new keys from counters 0 and 1.
def split2(key):
    bits0, bits1 = threefry(key[0], key[1], np.zeros((2,), np.uint32), np.arange(2, dtype=np.uint32))
    return jnp.stack([bits0, bits1], -1)


# Derive a key by using `distance` (the data to fold in) as the counter.
def fold_in(key, distance):
    bits0, bits1 = threefry(key[0], key[1], np.zeros((1,), np.uint32), np.full((1,), distance, np.uint32))
    return jnp.stack([bits0[0], bits1[0]])


# The function to export, and below it the same computation with jax.random.
def handmade(key):
    return bits32(fold_in(split2(key)[1], 7), 8)


def reference(key):
    k = jax.random.wrap_key_data(key)
    return jax.random.bits(jax.random.fold_in(jax.random.split(k)[1], 7), (8,))


def uniform_jax_style(key):
    """Mantissa trick JAX uses for uniform; needs bitcast_convert_type."""
    mantissa_bits = bits32(key, 4)
    return lax.bitcast_convert_type((mantissa_bits >> 9) | jnp.uint32(0x3F800000), jnp.float32) - 1.0


# Compare the ONNX output and the eager output with jax.random for several seeds.
def check_bit_exact():
    model = to_onnx(handmade, SPEC)  # default opset
    opsets = [opset_entry.version for opset_entry in model.opset_import if opset_entry.domain in ("", "ai.onnx")]
    print("opset", opsets, "ops", op_types(model), "nodes", len(model.graph.node))
    inference_session, input_name = session(model.SerializeToString())
    all_match = True
    for seed in (0, 1, 42, 2**31 - 1):
        k = raw_key(seed)
        expected = np.asarray(reference(k))
        all_match &= np.array_equal(inference_session.run(None, {input_name: k})[0], expected)
        all_match &= np.array_equal(np.asarray(handmade(k)), expected)
    print("bit-exact vs jax.random (split+fold_in+bits) in jax2onnx/ORT:", all_match)


# Try uniform's bit trick, which needs a bitcast, at newer opsets.
def check_bitcast_uniform():
    k = raw_key(0)
    expected = np.asarray(jax.random.uniform(jax.random.wrap_key_data(k), (4,)))
    for opset in (23, 26):
        try:
            inference_session, input_name = session(to_onnx(uniform_jax_style, SPEC, opset=opset).SerializeToString())
            match = np.array_equal(inference_session.run(None, {input_name: k})[0], expected)
            print("bitcast uniform opset", opset, "OK, match:", match)
        except Exception as error:  # noqa: BLE001
            print("bitcast uniform opset", opset, "FAILED:", type(error).__name__, str(error)[:160])


def main():
    print("jax", jax.__version__, "jax2onnx", metadata.version("jax2onnx"), "ort", ort.__version__,
          "partitionable", jax.config.jax_threefry_partitionable)
    check_bit_exact()
    check_bitcast_uniform()
    # primitives JAX emits for jax.random.normal with a raw key
    print(jax.make_jaxpr(lambda key_words: jax.random.normal(jax.random.wrap_key_data(key_words), (4,)))(np.zeros(2, np.uint32)))


if __name__ == "__main__":
    main()
