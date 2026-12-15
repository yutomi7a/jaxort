from importlib import metadata

import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
from jax import lax
from jax2onnx import to_onnx

# Check that a hand-written threefry exported by jax2onnx matches jax.random bit for bit.
# threefry_in_jax2onnx.py is the more readable version of this script.
print("jax", jax.__version__, "jax2onnx", metadata.version("jax2onnx"), "ort", ort.__version__,
      "partitionable", jax.config.jax_threefry_partitionable)

# Threefry-2x32 with 20 rounds: rotation constants, then mix rounds with key injection.
ROT = ((13, 15, 26, 6), (17, 29, 16, 24))
def rotate_left(word, distance): return lax.shift_left(word, jnp.uint32(distance)) | lax.shift_right_logical(word, jnp.uint32(32 - distance))
def threefry(key0, key1, word0, word1):
    key_schedule = [key0, key1, key0 ^ key1 ^ jnp.uint32(0x1BD11BDA)]
    word0 = word0 + key_schedule[0]; word1 = word1 + key_schedule[1]
    for group in range(5):
        for rotation in ROT[group % 2]:
            word0 = word0 + word1; word1 = rotate_left(word1, rotation); word1 = word0 ^ word1
        word0 = word0 + key_schedule[(group + 1) % 3]; word1 = word1 + key_schedule[(group + 2) % 3] + jnp.uint32(group + 1)
    return word0, word1
# bits32 / split2 / fold_in reproduce jax.random.bits / split / fold_in.
def bits32(key, count):
    counter_high = np.zeros((count,), np.uint32); counter_low = np.arange(count, dtype=np.uint32)
    bits0, bits1 = threefry(key[0], key[1], counter_high, counter_low); return bits0 ^ bits1
def split2(key):
    bits0, bits1 = threefry(key[0], key[1], np.zeros((2,), np.uint32), np.arange(2, dtype=np.uint32))
    return jnp.stack([bits0, bits1], -1)
def fold_in(key, distance):
    bits0, bits1 = threefry(key[0], key[1], np.zeros((1,), np.uint32), np.full((1,), distance, np.uint32))
    return jnp.stack([bits0[0], bits1[0]])

# split, take the second key, fold in 7, then draw 8 words.
def handmade(key): return bits32(fold_in(split2(key)[1], 7), 8)
def reference(key):
    wrapped_key = jax.random.wrap_key_data(key)
    return jax.random.bits(jax.random.fold_in(jax.random.split(wrapped_key)[1], 7), (8,))

# Export, then compare ONNX, hand-written eager and jax.random results for several seeds.
spec = [jax.ShapeDtypeStruct((2,), jnp.uint32)]
model = to_onnx(handmade, spec)  # default opset
print("opset", [opset_entry.version for opset_entry in model.opset_import if opset_entry.domain in ("", "ai.onnx")], "ops", sorted({count.op_type for count in model.graph.node}), "nodes", len(model.graph.node))
inference_session = ort.InferenceSession(model.SerializeToString()); input_name = inference_session.get_inputs()[0].name
all_match = True
for seed in (0, 1, 42, 2**31 - 1):
    wrapped_key = np.asarray(jax.random.key_data(jax.random.key(seed)))
    onnx_bits = np.asarray(inference_session.run(None, {input_name: wrapped_key})[0]); expected_bits = np.asarray(reference(wrapped_key)); eager_bits = np.asarray(handmade(wrapped_key))
    all_match &= np.array_equal(onnx_bits, expected_bits) and np.array_equal(eager_bits, expected_bits)
print("bit-exact vs jax.random (split+fold_in+bits) in jax2onnx/ORT:", all_match)
