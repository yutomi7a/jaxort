"""Repro: jax2onnx drops the key input of jax.random.normal (output ignores the key)."""
from importlib import metadata

import jax
import jax.numpy as jnp
import onnxruntime as ort
from _common import format_values, op_types, raw_key, session
from jax2onnx import to_onnx


# Run the exported model with key0, key0, key1: if the key were used, only the third output
# would differ.
def main():
    print("jax2onnx", metadata.version("jax2onnx"), "onnxruntime", ort.__version__)
    func = lambda key: jax.random.normal(jax.random.wrap_key_data(key), (4,))
    model = to_onnx(func, [jax.ShapeDtypeStruct((2,), jnp.uint32)], opset=21)
    print("ops:", op_types(model))
    inference_session, input_name = session(model.SerializeToString())
    key0, key1 = raw_key(0), raw_key(1)
    for key_words in (key0, key0, key1):
        print("key", key_words, "->", format_values(inference_session.run(None, {input_name: key_words})[0]))


if __name__ == "__main__":
    main()
