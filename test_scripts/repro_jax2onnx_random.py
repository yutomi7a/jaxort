"""Repro: jax2onnx drops the key input of jax.random.normal (output ignores the key)."""
import importlib.metadata as md

import jax
import jax.numpy as jnp
import onnxruntime as ort
from jax2onnx import to_onnx

from _common import fmt, op_types, raw_key, session


def main():
    print("jax2onnx", md.version("jax2onnx"), "onnxruntime", ort.__version__)
    fn = lambda key: jax.random.normal(jax.random.wrap_key_data(key), (4,))
    model = to_onnx(fn, [jax.ShapeDtypeStruct((2,), jnp.uint32)], opset=21)
    print("ops:", op_types(model))
    sess, name = session(model.SerializeToString())
    k0, k1 = raw_key(0), raw_key(1)
    for k in (k0, k0, k1):
        print("key", k, "->", fmt(sess.run(None, {name: k})[0]))


if __name__ == "__main__":
    main()
