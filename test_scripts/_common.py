"""Helpers shared by the jax2onnx / jaxort random-number scripts."""
import numpy as np
import onnxruntime as ort


def raw_key(seed):
    """uint32[2] key data for a JAX PRNG seed."""
    import jax
    return np.asarray(jax.random.key_data(jax.random.key(seed)))


def op_types(model):
    """Sorted set of ONNX op types used in a model (ModelProto or serialized bytes)."""
    import onnx
    if isinstance(model, (bytes, bytearray)):
        model = onnx.load_from_string(bytes(model))
    return sorted({n.op_type for n in model.graph.node})


def session(model_bytes):
    """InferenceSession plus its first input name."""
    s = ort.InferenceSession(model_bytes)
    return s, s.get_inputs()[0].name


def fmt(a, digits=4):
    return np.asarray(a).reshape(-1).round(digits)
