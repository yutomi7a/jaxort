"""Helpers shared by the jax2onnx / jaxort random-number scripts."""
import numpy as np
import onnxruntime as ort


def raw_key(seed):
    """uint32[2] key data for a JAX PRNG seed."""
    # JAX is imported inside the function so that the other helpers work without it.
    import jax
    return np.asarray(jax.random.key_data(jax.random.key(seed)))


def op_types(model):
    """Sorted set of ONNX op types used in a model (ModelProto or serialized bytes)."""
    import onnx
    # Accept the serialized form as well, which is what jaxort's export_onnx returns.
    if isinstance(model, (bytes, bytearray)):
        model = onnx.load_from_string(bytes(model))
    return sorted({node.op_type for node in model.graph.node})


def session(model_bytes):
    """InferenceSession plus its first input name."""
    inference_session = ort.InferenceSession(model_bytes)
    return inference_session, inference_session.get_inputs()[0].name


def format_values(values, digits=4):
    return np.asarray(values).reshape(-1).round(digits)
