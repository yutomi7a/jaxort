import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
from jax2onnx import to_onnx

# Minimal reproduction: for each dtype, export jnp.arange and try to run it on onnxruntime.
for dtype_name in ("bool", "int8", "int16", "int32", "uint8", "uint16", "uint32", "float16", "bfloat16", "float32"):
    dtype = jnp.dtype(dtype_name)
    model = to_onnx(lambda value, dtype=dtype: jnp.arange(4, dtype=dtype) + value * 0, [jax.ShapeDtypeStruct((), dtype)])
    try:
        inference_session = ort.InferenceSession(model.SerializeToString())
        # onnxruntime takes bfloat16 inputs as float32 here, since NumPy has no bfloat16.
        feed = np.zeros((), np.float32 if dtype_name == "bfloat16" else dtype)
        print(dtype_name, "OK", inference_session.run(None, {inference_session.get_inputs()[0].name: feed})[0])
    except Exception as error:  # noqa: BLE001
        print(dtype_name, "FAIL", str(error)[:100])
