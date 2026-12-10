import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
from jax2onnx import to_onnx

# For each dtype: export jnp.arange with jax2onnx, then check that onnxruntime can run it.
jax.config.update("jax_enable_x64", False)
for dtype_name in ("bool","int8","int16","int32","int64","uint8","uint16","uint32","uint64","float16","bfloat16","float32"):
    dtype = jnp.dtype(dtype_name)
    make_arange = lambda dtype=dtype: jnp.arange(4, dtype=dtype)
    # Skip dtypes that JAX itself cannot do.
    try: expected = np.asarray(make_arange())
    except Exception as error: print(f"{dtype_name:9} JAX itself fails: {str(error)[:60]}"); continue  # noqa: BLE001
    # Step 1: export. The `value*0` keeps an input in the graph.
    try:
        model = to_onnx(lambda value, dtype=dtype: jnp.arange(4, dtype=dtype) + value*0, [jax.ShapeDtypeStruct((), dtype)])
    except Exception as error:  # noqa: BLE001
        print(f"{dtype_name:9} EXPORT FAIL {type(error).__name__}: {str(error)[:80]}"); continue
    range_ops = [node.op_type for node in model.graph.node if node.op_type=="Range"]
    range_type = None
    # Step 2: load and run. For a load failure, print the part of the message that names the type.
    try:
        inference_session = ort.InferenceSession(model.SerializeToString())
        result = inference_session.run(None, {inference_session.get_inputs()[0].name: np.zeros((), expected.dtype if dtype_name!="bfloat16" else np.float32)})[0]
        print(f"{dtype_name:9} OK   {result} (JAX dtype {expected.dtype})")
    except Exception as error:  # noqa: BLE001
        message=str(error); type_start=message.find("Type '"); print(f"{dtype_name:9} LOAD FAIL {message[type_start:type_start+60] if type_start>=0 else message[:80]}")
