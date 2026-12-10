"""jaxort exports a random graph whose output matches jax.random."""
import jax
import numpy as np
from _common import format_values, op_types, raw_key, session

import jaxort
import jaxort.random as jaxort_random


# split -> fold_in -> normal, written once for jaxort and once for JAX.
def jaxort_func(key):
    return jaxort_random.normal(jaxort_random.fold_in(jaxort_random.split(key)[1], 7), (4,))


def jax_func(key):
    return jax.random.normal(jax.random.fold_in(jax.random.split(key)[1], 7), (4,))


# Export with jaxort, run the model on onnxruntime and compare with JAX for repeated and new
# seeds.
def main():
    model = jaxort.jit(jaxort_func).export_onnx(np.zeros(2, np.uint32))
    inference_session, input_name = session(model)
    batched = len(inference_session.get_inputs()[0].shape or ()) == 2  # exported graphs carry a batch axis
    print("ops:", op_types(model))
    for seed in (0, 0, 1):
        key_words = raw_key(seed)
        expected = jax_func(jax.random.key(seed))
        actual = inference_session.run(None, {input_name: key_words[None] if batched else key_words})[0]
        print(seed, "JAX", format_values(expected), "ONNX", format_values(actual))


if __name__ == "__main__":
    main()
