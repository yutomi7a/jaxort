"""jaxort exports a random graph whose output matches jax.random."""
import jax
import numpy as np

import jaxort
import jaxort.random as jr
from _common import fmt, op_types, raw_key, session


def jaxort_fn(key):
    return jr.normal(jr.fold_in(jr.split(key)[1], 7), (4,))


def jax_fn(key):
    return jax.random.normal(jax.random.fold_in(jax.random.split(key)[1], 7), (4,))


def main():
    model = jaxort.jit(jaxort_fn).export_onnx(np.zeros(2, np.uint32))
    sess, name = session(model)
    batched = len(sess.get_inputs()[0].shape or ()) == 2  # exported graphs carry a batch axis
    print("ops:", op_types(model))
    for seed in (0, 0, 1):
        k = raw_key(seed)
        ref = jax_fn(jax.random.key(seed))
        out = sess.run(None, {name: k[None] if batched else k})[0]
        print(seed, "JAX", fmt(ref), "ONNX", fmt(out))


if __name__ == "__main__":
    main()
