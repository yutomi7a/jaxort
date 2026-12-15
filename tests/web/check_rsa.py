"""Script run in both Pyodide and plain Python to check that the outputs are the same."""
import json
import sys

import jax
import jax.numpy as jnp
import numpy

sys.stderr.write(f"backend: {jax.get_backend().name}\n")  # ty: ignore[missing-attribute]  (`jax` is jaxort here)

# same model as tests/test_memo.py
from rsa_model import L0, L1, S1

# Single calls, a vmap over the memo model and a plain jitted function.
results = {
    "L0": L0(),
    "S1": S1(1.5),
    "L1": L1(2.0),
    "vmapL1": jax.vmap(L1)(jnp.array([1.0, 2.0, 3.0])),
    "jit": jax.jit(lambda lhs, rhs: jnp.where(lhs > rhs, jnp.exp(lhs), jnp.log(rhs + 1)).sum())(
        numpy.float32(1.0), numpy.float32(2.0)),
}
print(json.dumps({name: numpy.asarray(result).round(6).tolist() for name, result in results.items()}))
