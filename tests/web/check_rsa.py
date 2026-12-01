"""Script run in both Pyodide and plain Python to check that the outputs are the same."""
import json
import sys

import numpy

import jax
import jax.numpy as jnp

sys.stderr.write(f"backend: {jax.get_backend().name}\n")

# same model as tests/test_memo.py
from rsa_model import L0, L1, S1  # noqa: E402

res = {
    "L0": L0(),
    "S1": S1(1.5),
    "L1": L1(2.0),
    "vmapL1": jax.vmap(L1)(jnp.array([1.0, 2.0, 3.0])),
    "jit": jax.jit(lambda a, b: jnp.where(a > b, jnp.exp(a), jnp.log(b + 1)).sum())(
        numpy.float32(1.0), numpy.float32(2.0)),
}
print(json.dumps({k: numpy.asarray(v).round(6).tolist() for k, v in res.items()}))
