"""Run the memo RSA model of tests/web on JAX and print the results as JSON (last line of stdout)."""
import json
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "web"))
from rsa_model import L0, L1, S1

results = {
    "L0": L0(),
    "S1": S1(1.5),
    "L1": L1(2.0),
    "vmapL1": jax.vmap(L1)(jnp.array([1.0, 2.0, 3.0])),
}
print(json.dumps({name: numpy.asarray(result).tolist() for name, result in results.items()}))
