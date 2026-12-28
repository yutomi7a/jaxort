"""Script that runs jax.random, jax.lax and jax.grad in both Pyodide and plain Python so their outputs can be compared.

Checks that uint32 ops (random), Loop (lax loops) and ScatterElements (grad) work on jax-js.
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy

sys.stderr.write(f"backend: {jax.get_backend().name}\n")  # ty: ignore[missing-attribute]  (`jax` is jaxort here)
random, lax = jax.random, jax.lax
key = random.PRNGKey(0)


# Negative log density of a banana-shaped distribution, sampled below with HMC.
def potential(position):
    return 0.5 * (position[0] ** 2 / 4.0 + (position[1] - 0.5 * position[0] ** 2) ** 2)


# One HMC step: draw a momentum, run 10 leapfrog steps, then accept or reject.
def hmc_step(position, key_in):
    momentum_key, accept_key = random.split(key_in)
    initial_momentum = random.normal(momentum_key, position.shape)

    def step(index, state):
        position, momentum = state
        momentum = momentum - 0.1 * jax.grad(potential)(position)
        position = position + 0.2 * momentum
        momentum = momentum - 0.1 * jax.grad(potential)(position)
        return position, momentum

    proposed_position, proposed_momentum = lax.fori_loop(0, 10, step, (position, initial_momentum))
    initial_energy, proposed_energy = potential(position) + 0.5 * jnp.sum(initial_momentum ** 2), potential(proposed_position) + 0.5 * jnp.sum(proposed_momentum ** 2)
    position = jnp.where(jnp.log(random.uniform(accept_key)) < initial_energy - proposed_energy, proposed_position, position)
    return position, position


# One entry per feature to compare between the two backends.
results = {
    "split": random.split(key, 3),
    "uniform": jax.jit(lambda key_in: random.uniform(key_in, (8,)))(key),
    "normal": jax.jit(lambda key_in: random.normal(key_in, (8,)))(key),
    "categorical": jax.jit(lambda key_in: random.categorical(key_in, jnp.log(jnp.array([0.2, 0.3, 0.5])), shape=(8,)))(key),
    "randint": jax.jit(lambda key_in: random.randint(key_in, (8,), 0, 100))(key),
    # TopK (two outputs) ranks the draws.
    "permutation": jax.jit(lambda key_in: random.permutation(key_in, 8))(key),
    "choice without replacement": jax.jit(lambda key_in, p: random.choice(key_in, 6, (3,), replace=False, p=p))(
        key, jnp.array([0.1, 0.2, 0.3, 0.1, 0.2, 0.1])),
    "scan_ys": lax.scan(lambda carry, value: (carry * 0.5 + value, carry), 0.0, jnp.arange(5.0))[1],
    "while": lax.while_loop(lambda state: state < 50.0, lambda state: state * 1.7, 1.0),
    "grad": jax.grad(lambda value: jnp.sum(jnp.sin(value) * value[::-1] ** 2))(jnp.array([0.1, 0.5, 2.0])),
    "hessian": jax.hessian(lambda value: jnp.sum(value ** 3))(jnp.array([1.0, 2.0])),
    "grad_scan": jax.grad(lambda factor: jnp.sum(lax.scan(lambda carry, value: (carry * factor + jnp.sin(value), carry ** 2), 0.0, jnp.arange(5.0))[1]))(0.8),
    # 10 steps: 50 unrolled to more than _plan.UNROLL_LIMIT operations, which jax-js refuses to run.
    "hmc": jax.jit(lambda key_in, initial_position: lax.scan(hmc_step, initial_position, random.split(key_in, 10))[1])(key, jnp.zeros(2)),
}
print(json.dumps({key_in: numpy.asarray(result, dtype=float).round(5).tolist() for key_in, result in results.items()}))
