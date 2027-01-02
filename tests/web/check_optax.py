"""optax 0.2.9 (ADR 0003) on jax-js: training steps of optax.adam, compared with tests/web/expected/.

Run with JAXORT_WITH_OPTAX=1, which installs optax's wheel, checked against its SHA-256 (run_pyodide.mjs). The same
script runs on real JAX with optax installed; on 2027-01-02 it agreed within a few float32 ulps (Adam divides by a
square root).
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy
import optax

# real JAX has no get_backend
sys.stderr.write(f"backend: {jax.get_backend().name if hasattr(jax, 'get_backend') else jax.default_backend()}\n")

# A least-squares fit of y = x @ w + b, with a pytree of parameters.
features = numpy.array([[1.0, 2.0, -1.0], [0.5, -1.5, 2.0], [-2.0, 0.25, 1.0], [3.0, 1.0, 0.5]], numpy.float32)
targets = numpy.array([1.0, -2.0, 0.5, 3.0], numpy.float32)
initial = {"w": numpy.zeros(3, numpy.float32), "b": numpy.float32(0.0)}


def loss(params):
    return jnp.mean((features @ params["w"] + params["b"] - targets) ** 2)


optimizer = optax.adam(0.1)


@jax.jit
def step(params, state):
    value, grads = jax.value_and_grad(loss)(params)
    updates, state = optimizer.update(grads, state, params)
    return optax.apply_updates(params, updates), state, value


def as_lists(tree):
    return jax.tree.map(lambda leaf: numpy.asarray(leaf).tolist(), tree)


params, state = initial, optimizer.init(initial)
losses = []
for _ in range(30):
    params, state, value = step(params, state)
    losses.append(float(value))


# The same 30 steps as one scan, the optimizer state a loop carry.
@jax.jit
def train(params):
    def body(carry, _):
        params, state = carry
        params, state, value = step(params, state)
        return (params, state), value

    (params, state), values = jax.lax.scan(body, (params, optimizer.init(params)), None, length=30)
    return params, state, values


scanned_params, scanned_state, scanned_losses = train(initial)
results = {
    "losses": losses,
    "params": as_lists(params),
    "count": numpy.asarray(state[0].count).tolist(),  # adam is chain(scale_by_adam, scale): ScaleByAdamState first
    "mu": as_lists(state[0].mu),
    "nu": as_lists(state[0].nu),
    "state types": [type(part).__name__ for part in state],
    "scan losses": numpy.asarray(scanned_losses).tolist(),
    "scan params": as_lists(scanned_params),
    "scan count": numpy.asarray(scanned_state[0].count).tolist(),
}
print(json.dumps(results))
