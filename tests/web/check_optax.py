"""optax 0.2.9 (ADR 0003) on jax-js: training steps of adam, adamw and sgd, compared with tests/web/expected/.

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
STEPS = 30


def loss(params):
    return jnp.mean((features @ params["w"] + params["b"] - targets) ** 2)


def as_lists(tree):
    return jax.tree.map(lambda leaf: numpy.asarray(leaf).tolist(), tree)


def train(optimizer):
    """STEPS steps, one jitted call each, and the same steps as one scan with the optimizer state as the carry."""
    @jax.jit
    def step(params, state):
        value, grads = jax.value_and_grad(loss)(params)
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state, value

    params, state = initial, optimizer.init(initial)
    losses = []
    for _ in range(STEPS):
        params, state, value = step(params, state)
        losses.append(float(value))

    @jax.jit
    def scanned(params):
        def body(carry, _):
            params, state, value = step(*carry)
            return (params, state), value

        return jax.lax.scan(body, (params, optimizer.init(params)), None, length=STEPS)

    (scan_params, scan_state), scan_losses = scanned(initial)
    return {  # in key order, as the snapshots are
        "losses": losses,
        "params": as_lists(params),
        "scan losses": numpy.asarray(scan_losses).tolist(),
        "scan params": as_lists(scan_params),
        "scan state": as_lists(jax.tree.leaves(scan_state)),
        "state": as_lists(jax.tree.leaves(state)),  # counts, moments and momentum traces, in tree order
        "state types": [type(part).__name__ for part in state],
    }


optimizers = {
    "adam": optax.adam(0.1),
    "adamw": optax.adamw(0.1, weight_decay=0.05),  # adam with decoupled weight decay
    "sgd": optax.sgd(0.02),
    "sgd momentum": optax.sgd(0.02, momentum=0.9),  # a momentum trace in the state
}
print(json.dumps({name: train(optimizers[name]) for name in sorted(optimizers)}))
