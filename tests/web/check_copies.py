"""Two values that update each other, in loops that jax-js compiles unrolled: the results, and how long the first call takes.

jax-js 0.1.30 copied the expressions shared by such values, so that compiling took exponentially longer with the
number of steps: 6 leapfrog steps took 0.9 s, 7 steps 6 s, and 8 ran out of memory.

Prints the results as JSON. stderr gets the seconds of the slowest first call.
"""
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy

STEPS = 30
values = numpy.linspace(-1, 1, 10, dtype=numpy.float32)
force = jax.grad(lambda position: -jnp.sum(position**2 / 2 + jnp.cos(position)))


def leapfrog(position, momentum):
    def step(_index, state):
        position, momentum = state
        momentum = momentum + 0.05 * force(position)
        position = position + 0.1 * momentum
        return position, momentum + 0.05 * force(position)

    return jax.lax.fori_loop(0, STEPS, step, (position, momentum))


def pair(x, y):
    for _ in range(STEPS):
        y = y + x
        x = x + y
    return x


def pair_numpy(x, y):  # the same float32 additions, one by one
    for _ in range(STEPS):
        y = y + x
        x = x + y
    return x


results, slowest = {}, 0.0
for name, function, arguments in (("leapfrog", jax.jit(leapfrog), (values, -values)),
                                  ("pair", jax.jit(pair), (values, values / 3))):
    start = time.perf_counter()
    results[name] = function(*arguments)
    slowest = max(slowest, time.perf_counter() - start)
results["pair (NumPy)"] = pair_numpy(values, values / 3)
sys.stderr.write(f"backend: {jax.get_backend().name}\nfirst call: {slowest:.3f} s\n")
print(json.dumps({name: numpy.asarray(result).tolist() for name, result in results.items()}))
