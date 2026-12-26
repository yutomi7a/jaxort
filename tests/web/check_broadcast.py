"""Tables that are broadcast to a large grid (as memo models do), on jax-js: the results, and that the tables are computed once.

Prints the results as JSON. In Pyodide, stderr gets how many times longer a run takes than one that is given the table.
"""
import json
import statistics
import sys
import time

import jax
import jax.numpy as jnp
import numpy

SIZE = 300
values = numpy.linspace(-1, 1, SIZE, dtype=numpy.float32)


def make_table(x):
    for _ in range(4):
        x = jnp.tanh(jnp.exp(jnp.sin(x)) / 2)
    return x


def sum_products(table, other):
    # Reshaped, as memo does: indexing with None is recorded as a Gather, whose result jax-js always stores.
    return (table.reshape(SIZE, 1, 1) * other.reshape(1, SIZE, 1) * jnp.arange(1.0, 11.0)).sum(axis=(0, 2))


whole = jax.jit(lambda x, other: sum_products(make_table(x), other))
given_table = jax.jit(sum_products)
# A value that is stored and also a result, itself and through a view.
also_result = jax.jit(lambda x, other: (make_table(x), make_table(x).reshape(1, SIZE), sum_products(make_table(x), other)))


def seconds(function, *arguments):
    start = time.perf_counter()
    function(*arguments)
    return time.perf_counter() - start


table = numpy.asarray(jax.jit(make_table)(values))
results = {"whole": whole(values, values), "given_table": given_table(table, values)}
results |= {f"also_result {index}": result for index, result in enumerate(also_result(values, values))}
ratio = statistics.median(seconds(whole, values, values) for _ in range(9)) / statistics.median(
    seconds(given_table, table, values) for _ in range(9))
sys.stderr.write(f"backend: {jax.get_backend().name}\nratio: {ratio:.2f}\n")  # ty: ignore[missing-attribute]
print(json.dumps({name: numpy.asarray(result).tolist() for name, result in results.items()}))
