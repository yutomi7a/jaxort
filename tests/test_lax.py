"""Check that jaxort.lax control flow (recorded as ONNX Loop / where) gives the same results as real JAX."""
from collections.abc import Callable

import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.lax as jaxort_lax
import jaxort.numpy as jnp
import jaxort.random as jaxort_random

jax = pytest.importorskip("jax")
real_jnp, real_lax, real_random = jax.numpy, jax.lax, jax.random

SEQUENCE = np.linspace(0, 1, 5).astype(np.float32)
KEY = np.asarray(real_random.PRNGKey(0))

# name: (function taking np, lax, random and returning a function, arguments)
CASES: dict[str, tuple[Callable, tuple]] = {
    # scan: single carry, pytree carry and outputs, reverse, no xs, vector carry.
    "scan_cumsum": (lambda xnp, lax_impl, random_impl: lambda values: lax_impl.scan(lambda carry, value: (carry + value, carry * value), 0.0, values), (SEQUENCE,)),
    "scan_pytree": (lambda xnp, lax_impl, random_impl: lambda factor, values: lax_impl.scan(
        lambda carry, value: ((carry[0] + value * factor, carry[1] * 2), {"y": carry[0], "z": value}), (factor, 1.0), values), (np.float32(0.5), SEQUENCE)),
    "scan_reverse": (lambda xnp, lax_impl, random_impl: lambda values: lax_impl.scan(lambda carry, value: (carry * 0.5 + value, carry), 0.0, values, reverse=True), (SEQUENCE,)),
    "scan_length": (lambda xnp, lax_impl, random_impl: lambda factor: lax_impl.scan(lambda carry, _: (carry * factor, carry), 1.0, None, length=4), (np.float32(1.5),)),
    "scan_vector_carry": (lambda xnp, lax_impl, random_impl: lambda vec: lax_impl.scan(lambda carry, value: (carry + value * vec, xnp.sum(carry)), xnp.zeros(3), SEQUENCE),
                          (np.arange(3, dtype=np.float32),)),
    # Loops with constant bounds, a traced bound, and a data-dependent stop condition.
    "fori_loop": (lambda xnp, lax_impl, random_impl: lambda factor: lax_impl.fori_loop(0, 10, lambda index, vec: vec * factor + index, 1.0), (np.float32(0.9),)),
    "fori_loop_traced_bounds": (lambda xnp, lax_impl, random_impl: lambda bound: lax_impl.fori_loop(0, bound, lambda index, vec: vec + index, 0), (np.int32(7),)),
    "while_loop": (lambda xnp, lax_impl, random_impl: lambda factor: lax_impl.while_loop(lambda state: state[0] < 100.0, lambda state: (state[0] * factor, state[1] + 1), (1.0, 0)),
                   (np.float32(1.7),)),
    # Branching with a traced predicate or index.
    "cond": (lambda xnp, lax_impl, random_impl: lambda value: lax_impl.cond(value > 0, lambda other: other * 2, lambda other: -other, value), (np.float32(-3.0),)),
    "cond_tuple": (lambda xnp, lax_impl, random_impl: lambda value: lax_impl.cond(value > 0, lambda other: (other * 2, other), lambda other: (-other, other + 1), value), (np.float32(3.0),)),
    "switch": (lambda xnp, lax_impl, random_impl: lambda index, value: lax_impl.switch(index, [lambda other: other, lambda other: other * 10, lambda other: -other], value),
               (np.int32(1), np.float32(2.0))),
    # Mapping, random keys carried through loops, and a loop inside a loop.
    "map": (lambda xnp, lax_impl, random_impl: lambda values: lax_impl.map(lambda value: value ** 2 + 1, values), (SEQUENCE,)),
    "random_walk": (lambda xnp, lax_impl, random_impl: lambda key: lax_impl.scan(lambda carry, subkey: (carry + random_impl.normal(subkey), carry), 0.0, random_impl.split(key, 6)), (KEY,)),
    "fori_loop_key": (lambda xnp, lax_impl, random_impl: lambda key: lax_impl.fori_loop(
        0, 5, lambda index, state: (random_impl.split(state[0])[0], state[1] + random_impl.uniform(random_impl.split(state[0])[1])), (key, 0.0)), (KEY,)),
    "nested": (lambda xnp, lax_impl, random_impl: lambda factor: lax_impl.fori_loop(
        0, 3, lambda index, vec: lax_impl.fori_loop(0, 4, lambda inner_index, inner_value: inner_value + factor * index * inner_index, vec), 0.0), (np.float32(1.0),)),
}


# Every case both under jit and eagerly.
@pytest.mark.parametrize("jit", [True, False], ids=["jit", "eager"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_jax(name, jit):
    make_func, args = CASES[name]
    ours, theirs = make_func(jnp, jaxort_lax, jaxort_random), make_func(real_jnp, real_lax, real_random)
    if jit:
        ours, theirs = jaxort.jit(ours), jax.jit(theirs)
    assert_tree_close(ours(*args), theirs(*args), tol=1e-5)


# Control flow under vmap, where batch elements may take different paths.
VMAP = {
    "scan": lambda xnp, lax_impl: lambda factor: lax_impl.scan(lambda carry, value: (carry * factor + value, carry), 0.0, SEQUENCE),
    "while_loop": lambda xnp, lax_impl: lambda factor: lax_impl.while_loop(lambda state: state < 10.0, lambda state: state * factor, 1.0),
    "cond": lambda xnp, lax_impl: lambda value: lax_impl.cond(value > 1, lambda other: other * 2, lambda other: -other, value),
}


@pytest.mark.parametrize("name", sorted(VMAP))
def test_vmap(name):
    values = np.array([1.2, 1.5, 3.0], np.float32)  # greater than 1 so that while_loop terminates
    assert_tree_close(jaxort.vmap(VMAP[name](jnp, jaxort_lax))(values), jax.vmap(VMAP[name](real_jnp, real_lax))(values))


# The graph must not be unrolled, and a second call must reuse it.
def test_loop_is_one_onnx_node():
    func = jaxort.jit(lambda factor: jaxort_lax.fori_loop(0, 1000, lambda index, vec: vec * factor, 1.0))
    model = func.export_onnx(np.float32(1.0))
    assert b"Loop" in model
    before = jaxort.STATS["nodes"]
    func(np.float32(0.999))
    assert jaxort.STATS["nodes"] == before  # the second call does not re-record


def test_carry_shape_change_is_an_error():
    with pytest.raises(TypeError):
        jaxort.jit(lambda factor: jaxort_lax.fori_loop(0, 3, lambda index, vec: jnp.stack([vec, vec]), factor))(np.float32(1.0))


# A Python int or float as initial carry is weakly typed: JAX promotes it to the dtype that the body gives it, and
# traces the body again. jaxort kept it int32 and cast every new carry back, so fori_loop(0, 3, c + 1.5, 0) was 3
# instead of 4.5, silently. Python bools are not weak, and the second pass must give every carry its dtype.
WEAK_CARRIES = {
    "fori_loop_int_to_float": lambda lax, v: lax.fori_loop(0, 3, lambda i, c: c + v, 0),
    "fori_loop_float_stays": lambda lax, v: lax.fori_loop(0, 3, lambda i, c: c * v, 1.0),
    "fori_loop_int_stays": lambda lax, v: lax.fori_loop(0, 3, lambda i, c: c + i, 0),
    "fori_loop_no_iterations": lambda lax, v: lax.fori_loop(2, 2, lambda i, c: c + v, 0),
    "fori_loop_traced_bound": lambda lax, v: lax.fori_loop(0, (v * 2).astype(np.int32), lambda i, c: c + v, 0),
    "scan": lambda lax, v: lax.scan(lambda c, x: (c + x * v, c), 0, np.arange(3, dtype=np.float32)),
    "while_loop": lambda lax, v: lax.while_loop(lambda c: c < 5, lambda c: c + v, 0),
    "tuple_partly_weak": lambda lax, v: lax.fori_loop(0, 3, lambda i, c: (c[0] + v, c[1] + 1), (0, 0)),
    "list": lambda lax, v: lax.fori_loop(0, 3, lambda i, c: [c[0] * v], [1]),
    "python_float_to_int_body": lambda lax, v: lax.fori_loop(0, 3, lambda i, c: c + 1, 0.5),
}


@pytest.mark.parametrize("jit", [True, False], ids=["jit", "eager"])
@pytest.mark.parametrize("name", WEAK_CARRIES)
def test_weak_carries_are_promoted(name, jit):
    def run(module):
        function = lambda v: WEAK_CARRIES[name](module.lax, v)
        return (module.jit(function) if jit else function)(np.float32(1.5))
    got, expected = run(jaxort), run(jax)
    assert [np.asarray(leaf).dtype for leaf in jax.tree_util.tree_leaves(got)] == \
           [np.asarray(leaf).dtype for leaf in jax.tree_util.tree_leaves(expected)]
    assert_tree_close(got, expected, exact=True)


# A body that changes the dtype of a strongly typed carry (a NumPy or jnp value, a Python bool), or that turns a weak
# carry into a dtype it cannot be promoted to, is an error in JAX; jaxort cast it back silently.
STRONG_CARRIES = {
    "numpy_int32": lambda lax, v: lax.fori_loop(0, 3, lambda i, c: c + v, np.int32(0)),
    "python_bool": lambda lax, v: lax.fori_loop(0, 3, lambda i, c: c + v, True),
    "jnp_array": lambda lax, v: lax.fori_loop(0, 3, lambda i, c: c + v, np.zeros(2, np.int32)),
    "weak_float_to_int": lambda lax, v: lax.fori_loop(0, 3, lambda i, c: (c * 0).astype(np.int32), 0.5),
    "weak_int_to_bool": lambda lax, v: lax.fori_loop(0, 3, lambda i, c: c > v, 0),
    "body_returns_python_int": lambda lax, v: lax.fori_loop(0, 3, lambda i, c: 0, v),
    "scan": lambda lax, v: lax.scan(lambda c, x: (c + x * v, c), np.int32(0), np.arange(3, dtype=np.float32)),
    "while_loop": lambda lax, v: lax.while_loop(lambda c: c < 5, lambda c: c + v, np.int32(0)),
}


@pytest.mark.parametrize("name", STRONG_CARRIES)
def test_carry_dtype_changes_are_errors(name):
    message = "while_loop body" if name == "while_loop" else "scan body"
    with pytest.raises(TypeError, match=f"{message} function carry input and carry output must have equal types"):
        jax.jit(lambda v: STRONG_CARRIES[name](jax.lax, v))(np.float32(1.5))
    with pytest.raises(TypeError, match=f"{message} function carry input and carry output must have equal types"):
        jaxort.jit(lambda v: STRONG_CARRIES[name](jaxort.lax, v))(np.float32(1.5))


# A loop body must return its state with the structure it was given.
@pytest.mark.parametrize("what, loop", [
    ("scan: carry", lambda value: jaxort_lax.scan(lambda carry, _: ((carry, carry), None), value, None, length=3)),
    ("fori_loop: value", lambda value: jaxort_lax.fori_loop(0, 3, lambda index, state: (state, state), value)),
    ("while_loop: value", lambda value: jaxort_lax.while_loop(lambda state: state < 3, lambda state: (state, state), value)),
])
def test_loop_structure_change_is_an_error(what, loop):
    with pytest.raises(TypeError, match=f"{what} structure changed"):
        jaxort.jit(loop)(np.float32(1.0))


# A state without arrays gives nothing to record: the loops run in Python, outside jit and inside a trace.
@pytest.mark.parametrize("jit", [False, True])
def test_loops_without_array_state(jit):
    visited = []

    def loops(state):
        jaxort_lax.fori_loop(2, 5, lambda index, value: (visited.append(int(index)), value)[1], state)
        keep_going = iter([True, True, False])
        jaxort_lax.while_loop(lambda value: next(keep_going), lambda value: (visited.append("while"), value)[1], state)
        jaxort_lax.scan(lambda carry, _: (visited.append("scan"), (carry, None))[1], state, None, length=2)
        return state

    (jaxort.jit(loops) if jit else loops)(())
    assert visited == [2, 3, 4, "while", "while", "scan", "scan"]
