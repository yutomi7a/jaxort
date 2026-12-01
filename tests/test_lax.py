"""Check that jaxort.lax control flow (recorded as ONNX Loop / where) gives the same results as real JAX."""
import numpy as np
import pytest

import jaxort
import jaxort.lax as jl
import jaxort.numpy as jnp
import jaxort.random as jr

from _compare import assert_tree_close

jax = pytest.importorskip("jax")
J, L, R = jax.numpy, jax.lax, jax.random

XS = np.linspace(0, 1, 5).astype(np.float32)
KEY = np.asarray(R.PRNGKey(0))

# name: (function taking np, lax, random and returning a function, arguments)
CASES = {
    "scan_cumsum": (lambda n, l, r: lambda xs: l.scan(lambda c, x: (c + x, c * x), 0.0, xs), (XS,)),
    "scan_pytree": (lambda n, l, r: lambda a, xs: l.scan(
        lambda c, x: ((c[0] + x * a, c[1] * 2), {"y": c[0], "z": x}), (a, 1.0), xs), (np.float32(0.5), XS)),
    "scan_reverse": (lambda n, l, r: lambda xs: l.scan(lambda c, x: (c * 0.5 + x, c), 0.0, xs, reverse=True), (XS,)),
    "scan_length": (lambda n, l, r: lambda a: l.scan(lambda c, _: (c * a, c), 1.0, None, length=4), (np.float32(1.5),)),
    "scan_vector_carry": (lambda n, l, r: lambda v: l.scan(lambda c, x: (c + x * v, n.sum(c)), n.zeros(3), XS),
                          (np.arange(3, dtype=np.float32),)),
    "fori_loop": (lambda n, l, r: lambda a: l.fori_loop(0, 10, lambda i, v: v * a + i, 1.0), (np.float32(0.9),)),
    "fori_loop_traced_bounds": (lambda n, l, r: lambda m: l.fori_loop(0, m, lambda i, v: v + i, 0), (np.int32(7),)),
    "while_loop": (lambda n, l, r: lambda a: l.while_loop(lambda s: s[0] < 100.0, lambda s: (s[0] * a, s[1] + 1), (1.0, 0)),
                   (np.float32(1.7),)),
    "cond": (lambda n, l, r: lambda x: l.cond(x > 0, lambda y: y * 2, lambda y: -y, x), (np.float32(-3.0),)),
    "cond_tuple": (lambda n, l, r: lambda x: l.cond(x > 0, lambda y: (y * 2, y), lambda y: (-y, y + 1), x), (np.float32(3.0),)),
    "switch": (lambda n, l, r: lambda i, x: l.switch(i, [lambda y: y, lambda y: y * 10, lambda y: -y], x),
               (np.int32(1), np.float32(2.0))),
    "map": (lambda n, l, r: lambda xs: l.map(lambda x: x ** 2 + 1, xs), (XS,)),
    "random_walk": (lambda n, l, r: lambda k: l.scan(lambda c, k2: (c + r.normal(k2), c), 0.0, r.split(k, 6)), (KEY,)),
    "fori_loop_key": (lambda n, l, r: lambda k: l.fori_loop(
        0, 5, lambda i, s: (r.split(s[0])[0], s[1] + r.uniform(r.split(s[0])[1])), (k, 0.0)), (KEY,)),
    "nested": (lambda n, l, r: lambda a: l.fori_loop(
        0, 3, lambda i, v: l.fori_loop(0, 4, lambda j, w: w + a * i * j, v), 0.0), (np.float32(1.0),)),
}


@pytest.mark.parametrize("jit", [True, False], ids=["jit", "eager"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_jax(name, jit):
    mk, args = CASES[name]
    ours, theirs = mk(jnp, jl, jr), mk(J, L, R)
    if jit:
        ours, theirs = jaxort.jit(ours), jax.jit(theirs)
    assert_tree_close(ours(*args), theirs(*args), tol=1e-5)


VMAP = {
    "scan": lambda n, l: lambda a: l.scan(lambda c, x: (c * a + x, c), 0.0, XS),
    "while_loop": lambda n, l: lambda a: l.while_loop(lambda s: s < 10.0, lambda s: s * a, 1.0),
    "cond": lambda n, l: lambda x: l.cond(x > 1, lambda y: y * 2, lambda y: -y, x),
}


@pytest.mark.parametrize("name", sorted(VMAP))
def test_vmap(name):
    xs = np.array([1.2, 1.5, 3.0], np.float32)  # greater than 1 so that while_loop terminates
    assert_tree_close(jaxort.vmap(VMAP[name](jnp, jl))(xs), jax.vmap(VMAP[name](J, L))(xs))


def test_loop_is_one_onnx_node():
    f = jaxort.jit(lambda a: jl.fori_loop(0, 1000, lambda i, v: v * a, 1.0))
    model = f.export_onnx(np.float32(1.0))
    assert b"Loop" in model
    before = jaxort.STATS["nodes"]
    f(np.float32(0.999))
    assert jaxort.STATS["nodes"] == before  # the second call does not re-record


def test_carry_shape_change_is_an_error():
    with pytest.raises(TypeError):
        jaxort.jit(lambda a: jl.fori_loop(0, 3, lambda i, v: jnp.stack([v, v]), a))(np.float32(1.0))
