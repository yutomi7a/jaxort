"""Check that jaxort.grad (autodiff by walking the recorded graph backwards) gives the same gradients as real JAX."""
import numpy as np
import pytest

import jaxort
import jaxort.numpy as jnp

from _compare import assert_tree_close

jax = pytest.importorskip("jax")
J = jax.numpy

A = np.array([[0.2, 1.5, -0.3], [2.0, -1.0, 0.7]], np.float32)
V = np.array([0.3, -1.2, 0.8], np.float32)


def cases(n, M):
    return {
        "poly": (lambda x: x ** 3 + 2 * x * x - x, (np.float32(1.3),)),
        "exp_log_trig": (lambda x: n.log(1 + n.exp(x)) * n.sin(x) + n.cos(x) ** 2, (np.float32(0.7),)),
        "vector": (lambda x: n.sum(n.tanh(x) * x), (V,)),
        "matvec": (lambda x: n.sum(n.dot(A, x) ** 2), (V,)),
        "broadcast": (lambda x: n.sum(A * x + x / (A + 3)), (V,)),
        "where": (lambda x: n.sum(n.where(x > 0, x ** 2, -x)), (V,)),
        "max": (lambda x: n.max(x * 2) + n.sum(n.maximum(x, 0.1)), (V,)),
        "logsumexp": (lambda x: M.scipy.special.logsumexp(x * A), (V,)),
        "index_slice": (lambda x: x[0] * x[2] + n.sum(x[1:] ** 2), (V,)),
        "traced_index": (lambda x, i: x[i] ** 2 * x[0], (V, np.int32(2))),
        "stack": (lambda x: n.sum(n.stack([x, x * 2]) ** 2), (V,)),
        "concatenate": (lambda x: n.sum(n.concatenate([x, x[:2]]) * n.arange(5.0)), (V,)),
        "two_args": (lambda x, y: x * n.sin(y) + y ** 2, (np.float32(1.0), np.float32(2.0))),
        "mean_var_std": (lambda x: n.mean(x) * n.var(x) + n.std(x), (V,)),
        "reshape_transpose": (lambda x: n.sum(n.reshape(n.outer(x, x), (9,))[::2] * n.arange(5.0))
                              + n.sum(n.outer(x, V).T ** 2), (V,)),
        "sqrt_div": (lambda x: n.sum(n.sqrt(x * x + 1) / (x * x + 2)), (V,)),
        "nn": (lambda x: n.sum(M.nn.sigmoid(x) + M.nn.softplus(x) + M.nn.log_softmax(x)), (V,)),
        "norm_logpdf": (lambda mu: n.sum(M.scipy.stats.norm.logpdf(V, mu, 2.0)), (np.float32(0.3),)),
        "cumsum": (lambda x: n.sum(n.cumsum(x) ** 2), (V,)),
        "abs_pow": (lambda x: n.sum(n.abs(x) ** 1.5), (V,)),
        "stop_gradient": (lambda x: n.sum(x * M.lax.stop_gradient(x)), (V,)),
        "cond": (lambda x: M.lax.cond(x > 0, lambda y: y ** 2, lambda y: -y ** 3, x), (np.float32(-0.5),)),
        "dict_params": (lambda p: n.sum((p["w"] * V + p["b"]) ** 2), ({"w": np.float32(0.5), "b": np.float32(-0.2)},)),
        "reparameterization": (lambda mu: n.sum((mu + 2 * M.random.normal(M.random.PRNGKey(0), (4,))) ** 2),
                               (np.float32(0.5),)),
    }


NAMES = sorted(cases(jnp, jaxort))


def _pair(name):
    (f, args), (g, _) = cases(jnp, jaxort)[name], cases(J, jax)[name]
    return f, g, args


@pytest.mark.parametrize("name", NAMES)
def test_grad(name):
    f, g, args = _pair(name)
    assert_tree_close(jaxort.grad(f)(*args), jax.grad(g)(*args), tol=1e-4)


@pytest.mark.parametrize("name", NAMES)
def test_jit_value_and_grad(name):
    f, g, args = _pair(name)
    assert_tree_close(jaxort.jit(jaxort.value_and_grad(f))(*args), jax.jit(jax.value_and_grad(g))(*args), tol=1e-4)


def test_argnums_tuple():
    f = lambda n: (lambda x, y: x * n.sin(y) + y ** 2)  # noqa: E731
    args = (np.float32(1.0), np.float32(2.0))
    assert_tree_close(jaxort.grad(f(jnp), argnums=(0, 1))(*args), jax.grad(f(J), argnums=(0, 1))(*args))


def test_higher_order_and_vmap():
    assert_tree_close(jaxort.hessian(lambda x: jnp.sum(jnp.sin(x) * x ** 2))(V),
                      jax.hessian(lambda x: J.sum(J.sin(x) * x ** 2))(V), tol=1e-4)
    assert_tree_close(jaxort.grad(jaxort.grad(lambda x: x ** 4 * jnp.exp(x)))(np.float32(0.5)),
                      jax.grad(jax.grad(lambda x: x ** 4 * J.exp(x)))(0.5), tol=1e-4)
    assert_tree_close(jaxort.vmap(jaxort.grad(lambda x: x ** 3))(V), jax.vmap(jax.grad(lambda x: x ** 3))(V))
    assert_tree_close(jaxort.jacrev(lambda x: jnp.tanh(A @ x))(V), jax.jacrev(lambda x: J.tanh(A @ x))(V), tol=1e-4)


def test_has_aux():
    got = jaxort.grad(lambda x: (jnp.sum(x ** 2), x * 2), has_aux=True)(V)
    assert_tree_close(got, jax.grad(lambda x: (J.sum(x ** 2), x * 2), has_aux=True)(V))


def _hmc(n, M, steps=200):
    R, L = M.random, M.lax

    def U(q):  # banana-shaped 2-D distribution (its -log)
        return 0.5 * (q[0] ** 2 / 4.0 + (q[1] - 0.5 * q[0] ** 2) ** 2)

    def leapfrog(q, p, eps, k):
        def step(i, s):
            q, p = s
            p = p - 0.5 * eps * M.grad(U)(q)
            q = q + eps * p
            p = p - 0.5 * eps * M.grad(U)(q)
            return q, p
        return L.fori_loop(0, k, step, (q, p))

    def hmc_step(q, key):
        k1, k2 = R.split(key)
        p0 = R.normal(k1, q.shape)
        q1, p1 = leapfrog(q, p0, 0.2, 10)
        h0 = U(q) + 0.5 * n.sum(p0 ** 2)
        h1 = U(q1) + 0.5 * n.sum(p1 ** 2)
        q = n.where(n.log(R.uniform(k2)) < h0 - h1, q1, q)
        return q, q

    return lambda key, q0: L.scan(hmc_step, q0, R.split(key, steps))


def test_hmc_matches_jax():
    """HMC using grad inside a loop body. The random numbers also match, so the chain is the same as in JAX."""
    q0 = np.zeros(2, np.float32)
    key = jax.random.PRNGKey(0)
    got = jaxort.jit(_hmc(jnp, jaxort))(np.asarray(key), q0)
    want = jax.jit(_hmc(J, jax))(key, q0)
    assert_tree_close(got, want, tol=1e-3)


XS = np.linspace(0.1, 1, 5).astype(np.float32)


def loop_cases(n, M):
    L = M.lax
    return {
        "fori_pow": (lambda x: L.fori_loop(0, 3, lambda i, y: y * x, 1.0), (np.float32(2.0),)),
        "fori_carry": (lambda x: L.fori_loop(0, 5, lambda i, y: n.sin(y) + 0.1 * i, x), (np.float32(0.7),)),
        "scan_ys": (lambda a: n.sum(L.scan(lambda c, x: (c * a + x, c ** 2), 0.0, XS)[1]), (np.float32(0.8),)),
        "scan_wrt_xs": (lambda xs: L.scan(lambda c, x: (c * 0.9 + n.sin(x), None), 0.0, xs)[0], (XS,)),
        "scan_vector": (lambda w: n.sum(L.scan(lambda c, x: (n.tanh(c * w + x), c), n.zeros(3), XS)[0]), (V,)),
        "scan_int_carry": (lambda a: L.scan(lambda c, x: ((c[0] * a + x, c[1] + 1), c[0]), (1.0, 0), XS)[0][0],
                           (np.float32(0.5),)),
        "scan_reverse": (lambda a: n.sum(L.scan(lambda c, x: (c * a + x, c), 0.0, XS, reverse=True)[1]),
                         (np.float32(0.8),)),
        "nested": (lambda a: L.fori_loop(0, 3, lambda i, y: L.fori_loop(0, 2, lambda j, z: z * a + 0.1, y), 1.0),
                   (np.float32(1.1),)),
        "leapfrog_wrt_step": (lambda eps: n.sum(L.fori_loop(
            0, 10, lambda i, s: (s[0] + eps * s[1], s[1] - eps * M.grad(lambda q: n.sum(q ** 2) / 2)(s[0] + eps * s[1])),
            (V, V[::-1].copy()))[0]), (np.float32(0.1),)),
        "random_walk": (lambda th: n.mean(L.scan(
            lambda x, k: (x + th * (1.0 - x) + 0.1 * M.random.normal(k), x ** 2), 0.0,
            M.random.split(M.random.PRNGKey(0), 200))[1]), (np.float32(0.3),)),
    }


LOOP_NAMES = sorted(loop_cases(jnp, jaxort))


@pytest.mark.parametrize("jit", [True, False], ids=["jit", "eager"])
@pytest.mark.parametrize("name", LOOP_NAMES)
def test_grad_through_loops(name, jit):
    (f, args), (g, _) = loop_cases(jnp, jaxort)[name], loop_cases(J, jax)[name]
    ours, theirs = jaxort.value_and_grad(f), jax.value_and_grad(g)
    if jit:
        ours, theirs = jaxort.jit(ours), jax.jit(theirs)
    assert_tree_close(ours(*args), theirs(*args), tol=1e-4)


def test_hessian_through_loop():
    f = lambda n, M: (lambda x: M.lax.fori_loop(0, 3, lambda i, y: y * x, 1.0))  # noqa: E731
    assert_tree_close(jaxort.hessian(f(jnp, jaxort))(np.float32(2.0)), jax.hessian(f(J, jax))(2.0))


def test_grad_through_while_loop_is_an_error():
    # JAX cannot reverse-differentiate through while_loop either
    with pytest.raises(NotImplementedError):
        jaxort.grad(lambda x: jaxort.lax.while_loop(lambda s: s < 10.0, lambda s: s * x, 1.0))(np.float32(2.0))


def test_int_argument_is_an_error():
    with pytest.raises(TypeError):
        jaxort.grad(lambda i: i * 2.0)(np.int32(3))


def test_recursion():
    """Recursion is unrolled at trace time, so it is differentiable as is (the depth argument is a Python number)."""
    def mk(n_):
        def f(x, n):
            return x if n == 0 else n_.sin(f(x, n - 1)) * x
        return f
    assert_tree_close(jaxort.grad(mk(jnp))(np.float32(0.7), 5), jax.grad(mk(J))(0.7, 5), tol=1e-5)
    assert_tree_close(jaxort.jit(jaxort.grad(mk(jnp)), static_argnums=1)(np.float32(0.7), 5),
                      jax.grad(mk(J))(0.7, 5), tol=1e-5)
