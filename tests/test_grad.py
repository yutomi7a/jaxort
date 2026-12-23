"""Check that jaxort.grad (autodiff by walking the recorded graph backwards) gives the same gradients as real JAX."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")
real_jnp = jax.numpy

MATRIX = np.array([[0.2, 1.5, -0.3], [2.0, -1.0, 0.7]], np.float32)
VECTOR = np.array([0.3, -1.2, 0.8], np.float32)


# The same expressions are built for jaxort and for JAX: `n` is the numpy module and
# `jax_impl` the top-level package. Each entry is (function, arguments).
def cases(n, jax_impl):
    return {
        "poly": (lambda value: value ** 3 + 2 * value * value - value, (np.float32(1.3),)),
        "exp_log_trig": (lambda value: n.log(1 + n.exp(value)) * n.sin(value) + n.cos(value) ** 2, (np.float32(0.7),)),
        "vector": (lambda value: n.sum(n.tanh(value) * value), (VECTOR,)),
        "matvec": (lambda value: n.sum(n.dot(MATRIX, value) ** 2), (VECTOR,)),
        "broadcast": (lambda value: n.sum(MATRIX * value + value / (MATRIX + 3)), (VECTOR,)),
        "where": (lambda value: n.sum(n.where(value > 0, value ** 2, -value)), (VECTOR,)),
        "max": (lambda value: n.max(value * 2) + n.sum(n.maximum(value, 0.1)), (VECTOR,)),
        "logsumexp": (lambda value: jax_impl.scipy.special.logsumexp(value * MATRIX), (VECTOR,)),
        "index_slice": (lambda value: value[0] * value[2] + n.sum(value[1:] ** 2), (VECTOR,)),
        "traced_index": (lambda value, index: value[index] ** 2 * value[0], (VECTOR, np.int32(2))),
        "stack": (lambda value: n.sum(n.stack([value, value * 2]) ** 2), (VECTOR,)),
        "concatenate": (lambda value: n.sum(n.concatenate([value, value[:2]]) * n.arange(5.0)), (VECTOR,)),
        "two_args": (lambda value, other: value * n.sin(other) + other ** 2, (np.float32(1.0), np.float32(2.0))),
        "mean_var_std": (lambda value: n.mean(value) * n.var(value) + n.std(value), (VECTOR,)),
        "reshape_transpose": (lambda value: n.sum(n.reshape(n.outer(value, value), (9,))[::2] * n.arange(5.0))
                              + n.sum(n.outer(value, VECTOR).T ** 2), (VECTOR,)),
        "sqrt_div": (lambda value: n.sum(n.sqrt(value * value + 1) / (value * value + 2)), (VECTOR,)),
        "nn": (lambda value: n.sum(jax_impl.nn.sigmoid(value) + jax_impl.nn.softplus(value) + jax_impl.nn.log_softmax(value)), (VECTOR,)),
        "norm_logpdf": (lambda mean: n.sum(jax_impl.scipy.stats.norm.logpdf(VECTOR, mean, 2.0)), (np.float32(0.3),)),
        "cumsum": (lambda value: n.sum(n.cumsum(value) ** 2), (VECTOR,)),
        "log1p_expm1": (lambda value: n.sum(n.log1p(value * 1e-3) + n.expm1(value) * n.log1p(value ** 2)), (VECTOR,)),
        "abs_pow": (lambda value: n.sum(n.abs(value) ** 1.5), (VECTOR,)),
        "stop_gradient": (lambda value: n.sum(value * jax_impl.lax.stop_gradient(value)), (VECTOR,)),
        "cond": (lambda value: jax_impl.lax.cond(value > 0, lambda other: other ** 2, lambda other: -other ** 3, value), (np.float32(-0.5),)),
        "dict_params": (lambda momentum: n.sum((momentum["w"] * VECTOR + momentum["b"]) ** 2), ({"w": np.float32(0.5), "b": np.float32(-0.2)},)),
        "reparameterization": (lambda mean: n.sum((mean + 2 * jax_impl.random.normal(jax_impl.random.PRNGKey(0), (4,))) ** 2),
                               (np.float32(0.5),)),
    }


NAMES = sorted(cases(jnp, jaxort))


# (jaxort function, JAX function, arguments) for one case.
def _pair(name):
    (func, args), (real_func, _) = cases(jnp, jaxort)[name], cases(real_jnp, jax)[name]
    return func, real_func, args


# Gradient outside jit.
@pytest.mark.parametrize("name", NAMES)
def test_grad(name):
    func, real_func, args = _pair(name)
    assert_tree_close(jaxort.grad(func)(*args), jax.grad(real_func)(*args), tol=1e-4)


# Value and gradient together, under jit.
@pytest.mark.parametrize("name", NAMES)
def test_jit_value_and_grad(name):
    func, real_func, args = _pair(name)
    assert_tree_close(jaxort.jit(jaxort.value_and_grad(func))(*args), jax.jit(jax.value_and_grad(real_func))(*args), tol=1e-4)


# Gradients with respect to several arguments at once.
def test_argnums_tuple():
    func = lambda n: (lambda value, other: value * n.sin(other) + other ** 2)
    args = (np.float32(1.0), np.float32(2.0))
    assert_tree_close(jaxort.grad(func(jnp), argnums=(0, 1))(*args), jax.grad(func(real_jnp), argnums=(0, 1))(*args))


# hessian, grad of grad, vmap of grad and a Jacobian.
def test_higher_order_and_vmap():
    assert_tree_close(jaxort.hessian(lambda value: jnp.sum(jnp.sin(value) * value ** 2))(VECTOR),
                      jax.hessian(lambda value: real_jnp.sum(real_jnp.sin(value) * value ** 2))(VECTOR), tol=1e-4)
    assert_tree_close(jaxort.grad(jaxort.grad(lambda value: value ** 4 * jnp.exp(value)))(np.float32(0.5)),
                      jax.grad(jax.grad(lambda value: value ** 4 * real_jnp.exp(value)))(0.5), tol=1e-4)
    assert_tree_close(jaxort.vmap(jaxort.grad(lambda value: value ** 3))(VECTOR), jax.vmap(jax.grad(lambda value: value ** 3))(VECTOR))
    assert_tree_close(jaxort.jacrev(lambda value: jnp.tanh(MATRIX @ value))(VECTOR), jax.jacrev(lambda value: real_jnp.tanh(MATRIX @ value))(VECTOR), tol=1e-4)


# grad of a function that vmaps over constants with a traced unmapped argument (per-example losses),
# inside scan: vmap's batch-folding Reshapes must be undone with the operand's own batch size.
def test_grad_through_vmap_with_unmapped_traced():
    data = np.linspace(-1, 1, 12, dtype=np.float32).reshape(6, 2)

    def make(jax_impl, jnp_impl):
        def loss(w):
            return jnp_impl.mean(jax_impl.vmap(lambda w, x: jnp_impl.sum(w * x) ** 2, in_axes=(None, 0))(w, data))

        def train(w):
            def step(w, _):
                value, g = jax_impl.value_and_grad(loss)(w)
                return w - 0.1 * g, value
            return jax_impl.lax.scan(step, w, None, length=5)
        return jax_impl.jit(train)
    w0 = np.array([0.5, -0.3], np.float32)
    assert_tree_close(make(jaxort, jnp)(w0), make(jax, real_jnp)(w0), tol=1e-5)


# Auxiliary output is returned alongside the gradient and is not differentiated.
def test_has_aux():
    got = jaxort.grad(lambda value: (jnp.sum(value ** 2), value * 2), has_aux=True)(VECTOR)
    assert_tree_close(got, jax.grad(lambda value: (real_jnp.sum(value ** 2), value * 2), has_aux=True)(VECTOR))


# Hamiltonian Monte Carlo: scan over steps, an inner fori_loop (leapfrog) calling grad, and a
# Metropolis accept / reject.
def _hmc(n, jax_impl, steps=200):
    random_impl, lax_impl = jax_impl.random, jax_impl.lax

    def potential(position):  # banana-shaped 2-D distribution (its -log)
        return 0.5 * (position[0] ** 2 / 4.0 + (position[1] - 0.5 * position[0] ** 2) ** 2)

    def leapfrog(position, momentum, step_size, key_or_steps):
        def step(index, state):
            position, momentum = state
            momentum = momentum - 0.5 * step_size * jax_impl.grad(potential)(position)
            position = position + step_size * momentum
            momentum = momentum - 0.5 * step_size * jax_impl.grad(potential)(position)
            return position, momentum
        return lax_impl.fori_loop(0, key_or_steps, step, (position, momentum))

    def hmc_step(position, key):
        momentum_key, accept_key = random_impl.split(key)
        initial_momentum = random_impl.normal(momentum_key, position.shape)
        proposed_position, proposed_momentum = leapfrog(position, initial_momentum, 0.2, 10)
        initial_energy = potential(position) + 0.5 * n.sum(initial_momentum ** 2)
        proposed_energy = potential(proposed_position) + 0.5 * n.sum(proposed_momentum ** 2)
        position = n.where(n.log(random_impl.uniform(accept_key)) < initial_energy - proposed_energy, proposed_position, position)
        return position, position

    return lambda key, initial_position: lax_impl.scan(hmc_step, initial_position, random_impl.split(key, steps))


def test_hmc_matches_jax():
    """HMC using grad inside a loop body. The random numbers also match, so the chain is the same as in JAX."""
    initial_position = np.zeros(2, np.float32)
    key = jax.random.PRNGKey(0)
    got = jaxort.jit(_hmc(jnp, jaxort))(np.asarray(key), initial_position)
    want = jax.jit(_hmc(real_jnp, jax))(key, initial_position)
    assert_tree_close(got, want, tol=1e-3)


SEQUENCE = np.linspace(0.1, 1, 5).astype(np.float32)


# Functions whose gradient has to go through an ONNX Loop.
def loop_cases(n, jax_impl):
    lax_impl = jax_impl.lax
    return {
        "fori_pow": (lambda value: lax_impl.fori_loop(0, 3, lambda index, other: other * value, 1.0), (np.float32(2.0),)),
        "fori_carry": (lambda value: lax_impl.fori_loop(0, 5, lambda index, other: n.sin(other) + 0.1 * index, value), (np.float32(0.7),)),
        "scan_ys": (lambda factor: n.sum(lax_impl.scan(lambda carry, value: (carry * factor + value, carry ** 2), 0.0, SEQUENCE)[1]), (np.float32(0.8),)),
        "scan_wrt_xs": (lambda values: lax_impl.scan(lambda carry, value: (carry * 0.9 + n.sin(value), None), 0.0, values)[0], (SEQUENCE,)),
        "scan_vector": (lambda weight: n.sum(lax_impl.scan(lambda carry, value: (n.tanh(carry * weight + value), carry), n.zeros(3), SEQUENCE)[0]), (VECTOR,)),
        "scan_int_carry": (lambda factor: lax_impl.scan(lambda carry, value: ((carry[0] * factor + value, carry[1] + 1), carry[0]), (1.0, 0), SEQUENCE)[0][0],
                           (np.float32(0.5),)),
        "scan_reverse": (lambda factor: n.sum(lax_impl.scan(lambda carry, value: (carry * factor + value, carry), 0.0, SEQUENCE, reverse=True)[1]),
                         (np.float32(0.8),)),
        "nested": (lambda factor: lax_impl.fori_loop(0, 3, lambda index, other: lax_impl.fori_loop(0, 2, lambda inner_index, inner_value: inner_value * factor + 0.1, other), 1.0),
                   (np.float32(1.1),)),
        "leapfrog_wrt_step": (lambda step_size: n.sum(lax_impl.fori_loop(
            0, 10, lambda index, state: (state[0] + step_size * state[1], state[1] - step_size * jax_impl.grad(lambda position: n.sum(position ** 2) / 2)(state[0] + step_size * state[1])),
            (VECTOR, VECTOR[::-1].copy()))[0]), (np.float32(0.1),)),
        "random_walk": (lambda theta: n.mean(lax_impl.scan(
            lambda value, key_or_steps: (value + theta * (1.0 - value) + 0.1 * jax_impl.random.normal(key_or_steps), value ** 2), 0.0,
            jax_impl.random.split(jax_impl.random.PRNGKey(0), 200))[1]), (np.float32(0.3),)),
    }


LOOP_NAMES = sorted(loop_cases(jnp, jaxort))


# Each loop case both under jit and eagerly.
@pytest.mark.parametrize("jit", [True, False], ids=["jit", "eager"])
@pytest.mark.parametrize("name", LOOP_NAMES)
def test_grad_through_loops(name, jit):
    (func, args), (real_func, _) = loop_cases(jnp, jaxort)[name], loop_cases(real_jnp, jax)[name]
    ours, theirs = jaxort.value_and_grad(func), jax.value_and_grad(real_func)
    if jit:
        ours, theirs = jaxort.jit(ours), jax.jit(theirs)
    assert_tree_close(ours(*args), theirs(*args), tol=1e-4)


# Second derivative through a loop (differentiates the reverse loop).
def test_hessian_through_loop():
    func = lambda n, jax_impl: (lambda value: jax_impl.lax.fori_loop(0, 3, lambda index, other: other * value, 1.0))
    assert_tree_close(jaxort.hessian(func(jnp, jaxort))(np.float32(2.0)), jax.hessian(func(real_jnp, jax))(2.0))


def test_grad_through_while_loop_is_an_error():
    # JAX cannot reverse-differentiate through while_loop either
    with pytest.raises(NotImplementedError):
        jaxort.grad(lambda value: jaxort.lax.while_loop(lambda state: state < 10.0, lambda state: state * value, 1.0))(np.float32(2.0))


# Differentiating with respect to an integer is rejected, as in JAX.
def test_int_argument_is_an_error():
    with pytest.raises(TypeError):
        jaxort.grad(lambda index: index * 2.0)(np.int32(3))


def test_recursion():
    """Recursion is unrolled at trace time, so it is differentiable as is (the depth argument is a Python number)."""
    def make_recursive(numpy_impl):
        def func(value, n):
            return value if n == 0 else numpy_impl.sin(func(value, n - 1)) * value
        return func
    assert_tree_close(jaxort.grad(make_recursive(jnp))(np.float32(0.7), 5), jax.grad(make_recursive(real_jnp))(0.7, 5), tol=1e-5)
    assert_tree_close(jaxort.jit(jaxort.grad(make_recursive(jnp)), static_argnums=1)(np.float32(0.7), 5),
                      jax.grad(make_recursive(real_jnp))(0.7, 5), tol=1e-5)


# Points where the function has a kink (or where a naive formula has one): values, first and second
# derivatives follow JAX's conventions (abs'(0) = 1, relu'(0) = 0, softplus smooth at 0), also for inf / nan.
KINK_POINTS = np.array([0.0, -0.0, 1e-30, -1e-30, 0.7, -0.7, 30.0, -30.0, 100.0, -100.0, np.inf, -np.inf, np.nan], np.float32)


@pytest.mark.parametrize("name", ["abs", "relu", "softplus", "log_sigmoid"])
def test_kinks_match_jax(name):
    func = jnp.abs if name == "abs" else getattr(jaxort.nn, name)
    real_func = real_jnp.abs if name == "abs" else getattr(jax.nn, name)
    for transform, real_transform in ((jaxort.jit, jax.jit), (jaxort.grad, jax.grad), (lambda f: jaxort.grad(jaxort.grad(f)), lambda f: jax.grad(jax.grad(f)))):
        got = np.asarray(jaxort.vmap(transform(func))(KINK_POINTS))
        expected = np.asarray(jax.vmap(real_transform(real_func))(KINK_POINTS))
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-7, equal_nan=True)


# d(x / y)/dy = -(x / y) / y, as in JAX. The rule -x / y^2 squared y: below |y| = 1e-19 that underflowed (d(0 / 1e-30)/dy
# was 0 * inf = nan, JAX gives -0) and above 1.8e19 it overflowed (d(1e30 / 1e30)/dy was -0 instead of -1e-30).
DIVISION_POINTS = np.array([0.0, -0.0, 1e-30, -1e-30, 1e-20, 1e-7, 0.5, -3.0, 1e10, 1e20, 1e30, -1e30, 3e38, np.inf, -np.inf, np.nan], np.float32)


def test_divide_gradient_without_squaring():
    numerators, denominators = (array.ravel() for array in np.meshgrid(DIVISION_POINTS, DIVISION_POINTS, indexing="ij"))
    with np.errstate(all="ignore"):
        for argnums in (0, 1, (0, 1)):
            got = jaxort.jit(jaxort.vmap(jaxort.grad(jnp.divide, argnums=argnums)))(numerators, denominators)
            expected = jax.jit(jax.vmap(jax.grad(real_jnp.divide, argnums=argnums)))(numerators, denominators)
            for got_leaf, expected_leaf in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(expected)):
                got_leaf, expected_leaf = np.asarray(got_leaf), np.asarray(expected_leaf)
                # XLA flushes subnormals such as 1 / 3e38 to 0 (hence atol), and so gets inf * 0 = nan for inf / 3e38,
                # where onnxruntime gives -inf
                flushed = np.isinf(numerators) & (np.abs(denominators) > 1e38) & np.isfinite(denominators)
                np.testing.assert_allclose(got_leaf[~flushed], expected_leaf[~flushed], rtol=2e-7, atol=1.2e-38, equal_nan=True)
                np.testing.assert_array_equal(np.signbit(got_leaf[~flushed]) | np.isnan(got_leaf[~flushed]),
                                              np.signbit(expected_leaf[~flushed]) | np.isnan(expected_leaf[~flushed]))
    for numerator, denominator, expected_grad in ((0.0, 1e-30, -0.0), (1e30, 1e30, -1e-30), (1.0, 1e-20, -np.inf), (2.0, 4.0, -0.125)):
        got_grad = jaxort.grad(jnp.divide, argnums=1)(np.float32(numerator), np.float32(denominator))
        np.testing.assert_array_equal(got_grad, np.float32(expected_grad))
        assert np.signbit(got_grad) == np.signbit(np.float32(expected_grad))
    # the second derivatives go through the rule's own formula
    first, second = np.array([1.0, 2.0, -3.0], np.float32), np.array([0.5, 4.0, 1e-3], np.float32)
    assert_tree_close(jaxort.vmap(jaxort.hessian(jnp.divide, argnums=(0, 1)))(first, second),
                      jax.vmap(jax.hessian(real_jnp.divide, argnums=(0, 1)))(first, second), tol=1e-5)


# d/dx acosh(x) = rsqrt(x - 1) rsqrt(x + 1), JAX's form. rsqrt((x - 1)(x + 1)) was finite below -1, where acosh is nan
# (0.577 at x = -2), and its product overflowed above 1.8e19 (0 instead of 1e-20 at x = 1e20).
ACOSH_POINTS = np.array([-np.inf, -1e20, -2.0, -1.0, -0.5, -0.0, 0.0, 0.5, 0.9999999, 1.0, 1.0000001, 1.5, 2.0, 10.0,
                         1e10, 1e19, 1e20, 1e30, 3e38, np.inf, np.nan], np.float32)


def test_arccosh_gradient():
    with np.errstate(all="ignore"):
        for transform, real_transform in ((jaxort.grad, jax.grad), (lambda f: jaxort.grad(jaxort.grad(f)), lambda f: jax.grad(jax.grad(f)))):
            got = np.asarray(jaxort.jit(jaxort.vmap(transform(jnp.arccosh)))(ACOSH_POINTS))
            expected = np.asarray(jax.jit(jax.vmap(real_transform(real_jnp.arccosh)))(ACOSH_POINTS))
            # atol: XLA flushes subnormal results such as acosh'(3e38) = 3.3e-39 to 0
            np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1.2e-38, equal_nan=True)
    assert np.isnan(jaxort.grad(jnp.arccosh)(np.float32(-2.0)))
    np.testing.assert_allclose(jaxort.grad(jnp.arccosh)(np.float32(1e20)), np.float32(1e-20), rtol=2e-7)


# d/dx asinh(x) = rsqrt(x^2 + 1) with x scaled first, as JAX does: x^2 overflowed from |x| = 1.8e19 on, so the
# derivative was 0 there (1e-20 at x = 1e20).
ASINH_POINTS = np.array([-np.inf, -3e38, -1e30, -1e20, -1e19, -2.0, -0.0, 0.0, 1e-30, 1e-7, 0.5, 1.0, 10.0, 1e10, 4.6e18,
                         1e19, 2e19, 1e20, 1e30, 3e38, np.inf, np.nan], np.float32)


def test_arcsinh_gradient():
    with np.errstate(all="ignore"):
        for transform, real_transform in ((jaxort.grad, jax.grad), (lambda f: jaxort.grad(jaxort.grad(f)), lambda f: jax.grad(jax.grad(f)))):
            got = np.asarray(jaxort.jit(jaxort.vmap(transform(jnp.arcsinh)))(ASINH_POINTS))
            expected = np.asarray(jax.jit(jax.vmap(real_transform(real_jnp.arcsinh)))(ASINH_POINTS))
            np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1.2e-38, equal_nan=True)  # atol: XLA flushes 1 / 3e38
        reference = 1 / np.sqrt(ASINH_POINTS.astype(np.float64) ** 2 + 1)
        got = np.asarray(jaxort.jit(jaxort.vmap(jaxort.grad(jnp.arcsinh)))(ASINH_POINTS), np.float64)
    finite = np.isfinite(reference) & (reference > 1.2e-38)
    assert np.max(np.abs(got - reference)[finite] / reference[finite]) < 2e-7
