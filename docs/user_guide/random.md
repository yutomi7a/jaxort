# Random numbers

JAX's guide: [Pseudorandom numbers](https://docs.jax.dev/en/latest/101/random.html). Its rules apply unchanged: keys
are explicit values, and each key is used once.

```python
import jaxort as jax
import jaxort.numpy as jnp

key = jax.random.key(0)
key, subkey = jax.random.split(key)
u = jax.random.uniform(subkey, (3,))
n = jax.random.normal(jax.random.fold_in(key, 1), (2, 2))
dice = jax.random.randint(jax.random.fold_in(key, 2), (5,), 1, 7)
picked = jax.random.categorical(jax.random.fold_in(key, 3), jnp.log(jnp.array([0.2, 0.8])), shape=(4,))
weights = jax.random.choice(jax.random.fold_in(key, 5), 5, shape=(3,), replace=False,
                            p=jnp.array([0.0, 0.1, 0.2, 0.3, 0.4]))
cells = jax.random.gamma(jax.random.fold_in(key, 7), jnp.array([0.5, 2.0, 9.0]), shape=(4, 3))
simplex = jax.random.dirichlet(jax.random.fold_in(key, 6), jnp.array([1.0, 2.0, 3.0]), shape=(4,))
rates = jax.random.poisson(jax.random.fold_in(key, 4), jnp.array([0.5, 3.5, 40.0]), shape=(8, 3))
```

## Keys

The generator is threefry2x32 with JAX's default partitionable counter layout.

A key is a plain `uint32` array of shape `(2,)`. `jax.random.key` and `jax.random.PRNGKey` return the same thing,
whereas in JAX `key` returns a typed key array. `key_data` and `wrap_key_data` exist, so code that uses them works on
both. Other generator implementations (`impl=`) are not available.

## Agreement with JAX

| Functions | Agreement |
|---|---|
| `split`, `fold_in`, `bits`, `randint`, `categorical`, `choice`, `permutation`, `shuffle`, `uniform` on `[0, 1)` | bit for bit |
| `normal`, `gamma`, `loggamma`, `beta`, `dirichlet` and the other continuous transforms | within about 2e-5 |
| `poisson` | bit for bit for rates up to about 100; above that a few draws can differ (see below) |
| `uniform(minval=..., maxval=...)` | within a few ulp |

The bounded-uniform difference comes from XLA fusing a multiply and an add on some CPUs, which jaxort cannot follow.
When `maxval - minval` is not finite, jaxort returns NaN.

## Available distributions

`bernoulli`, `beta`, `categorical`, `cauchy`, `choice`, `dirichlet`, `exponential`, `gamma`, `gumbel` (`mode='low'`),
`laplace`, `loggamma`, `logistic`, `multivariate_normal` (`method='cholesky'`), `normal`, `permutation`, `poisson`, `rademacher`,
`randint`, `truncated_normal`, `uniform`, `shuffle`.

`gamma(key, a, shape=None, dtype=None)` samples Gamma(shape=`a`, scale=1) with the same Marsaglia and Tsang rejection
sampler as JAX (`method='exact'`; `'approximate'` is not available). Each element gets the key JAX gives it, and one ONNX
Loop redraws until every element is accepted, so the samples agree with JAX's. `loggamma` is the same in log space.
`beta(key, a, b, shape=None, dtype=None)` and `dirichlet(key, alpha, shape=None, dtype=None)` build on `loggamma` as
JAX does. As in JAX, `shape` is the result shape of `gamma` and `beta` (the parameters must broadcast to it), and the
batch shape of `dirichlet` (the last axis is `alpha`'s).

The gradient with respect to `a` works, for `gamma`, `loggamma`, `beta` and `dirichlet`, and equals JAX's to about 1e-4.
It is the implicit reparameterization gradient `dx/da = -(dP/da) / (dP/dx)`, with `P` the regularized incomplete gamma
function, as in JAX's `lax.random_gamma_grad`. It runs a series or a continued fraction (up to 10000 terms) as an ONNX
Loop, so for `a` in the millions the gradient costs about 0.5 s per 1000 samples.

**Do not take second derivatives with respect to `a`.** The first derivative is treated as a constant, so
`grad(grad(...))` of a sample returns 0, and a `hessian` through one is wrong, without an error. JAX raises for
`grad(grad(...))`.

`poisson(key, lam, shape=None, dtype=None)` returns integer counts, int32 by default (`method='exact'` only). It runs
JAX's two loops with JAX's keys: Knuth's algorithm for `lam < 10` and Hormann's transformed rejection above. Both are
ONNX Loops over the whole array, as in JAX. The acceptance test compares terms of a log probability that grow with
`lam` (about 1e6 at `lam = 1e5`), so float32 rounding differs from XLA's: up to a few hundred a draw is as in JAX, at
`lam = 1000` about one in 5000 differs, and at `lam = 1e5` a few percent do. The distribution is the same. Float
samplers return float32.

`choice(..., replace=False, p=...)` uses weighted sampling without replacement. `p` must be a one-dimensional vector
with one nonnegative, finite weight per population element, and enough weights must be positive for the requested
sample size. Without replacement, only `axis=0` is supported. `binomial` and other distributions remain unavailable
(see [API coverage](../reference/coverage.md#jaxrandom)).

`shuffle` was removed from JAX. jaxort keeps it with the old behaviour: every lane along the axis is shuffled
independently, the same as `permutation(key, x, axis, independent=True)`.
