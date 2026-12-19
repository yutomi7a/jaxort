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
```

<!-- jaxort only -->
```python
# These draw from the right distribution but not the same numbers as JAX, so the tests do not compare them.
rates = jax.random.poisson(jax.random.fold_in(key, 4), 3.5, shape=(8,))
simplex = jax.random.dirichlet(jax.random.fold_in(key, 6), jnp.array([1.0, 2.0, 3.0]), shape=(4,))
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
| `normal` and the existing continuous transforms | within about 2e-5 |
| `uniform(minval=..., maxval=...)` | within a few ulp |
| `gamma`, `beta`, `dirichlet` and `poisson` | sample from the requested distribution; individual draws do not match JAX |

The bounded-uniform difference comes from XLA fusing a multiply and an add on some CPUs, which jaxort cannot follow.
When `maxval - minval` is not finite, jaxort returns NaN.

## Available distributions

`bernoulli`, `beta`, `categorical`, `cauchy`, `choice`, `dirichlet`, `exponential`, `gamma`, `gumbel` (`mode='low'`),
`laplace`, `logistic`, `multivariate_normal` (`method='cholesky'`), `normal`, `permutation`, `poisson`, `rademacher`,
`randint`, `truncated_normal`, `uniform`, `shuffle`.

`gamma(key, a, shape=None, dtype=None)` samples Gamma(shape=`a`, scale=1); `beta(key, a, b, shape=None, dtype=None)`
samples Beta(`a`, `b`); `dirichlet(key, alpha, shape=None, dtype=None)` normalizes Gamma samples along the final
axis; and `poisson(key, lam, shape=None, dtype=None)` returns integer counts. The optional `shape` supplies sample
dimensions and broadcasts with the parameter dimensions. Float samplers return float32 by default; Poisson returns
int32.

`choice(..., replace=False, p=...)` uses weighted sampling without replacement. `p` must be a one-dimensional vector
with one nonnegative, finite weight per population element, and enough weights must be positive for the requested
sample size. Without replacement, only `axis=0` is supported. `binomial` and other distributions remain unavailable
(see [API coverage](../reference/coverage.md#jaxrandom)).

`shuffle` was removed from JAX. jaxort keeps it with the old behaviour: every lane along the axis is shuffled
independently, the same as `permutation(key, x, axis, independent=True)`.
