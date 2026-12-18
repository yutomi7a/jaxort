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
| `normal` and the other continuous distributions | within about 2e-5 |
| `uniform(minval=..., maxval=...)` | within a few ulp |

The last row comes from XLA fusing a multiply and an add on some CPUs, which jaxort cannot follow. When
`maxval - minval` is not finite, jaxort returns NaN.

## Available distributions

`bernoulli`, `categorical`, `cauchy`, `choice`, `exponential`, `gumbel` (`mode='low'`), `laplace`, `logistic`,
`multivariate_normal` (`method='cholesky'`), `normal`, `permutation`, `rademacher`, `randint`, `truncated_normal`,
`uniform`, `shuffle`.

Not available yet: `gamma`, `beta`, `dirichlet`, `poisson`, `binomial` and others (see
[API coverage](../reference/coverage.md#jaxrandom)). Also `choice(replace=False)` with `p`, and `choice` along an
axis other than 0.

`shuffle` was removed from JAX. jaxort keeps it with the old behaviour: every lane along the axis is shuffled
independently, the same as `permutation(key, x, axis, independent=True)`.
