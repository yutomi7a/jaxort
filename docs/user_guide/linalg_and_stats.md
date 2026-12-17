# Linear algebra and statistics

JAX's reference: [`jax.numpy.linalg`](https://docs.jax.dev/en/latest/jax.numpy.html),
[`jax.scipy`](https://docs.jax.dev/en/latest/jax.scipy.html).

## Linear algebra

```python
import jaxort as jax
import jaxort.numpy as jnp
from jaxort.scipy.linalg import cho_factor, cho_solve, solve_triangular

a = jnp.array([[4.0, 1.0], [1.0, 3.0]])
b = jnp.array([1.0, 2.0])

def solve_all(a, b):
    lower = jnp.linalg.cholesky(a)
    return (jnp.linalg.solve(a, b),
            cho_solve(cho_factor(a), b),
            solve_triangular(lower, b, lower=True),
            jnp.linalg.slogdet(a).logabsdet,
            jnp.linalg.inv(a),
            jnp.linalg.det(a),
            jnp.linalg.norm(b))

results = jax.jit(solve_all)(a, b)
gradient = jax.grad(lambda m: jnp.linalg.slogdet(m)[1])(a)
```

| Module | Functions |
|---|---|
| `jax.numpy.linalg` | `cholesky`, `det`, `inv`, `norm`, `slogdet`, `solve` |
| `jax.scipy.linalg` | `cho_factor`, `cho_solve`, `cholesky`, `det`, `inv`, `solve`, `solve_triangular` |

- All work on traced values, with leading batch axes, under `vmap`, and with gradients and hessians.
- JAX's conventions are kept: only the triangle that is read matters; `cholesky` of a matrix that is not positive
  definite is NaN; `slogdet` of a singular matrix is `(0, -inf)`.
- The gradient of `det` at an exactly singular matrix is NaN (JAX keeps it finite).
- ONNX has no factorization operators, so they are built from loops over rows, and large matrices are split into
  blocks of at most 64 rows joined by matrix products: see [performance](onnx_and_runtime.md#performance).
- `eigh`, `svd`, `qr`, `lstsq` and the matrix norms that need singular values are not available on traced values.

## `jax.scipy.stats`

```python
from jaxort.scipy import stats

x = jnp.linspace(0.1, 0.9, 5)
log_density = stats.norm.logpdf(x, loc=0.0, scale=1.0)
beta_density = stats.beta.pdf(x, 2.0, 3.0)
counts = stats.binom.logpmf(jnp.arange(4), 3, 0.5)
```

| Distribution | Functions |
|---|---|
| `norm` | `logpdf`, `pdf`, `logcdf`, `cdf` |
| `bernoulli` | `logpmf`, `pmf`, `cdf`, `ppf` |
| `binom` | `logpmf`, `pmf` |
| `poisson` | `logpmf`, `pmf` |
| `uniform` | `logpdf`, `pdf`, `cdf`, `ppf` |
| `expon` | `logpdf`, `pdf`, `logcdf`, `cdf`, `logsf`, `sf`, `ppf` |
| `gamma`, `beta`, `t`, `dirichlet`, `multivariate_normal` | `logpdf`, `pdf` |

## `jax.scipy.special` and `jax.nn`

```python
from jaxort.scipy import special

values = special.gammaln(x) + special.xlogy(x, x) + special.logsumexp(x)
probabilities = jax.nn.softmax(x)
```

`jax.scipy.special`: `betaln`, `erf`, `expit`, `factorial` (not `exact=True`), `gammaln`, `logsumexp`, `xlog1py`,
`xlogy`.

`jax.nn`: `log_sigmoid`, `log_softmax`, `logsumexp`, `one_hot`, `relu`, `sigmoid`, `softmax`, `softplus`.
