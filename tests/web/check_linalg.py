"""Script that runs jax.numpy.linalg, jax.scipy.linalg and jax.scipy.stats in both Pyodide and plain Python so their
outputs can be compared.

Checks the factorization Loops (GatherElements, Where, MatMul inside an ONNX Loop) and their gradients on onnxruntime-web,
and, on matrices larger than a block, the Slice, Trilu and Concat nodes that join the blocks.
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy

sys.stderr.write(f"backend: {jax.get_backend().name}\n")  # ty: ignore[missing-attribute]  (`jax` is jaxort here)
linalg, stats = jax.scipy.linalg, jax.scipy.stats

rng = numpy.random.default_rng(0)
factor = rng.normal(size=(5, 5))
spd = (factor @ factor.T + 5 * numpy.eye(5)).astype(numpy.float32)
general = rng.normal(size=(4, 4)).astype(numpy.float32)
rhs = rng.normal(size=(5, 2)).astype(numpy.float32)
batch = numpy.stack([spd[:3, :3], 2 * spd[:3, :3]])
points = numpy.array([0.0, -0.0, 1e-30, 0.5, 2.0, 3e38, numpy.inf, -numpy.inf, numpy.nan, -1.0], numpy.float32)
# Larger than a block, so factorized by halves. Rows of the general matrix are permuted to make LU swap them.
large_factor = rng.normal(size=(150, 150))
large_spd = (large_factor @ large_factor.T / 150 + numpy.eye(150)).astype(numpy.float32)
large_general = (large_factor / 150 + numpy.eye(150))[rng.permutation(150)].astype(numpy.float32)


def gp_loss(log_params):
    """Exact GP negative log marginal likelihood (RBF kernel)."""
    inputs = jnp.linspace(-2.0, 2.0, 6)
    targets = jnp.sin(2 * inputs)
    length, amplitude, noise = jnp.exp(log_params[0]), jnp.exp(log_params[1]), jnp.exp(log_params[2])
    kernel = amplitude * jnp.exp(-0.5 * (inputs[:, None] - inputs[None, :]) ** 2 / length ** 2) + noise * jnp.eye(6)
    cholesky_factor = linalg.cholesky(kernel, lower=True)
    alpha = linalg.cho_solve((cholesky_factor, True), targets)
    return 0.5 * jnp.dot(targets, alpha) + jnp.sum(jnp.log(jnp.diagonal(cholesky_factor)))


log_params = numpy.array([-0.3, 0.2, -2.0], numpy.float32)
mvn_args = (rng.normal(size=(3, 5)).astype(numpy.float32), numpy.zeros(5, numpy.float32), spd)

# One entry per feature to compare between the two backends.
results = {
    "cholesky": jax.jit(jnp.linalg.cholesky)(spd),
    "cholesky_batch_vmap": jax.vmap(jnp.linalg.cholesky)(batch),
    "cholesky_not_pd": jax.jit(jnp.linalg.cholesky)(numpy.array([[1.0, 2.0], [2.0, 1.0]], numpy.float32)),
    "solve_triangular": jax.jit(lambda a, b: linalg.solve_triangular(a, b, lower=True, trans=1))(spd, rhs),
    "solve_triangular_upper": jax.jit(lambda a, b: linalg.solve_triangular(a, b))(spd, rhs[:, 0]),
    "solve": jax.jit(jnp.linalg.solve)(general, rhs[:4]),
    "inv": jax.jit(jnp.linalg.inv)(general),
    "slogdet": jax.jit(jnp.linalg.slogdet)(general),
    "slogdet_singular": jax.jit(jnp.linalg.slogdet)(numpy.array([[1.0, 2.0], [2.0, 4.0]], numpy.float32)),
    "det": jax.jit(jnp.linalg.det)(general[:3, :3]),
    "norm": jax.jit(lambda value: jnp.linalg.norm(value, ord=1))(general),
    "gp_value_and_grad": jax.jit(jax.value_and_grad(gp_loss))(log_params),
    "gp_hessian": jax.hessian(gp_loss)(log_params),
    "lu_grad": jax.grad(lambda a: jnp.linalg.slogdet(a)[1] + jnp.sum(jnp.linalg.solve(a, rhs[:4, 0]) ** 2))(general),
    "mvn_logpdf": jax.jit(stats.multivariate_normal.logpdf)(*mvn_args),
    "mvn_grad": jax.grad(lambda cov: jnp.sum(stats.multivariate_normal.logpdf(mvn_args[0], mvn_args[1], cov)))(spd),
    "mvn_sample": jax.jit(lambda key, cov: jax.random.multivariate_normal(key, jnp.zeros(5), cov, (3,)))(jax.random.PRNGKey(1), spd),
    "gamma_logpdf": jax.jit(lambda x: stats.gamma.logpdf(x, 2.5, 0.0, 1.5))(points),
    "beta_logpdf": jax.jit(lambda x: stats.beta.logpdf(x, 2.0, 3.0))(points),
    "t_logpdf": jax.jit(lambda x: stats.t.logpdf(x, 40.0))(points),
    "poisson_logpmf": jax.jit(lambda k: stats.poisson.logpmf(k, 3.5))(points),
    "expon_logcdf": jax.jit(lambda x: stats.expon.logcdf(x, 0.0, 2.0))(points),
    "dirichlet_logpdf": jax.jit(stats.dirichlet.logpdf)(numpy.array([0.2, 0.3, 0.5], numpy.float32), numpy.array([0.5, 2.0, 3.0], numpy.float32)),
    "betaln": jax.jit(jax.scipy.special.betaln)(numpy.array([0.5, 2.0, 9.0, 1e6], numpy.float32), numpy.array([0.5, 30.0, 20.0, 1.0], numpy.float32)),
    "stats_grad": jax.grad(lambda a: stats.gamma.logpdf(1.7, a) + stats.beta.logpdf(0.3, a, 2.0) + stats.t.logpdf(0.7, a))(1.0),
    # Sums over the columns keep the printed result short.
    "large_cholesky": jax.jit(lambda a: jnp.linalg.cholesky(a).sum(0))(large_spd),
    "large_solve": jax.jit(jnp.linalg.solve)(large_general, large_spd[:, 0]),
    "large_inv": jax.jit(lambda a: jnp.linalg.inv(a).sum(0))(large_general),
    "large_slogdet": jax.jit(jnp.linalg.slogdet)(large_general),
    "large_grad": jax.grad(lambda a: jnp.sum(jnp.log(jnp.diagonal(jnp.linalg.cholesky(a)))) + jnp.linalg.slogdet(a)[1])(large_spd).sum(0),
    # A right-hand side with no columns: reshapes and broadcasts of arrays without elements.
    "solve_no_columns_grad": jax.grad(lambda a: jnp.sum(jnp.linalg.solve(a, numpy.zeros((4, 0), numpy.float32))))(general),
    "empty_reshape_grad": jax.grad(lambda x: jnp.sum(x.reshape(0, 3)) + jnp.sum(x.ravel()))(numpy.zeros((3, 0), numpy.float32)),
}
print(json.dumps({name: numpy.asarray(numpy.hstack([numpy.ravel(numpy.asarray(part, float)) for part in jax.tree_util.tree_leaves(result)]), dtype=float).round(5).tolist()
                  for name, result in results.items()}))
