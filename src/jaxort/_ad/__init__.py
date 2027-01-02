"""Reverse-mode automatic differentiation (`jax.grad` and friends).

Walks the recorded ONNX graph backwards and, using a per-op differentiation rule (VJP), appends nodes that compute the gradient.
All rules are written with jaxort traced values (`Traced`), so the appended nodes are themselves differentiable (e.g. `hessian`).
Differentiation through `lax.scan` and fixed-count `fori_loop` (ONNX Loop) is done by `_loop_vjp`. Differentiation through `while_loop` is not supported (same as JAX).

The modules, each building on the ones above it (only `_loops` calls back into `_backward`, at call time):
  _values    Looking up recorded values, and the shape helpers shared by the differentiation rules.
  _rules     The differentiation rule (VJP) of each ONNX op.
  _loops     Differentiation through an ONNX Loop (lax.scan and fixed-count fori_loop).
  _backward  The backward pass: walk the recorded nodes in reverse and apply each one's rule.
  _api       `jax.grad` and friends: value_and_grad, grad, jacrev (jacobian, jacfwd) and hessian.
  _custom    `jax.custom_vjp`, `jax.custom_jvp`: the gradient of a function given by its own rules (core._with_group_vjp).
This file re-exports the public functions and `_sum_to`, which the jnp functions with their own VJP rules use.
"""
from ._api import grad, hessian, jacfwd, jacobian, jacrev, value_and_grad
from ._custom import custom_jvp, custom_vjp
from ._values import _sum_to

__all__ = ["_sum_to", "custom_jvp", "custom_vjp", "grad", "hessian", "jacfwd", "jacobian", "jacrev", "value_and_grad"]
