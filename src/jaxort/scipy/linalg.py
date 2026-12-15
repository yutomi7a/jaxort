"""Stand-in for `jax.scipy.linalg`. Works on traced values and is differentiable. Functions not defined
here fall back to SciPy (not usable on traced values)."""
from __future__ import annotations

import warnings
from typing import Any, cast

from .. import _linalg
from .. import _trace as core
from .._linalg import _apply, _check_square, _inexact, _transpose
from .._trace import Array, ArrayLike, Traced


def cholesky(a: ArrayLike, lower: bool = False, overwrite_a: bool = False, check_finite: bool = True) -> Array:
    """Cholesky factor, upper by default (as in SciPy). Reads only that triangle of `a`; NaN if `a` is not positive definite."""
    a = _inexact(a)
    _check_square(a, "cholesky")
    if lower:
        return _apply(_linalg._cholesky, a)
    return _transpose(_apply(_linalg._cholesky, _transpose(a)))


def cho_factor(a: ArrayLike, lower: bool = False, overwrite_a: bool = False, check_finite: bool = True) -> tuple[Array, bool]:
    return cholesky(a, lower=lower), lower


def _treat_as_vector(a: ArrayLike, b: ArrayLike, name: str) -> bool:
    """JAX's rule for a vector right-hand side, including its deprecated batched-vector form."""
    if core.ndim(b) == 1:
        return True
    if core.ndim(a) == core.ndim(b) + 1 and core.shape(a)[-1] == core.shape(b)[-1]:
        warnings.warn(f"jax.scipy.linalg.{name}: batched 1D solves with b.ndim > 1 are deprecated, and in the future will "
                      f"be treated as a batched 2D solve. Use {name}(..., b[..., None]).squeeze(-1) to avoid this warning.",
                      FutureWarning, stacklevel=3)
        return True
    return False


def _triangular(a: ArrayLike, b: ArrayLike, vector: bool, lower: bool, transpose: bool, unit_diagonal: bool = False) -> Array:
    solve = _linalg._triangular_solve
    if vector:
        b = core.expand_dims(b, -1)
        return core.squeeze(_apply(solve, a, b, lower=lower, transpose=transpose, unit_diagonal=unit_diagonal), -1)
    return _apply(solve, a, b, lower=lower, transpose=transpose, unit_diagonal=unit_diagonal)


def solve_triangular(a: ArrayLike, b: ArrayLike, trans: int | str = 0, lower: bool = False, unit_diagonal: bool = False,
                     overwrite_b: bool = False, debug: None = None, check_finite: bool = True) -> Array:
    """x with op(a) x = b, reading only the lower or upper triangle of `a` (trans: 0 / 'N', 1 / 'T' or 2 / 'C')."""
    if trans in (0, "N"):
        transpose = False
    elif trans in (1, "T", 2, "C"):  # real matrices: the conjugate transpose is the transpose
        transpose = True
    else:
        raise ValueError(f"Invalid 'trans' value {trans}")
    a, b = _inexact(a), _inexact(b)
    _check_square(a, "solve_triangular")
    return _triangular(a, b, _treat_as_vector(a, b, "solve_triangular"), lower, transpose, unit_diagonal)


def cho_solve(c_and_lower: tuple[ArrayLike, bool], b: ArrayLike, overwrite_b: bool = False, check_finite: bool = True) -> Array:
    """x with a x = b, from `(c, lower)` as returned by cho_factor."""
    factor, lower = c_and_lower
    factor, b = _inexact(factor), _inexact(b)
    _check_square(factor, "cho_solve")
    vector = _treat_as_vector(factor, b, "cho_solve")
    # a = L L^T (or U^T U): solve with the triangular factor on the left first, then with its transpose.
    half = _triangular(factor, b, vector, lower, transpose=not lower)
    return _triangular(factor, half, vector, lower, transpose=lower)


def _positive_definite_solve(a: Traced, b: Traced, lower: bool) -> Traced:
    """x with a x = b through the Cholesky factor of a (assume_a='pos'). As in JAX (custom_linear_solve with
    symmetric=True), the gradient for b reuses the factor and the gradient for a is -b_grad x^T."""
    from .._ad import _sum_to

    factors = (_linalg._cholesky(a) if lower else _transpose(_linalg._cholesky(cast(Traced, _transpose(a)))), lower)
    factors = (core._stop_gradient(factors[0]), lower)
    value = cho_solve(factors, core._stop_gradient(b))
    primals = [operand for operand in (a, b) if isinstance(operand, core.Traced)]

    def vjp(cotangent: Traced) -> list[Array]:
        b_grad = cho_solve(factors, cotangent)
        grads = []
        if isinstance(a, core.Traced):
            grads.append(_sum_to(-core._batched_matmul(b_grad, _transpose(solution)), a.shape))
        if isinstance(b, core.Traced):
            grads.append(_sum_to(b_grad, b.shape))
        return grads

    solution = core._with_vjp(value, primals, vjp)
    return solution


def solve(a: ArrayLike, b: ArrayLike, lower: bool = False, overwrite_a: bool = False, overwrite_b: bool = False, debug: bool = False,
          check_finite: bool = True, assume_a: str = "gen") -> Array:
    """x with a x = b. assume_a='pos' solves through the Cholesky factor (of the `lower` or upper triangle)."""
    valid_assume_a = ["gen", "sym", "her", "pos"]
    if assume_a not in valid_assume_a:
        raise ValueError(f"Expected assume_a to be one of {valid_assume_a}; got {assume_a!r}")
    if assume_a != "pos":
        return _linalg.solve(a, b)
    a, b = _inexact(a), _inexact(b)
    _check_square(a, "solve")
    if core.ndim(a) == core.ndim(b) + 1:  # b is (..., n)
        return core.squeeze(_apply(_positive_definite_solve, a, core.expand_dims(b, -1), lower=lower), -1)
    return _apply(_positive_definite_solve, a, b, lower=lower)


def inv(a: ArrayLike, overwrite_a: bool = False, check_finite: bool = True) -> Array:
    return _linalg.inv(a)


def det(a: ArrayLike, overwrite_a: bool = False, check_finite: bool = True) -> Array:
    return _linalg.det(a)


# Any other name comes from SciPy, wrapped so that it rejects traced values.
def __getattr__(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)
    import scipy.linalg as sp

    scipy_func = getattr(sp, name)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if core._first_traced(*args, *kwargs.values()) is not None:
            raise NotImplementedError(f"jax.scipy.linalg.{name} is not yet supported on traced values")
        return core._as_constant(scipy_func(*args, **kwargs))

    wrapper.__name__ = name
    return wrapper
