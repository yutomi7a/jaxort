"""Stand-in for `jax.scipy.linalg`. Works on traced values and is differentiable. Functions not defined
here fall back to SciPy (not usable on traced values)."""
import warnings

from .. import _linalg
from .. import _trace as core
from .._linalg import _apply, _check_square, _inexact, _transpose


def cholesky(a, lower=False, overwrite_a=False, check_finite=True):
    """Cholesky factor, upper by default (as in SciPy). Reads only that triangle of `a`; NaN if `a` is not positive definite."""
    a = _inexact(a)
    _check_square(a, "cholesky")
    if lower:
        return _apply(_linalg._cholesky, a)
    return _transpose(_apply(_linalg._cholesky, _transpose(a)))


def cho_factor(a, lower=False, overwrite_a=False, check_finite=True):
    return cholesky(a, lower=lower), lower


def _treat_as_vector(a, b, name):
    """JAX's rule for a vector right-hand side, including its deprecated batched-vector form."""
    if core.ndim(b) == 1:
        return True
    if core.ndim(a) == core.ndim(b) + 1 and core.shape(a)[-1] == core.shape(b)[-1]:
        warnings.warn(f"jax.scipy.linalg.{name}: batched 1D solves with b.ndim > 1 are deprecated, and in the future will "
                      f"be treated as a batched 2D solve. Use {name}(..., b[..., None]).squeeze(-1) to avoid this warning.",
                      FutureWarning, stacklevel=3)
        return True
    return False


def _triangular(a, b, vector, lower, transpose, unit_diagonal=False):
    solve = _linalg._triangular_solve
    if vector:
        b = core.expand_dims(b, -1)
        return core.squeeze(_apply(solve, a, b, lower=lower, transpose=transpose, unit_diagonal=unit_diagonal), -1)
    return _apply(solve, a, b, lower=lower, transpose=transpose, unit_diagonal=unit_diagonal)


def solve_triangular(a, b, trans=0, lower=False, unit_diagonal=False, overwrite_b=False, debug=None, check_finite=True):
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


def cho_solve(c_and_lower, b, overwrite_b=False, check_finite=True):
    """x with a x = b, from `(c, lower)` as returned by cho_factor."""
    factor, lower = c_and_lower
    factor, b = _inexact(factor), _inexact(b)
    _check_square(factor, "cho_solve")
    vector = _treat_as_vector(factor, b, "cho_solve")
    # a = L L^T (or U^T U): solve with the triangular factor on the left first, then with its transpose.
    half = _triangular(factor, b, vector, lower, transpose=not lower)
    return _triangular(factor, half, vector, lower, transpose=lower)


def _positive_definite_solve(a, b, lower):
    """x with a x = b through the Cholesky factor of a (assume_a='pos'). As in JAX (custom_linear_solve with
    symmetric=True), the gradient for b reuses the factor and the gradient for a is -b_grad x^T."""
    from .._ad import _sum_to

    factors = (_linalg._cholesky(a) if lower else _transpose(_linalg._cholesky(_transpose(a))), lower)
    factors = (core._stop_gradient(factors[0]), lower)
    value = cho_solve(factors, core._stop_gradient(b))
    primals = [operand for operand in (a, b) if isinstance(operand, core.Traced)]

    def vjp(cotangent):
        b_grad = cho_solve(factors, cotangent)
        grads = []
        if isinstance(a, core.Traced):
            grads.append(_sum_to(-core._batched_matmul(b_grad, _transpose(solution)), a.shape))
        if isinstance(b, core.Traced):
            grads.append(_sum_to(b_grad, b.shape))
        return grads

    solution = core._with_vjp(value, primals, vjp)
    return solution


def solve(a, b, lower=False, overwrite_a=False, overwrite_b=False, debug=False, check_finite=True, assume_a="gen"):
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


def inv(a, overwrite_a=False, check_finite=True):
    return _linalg.inv(a)


def det(a, overwrite_a=False, check_finite=True):
    return _linalg.det(a)


# Any other name comes from SciPy, wrapped so that it rejects traced values.
def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    import scipy.linalg as sp

    scipy_func = getattr(sp, name)

    def wrapper(*args, **kwargs):
        if core._first_traced(*args, *kwargs.values()) is not None:
            raise NotImplementedError(f"jax.scipy.linalg.{name} is not yet supported on traced values")
        return core._as_constant(scipy_func(*args, **kwargs))

    wrapper.__name__ = name
    return wrapper
