"""Stand-in for `jax.scipy.special`. Functions not defined here fall back to SciPy (not usable on traced values)."""
from __future__ import annotations

from typing import Any

# These work on traced values; the implementations are shared with jax.nn and lax.
from .._trace import _as_constant, _first_traced
from .._trace import _betaln as betaln
from .._trace import _erf as erf
from .._trace import _erfc as erfc
from .._trace import _factorial as factorial
from .._trace import _gammaln as gammaln
from .._trace import _logsumexp as logsumexp
from .._trace import _sigmoid as expit
from .._trace import _xlog1py as xlog1py
from .._trace import _xlogy as xlogy

__all__ = ["betaln", "erf", "erfc", "expit", "factorial", "gammaln", "logsumexp", "xlog1py", "xlogy"]


# Any other name comes from SciPy, wrapped so that it rejects traced values. SciPy is
# imported only when needed, because it is an optional dependency.
def __getattr__(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)
    import scipy.special as sp

    scipy_func = getattr(sp, name)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if _first_traced(*args, *kwargs.values()) is not None:
            raise NotImplementedError(f"jax.scipy.special.{name} is not yet supported on traced values")
        return _as_constant(scipy_func(*args, **kwargs))

    wrapper.__name__ = name
    return wrapper
