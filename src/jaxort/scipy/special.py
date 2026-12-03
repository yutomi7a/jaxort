"""Stand-in for `jax.scipy.special`. Functions not defined here fall back to SciPy (not usable on traced values)."""
from .._trace import _anyT, _c
from .._trace import _erf as erf
from .._trace import _logsumexp as logsumexp
from .._trace import _sigmoid as expit
from .._trace import _xlogy as xlogy

__all__ = ["erf", "expit", "logsumexp", "xlogy"]


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    import scipy.special as sp

    f = getattr(sp, name)

    def g(*a, **k):
        if _anyT(*a, *k.values()) is not None:
            raise NotImplementedError(f"jax.scipy.special.{name} is not yet supported on traced values")
        return _c(f(*a, **k))

    g.__name__ = name
    return g
