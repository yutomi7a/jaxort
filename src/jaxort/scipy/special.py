"""Stand-in for `jax.scipy.special`. Functions not defined here fall back to SciPy (not usable on traced values)."""
from .._trace import _anyT, _c, _erf as erf, _logsumexp as logsumexp, _sigmoid as expit, _xlogy as xlogy  # noqa: F401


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
