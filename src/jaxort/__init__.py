"""jaxort: a stand-in for `jax` / `jax.numpy` that runs JAX code as ONNX.

Use it as `import jaxort as jax` and `import jaxort.numpy as jnp`. A `jax.jit` function is traced once
when called, its computation is recorded as an ONNX graph, and the graph is run with jax-js in the browser (Pyodide).
`jax.vmap` folds the mapped axis into the batch axis and runs once.

For libraries that `import jax` (such as memo-lang), call `jaxort.install()` first so that
importing `jax` loads jaxort.
"""
from __future__ import annotations

import sys
from importlib import metadata as _metadata
from types import ModuleType

from . import (_jax_js, _runtime, core, dtypes, flatten_util, lax, nn, numpy, random, scipy, sharding, tree,
               tree_util, typing)
from ._ad import custom_jvp, custom_vjp, grad, hessian, jacfwd, jacobian, jacrev, value_and_grad
from ._runtime import STATS, get_backend, set_backend  # noqa: F401
from ._trace import ShapeDtypeStruct, eval_shape, jit, vmap
from ._typeof import typeof
from .lax import stop_gradient

# The installed version, which the build takes from the git tag (see pyproject.toml). A source tree put on sys.path
# without installing has no metadata; "0+unknown" sorts before every release.
try:
    __version__ = _metadata.version("jaxort")
except _metadata.PackageNotFoundError:
    __version__ = "0+unknown"
__all__ = [
    "STATS",
    "Array",
    "ShapeDtypeStruct",
    "core",
    "custom_jvp",
    "custom_vjp",
    "dtypes",
    "eval_shape",
    "flatten_util",
    "grad",
    "hessian",
    "init_jax_js",
    "install",
    "jacfwd",
    "jacobian",
    "jacrev",
    "jit",
    "lax",
    "nn",
    "numpy",
    "random",
    "scipy",
    "sharding",
    "stop_gradient",
    "tree",
    "tree_util",
    "typeof",
    "typing",
    "uninstall",
    "value_and_grad",
    "vmap",
]

# So that annotations like jax.Array keep working.
Array = numpy.ndarray

# Module names that install() points at jaxort.
_ALIASES = {
    "jax": sys.modules[__name__],
    "jax.numpy": numpy,
    "jax.numpy.linalg": numpy.linalg,
    "jax.nn": nn,
    "jax.scipy": scipy,
    "jax.scipy.linalg": scipy.linalg,
    "jax.scipy.special": scipy.special,
    "jax.scipy.stats": scipy.stats,
    "jax.scipy.stats.bernoulli": scipy.stats.bernoulli,
    "jax.scipy.stats.beta": scipy.stats.beta,
    "jax.scipy.stats.binom": scipy.stats.binom,
    "jax.scipy.stats.dirichlet": scipy.stats.dirichlet,
    "jax.scipy.stats.expon": scipy.stats.expon,
    "jax.scipy.stats.gamma": scipy.stats.gamma,
    "jax.scipy.stats.multivariate_normal": scipy.stats.multivariate_normal,
    "jax.scipy.stats.norm": scipy.stats.norm,
    "jax.scipy.stats.poisson": scipy.stats.poisson,
    "jax.scipy.stats.t": scipy.stats.t,
    "jax.scipy.stats.uniform": scipy.stats.uniform,
    "jax.random": random,
    "jax.sharding": sharding,
    "jax.core": core,
    "jax.dtypes": dtypes,
    "jax.flatten_util": flatten_util,
    "jax.lax": lax,
    "jax.tree": tree,
    "jax.tree_util": tree_util,
    "jax.typing": typing,
}
# The modules that install() removed, so that uninstall() can put them back.
_saved: dict[str, ModuleType] | None = None


# memo is removed too: it holds a reference to whichever jax it was imported with.
def _replaced(name: str) -> bool:
    return name in ("jax", "memo") or name.startswith(("jax.", "memo."))


def install() -> None:
    """Make `import jax` load jaxort.

    Already imported `jax` and `memo` modules are removed (memo is re-imported on top of jaxort at the next `import memo`).
    Call `uninstall()` to undo.
    """
    global _saved
    if _saved is None:
        _saved = {module_name: module for module_name, module in sys.modules.items() if _replaced(module_name)}
    for module_name in [name for name in sys.modules if _replaced(name)]:
        del sys.modules[module_name]
    sys.modules.update(_ALIASES)


def uninstall() -> None:
    """Restore the state from before `install()`."""
    global _saved
    for module_name in [name for name in sys.modules if _replaced(name)]:
        del sys.modules[module_name]
    if _saved:
        sys.modules.update(_saved)
    _saved = None


async def init_jax_js(url: str = _jax_js.JAX_JS_URL, device: str = "auto") -> None:
    """In the browser, load jax-js now (otherwise it is loaded at the first computation).

    `device` is "wasm", "webgpu", or "auto": WebGPU, where the browser has it, for models on large grids only. A model
    that jax-js cannot run raises NotImplementedError, which says why.
    """
    backend = _jax_js.JaxJsBackend(url, device)
    await backend.init()
    set_backend(backend)
