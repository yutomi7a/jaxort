"""List the public JAX names that jaxort does not define.

Compares names only: a function counted as implemented may still lack some of JAX's arguments.

Run from the project root:
    PYTHONPATH=src uv run --no-project --with jax --with numpy --with onnxruntime python test_scripts/gap.py
"""
import importlib

import jax
import numpy as np

import jaxort

# Submodules to compare, as suffixes of "jax" / "jaxort".
MODULES = ["", ".numpy", ".numpy.linalg", ".numpy.fft", ".lax", ".random", ".nn", ".nn.initializers",
           ".scipy.special", ".scipy.stats", ".scipy.stats.norm", ".scipy.linalg", ".tree", ".tree_util", ".typing"]


# __all__ if the module defines it, otherwise every public attribute that is callable.
def public_callables(module):
    names = getattr(module, "__all__", None) or dir(module)
    return {name for name in names if not name.startswith("_") and callable(getattr(module, name, None))}


# Print how many of JAX's names jaxort defines, followed by the missing ones.
def report_module(suffix):
    wanted = public_callables(importlib.import_module("jax" + suffix))
    try:
        module = importlib.import_module("jaxort" + suffix)
    except ModuleNotFoundError:
        module = None
    # vars() ignores names served by a module __getattr__ (the NumPy fallback)
    defined = set() if module is None else wanted & set(vars(module))
    note = " (module missing)" if module is None else ""
    print(f"\n## jax{suffix}: {len(defined)}/{len(wanted)}{note}")
    print(" ".join(sorted(wanted - defined)))


# The same for array methods and attributes.
def report_array_methods():
    names = sorted(name for name in dir(jax.Array) if not name.startswith("_"))

    # Checked on a real traced value: dir(Traced) would miss instance attributes such as shape and dtype
    def check(value):
        print("\n## Array attributes missing on traced values")
        print(" ".join(name for name in names if not hasattr(value, name)))
        return value

    jaxort.jit(check)(np.ones((2, 2), np.float32))


if __name__ == "__main__":
    print("jax", jax.__version__)
    for suffix in MODULES:
        report_module(suffix)
    report_array_methods()
