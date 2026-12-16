"""Write docs/reference/coverage.md: which names of JAX's public API jaxort implements.

The names come from the installed JAX (the version in uv.lock), so the page is compared, not hand-written:

    uv run --extra test python scripts/gen_coverage.py

tests/test_docs.py fails when the page is out of date.
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil
import warnings
from pathlib import Path
from types import ModuleType

import jax
import numpy as np

import jaxort

OUTPUT = Path(__file__).resolve().parent.parent / "docs" / "reference" / "coverage.md"
JAX_API = "https://docs.jax.dev/en/latest/_autosummary/{}.html"

# Modules other than jax.numpy and jax.scipy.stats, by their name under `jax`.
MODULES = ("", "lax", "random", "nn", "numpy.linalg", "scipy.linalg", "scipy.special", "tree", "tree_util")


def _module(root: str, path: str) -> ModuleType:
    # By attribute, not by import: jaxort.numpy.linalg is an attribute of the jaxort.numpy module.
    module = importlib.import_module(root)
    for part in path.split(".") if path else ():
        module = getattr(module, part) if hasattr(module, part) else importlib.import_module(f"{module.__name__}.{part}")
    return module


def _functions(module: ModuleType) -> list[str]:
    """Public functions of a JAX module (classes, dtypes, constants and submodules are left out)."""
    names = []
    with warnings.catch_warnings():  # reading a deprecated JAX name warns
        warnings.simplefilter("ignore")
        for name in dir(module):
            if name.startswith("_"):
                continue
            value = getattr(module, name, None)
            if callable(value) and not isinstance(value, type) and not inspect.ismodule(value):
                names.append(name)
    return sorted(names)


def _implemented(module: ModuleType) -> set[str]:
    """Names that the jaxort module defines itself (not through a NumPy fallback)."""
    return {name for name, value in vars(module).items() if not name.startswith("_") and callable(value)}


def _link(path: str, name: str) -> str:
    qualified = ".".join(part for part in ("jax", path, name) if part)
    return f"[`{name}`]({JAX_API.format(qualified)})"


def _plain(names: list[str]) -> str:
    return ", ".join(f"`{name}`" for name in names)


def _collapsed(summary: str, names: list[str]) -> list[str]:
    if not names:
        return []
    return ['<details markdown="1">', f"<summary>{summary} ({len(names)})</summary>", "", _plain(names), "", "</details>", ""]


def _numpy_section() -> tuple[list[str], tuple[str, int, int]]:
    names = _functions(jax.numpy)
    implemented = _implemented(jaxort.numpy)
    traced = [name for name in names if name in implemented]
    constant = [name for name in names if name not in implemented and callable(getattr(np, name, None))]
    missing = [name for name in names if name not in implemented and name not in constant]
    lines = [
        "## jax.numpy",
        "",
        f"### Works on traced and constant arrays ({len(traced)})",
        "",
        ", ".join(_link("numpy", name) for name in traced),
        "",
        f"### Works on constant arrays only ({len(constant)})",
        "",
        "These are NumPy's own functions. They raise `NotImplementedError` when an argument depends on the input of a",
        "`jit`, `vmap` or `grad` function, and they follow NumPy's semantics where those differ from JAX's.",
        "",
        _plain(constant),
        "",
        f"### Not available ({len(missing)})",
        "",
        _plain(missing),
        "",
    ]
    return lines, ("jax.numpy", len(traced), len(names))


def _module_section(path: str) -> tuple[list[str], tuple[str, int, int]]:
    title = f"jax.{path}" if path else "jax"
    names = _functions(_module("jax", path))
    implemented = _implemented(_module("jaxort", path))
    present = [name for name in names if name in implemented]
    missing = [name for name in names if name not in implemented]
    lines = [f"## {title}", "", ", ".join(_link(path, name) for name in present), ""]
    lines += _collapsed("Not implemented", missing)
    return lines, (title, len(present), len(names))


def _stats_section() -> tuple[list[str], tuple[str, int, int]]:
    lines = ["## jax.scipy.stats", "", "| Distribution | Implemented | Not implemented |", "|---|---|---|"]
    missing_distributions, total, count = [], 0, 0
    ours = {info.name for info in pkgutil.iter_modules(jaxort.scipy.stats.__path__) if not info.name.startswith("_")}
    for info in pkgutil.iter_modules(jax.scipy.stats.__path__):
        if info.name.startswith("_"):
            continue
        path = f"scipy.stats.{info.name}"
        names = _functions(_module("jax", path))
        total += len(names)
        if info.name not in ours:
            missing_distributions.append(info.name)
            continue
        implemented = _implemented(_module("jaxort", path))
        present = [name for name in names if name in implemented]
        count += len(present)
        links = ", ".join(_link(path, name) for name in present)
        lines.append(f"| `{info.name}` | {links} | {_plain([name for name in names if name not in implemented])} |")
    lines.append("")
    lines += _collapsed("Distributions not implemented", sorted(missing_distributions))
    return lines, ("jax.scipy.stats", count, total)


def render() -> str:
    """The whole page."""
    sections = [_numpy_section()] + [_module_section(path) for path in MODULES] + [_stats_section()]
    lines = [
        "<!-- Generated by scripts/gen_coverage.py. Do not edit by hand. -->",
        "",
        "# API coverage",
        "",
        f"Function names of JAX {jax.__version__} that jaxort implements. Each implemented name links to its page in the",
        "[JAX documentation](https://docs.jax.dev/en/latest/jax.html). A name listed here may still support fewer",
        "arguments than JAX's version: see the [API reference](api.md) and",
        "[Differences from JAX](../user_guide/differences_from_jax.md).",
        "",
        "Only functions are counted, not classes, dtypes or constants.",
        "",
        "| Module | Implemented | In JAX |",
        "|---|---:|---:|",
    ]
    lines += [f"| `{title}` | {count} | {total} |" for _, (title, count, total) in sections]
    lines.append("")
    for section, _ in sections:
        lines += section
    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(render())
