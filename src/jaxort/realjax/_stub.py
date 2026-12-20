"""Import hook that makes every `jaxlib.*` module importable without jaxlib.

JAX imports many names from jaxlib that it only uses on devices (XLA clients, compilers, shardings, profilers).
Here every such module is a `StubModule`: an attribute that has no replacement is a placeholder class, which can be
called, subclassed, used as a context manager or as a type annotation, and does nothing. The names JAX really uses
on the host while tracing get real replacements, registered in `REPLACEMENTS` by `_jaxlib.py`.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
import types
from collections.abc import Iterator, Mapping
from typing import Any

# (module name, attribute name) -> the object JAX gets instead of a placeholder.
REPLACEMENTS: dict[tuple[str, str], Any] = {}

# Placeholders are created once per name, so that `isinstance` checks against them are consistent.
_placeholders: dict[str, type] = {}


class _PlaceholderMeta(type):
    """Metaclass of placeholder classes: their attributes are placeholders too, and `T[...]` / `T | U` are `T`."""

    def __getattr__(cls, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return placeholder(f"{cls.__qualname__}.{name}")

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        # Classes that JAX derives from a placeholder are real classes and get their arguments.
        if cls.__dict__.get("__module__") != __name__:
            return type.__call__(cls, *args, **kwargs)
        return type.__call__(cls)

    def __getitem__(cls, item: Any) -> type:
        return cls

    def __or__(cls, other: Any) -> type:
        return cls

    def __ror__(cls, other: Any) -> type:
        return cls


class _Placeholder(metaclass=_PlaceholderMeta):
    """Instance of a placeholder class: does nothing, is falsy, iterates as empty and works as a context manager."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return placeholder(f"{type(self).__qualname__}().{name}")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return placeholder(f"{type(self).__qualname__}()()")()

    def __iter__(self) -> Iterator[Any]:
        return iter(())

    def __bool__(self) -> bool:
        return False

    def __enter__(self) -> _Placeholder:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


def placeholder(name: str) -> type:
    """The placeholder class for a dotted name such as `jaxlib._jax.Client`."""
    if name not in _placeholders:
        _placeholders[name] = _PlaceholderMeta(name, (_Placeholder,), {"__qualname__": name, "__module__": __name__})
    return _placeholders[name]


class StubModule(types.ModuleType):
    """A `jaxlib.*` module: replacements first, then loaded submodules, then placeholders."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        key = (self.__name__, name)
        if key in REPLACEMENTS:
            return REPLACEMENTS[key]
        submodule = sys.modules.get(f"{self.__name__}.{name}")
        if submodule is not None:
            return submodule
        return placeholder(f"{self.__name__}.{name}")


class _Loader(importlib.abc.Loader):
    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        module = StubModule(spec.name)
        module.__path__ = []  # a package, so that any submodule can be imported
        return module

    def exec_module(self, module: types.ModuleType) -> None:
        # Set the replacements as real attributes too, so that `from jaxlib._jax import name` finds them quickly.
        for (module_name, name), value in REPLACEMENTS.items():
            if module_name == module.__name__:
                setattr(module, name, value)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        if fullname == "jaxlib" or fullname.startswith("jaxlib."):
            return importlib.machinery.ModuleSpec(fullname, _Loader(), is_package=True)
        return None


def install(replacements: Mapping[tuple[str, str], Any]) -> None:
    """Register the replacements and put the import hook in front of every other finder."""
    REPLACEMENTS.update(replacements)
    if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
