"""The parts of jaxlib that JAX uses on the host while tracing, for running real JAX without jaxlib.

Two kinds of replacement:

- jaxlib's own C++ code, compiled to WebAssembly (`_jaxlib_wasm`, built from jaxlib's sources by
  `jaxlib_wasm/build.sh`): pytree, config, utils, weakref_lru_cache, _pretty_printer and canonicalize_value.
- Python stand-ins for the rest, which in jaxlib is tied to XLA: the jit / pjit entry points (always the slow path,
  which traces and then calls `pjit._pjit_call_impl_python`), `Array` (only as an `isinstance` target for tracers),
  partition specs, and tracebacks.

Every other jaxlib name is a placeholder from `_stub.py`. Device-side classes (shardings, `ArrayImpl`) are `None`,
which JAX's own code accepts.
"""
from __future__ import annotations

import sys
import types
from collections.abc import Callable, Sequence
from typing import Any

# The jaxlib release that the replacements follow. JAX requires exactly this jaxlib version.
JAXLIB_VERSION = "0.12.1"
# jaxlib's extension version (`jaxlib.xla_client._version`); JAX switches some code paths on it.
EXTENSION_VERSION = 525

# Submodules of the native module and the jaxlib modules whose names they provide.
NATIVE_SUBMODULES = ("pytree", "config", "utils", "weakref_lru_cache", "pretty_printer", "canonicalize")
CANONICALIZE_NAMES = (
    "canonicalize_value",
    "register_canonicalize_value_handler",
    "set_typed_int_type",
    "set_typed_float_type",
    "set_typed_complex_type",
    "set_typed_ndarray_type",
    "set_invalid_input_exception",
    "set_valid_dtypes",
)


class ArgumentSignature:
    """The cache key of a jit call (`jax_jit.ArgumentSignature`), with jaxlib's hashing and equality rules."""

    def __init__(self, dynamic_arg_treedefs: tuple[Any, ...], dynamic_arg_names: tuple[str, ...],
                 static_args: tuple[Any, ...], static_arg_names: tuple[str, ...]) -> None:
        self.dynamic_arg_treedefs = dynamic_arg_treedefs
        self.dynamic_arg_names = dynamic_arg_names
        self.static_args = static_args
        self.static_arg_names = static_arg_names

    def __hash__(self) -> int:
        hashes = []
        for value in self.static_args:
            try:
                hashes.append(hash(value))
            except TypeError as error:
                raise ValueError(
                    "Non-hashable static arguments are not supported. An error occurred while trying to hash an "
                    f"object of type {type(value)}, {value}. The error was:\n{type(error).__name__}: {error}\n"
                ) from None
        return hash((self.dynamic_arg_treedefs, self.dynamic_arg_names, tuple(hashes), self.static_arg_names))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArgumentSignature):
            return NotImplemented
        if (self.dynamic_arg_treedefs != other.dynamic_arg_treedefs or self.dynamic_arg_names != other.dynamic_arg_names
                or self.static_arg_names != other.static_arg_names or len(self.static_args) != len(other.static_args)):
            return False
        for mine, theirs in zip(self.static_args, other.static_args, strict=True):
            try:
                if type(mine) is not type(theirs) or not bool(mine == theirs):
                    return False
            except Exception as error:
                raise ValueError(
                    "static arguments should be comparable using __eq__.The following error was raised when "
                    f"comparing two objects of types {type(mine)} and {type(theirs)}. The error was:\n"
                    f"{type(error).__name__}: {error}"
                ) from None
        return True


def parse_arguments(positional_args: Sequence[Any], keyword_args: Sequence[Any], kwnames: Sequence[str],
                    static_argnums: Sequence[int], static_argnames: Sequence[str],
                    pytree_registry: Any) -> tuple[ArgumentSignature, list[Any]]:
    """`jax_jit.parse_arguments`: split static from dynamic arguments and flatten the dynamic ones.

    As in jaxlib, keyword arguments are taken in the order of their names, not the order of the call: JAX relies on
    this when it matches the flattened leaves to the parameters (jax.random.categorical gave wrong samples without it).
    """
    count = len(positional_args)
    leaves: list[Any] = []
    treedefs = []
    static_args = []

    def flatten(value: Any) -> None:
        value_leaves, treedef = pytree_registry.flatten(value)
        leaves.extend(value_leaves)
        treedefs.append(treedef)

    for index, value in enumerate(positional_args):
        if any(index == (number if number >= 0 else number + count) for number in static_argnums):
            static_args.append(value)
        else:
            flatten(value)
    dynamic_names, static_names = [], []
    for name, value in sorted(zip(kwnames, keyword_args, strict=True), key=lambda item: item[0]):
        if name in static_argnames:
            static_names.append(name)
            static_args.append(value)
        else:
            dynamic_names.append(name)
            flatten(value)
    signature = ArgumentSignature(tuple(treedefs), tuple(dynamic_names), tuple(static_args), tuple(static_names))
    return signature, leaves


class PjitFunction:
    """What `jax.jit` returns (`_jax.PjitFunction`), without the C++ fast path: every call goes to `cache_miss`."""

    def __init__(self, name: str, fun: Callable[..., Any], cache_miss: Callable[..., Any], *rest: Any) -> None:
        self.__name__ = name
        self._fun = fun
        self._cache_miss = cache_miss

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._cache_miss(*args, **kwargs)[0]

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        return self if instance is None else types.MethodType(self, instance)


def pjit(name: str, fun: Callable[..., Any], cache_miss: Callable[..., Any], *rest: Any) -> PjitFunction:
    """`_jax.pjit`. Each function gets its own subclass, because JAX sets attributes on `type(jitted_function)`."""
    function_class = type("PjitFunction", (PjitFunction,), {})
    return function_class(name, fun, cache_miss, *rest)


class PjitFunctionCache:
    """`_jax.PjitFunctionCache`: there is no fast path to cache, so it holds nothing."""

    def __init__(self, capacity: int | None = None) -> None:
        pass

    @staticmethod
    def clear_all() -> None:
        pass

    def clear(self) -> None:
        pass


# The tracer classes JAX registers with `set_tracer_class`: they count as `jax.Array`, as in jaxlib.
_tracer_classes: list[type] = []


class _ArrayMeta(type):
    def __instancecheck__(cls, instance: Any) -> bool:
        return cls.__subclasscheck__(type(instance))

    def __subclasscheck__(cls, subclass: type) -> bool:
        # Only `Array` itself accepts tracers; JAX's subclasses of it (ArrayImpl and others) must not.
        if cls is Array and any(issubclass(subclass, tracer) for tracer in _tracer_classes):
            return True
        return type.__subclasscheck__(cls, subclass)


class Array(metaclass=_ArrayMeta):
    """`jax.Array` as jaxlib defines it: the base class of concrete arrays, and an `isinstance` target for tracers."""

    __slots__ = ()


# `set_pspec_unconstrained` gives the object that stands for an unconstrained partition.
_unconstrained: list[Any] = []


def canonicalize_partition(partition: Any) -> Any:
    """`_jax.canonicalize_partition`: one-element tuples become their element, empty ones None."""
    if partition is None or (_unconstrained and partition is _unconstrained[0]):
        return partition
    if isinstance(partition, (list, tuple)):
        partition = tuple(partition)
        if len(partition) == 1:
            return partition[0]
        if len(partition) == 0:
            return None
    return partition


def canonicalize_partitions(partitions: Sequence[Any]) -> tuple[Any, ...]:
    return tuple(canonicalize_partition(partition) for partition in partitions)


class Traceback:
    """`xla_client.Traceback`: the Python frames where a JAX operation was created (for error messages)."""

    __slots__ = ("_frames",)

    def __init__(self, frames: tuple[list[types.CodeType], list[int]]) -> None:
        self._frames = frames

    @staticmethod
    def get_traceback() -> Traceback:
        frame: types.FrameType | None = sys._getframe(1)
        codes, last_instructions = [], []
        while frame is not None:
            codes.append(frame.f_code)
            last_instructions.append(frame.f_lasti)
            frame = frame.f_back
        return Traceback((codes, last_instructions))

    def raw_frames(self) -> tuple[list[types.CodeType], list[int]]:
        return self._frames

    @staticmethod
    def code_addr2location(code: types.CodeType, last_instruction: int) -> tuple[str, int, int, int, int]:
        """(file name, line, column, end line, end column) of the instruction at byte offset `last_instruction`."""
        position = None
        for index, instruction_position in enumerate(code.co_positions()):
            if index * 2 >= last_instruction:  # one 2-byte code unit per entry
                position = instruction_position
                break
        line, end_line, column, end_column = position or (code.co_firstlineno, code.co_firstlineno, 0, 0)
        line = line or code.co_firstlineno
        return (code.co_filename, line, column or 0, end_line or line, end_column or 0)

    def as_python_traceback(self) -> None:
        return None

    @property
    def frames(self) -> list[Any]:
        return []


def replacements(native: Any) -> dict[tuple[str, str], Any]:
    """The objects that replace jaxlib names, keyed by (module, attribute).

    `native` is the `_jaxlib_wasm` module, or any object with the same submodules (`NATIVE_SUBMODULES`).
    """
    canonicalize = native.canonicalize
    jax_jit = types.SimpleNamespace(
        parse_arguments=parse_arguments,
        ArgumentSignature=ArgumentSignature,
        set_enable_x64_state=canonicalize.set_enable_x64_state,
        set_disable_jit_state=lambda state: None,
        set_post_hook_state=lambda state: None,
    )
    result: dict[tuple[str, str], Any] = {
        ("jaxlib.version", "__version__"): JAXLIB_VERSION,
        ("jaxlib.version", "_version"): JAXLIB_VERSION,
        ("jaxlib.xla_client", "_version"): EXTENSION_VERSION,
        ("jaxlib.xla_client", "_xla_version"): 0,
        ("jaxlib.xla_client", "_ifrt_version"): 0,
        ("jaxlib._jax", "pytree"): native.pytree,
        ("jaxlib._jax", "config"): native.config,
        ("jaxlib._jax", "jax_jit"): jax_jit,
        ("jaxlib._jax", "pjit"): pjit,
        ("jaxlib._jax", "PjitFunction"): PjitFunction,
        ("jaxlib._jax", "PjitFunctionCache"): PjitFunctionCache,
        ("jaxlib._jax", "Array"): Array,
        ("jaxlib.xla_client", "Array"): Array,
        ("jaxlib._jax", "set_tracer_class"): _tracer_classes.append,
        ("jaxlib._jax", "canonicalize_partition"): canonicalize_partition,
        ("jaxlib._jax", "canonicalize_partitions"): canonicalize_partitions,
        ("jaxlib._jax", "set_pspec_unconstrained"): _unconstrained.append,
        ("jaxlib._jax", "Traceback"): Traceback,
        ("jaxlib.xla_client", "Traceback"): Traceback,
    }
    for name in CANONICALIZE_NAMES:
        result[("jaxlib._jax", name)] = getattr(canonicalize, name)
    whole_modules = (("jaxlib.utils", native.utils), ("jaxlib.weakref_lru_cache", native.weakref_lru_cache),
                     ("jaxlib._pretty_printer", native.pretty_printer))
    for module_name, submodule in whole_modules:
        for name in dir(submodule):
            if not name.startswith("__"):
                result[(module_name, name)] = getattr(submodule, name)
    # Device-side classes: JAX checks `isinstance(x, Sharding)` etc. only when they are classes.
    for name in ("Sharding", "SingleDeviceSharding", "GSPMDSharding", "NamedSharding", "ArrayImpl"):
        result[("jaxlib.xla_client", name)] = None
    return result
