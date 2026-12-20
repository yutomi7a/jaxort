"""Run real JAX computations on jaxort's ONNX backend.

Without XLA, every computation JAX dispatches ends in `pjit._pjit_call_impl_python`, which would lower the jaxpr to
StableHLO and compile it, and every transfer (`jnp.asarray(numpy_array)`, `jax.device_put`) in
`dispatch._device_put_impl`, which asks XLA for devices. `install()` replaces both: the jaxpr is exported to ONNX with jax2onnx and run on
the backend jaxort already uses (onnxruntime, or onnxruntime-web in Pyodide). Results are `OrtArray`s, concrete
arrays that hold a NumPy array on the host and have the methods of `jax.Array`.

Jaxprs made only of data movement (casts, reshapes, broadcasts, device_put; JAX emits these for `jnp.array(...)`)
and integer bit operations are evaluated with NumPy instead, which needs no model and also works while jax2onnx
itself is being imported. Both give exactly what XLA gives. This also covers `jax.random.key(seed)` outside `jit`, whose
jaxpr jax2onnx 0.20 exports with an int32 BitShift that onnxruntime rejects.
"""
from __future__ import annotations

import collections
import contextlib
import functools
import math
from collections.abc import Callable, Generator, Iterator, Sequence
from typing import Any, cast

import numpy as np

from .. import _runtime

# jax2onnx settings: JAX's own threefry random bits (bit-exact keys and samples); the float samplers need BitCast,
# which is in opset 26.
OPSET = 26
PRNG_MODE = "threefry"
# onnxruntime-web release that runs opset 26 (jaxort's own models need only opset 18).
ORT_VERSION = "1.31.1"
ORT_URL = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/"
# Number of exported models kept, most recently used first.
CACHE_SIZE = 256

STATS = {"numpy": 0, "exports": 0, "runs": 0}


def _broadcast_in_dim(value: np.ndarray, *, shape: Sequence[int], broadcast_dimensions: Sequence[int],
                      **params: Any) -> np.ndarray:
    new_axes = tuple(axis for axis in range(len(shape)) if axis not in broadcast_dimensions)
    return np.broadcast_to(np.expand_dims(value, new_axes), shape)


def _shift(value: np.ndarray, amount: np.ndarray, *, left: bool) -> np.ndarray:
    """lax.shift_left / shift_right_logical: on the bit pattern, and 0 when the amount is out of [0, bits)."""
    value, amount = np.asarray(value), np.asarray(amount)
    unsigned = np.dtype(f"uint{value.dtype.itemsize * 8}")
    bits = value.astype(unsigned, copy=False) if value.dtype == unsigned else value.view(unsigned)
    in_range = (amount >= 0) & (amount < value.dtype.itemsize * 8)
    safe_amount = np.where(in_range, amount, 0).astype(unsigned)
    shifted = np.left_shift(bits, safe_amount) if left else np.right_shift(bits, safe_amount)
    return np.where(in_range, shifted, unsigned.type(0)).astype(unsigned).view(value.dtype)


def _iota(*, dtype: Any, shape: Sequence[int], dimension: int, **params: Any) -> np.ndarray:
    index_shape = [1] * len(shape)
    index_shape[dimension] = shape[dimension]
    return np.broadcast_to(np.arange(shape[dimension], dtype=dtype).reshape(index_shape), shape)


# Primitives that only move, cast or combine bits, evaluated with NumPy (exactly as XLA computes them).
_NUMPY_RULES: dict[str, Callable[..., Any]] = {
    "convert_element_type": lambda value, *, new_dtype, **params: np.asarray(value).astype(new_dtype),
    "device_put": lambda *values, **params: list(values),
    "broadcast_in_dim": _broadcast_in_dim,
    "reshape": lambda value, *, new_sizes, **params: np.reshape(value, new_sizes),
    "concatenate": lambda *values, dimension, **params: np.concatenate(values, axis=dimension),
    "iota": _iota,
    "and": lambda a, b, **params: np.bitwise_and(a, b),
    "or": lambda a, b, **params: np.bitwise_or(a, b),
    "xor": lambda a, b, **params: np.bitwise_xor(a, b),
    "shift_left": lambda a, b, **params: _shift(a, b, left=True),
    "shift_right_logical": lambda a, b, **params: _shift(a, b, left=False),
}


def _evaluate_with_numpy(closed_jaxpr: Any, args: Sequence[np.ndarray]) -> list[np.ndarray] | None:
    """Evaluate the jaxpr with NumPy, or return None if it has a primitive outside `_NUMPY_RULES`."""
    from jax._src import core

    jaxpr = closed_jaxpr.jaxpr
    if any(str(equation.primitive) not in _NUMPY_RULES for equation in jaxpr.eqns):
        return None
    values: dict[Any, Any] = dict(zip(jaxpr.constvars, map(np.asarray, closed_jaxpr.consts), strict=True))
    values.update(zip(jaxpr.invars, args, strict=True))

    def read(variable: Any) -> Any:
        return variable.val if isinstance(variable, core.Literal) else values[variable]

    for equation in jaxpr.eqns:
        result = _NUMPY_RULES[str(equation.primitive)](*map(read, equation.invars), **equation.params)
        results = result if equation.primitive.multiple_results else [result]
        values.update(zip(equation.outvars, results, strict=True))
    return [read(variable) for variable in jaxpr.outvars]


@contextlib.contextmanager
def _patches_without_missing_targets(apply_patches: Callable[..., Any],
                                      specs: Sequence[Any]) -> Generator[None]:
    """jax2onnx patches flax and equinox functions too, and fails when they are not installed: skip those."""
    from jax2onnx.plugins import _patching

    available = []
    for spec in specs:
        try:
            _patching._resolve(spec.target)
        except ImportError:
            continue
        available.append(spec)
    with apply_patches(available):
        yield


def _import_jax2onnx() -> Callable[..., Any]:
    import logging

    # jax2onnx logs a traceback for each plugin it cannot import. Without flax and equinox (and without devices,
    # which the equinox plugins' test data asks for) those are expected, so keep them quiet.
    plugin_logger = logging.getLogger("jax2onnx.plugins.plugin_system")
    level = plugin_logger.level
    plugin_logger.setLevel(logging.ERROR)
    try:
        from jax2onnx.plugins import _patching, plugin_system

        if not isinstance(_patching.apply_patches, functools.partial):
            # Any: type checkers let only jax2onnx's own function be assigned to `apply_patches`.
            patched = cast(Any, functools.partial(_patches_without_missing_targets, _patching.apply_patches))
            _patching.apply_patches = patched
            plugin_system.apply_patches = patched
        from jax2onnx import to_onnx
    finally:
        plugin_logger.setLevel(level)
    return to_onnx


def _iota_2x32_shape(*, shape: Sequence[int], **params: Any) -> list[Any]:
    """`prng.iota_2x32_shape` from lax ops: the row-major index as (high, low) uint32 words (high is 0 below 2**32)."""
    from jax import lax

    if math.prod(shape) >= 2**32:
        raise NotImplementedError("random arrays of 2**32 or more elements")
    index = lax.full(shape, 0, np.uint32)
    stride = 1
    for axis in reversed(range(len(shape))):
        index = index + lax.broadcasted_iota(np.uint32, shape, axis) * np.uint32(stride)
        stride *= shape[axis]
    return [lax.full(shape, 0, np.uint32), index]


def _evaluate_for_export(closed_jaxpr: Any, args: Sequence[Any]) -> list[Any]:
    """Evaluate the jaxpr under jax2onnx's trace, rewriting what jax2onnx has no plugin for.

    JAX's random functions, when not under `jit`, dispatch jaxprs with the low-level primitives `threefry2x32` and
    `iota_2x32_shape` (under `jit` they stay `random_bits` etc., which jax2onnx converts itself). Both are expanded
    into lax operations here, `threefry2x32` with JAX's own reference implementation. Nested `jit` calls are inlined
    so that the rewriting reaches them too.
    """
    from jax._src import core, pjit
    from jax._src.random import prng, threefry2x32

    jaxpr = closed_jaxpr.jaxpr
    values: dict[Any, Any] = dict(zip(jaxpr.constvars, closed_jaxpr.consts, strict=True))
    values.update(zip(jaxpr.invars, args, strict=True))

    def read(variable: Any) -> Any:
        return variable.val if isinstance(variable, core.Literal) else values[variable]

    for equation in jaxpr.eqns:
        inputs = [read(variable) for variable in equation.invars]
        if equation.primitive is threefry2x32.threefry2x32_p:
            results = list(threefry2x32._threefry2x32_lowering(*inputs, use_rolled_loops=False))
        elif equation.primitive is prng.iota_2x32_shape_p:
            results = _iota_2x32_shape(**equation.params)
        elif equation.primitive is pjit.jit_p:
            results = _evaluate_for_export(equation.params["jaxpr"], inputs)
        else:
            result = equation.primitive.bind(*inputs, **equation.params)
            results = result if equation.primitive.multiple_results else [result]
        values.update(zip(equation.outvars, results, strict=True))
    return [read(variable) for variable in jaxpr.outvars]


def _is_key(aval: Any) -> bool:
    from jax._src import dtypes

    return dtypes.issubdtype(aval.dtype, dtypes.extended)


class _Model:
    """An exported jaxpr loaded on jaxort's backend. Typed PRNG keys cross it as their raw uint32 data."""

    def __init__(self, closed_jaxpr: Any) -> None:
        import jax
        from jax._src import core
        from jax._src.random import prng

        def physical_function(*raw_args: Any) -> list[Any]:
            args = [prng.random_wrap(arg, impl=aval.dtype._impl) if _is_key(aval) else arg
                    for arg, aval in zip(raw_args, closed_jaxpr.in_avals, strict=True)]
            outputs = _evaluate_for_export(closed_jaxpr, args)
            return [prng.random_unwrap(output) if _is_key(aval) else output
                    for output, aval in zip(outputs, closed_jaxpr.out_avals, strict=True)]

        try:
            to_onnx = _import_jax2onnx()
        except ImportError as error:
            raise ImportError("jaxort.realjax computes with jax2onnx, which is not installed") from error
        physical_avals = [core.physical_aval(aval) for aval in closed_jaxpr.in_avals]
        specs = [jax.ShapeDtypeStruct(aval.shape, aval.dtype) for aval in physical_avals]
        model = to_onnx(physical_function, specs, model_name="jit", prng_mode=PRNG_MODE, opset=OPSET)
        self.input_names = [value.name for value in model.graph.input]
        if len(self.input_names) != len(specs):
            raise NotImplementedError(f"jax2onnx kept {len(self.input_names)} of the {len(specs)} inputs")
        self.session = _runtime.Session(_runtime.get_backend(), model.SerializeToString())
        STATS["exports"] += 1

    def run(self, args: Sequence[np.ndarray]) -> list[np.ndarray]:
        STATS["runs"] += 1
        return self.session.run(dict(zip(self.input_names, args, strict=True)))


# id(jaxpr) -> (jaxpr, model). The jaxpr is kept so that its id is not reused while the entry exists.
_models: collections.OrderedDict[int, tuple[Any, _Model]] = collections.OrderedDict()


def _model(closed_jaxpr: Any) -> _Model:
    entry = _models.get(id(closed_jaxpr))
    if entry is not None and entry[0] is closed_jaxpr:
        _models.move_to_end(id(closed_jaxpr))
        return entry[1]
    model = _Model(closed_jaxpr)
    _models[id(closed_jaxpr)] = (closed_jaxpr, model)
    while len(_models) > CACHE_SIZE:
        _models.popitem(last=False)
    return model


def _call_impl(*args: Any, jaxpr: Any, **params: Any) -> tuple[list[Any], None, None, list[Any]]:
    """Replacement for `pjit._pjit_call_impl_python`: returns (outputs, compiled, profiler, const_args)."""
    from jax._src import core
    from jax._src.random import prng

    has_keys = any(map(_is_key, (*jaxpr.in_avals, *jaxpr.out_avals)))
    inputs = []
    for arg, aval in zip(args, jaxpr.in_avals, strict=True):
        if _is_key(aval):
            aval, arg = core.physical_aval(aval), arg._base_array
        inputs.append(np.asarray(arg, dtype=aval.dtype))
    outputs = None if has_keys else _evaluate_with_numpy(jaxpr, inputs)
    if outputs is None:
        outputs = _model(jaxpr).run(inputs)
    else:
        STATS["numpy"] += 1
    arrays = []
    for output, aval in zip(outputs, jaxpr.out_avals, strict=True):
        physical = core.physical_aval(aval) if _is_key(aval) else aval
        array = OrtArray(np.asarray(output, dtype=physical.dtype).reshape(physical.shape), physical)
        arrays.append(prng.PRNGKeyArray(aval.dtype._impl, array) if _is_key(aval) else array)
    return arrays, None, None, []


OrtArray: Any = None


def _define_array_class() -> type:
    from jax._src import basearray, core, dtypes
    from jax._src.numpy import array_methods

    class OrtArrayImpl(basearray.Array):
        """A concrete JAX array: a NumPy array on the host and its aval; operators and methods as on `jax.Array`."""

        __slots__ = ("_value", "aval")

        def __init__(self, value: np.ndarray, aval: Any) -> None:
            self._value = value
            self.aval = aval

        # basearray.Array declares a narrower __array__ than the NumPy protocol, which this one follows.
        def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:  # ty: ignore[incompatible-method-override]
            return self._value if dtype is None else self._value.astype(dtype)

        @property
        def shape(self) -> tuple[int, ...]:
            return self._value.shape

        @property
        def dtype(self) -> np.dtype:
            return self._value.dtype

        @property
        def ndim(self) -> int:
            return self._value.ndim

        @property
        def size(self) -> int:
            return self._value.size

        @property
        def weak_type(self) -> bool:
            return self.aval.weak_type

        def __repr__(self) -> str:
            # As ArrayImpl.__repr__: `Array([1., 2.], dtype=float32)`.
            prefix = "Array("
            dtype_text = f"dtype={self.dtype.name}" + (", weak_type=True" if self.aval.weak_type else "")
            line_width = np.get_printoptions()["linewidth"]
            if self.size == 0:
                text = f"[], shape={self.shape}"
            elif self._value.nbytes >= 1 << 20:
                text = f"shape={self.shape}"
            else:
                text = np.array2string(self._value, prefix=prefix, suffix=",", separator=", ",
                                       max_line_width=line_width)
            last_line_length = len(text) - text.rfind("\n") + 1
            separator = " " * len(prefix) if last_line_length + len(dtype_text) + 2 > line_width else " "
            return f"{prefix}{text},{separator}{dtype_text})"

        def __str__(self) -> str:
            return str(self._value)

        def __len__(self) -> int:
            return len(self._value)

        def __iter__(self) -> Iterator[Any]:
            return (self[index] for index in range(len(self)))

        def __bool__(self) -> bool:
            return bool(self._value)

        def __int__(self) -> int:
            return int(self._value)

        def __float__(self) -> float:
            return float(self._value)

        def __index__(self) -> int:
            return int(self._value)

        def tolist(self) -> Any:
            return self._value.tolist()

        def item(self, *args: Any) -> Any:
            return self._value.item(*args)

        def block_until_ready(self) -> OrtArrayImpl:
            return self

        # Single-device, uncommitted: JAX's checks for placement accept these.
        sharding = None
        _committed = False

    own = {name: OrtArrayImpl.__dict__[name] for name in (
        "__array__", "shape", "dtype", "ndim", "size", "weak_type", "__repr__", "__str__", "__len__", "__iter__", "__bool__",
        "__int__", "__float__", "__index__", "tolist", "item", "block_until_ready", "sharding", "_committed")}
    # The operators and methods of jax.Array (`x + y`, `x.sum()`, `x[i]`, ...), as JAX sets them on ArrayImpl.
    array_methods._set_array_base_attributes(OrtArrayImpl)
    for name, value in own.items():
        setattr(OrtArrayImpl, name, value)
    OrtArrayImpl.__name__ = OrtArrayImpl.__qualname__ = "OrtArray"
    dtypes.register_canonicalize_value_handler(OrtArrayImpl, None)
    core.pytype_aval_mappings[OrtArrayImpl] = lambda array: array.aval
    return OrtArrayImpl


def _patch_key_sharding() -> None:
    """Typed PRNG keys (`jax.random.key`) derive their sharding from their base array's; ours have none."""
    from jax._src.random import prng

    sharding = prng.PRNGKeyArray.sharding
    if getattr(sharding, "_jaxort", False):
        return

    def key_sharding(self: Any) -> Any:
        return None if self._base_array.sharding is None else sharding.fget(self)

    key_sharding._jaxort = True  # ty: ignore[missing-attribute]
    setattr(prng.PRNGKeyArray, "sharding", property(key_sharding))  # noqa: B010  (ty: property type)


def _device_put(x: Any, *, device: Any = None, src: Any = None, copy: Any = None, aval: Any = None) -> Any:
    """Replacement for `dispatch._device_put_impl`: there is one host "device", so a put only makes an `OrtArray`."""
    from jax._src import core
    from jax._src.random import prng

    if isinstance(x, (OrtArray, prng.PRNGKeyArray)):
        return x
    if aval is None:
        aval = core.shaped_abstractify(x)
    return OrtArray(np.array(x, dtype=aval.dtype).reshape(aval.shape), aval)


def install() -> None:
    """Route JAX's dispatch to jaxort's backend, then import jax2onnx (its import already runs a few `jnp` calls)."""
    global OrtArray
    from jax._src import dispatch, pjit

    if OrtArray is None:
        OrtArray = _define_array_class()
    _patch_key_sharding()
    # setattr: the replacements take the same arguments, but are typed more loosely than JAX's own functions.
    setattr(pjit, "_pjit_call_impl_python", _call_impl)  # noqa: B010
    setattr(dispatch, "_device_put_impl", _device_put)  # noqa: B010
    if _runtime.in_pyodide() and _runtime._backend is None:
        _runtime.set_backend(_runtime.WebBackend(ORT_URL))
    # Without jax2onnx, tracing (make_jaxpr, grad of a traced function, ...) still works; computing raises.
    with contextlib.suppress(ImportError):
        _import_jax2onnx()
