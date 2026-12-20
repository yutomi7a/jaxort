# Smoke test of _jaxlib_wasm in Pyodide: each of the 6 submodules is loaded and does real work.
import numpy as np
import _jaxlib_wasm as N

out = [f"submodules: {', '.join(k for k in ('pytree', 'config', 'utils', 'weakref_lru_cache', 'pretty_printer', 'canonicalize') if hasattr(N, k))}"]

# pytree
reg = N.pytree.default_registry()
leaves, treedef = reg.flatten({"a": (1, 2), "b": [3, None]})
out.append(f"pytree: leaves={leaves} rebuilt={treedef.unflatten([10, 20, 30])}")

# config
x64 = N.config.Config("enable_x64", False)
out.append(f"config: {x64.value}")

# weakref_lru_cache
calls = []
class Ctx: pass
cache = N.weakref_lru_cache.weakref_lru_cache(lambda: None, lambda ctx, v: (calls.append(v), v * 2)[1], 16)
ctx = Ctx()
out.append(f"weakref_lru_cache: {cache(ctx, 3)}, {cache(ctx, 3)}, calls={len(calls)}")

# pretty_printer
P = N.pretty_printer
out.append("pretty_printer: " + repr(P.text("let") + P.nest(2, P.text(" x = 1"))))

# canonicalize: same API as jaxlib._jax (TypedInt etc. are simple stand-ins here)
class TypedInt(int):
    def __new__(cls, v, dtype): o = super().__new__(cls, v); o.dtype = dtype; return o
class TypedFloat(float):
    def __new__(cls, v, dtype): o = super().__new__(cls, v); o.dtype = dtype; return o
class TypedComplex(complex):
    def __new__(cls, v, dtype): o = super().__new__(cls, v); o.dtype = dtype; return o
class TypedNdArray:
    def __init__(self, a): self.dtype = a.dtype
class InvalidInput(TypeError): pass
C = N.canonicalize
for f, t in ((C.set_typed_int_type, TypedInt), (C.set_typed_float_type, TypedFloat),
             (C.set_typed_complex_type, TypedComplex), (C.set_typed_ndarray_type, TypedNdArray)):
    f(t)
C.set_invalid_input_exception(InvalidInput)
C.set_valid_dtypes({np.dtype(d) for d in ("bool", "int8", "int32", "int64", "uint32", "float32", "float64", "complex64", "complex128")})
C.set_enable_x64_state(x64)
show = lambda v: f"{type(v).__name__}:{v.dtype}"
values = (1, 1.5, 1j, np.ones(2, np.float64), np.float64(2))
out.append("canonicalize x64=False: " + ", ".join(show(C.canonicalize_value(v)) for v in values))
x64.set_global(True)
out.append("canonicalize x64=True: " + ", ".join(show(C.canonicalize_value(v)) for v in values))
try:
    C.canonicalize_value("s")
except InvalidInput as e:
    out.append(f"canonicalize error: {e}")
print("\n".join(out))
