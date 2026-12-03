"""Core of the jax / jax.numpy stand-in: records computations as an ONNX graph.

memo-lang (pure Python) compiles `@memo` models into `@jax.jit` functions. jaxort's `jit` traces such a function once
per combination of argument types and records computations on argument-dependent values (class `T`) as ONNX nodes.
Values that do not depend on the arguments (domains, constants) are computed eagerly with NumPy (class `CArr`).
The recorded graph is serialized to an ONNX model (`_onnx.py`) and run with onnxruntime (onnxruntime-web in the browser).
Every recorded value has a leading batch axis B, so the same model computes both a single call (B=1) and
a call mapped with `jax.vmap` (B=N).
"""
import builtins
import functools
from typing import cast

import numpy as np

from . import _onnx, _runtime
from ._tree import tree_flatten, tree_leaves

# The graph currently being recorded; None outside tracing (ops on T only run while tracing).
_G = cast("Graph", None)

_ONNX_T = _onnx.DTYPE_TO_ONNX
F32, I32, I64, BOOL, U32 = (np.dtype(x) for x in ("float32", "int32", "int64", "bool", "uint32"))


def _canon(dt):
    dt = np.dtype(dt)
    if dt.kind == "f":
        return F32
    if dt.kind == "u" and dt.itemsize >= 4:
        return U32  # PRNG keys (jax.random) are uint32
    if dt.kind in "iu":
        return I32
    if dt.kind == "b":
        return BOOL
    raise TypeError(f"unsupported dtype {dt}")


class Graph:
    """A graph being recorded. A Loop body (a graph with a parent) shares the name counter, constants and shape table with the outer graph."""

    def __init__(self, parent=None):
        self.nodes, self.parent = [], parent
        if parent is None:
            self.root, self.inits, self.n = self, [], 0
            self.info = {}      # name -> (shape without the batch axis, dtype). Registered when a T is created (used by grad)
            self.consts = {}    # constant name -> value
            self.nograd = set()  # outputs of stop_gradient
            self.loops = {}     # name of a Loop's first output -> information for differentiation (see _loop)
            self.stacked = {}   # name of per-iteration Loop outputs reordered to (B, iterations, ...) -> name of the Loop output
        else:
            self.root, self.inits = parent.root, parent.inits
            self.info, self.consts, self.nograd = parent.info, parent.consts, parent.nograd
            self.loops, self.stacked = parent.loops, parent.stacked
        self.ref = None  # a traced value used to get the size of the batch axis B (used by _batch_const)

    def fresh(self, p="v"):
        self.root.n += 1
        return f"{p}{self.root.n}"

    def const(self, arr, dt=None):
        arr = np.asarray(arr)
        if dt is not None:
            arr = arr.astype(dt)
        name = self.fresh("c")
        arr = np.array(arr, order="C")  # ascontiguousarray would turn a 0-d array into a 1-d one
        self.inits.append((name, arr))
        self.consts[name] = arr
        return name

    def op(self, op, inputs, **attrs):
        out = self.fresh()
        self.nodes.append((op, list(inputs), [out], attrs))
        return out


class CArr(np.ndarray):
    """Eager constant. Only difference from ndarray: indexing with a traced index records a Gather."""

    def __getitem__(self, key):
        k = key if isinstance(key, tuple) else (key,)
        if builtins.any(isinstance(x, T) for x in k):
            return _gather_const(np.asarray(self), k)
        return super().__getitem__(key)


def _c(x):
    """Eager value → CArr with JAX-like default dtypes."""
    a = np.asarray(x)
    if a.dtype.kind in "fiu" and a.dtype not in (F32, I32, U32):
        a = a.astype(_canon(a.dtype))
    return a.view(CArr)


class T:
    """Traced value: ONNX tensor of physical shape (B, *shape)."""
    __array_ufunc__ = None  # make NumPy defer to our reflected operators

    def __init__(self, name, shape, dtype):
        self.name, self.shape, self.dtype = name, tuple(int(s) for s in shape), np.dtype(dtype)
        if _G is not None:
            _G.info[name] = (self.shape, self.dtype)

    ndim = property(lambda s: len(s.shape))
    size = property(lambda s: int(np.prod(s.shape)))

    def __len__(self):
        return self.shape[0]

    def __bool__(self):
        raise TypeError("traced value used in Python control flow (not allowed in memo/JAX either)")

    def __repr__(self):
        return f"T({self.name}, {self.shape}, {self.dtype})"

    def astype(self, dt):
        return _cast(self, _canon(dt))

    def sum(self, axis=None, keepdims=False):
        return _reduce("ReduceSum", self, axis, keepdims)

    def max(self, axis=None, keepdims=False):
        return _reduce("ReduceMax", self, axis, keepdims)

    def min(self, axis=None, keepdims=False):
        return _reduce("ReduceMin", self, axis, keepdims)

    def mean(self, axis=None, keepdims=False):
        return mean(self, axis, keepdims)

    def ravel(self):
        return reshape(self, (-1,))

    flatten = ravel
    T = property(lambda s: permute_dims(s))

    def squeeze(self, axis=None):
        return squeeze(self, axis)

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = axes[0]
        return permute_dims(self, axes or None)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        return reshape(self, shape)

    def __getitem__(self, key):
        k = key if isinstance(key, tuple) else (key,)
        if builtins.any(isinstance(x, T) for x in k):
            return _gather_traced(self, k)
        idx = np.arange(self.size).reshape(self.shape)[key]
        flat = T(_G.op("Reshape", [self.name, _G.const([0, -1], I64)]), (self.size,), self.dtype).name
        out = _G.op("Gather", [flat, _G.const(idx, I64)], axis=1)
        return T(out, idx.shape, self.dtype)

    # arithmetic
    def __add__(s, o): return _bin("Add", s, o)
    def __radd__(s, o): return _bin("Add", o, s)
    def __sub__(s, o): return _bin("Sub", s, o)
    def __rsub__(s, o): return _bin("Sub", o, s)
    def __mul__(s, o): return _bin("Mul", s, o)
    def __rmul__(s, o): return _bin("Mul", o, s)
    def __truediv__(s, o): return _bin("Div", s, o, force=F32)
    def __rtruediv__(s, o): return _bin("Div", o, s, force=F32)
    def __pow__(s, o): return _bin("Pow", s, o, force=F32)
    def __rpow__(s, o): return _bin("Pow", o, s, force=F32)
    def __floordiv__(s, o): return _floordiv(s, o)
    def __rfloordiv__(s, o): return _floordiv(o, s)
    def __mod__(s, o): return _mod(s, o)
    def __rmod__(s, o): return _mod(o, s)
    def __eq__(s, o): return _bin("Equal", s, o, out=BOOL)
    def __ne__(s, o): return _unary("Not", _bin("Equal", s, o, out=BOOL))
    def __lt__(s, o): return _bin("Less", s, o, out=BOOL)
    def __le__(s, o): return _bin("LessOrEqual", s, o, out=BOOL)
    def __gt__(s, o): return _bin("Greater", s, o, out=BOOL)
    def __ge__(s, o): return _bin("GreaterOrEqual", s, o, out=BOOL)
    def __and__(s, o): return _bitwise("And", s, o)
    __rand__ = __and__
    def __or__(s, o): return _bitwise("Or", s, o)
    __ror__ = __or__
    def __xor__(s, o): return _bitwise("Xor", s, o)
    __rxor__ = __xor__
    def __lshift__(s, o): return _shift(s, o, "LEFT")
    def __rshift__(s, o): return _shift(s, o, "RIGHT")
    def __matmul__(s, o): return matmul(s, o)
    def __rmatmul__(s, o): return matmul(o, s)

    def __invert__(s):
        if s.dtype == BOOL:
            return _unary("Not", s)
        return _unary("BitwiseNot", s)
    def __neg__(s): return _unary("Neg", s)
    def __abs__(s): return _unary("Abs", s)
    __hash__ = object.__hash__


def _cast(t, dt):
    if t.dtype == dt:
        return t
    return T(_G.op("Cast", [t.name], to=_ONNX_T[dt]), t.shape, dt)


def _pad(t, rank):
    """Insert logical axes at the front (after the batch axis) to reach `rank`."""
    k = rank - t.ndim
    if k <= 0:
        return t
    out = _G.op("Unsqueeze", [t.name, _G.const(list(range(1, 1 + k)), I64)])
    return T(out, (1,) * k + t.shape, t.dtype)


_RANK = {BOOL: 0, I32: 1, I64: 1, U32: 1, F32: 2, np.dtype("float64"): 3}  # float64 is only used internally (FMA in random)


def _bin(op, a, b, force=None, out=None, **attrs):
    ta, tb = isinstance(a, T), isinstance(b, T)
    da = a.dtype if ta else _canon(np.asarray(a).dtype)
    db = b.dtype if tb else _canon(np.asarray(b).dtype)
    # Python scalars are "weak" in JAX: they take the traced operand's dtype if compatible
    if not ta and np.ndim(a) == 0 and not isinstance(a, np.ndarray):
        da = db if _RANK[db] >= _RANK[_canon(np.asarray(a).dtype)] else F32
    if not tb and np.ndim(b) == 0 and not isinstance(b, np.ndarray):
        db = da if _RANK[da] >= _RANK[_canon(np.asarray(b).dtype)] else F32
    dt = force or builtins.max(da, db, key=lambda d: _RANK[d])
    if op in ("Add", "Sub", "Mul") and dt == BOOL:
        dt = I32
    sa, sb = (a.shape if ta else np.shape(a)), (b.shape if tb else np.shape(b))
    shape = np.broadcast_shapes(sa, sb)

    def prep(x, t):
        if t:
            return _pad(_cast(x, dt), len(shape)).name
        return _G.const(np.asarray(x), dt)

    na, nb = prep(a, ta), prep(b, tb)
    return T(_G.op(op, [na, nb], **attrs), shape, out or dt)


def _bitwise(kind, a, b):
    """& | ^. Logical ops for booleans, bitwise ops for integers (same as JAX)."""
    da = a.dtype if isinstance(a, T) else _canon(np.asarray(a).dtype)
    db = b.dtype if isinstance(b, T) else _canon(np.asarray(b).dtype)
    if da == BOOL and db == BOOL:
        return _bin(kind, a, b, force=BOOL)
    return _bin("Bitwise" + kind, a, b)


def _shift(a, b, direction):
    """<< and >>. ONNX BitShift only supports unsigned integers, so these work only on uint32 (PRNG keys)."""
    da = a.dtype if isinstance(a, T) else _canon(np.asarray(a).dtype)
    if da != U32:
        raise NotImplementedError("<< and >> on traced values only support uint32")
    return _bin("BitShift", a, b, force=U32, direction=direction)


def _isint(x):
    d = x.dtype if isinstance(x, T) else np.asarray(x).dtype
    return np.dtype(d).kind in "iub"


def _floordiv(a, b):
    if _isint(a) and _isint(b):
        q = _bin("Div", a, b)  # truncates toward zero; memo only uses non-negative indices
        return q
    return floor(_bin("Div", a, b, force=F32))


def _mod(a, b):
    if _isint(a) and _isint(b):
        return _bin("Mod", a, b)
    return a - floor(_bin("Div", a, b, force=F32)) * b


def _unary(op, t, float_only=False):
    if float_only:
        t = _cast(t, F32)
    return T(_G.op(op, [t.name]), t.shape, t.dtype)


def _axes(t, axis):
    if axis is None:
        return list(range(t.ndim))
    axis = axis if isinstance(axis, (tuple, list)) else (axis,)
    return [int(a) % t.ndim for a in axis]


def _reduce(op, t, axis, keepdims):
    ax = _axes(t, axis)
    if t.dtype == BOOL:
        t = _cast(t, I32)
    if not ax:
        return t
    out = _G.op(op, [t.name, _G.const([a + 1 for a in ax], I64)], keepdims=int(keepdims))
    shape = tuple((1 if i in ax else s) for i, s in enumerate(t.shape) if keepdims or i not in ax)
    return T(out, shape, t.dtype)


def _gather_const(A, key):
    """A[key] where some key entries are traced integer arrays (memo's array lookups)."""
    A = np.asarray(A)
    k = len(key)
    if k > A.ndim:
        raise IndexError("too many indices")
    flat, stride = _flat_index(A.shape, key)
    data = A.reshape((stride,) + A.shape[k:])
    flat = _cast(flat, I64)
    out = _G.op("Gather", [_G.const(data, _canon(A.dtype)), flat.name], axis=0)
    return T(out, flat.shape + A.shape[k:], _canon(A.dtype))


def _flat_index(shape, key):
    flat, stride = None, 1
    for j in reversed(range(len(key))):
        i, n = key[j], shape[j]
        if isinstance(i, slice) or i is None or i is Ellipsis:
            raise NotImplementedError("mixing slices and traced indices")
        if isinstance(i, T):
            i = _cast(i, I64)
            i = where(i < 0, i + n, i)
        else:
            i = np.asarray(i) % n
        term = i * stride
        flat = term if flat is None else flat + term
        stride *= n
    return flat, stride


def _gather_traced(x, key):
    """x[key] where x is traced and key holds integer indices (some traced) for the leading axes."""
    k = len(key)
    flat, M = _flat_index(x.shape, key)
    flat = _cast(flat if isinstance(flat, T) else _batch_const(flat, x), I64)
    rest = list(x.shape[k:])
    data = T(_G.op("Reshape", [x.name, _G.const([0, M] + rest, I64)]), [M] + rest, x.dtype).name
    idx = _G.op("Unsqueeze", [flat.name, _G.const([-1], I64)])
    out = _G.op("GatherND", [data, idx], batch_dims=1)
    return T(out, flat.shape + tuple(rest), x.dtype)


def _batch_const(c, ref):
    """Turn an eager constant into a traced value with the batch axis of `ref`."""
    c = np.asarray(c)
    B = _G.op("Shape", [ref.name], start=0, end=1)
    shp = _G.op("Concat", [B, _G.const(list(c.shape), I64)], axis=0)
    cn = _G.const(c[None], _canon(c.dtype))
    return T(_G.op("Expand", [cn, shp]), c.shape, _canon(c.dtype))


# ---------------------------------------------------------------- jax.numpy stand-in

def _anyT(*xs):
    return next((x for x in xs if isinstance(x, T)), None)


def _hasT(x):
    if isinstance(x, T):
        return True
    return isinstance(x, (list, tuple)) and builtins.any(_hasT(e) for e in x)


def array(x, dtype=None, copy=None):
    if isinstance(x, T):
        return x.astype(dtype) if dtype is not None else x
    if isinstance(x, type):
        x = list(x)
    if isinstance(x, (list, tuple)) and _hasT(x):
        return stack([array(e) for e in x])
    a = _c(x)
    return _c(a.astype(dtype)) if dtype is not None else a


asarray = array


def ones(shape, dtype=F32):
    return _c(np.ones(shape, dtype))


def zeros(shape, dtype=F32):
    return _c(np.zeros(shape, dtype))


def zeros_like(x, dtype=None):
    if isinstance(x, T):
        return _c(np.zeros(x.shape, dtype or x.dtype))
    return _c(np.zeros_like(x, dtype=dtype))


def ones_like(x, dtype=None):
    if isinstance(x, T):
        return _c(np.ones(x.shape, dtype or x.dtype))
    return _c(np.ones_like(x, dtype=dtype))


broadcast_shapes = np.broadcast_shapes


def broadcast_to(x, shape):
    shape = tuple(int(s) for s in shape)
    if not isinstance(x, T):
        return _c(np.broadcast_to(x, shape))
    t = _pad(x, len(shape))
    out = _G.op("Expand", [t.name, _G.const([1] + list(shape), I64)])
    return T(out, shape, x.dtype)


def broadcast_arrays(*xs):
    shape = np.broadcast_shapes(*[np.shape(x) if not isinstance(x, T) else x.shape for x in xs])
    return [broadcast_to(x, shape) for x in xs]


def reshape(x, shape):
    if not isinstance(x, T):
        return _c(np.reshape(x, shape))
    shape = list(np.empty(x.shape, dtype=np.int8).reshape(shape).shape)
    out = _G.op("Reshape", [x.name, _G.const([0] + shape, I64)])
    return T(out, shape, x.dtype)


def permute_dims(x, axes=None):
    if not isinstance(x, T):
        return _c(np.transpose(x, axes))
    axes = list(reversed(range(x.ndim))) if axes is None else [int(a) % x.ndim for a in axes]
    out = _G.op("Transpose", [x.name], perm=[0] + [a + 1 for a in axes])
    return T(out, tuple(x.shape[a] for a in axes), x.dtype)


transpose = permute_dims


def swapaxes(x, a, b):
    if not isinstance(x, T):
        return _c(np.swapaxes(x, a, b))
    p = list(range(x.ndim))
    a, b = a % x.ndim, b % x.ndim
    p[a], p[b] = p[b], p[a]
    return permute_dims(x, p)


def moveaxis(x, src, dst):
    if not isinstance(x, T):
        return _c(np.moveaxis(x, src, dst))
    idx = list(range(x.ndim))
    src_l = [s % x.ndim for s in (src if isinstance(src, (list, tuple)) else [src])]
    dst_l = [d % x.ndim for d in (dst if isinstance(dst, (list, tuple)) else [dst])]
    rest = [i for i in idx if i not in src_l]
    perm = [None] * x.ndim
    for s, d in zip(src_l, dst_l):
        perm[d] = s
    it = iter(rest)
    perm = [p if p is not None else next(it) for p in perm]
    return permute_dims(x, perm)


def expand_dims(x, axis):
    if not isinstance(x, T):
        return _c(np.expand_dims(x, axis))
    n = x.ndim + (len(axis) if isinstance(axis, (tuple, list)) else 1)
    ax = sorted(a % n for a in (axis if isinstance(axis, (tuple, list)) else [axis]))
    out = _G.op("Unsqueeze", [x.name, _G.const([a + 1 for a in ax], I64)])
    shape = list(x.shape)
    for a in ax:
        shape.insert(a, 1)
    return T(out, shape, x.dtype)


def squeeze(x, axis=None):
    if not isinstance(x, T):
        return _c(np.squeeze(x, axis))
    ax = [i for i, s in enumerate(x.shape) if s == 1] if axis is None else _axes(x, axis)
    if not ax:
        return x
    out = _G.op("Squeeze", [x.name, _G.const([a + 1 for a in ax], I64)])
    return T(out, [s for i, s in enumerate(x.shape) if i not in ax], x.dtype)


def stack(xs, axis=0):
    ref = _anyT(*xs)
    if ref is None:
        return _c(np.stack([np.asarray(x) for x in xs], axis))
    xs = broadcast_arrays(*xs)
    dt = builtins.max((x.dtype if isinstance(x, T) else _canon(np.asarray(x).dtype) for x in xs), key=lambda d: _RANK[d])
    xs = [_cast(x if isinstance(x, T) else _batch_const(x, ref), dt) for x in xs]
    n = xs[0].ndim + 1
    a = axis % n
    ushape = list(xs[0].shape)
    ushape.insert(a, 1)
    us = [T(_G.op("Unsqueeze", [x.name, _G.const([a + 1], I64)]), ushape, dt).name for x in xs]
    shape = list(xs[0].shape)
    shape.insert(a, len(xs))
    return T(_G.op("Concat", us, axis=a + 1), shape, dt)


def where(c, a, b):
    if _anyT(c, a, b) is None:
        return _c(np.where(c, a, b))
    # promote a, b to a common dtype via a no-op binary op trick
    ta, tb = isinstance(a, T), isinstance(b, T)
    da = a.dtype if ta else _canon(np.asarray(a).dtype)
    db = b.dtype if tb else _canon(np.asarray(b).dtype)
    if not ta and np.ndim(a) == 0 and not isinstance(a, np.ndarray) and tb:
        da = db if _RANK[db] >= _RANK[da] else F32
    if not tb and np.ndim(b) == 0 and not isinstance(b, np.ndarray) and ta:
        db = da if _RANK[da] >= _RANK[db] else F32
    dt = builtins.max(da, db, key=lambda d: _RANK[d])
    sc = c.shape if isinstance(c, T) else np.shape(c)
    sa, sb = (a.shape if ta else np.shape(a)), (b.shape if tb else np.shape(b))
    shape = np.broadcast_shapes(sc, sa, sb)

    def prep(x, d):
        if isinstance(x, T):
            return _pad(_cast(x, d), len(shape)).name
        return _G.const(np.asarray(x), d)

    return T(_G.op("Where", [prep(c, BOOL), prep(a, dt), prep(b, dt)]), shape, dt)


def nan_to_num(x, nan=0.0, posinf=None, neginf=None):
    if not isinstance(x, T):
        return _c(np.nan_to_num(np.asarray(x), nan=nan, posinf=posinf, neginf=neginf))
    if x.dtype != F32:
        return x
    big = float(np.finfo(np.float32).max)
    isnan = T(_G.op("IsNaN", [x.name]), x.shape, BOOL)
    y = where(isnan, nan, x)
    pinf = T(_G.op("IsInf", [y.name], detect_negative=0), x.shape, BOOL)
    y = where(pinf, big if posinf is None else posinf, y)
    ninf = T(_G.op("IsInf", [y.name], detect_positive=0), x.shape, BOOL)
    return where(ninf, -big if neginf is None else neginf, y)


def _ufunc(np_f, onnx_op):
    def f(x, *a, **k):
        if not isinstance(x, T):
            return _c(np_f(x, *a, **k))
        return _unary(onnx_op, x, float_only=onnx_op not in ("Abs", "Neg", "Not"))
    f.__name__ = np_f.__name__
    return f


exp, log, abs, sqrt, tanh, floor, ceil = (_ufunc(np.exp, "Exp"), _ufunc(np.log, "Log"), _ufunc(np.abs, "Abs"),
                                          _ufunc(np.sqrt, "Sqrt"), _ufunc(np.tanh, "Tanh"),
                                          _ufunc(np.floor, "Floor"), _ufunc(np.ceil, "Ceil"))
negative = _ufunc(np.negative, "Neg")
logical_not = _ufunc(np.logical_not, "Not")


def round(x, decimals=0):
    if not isinstance(x, T):
        return _c(np.round(x, decimals))
    if decimals:
        return _unary("Round", _cast(x, F32) * 10.0 ** decimals) / 10.0 ** decimals
    return _unary("Round", x, float_only=True)


def log1p(x):
    return log(1 + x) if isinstance(x, T) else _c(np.log1p(x))


def expm1(x):
    return exp(x) - 1 if isinstance(x, T) else _c(np.expm1(x))


sin, cos, sign = _ufunc(np.sin, "Sin"), _ufunc(np.cos, "Cos"), _ufunc(np.sign, "Sign")


def square(x):
    return x * x if isinstance(x, T) else _c(np.square(x))


def reciprocal(x):
    return 1.0 / x if isinstance(x, T) else _c(np.reciprocal(np.asarray(x, dtype=F32)))


def power(a, b):
    return _c(np.power(a, b)) if _anyT(a, b) is None else _bin("Pow", a, b, force=F32)


def min(x, axis=None, keepdims=False, **k):
    return x.min(axis, keepdims) if isinstance(x, T) else _c(np.min(x, axis=axis, keepdims=keepdims, **k))


def mean(x, axis=None, keepdims=False, **k):
    if not isinstance(x, T):
        return _c(np.mean(x, axis=axis, keepdims=keepdims, **k))
    n = int(np.prod([x.shape[a] for a in _axes(x, axis)]))
    return _cast(x, F32).sum(axis, keepdims) / n


def var(x, axis=None, keepdims=False, ddof=0):
    if not isinstance(x, T):
        return _c(np.var(x, axis=axis, keepdims=keepdims, ddof=ddof))
    n = int(np.prod([x.shape[a] for a in _axes(x, axis)]))
    d = x - mean(x, axis, keepdims=True)
    return (d * d).sum(axis, keepdims) / (n - ddof)


def std(x, axis=None, keepdims=False, ddof=0):
    return sqrt(var(x, axis, keepdims, ddof))


def concatenate(xs, axis=0):
    ref = _anyT(*xs)
    if ref is None:
        return _c(np.concatenate([np.asarray(x) for x in xs], axis))
    dt = builtins.max((x.dtype if isinstance(x, T) else _canon(np.asarray(x).dtype) for x in xs),
                      key=lambda d: _RANK[d])
    xs = [_cast(x if isinstance(x, T) else _batch_const(x, ref), dt) for x in xs]
    a = axis % xs[0].ndim
    shape = list(xs[0].shape)
    shape[a] = builtins.sum(x.shape[a] for x in xs)
    return T(_G.op("Concat", [x.name for x in xs], axis=a + 1), shape, dt)


def dot(a, b):
    """Vector/matrix product (1-D and 2-D only). Written with multiply and sum, so it is differentiable as is."""
    if _anyT(a, b) is None:
        return _c(np.dot(a, b))
    na, nb = ndim(a), ndim(b)
    if na == 0 or nb == 0:
        return a * b
    if na == 1 and nb == 1:
        return sum(a * b)
    if na == 2 and nb == 1:
        return sum(a * expand_dims(b, 0), axis=1)
    if na == 1 and nb == 2:
        return sum(expand_dims(a, 1) * b, axis=0)
    if na == 2 and nb == 2:
        return sum(expand_dims(a, 2) * expand_dims(b, 0), axis=1)
    raise NotImplementedError("jnp.dot on traced values only supports 1-D and 2-D arrays")


def matmul(a, b):
    if _anyT(a, b) is None:
        return _c(np.matmul(a, b))
    return dot(a, b)


def vdot(a, b):
    return dot(reshape(a, (-1,)), reshape(b, (-1,)))


def outer(a, b):
    if _anyT(a, b) is None:
        return _c(np.outer(a, b))
    return expand_dims(reshape(a, (-1,)), 1) * expand_dims(reshape(b, (-1,)), 0)


def cumsum(x, axis=None):
    if not isinstance(x, T):
        return _c(np.cumsum(x, axis=axis))
    if axis is None:
        x, axis = reshape(x, (-1,)), 0
    a = axis % x.ndim
    return T(_G.op("CumSum", [x.name, _G.const(a + 1, I64)]), x.shape, x.dtype)


def isclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    if _anyT(a, b) is None:
        return _c(np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan))
    return abs(a - b) <= atol + rtol * abs(b)


def maximum(a, b):
    return _c(np.maximum(a, b)) if _anyT(a, b) is None else _bin("Max", a, b)


def minimum(a, b):
    return _c(np.minimum(a, b)) if _anyT(a, b) is None else _bin("Min", a, b)


def clip(x, a_min=None, a_max=None, min=None, max=None):
    lo = a_min if a_min is not None else min
    hi = a_max if a_max is not None else max
    if not isinstance(x, T):
        return _c(np.clip(x, lo, hi))
    if lo is not None:
        x = maximum(x, lo)
    if hi is not None:
        x = minimum(x, hi)
    return x


def sum(x, axis=None, keepdims=False, **k):
    return x.sum(axis, keepdims) if isinstance(x, T) else _c(np.sum(x, axis=axis, keepdims=keepdims, **k))


def max(x, axis=None, keepdims=False, **k):
    return x.max(axis, keepdims) if isinstance(x, T) else _c(np.max(x, axis=axis, keepdims=keepdims, **k))


def all(x, axis=None, keepdims=False):
    if not isinstance(x, T):
        return _c(np.all(x, axis=axis, keepdims=keepdims))
    return _reduce("ReduceMin", _cast(_cast(x, BOOL), I32), axis, keepdims) > 0


def any(x, axis=None, keepdims=False):
    if not isinstance(x, T):
        return _c(np.any(x, axis=axis, keepdims=keepdims))
    return _reduce("ReduceMax", _cast(_cast(x, BOOL), I32), axis, keepdims) > 0


def argmin(x, axis=None, keepdims=False):
    return _argx("ArgMin", np.argmin, x, axis, keepdims)


def argmax(x, axis=None, keepdims=False):
    return _argx("ArgMax", np.argmax, x, axis, keepdims)


def _argx(op, npf, x, axis, keepdims):
    if not isinstance(x, T):
        return _c(npf(x, axis=axis, keepdims=keepdims))
    if axis is None:
        x = reshape(x, (-1,))
        axis = 0
    ax = axis % x.ndim
    out = _G.op(op, [x.name], axis=ax + 1, keepdims=int(keepdims))
    shape = tuple((1 if i == ax else s) for i, s in enumerate(x.shape) if keepdims or i != ax)
    return _cast(T(out, shape, I64), I32)


def diagonal(x, offset=0, axis1=0, axis2=1):
    if not isinstance(x, T):
        return _c(np.diagonal(x, offset, axis1, axis2))
    idx = np.diagonal(np.arange(x.size).reshape(x.shape), offset, axis1, axis2)
    flat = T(_G.op("Reshape", [x.name, _G.const([0, -1], I64)]), (x.size,), x.dtype).name
    return T(_G.op("Gather", [flat, _G.const(idx, I64)], axis=1), idx.shape, x.dtype)


def isscalar(x):
    if isinstance(x, T):
        return x.ndim == 0
    return np.isscalar(x) or (isinstance(x, np.ndarray) and x.ndim == 0)


def ndim(x):
    return x.ndim if isinstance(x, T) else np.ndim(x)


def shape(x):
    return x.shape if isinstance(x, T) else np.shape(x)


def errstate(**k):
    return np.errstate(**k)


float32, int32, int64, bool_, uint32 = np.float32, np.int32, np.int64, np.bool_, np.uint32
float_, int_ = np.float32, np.int32
ndarray = np.ndarray
pi, e, inf, nan = np.pi, np.e, np.inf, np.nan


def _numpy_fallback(name):
    if name.startswith("__"):
        raise AttributeError(name)
    f = getattr(np, name)
    if not callable(f) or isinstance(f, type):
        return f

    def g(*a, **k):
        if _anyT(*a, *k.values()) is not None:
            raise NotImplementedError(f"jnp.{name} on a traced value is not supported yet")
        r = f(*a, **k)
        return _c(r) if isinstance(r, (np.ndarray, np.generic)) else r
    return g


# ---------------------------------------------------------------- jax stand-in

class Batched(np.ndarray):
    """A 1-D array of parameter values being vmapped over (outside of tracing)."""


class ShapeDtypeStruct:
    def __init__(self, shape, dtype):
        self.shape, self.dtype = tuple(shape), np.dtype(dtype)


def eval_shape(f, *args, **kwargs):
    global _G
    saved, _G = _G, Graph()
    try:
        def mk(a):
            if isinstance(a, ShapeDtypeStruct):
                return T(_G.fresh("x"), a.shape, _canon(a.dtype))
            return a
        out = f(*[mk(a) for a in args], **{k: mk(v) for k, v in kwargs.items()})
        return ShapeDtypeStruct(np.shape(out) if not isinstance(out, T) else out.shape, F32)
    finally:
        _G = saved


def _flatten(out):
    return tree_flatten(out)[0]


def _run_graph(g, inputs, outs, feeds):
    """Build an ONNX model from graph g and load it. inputs: [(name, dtype, shape without the batch axis)]."""
    outputs, kept, seen = [], [], set()
    input_names = {i[0] for i in inputs}
    for o in outs:
        if isinstance(o, T):
            name = o.name
            if name in seen or name in input_names:
                name = g.op("Identity", [o.name])
            seen.add(name)
            outputs.append((name, _ONNX_T[o.dtype], ["B", *o.shape]))
            kept.append(None)
        else:
            kept.append(_c(o))
    if outputs:
        vis = [(n, _ONNX_T[dt], ["B", *rest]) for n, dt, rest in inputs]
        sess = _runtime.build_and_load(g.nodes, g.inits, vis, outputs)
    else:
        sess = None
    return sess, kept


def _results(sess, kept, feeds, B):
    res = iter(sess.run(feeds)) if sess is not None else iter(())
    return [next(res) if k is None else np.broadcast_to(k[None], (B,) + k.shape) for k in kept]


def _per_arg(spec, n, what):
    if isinstance(spec, (list, tuple)):
        if len(spec) != n:
            raise ValueError(f"length {len(spec)} of {what} does not match the number of arguments {n}")
        return list(spec)
    return [spec] * n


def vmap(f, in_axes=0, out_axes=0, **kw):
    """Fold the mapped axis (0) into the batch axis and compute f in one go. Arguments and return values may be pytrees."""
    if out_axes != 0:
        raise NotImplementedError("vmap only supports out_axes=0")

    def g(*args):
        global _G
        axes = _per_arg(in_axes, len(args), "in_axes")
        if builtins.any(ax not in (0, None) for ax in axes):
            raise NotImplementedError("vmap only supports in_axes of 0 or None")
        leaves, mapped, tds = [], [], []
        for a, ax in zip(args, axes):
            lv, td = tree_flatten(a)
            tds.append(td)
            leaves += lv
            mapped += [ax is not None] * len(lv)
        idx = [i for i, m in enumerate(mapped) if m]
        if not idx:
            raise ValueError("vmap: no mapped arguments")
        sizes = {int(shape(leaves[i])[0]) for i in idx}
        if len(sizes) != 1:
            raise ValueError(f"vmap: mapped axis sizes differ: {sorted(sizes)}")
        N = sizes.pop()

        def rebuild(new):
            it, out = iter(new), []
            for td in tds:
                out.append(td.unflatten([next(it) for _ in range(td.num_leaves)]))
            return out

        ref = _anyT(*leaves)
        if ref is None and _G is not None:
            ref = _G.ref
        if _G is not None and ref is not None:
            new = list(leaves)
            for i in idx:
                x = leaves[i] if isinstance(leaves[i], T) else _batch_const(np.asarray(leaves[i]), ref)
                rest = list(x.shape[1:])
                new[i] = T(_G.op("Reshape", [x.name, _G.const([-1] + rest, I64)]), rest, x.dtype)
            for i, a in enumerate(leaves):
                if not mapped[i] and isinstance(a, T):  # unmapped traced values are repeated along the new axis
                    u = T(_G.op("Unsqueeze", [a.name, _G.const([1], I64)]), (1,) + a.shape, a.dtype)
                    e = T(_G.op("Expand", [u.name, _G.const([1, N] + [1] * a.ndim, I64)]), (N,) + a.shape, a.dtype)
                    new[i] = T(_G.op("Reshape", [e.name, _G.const([-1] + list(a.shape), I64)]), a.shape, a.dtype)
            saved_ref, _G.ref = _G.ref, new[idx[0]]
            try:
                out = f(*rebuild(new))
            finally:
                _G.ref = saved_ref
            outs, out_td = tree_flatten(out)
            res = []
            for o in outs:
                if isinstance(o, T):
                    res.append(T(_G.op("Reshape", [o.name, _G.const([-1, N] + list(o.shape), I64)]),
                                 (N,) + o.shape, o.dtype))
                else:
                    res.append(broadcast_to(_c(o), (N,) + np.shape(o)))
            return out_td.unflatten(res)
        # all mapped arguments are concrete: record f with batch size N and compute it right away with onnxruntime
        saved, _G = _G, Graph()
        try:
            new, inputs, feeds = list(leaves), [], {}
            for k, i in enumerate(idx):
                arr = np.asarray(leaves[i])
                dt = _canon(arr.dtype)
                name = f"m{k}"
                new[i] = T(name, arr.shape[1:], dt)
                inputs.append((name, dt, list(arr.shape[1:])))
                feeds[name] = np.ascontiguousarray(arr.astype(dt))
            _G.ref = new[idx[0]]
            outs, out_td = tree_flatten(f(*rebuild(new)))
            g_ = _G
        finally:
            _G = saved
        sess, kept = _run_graph(g_, inputs, outs, feeds)
        return out_td.unflatten([_c(v) for v in _results(sess, kept, feeds, N)])
    return g


def _strip(v):
    """Remove the batch axis (of size 1)."""
    v = np.asarray(v)[0]
    return v.view(CArr) if v.ndim > 0 else _c(v)


def jit(f=None, *, static_argnums=(), static_argnames=(), **kwargs):
    """Record f once per argument signature (pytree structure, shape and dtype of each leaf, values of static arguments) and compute it with ONNX.

    Array arguments also become ONNX inputs (changing their values does not trigger re-recording). Arguments in static_argnums
    are re-recorded for each value (same as JAX).
    """
    if f is None:
        return lambda g: jit(g, static_argnums=static_argnums, static_argnames=static_argnames, **kwargs)
    static = (static_argnums,) if isinstance(static_argnums, int) else tuple(static_argnums)
    cache = {}

    def prepare(args):
        nargs = len(args)
        st = tuple(sorted(i % nargs for i in static if -nargs <= i < nargs))
        dyn = tuple(a for i, a in enumerate(args) if i not in st)
        leaves, td = tree_flatten(dyn)
        specs, feeds = [], {}
        for k, leaf in enumerate(leaves):
            arr = np.asarray(leaf)
            dt = _canon(arr.dtype)
            specs.append((arr.shape, dt))
            feeds[f"x{k}"] = np.ascontiguousarray(arr.astype(dt).reshape((1,) + arr.shape))
        key = (td, tuple(specs), tuple((i, args[i]) for i in st))
        if key not in cache:
            cache[key] = _trace(f, args, st, td, specs)
        return cache[key], feeds

    @functools.wraps(f)
    def wrapped(*args, **kw):
        if _G is not None or kw or not args or _anyT(*tree_leaves(args)) is not None:
            return f(*args, **kw)
        (sess, kept, out_td), feeds = prepare(args)
        return out_td.unflatten([_strip(v) for v in _results(sess, kept, feeds, 1)])

    def export_onnx(*args):
        """Return the bytes of the ONNX model recorded for this argument signature (the pytree leaves of the arguments become inputs x0, x1, ...,
        each with a leading batch axis B). Returns None when every output is a constant independent of the arguments."""
        (sess, _, _), _ = prepare(args)
        return None if sess is None else sess.data

    wrapped.export_onnx = export_onnx  # type: ignore[attr-defined]
    return wrapped


def _trace(f, args, static, td, specs):
    global _G
    saved, _G = _G, Graph()
    try:
        ins = [T(f"x{k}", shp, dt) for k, (shp, dt) in enumerate(specs)]
        _G.ref = ins[0] if ins else None
        it = iter(td.unflatten(ins))
        full = [args[i] if i in static else next(it) for i in range(len(args))]
        outs, out_td = tree_flatten(f(*full))
        g = _G
    finally:
        _G = saved
    inputs = [(f"x{k}", dt, list(shp)) for k, (shp, dt) in enumerate(specs)]
    sess, kept = _run_graph(g, inputs, outs, None)
    return sess, kept, out_td


# ---------------------------------------------------------------- jax.nn / jax.scipy.special

def _sigmoid(x):
    return _unary("Sigmoid", x, float_only=True) if isinstance(x, T) else _c(1 / (1 + np.exp(-np.asarray(x))))


def _erf(x):
    if isinstance(x, T):
        return _unary("Erf", x, float_only=True)
    import math
    return _c(np.vectorize(math.erf)(np.asarray(x, dtype=np.float64)))


def _xlogy(x, y):
    if _anyT(x, y) is None:
        import scipy.special as sp
        return _c(sp.xlogy(x, y))
    return where(x == 0, 0.0, x * log(y))


def _logsumexp(a, axis=None, keepdims=False):
    if not isinstance(a, T):
        import scipy.special as sp
        return _c(sp.logsumexp(a, axis=axis, keepdims=keepdims))
    return _reduce("ReduceLogSumExp", _cast(a, F32), axis, keepdims)




# ---------------------------------------------------------------- lax control flow (ONNX Loop)


def _to_T(x, ref):
    """Keep a traced value as is; turn a concrete value into a traced value with a batch axis."""
    return x if isinstance(x, T) else _batch_const(_c(x), ref)


def _loop(n_iter, carries, body, while_cond=None):
    """Record an ONNX Loop.

    n_iter: number of iterations (int). If None, loop while while_cond(carry) is true (for any batch element).
    carries: values passed between iterations (a list of traced values).
    body(i, carry) -> (list of new carries, list of per-iteration outputs ys). i is an int32 traced value.
    For while, batch elements whose condition became false keep their values (same as a vmapped JAX while_loop).
    Returns: (list of final carries, list of per-iteration outputs stacked along the leading axis)
    """
    global _G
    parent = _G
    ref = parent.ref
    assert ref is not None, "loop recorded outside a trace"
    g = Graph(parent)
    g.ref = ref
    iname, cname = g.fresh("it"), g.fresh("cond")
    _G = g
    try:
        cars = [T(g.fresh("carry"), c.shape, c.dtype) for c in carries]
        it = T(_G.op("Expand", [_G.op("Cast", [_G.op("Reshape", [iname, _G.const([1], I64)])], to=_ONNX_T[I32]),
                                _G.op("Shape", [ref.name], start=0, end=1)]), (), I32)
        new, ys = body(it, cars)
        if len(new) != len(cars):
            raise TypeError("the number of loop carries changed")
        outs = []
        for c, n in zip(cars, new):
            n = _to_T(n, ref)
            if n.shape != c.shape:
                raise TypeError(f"loop carry shape changed: {c.shape} -> {n.shape} (this is an error in JAX too)")
            outs.append(_cast(n, c.dtype))
        if while_cond is not None:
            active = while_cond(cars)
            outs = [where(active, n, c) for n, c in zip(outs, cars)]
            nxt = while_cond(outs)
            cond_out = _any_scalar(nxt)
        else:
            cond_out = _G.op("Identity", [cname])
        ys = [_to_T(y, ref) for y in ys]
        out_names = [_G.op("Identity", [x.name]) for x in outs + ys]
    finally:
        _G = parent
    vi = lambda name, x: (name, _ONNX_T[x.dtype], ["B", *x.shape])
    sub = _onnx.SubGraph(
        g.nodes,
        [(iname, _onnx.INT64, []), (cname, _onnx.BOOL, [])] + [vi(c.name, c) for c in cars],
        [(cond_out, _onnx.BOOL, [])] + [vi(nm, x) for nm, x in zip(out_names, outs + ys)],
    )
    if while_cond is not None:
        m_in, c_in = "", _any_scalar(while_cond(carries))
    else:
        m_in, c_in = _G.const(np.array(n_iter, np.int64)), ""
    res = [_G.fresh() for _ in outs + ys]
    _G.nodes.append(("Loop", [m_in, c_in] + [c.name for c in carries], res, {"body": sub}))
    final = [T(r, c.shape, c.dtype) for r, c in zip(res, carries)]
    stacked = []
    for r, y in zip(res[len(outs):], ys):
        perm = [1, 0] + list(range(2, y.ndim + 2))  # Loop stacks as (iterations, B, ...); reorder to (B, iterations, ...)
        st = T(_G.op("Transpose", [r], perm=perm), (n_iter,) + y.shape, y.dtype)
        _G.stacked[st.name] = r
        stacked.append(st)
    # reverse-mode differentiation (_ad._loop_vjp) re-records and uses the body
    _G.loops[res[0]] = {"n": n_iter, "body": body, "carries": list(carries), "while": while_cond is not None,
                        "inputs": [c.name for c in cars] + [iname, cname],
                        "ys": [(y.shape, y.dtype) for y in ys]}
    return final, stacked


def _any_scalar(c):
    """Reduce "any element is true" over all elements, including the batch axis, to an ONNX boolean scalar."""
    c = _cast(c, BOOL) if c.dtype != BOOL else c
    m = _G.op("ReduceMax", [_G.op("Cast", [c.name], to=_ONNX_T[I32])], keepdims=0)
    return _G.op("Greater", [m, _G.const(np.int32(0))])


def _stop_gradient(x):
    if not isinstance(x, T):
        return x
    out = T(_G.op("Identity", [x.name]), x.shape, x.dtype)
    _G.nograd.add(out.name)
    return out
