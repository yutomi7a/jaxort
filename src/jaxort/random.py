"""Stand-in for `jax.random`.

Produces the same random numbers as JAX (threefry2x32, with the counter layout used when
`jax_threefry_partitionable=True`) using only 32-bit unsigned integer additions, XORs and shifts.
A traced key (inside `jit`) records ONNX uint32 ops; a concrete key is computed eagerly with NumPy.
Either way the bit stream is identical to real JAX. The bits-to-float conversion also follows JAX,
so `uniform` matches JAX exactly and `normal` etc. match up to ~1e-6 rounding differences.

A key is a uint32 array of shape (2,). `key(seed)` returns the same thing as `PRNGKey(seed)`.
"""
import math
from collections.abc import Sequence

import numpy as np

from . import _trace as _t
from ._trace import T, U32, F32, I32

__all__ = ["PRNGKey", "key", "key_data", "wrap_key_data", "split", "fold_in", "bits", "uniform", "normal",
           "bernoulli", "categorical", "gumbel", "randint", "exponential", "choice", "laplace", "logistic",
           "cauchy", "rademacher", "multivariate_normal", "truncated_normal"]

# A uint32 array that is either traced (recorded into the ONNX graph) or concrete (NumPy).
U32Array = T | np.ndarray
# A key: uint32 array of shape (2,).
Key = T | np.ndarray
ShapeLike = int | Sequence[int]


# ---------------------------------------------------------------- threefry2x32


def _u32(x: object) -> U32Array:
    """Convert to uint32 (records a Cast for traced values)."""
    if isinstance(x, T):
        return _t._cast(x, U32)
    return np.asarray(x).astype(np.uint32)


def _rotl(x: U32Array, d: int) -> U32Array:
    """Rotate a 32-bit word left by d bits."""
    return (x << d) | (x >> (32 - d))


# Rotation amounts, alternating between the two tables every 4 rounds (Salmon et al., 2011).
_ROT = ((13, 15, 26, 6), (17, 29, 16, 24))
# Key-schedule parity constant of Threefish/Threefry.
_KS_PARITY = 0x1BD11BDA


def _threefry2x32(k0: U32Array, k1: U32Array, x0: U32Array, x1: U32Array) -> tuple[U32Array, U32Array]:
    """Threefry-2x32 with 20 rounds, matching `jax._src.prng.threefry2x32`.

    All arguments are uint32 and only need to be broadcast-compatible. Wrap-around on overflow is
    intended (uint32 arithmetic), so NumPy overflow warnings are silenced.
    """
    with np.errstate(over="ignore"):
        ks = [k0, k1, k0 ^ k1 ^ _KS_PARITY]
        # Initial key injection.
        x0 = x0 + ks[0]
        x1 = x1 + ks[1]
        # 5 groups of 4 mix rounds; after each group, inject the rotated key plus the group counter.
        for i in range(5):
            for r in _ROT[i % 2]:
                x0 = x0 + x1
                x1 = _rotl(x1, r)
                x1 = x0 ^ x1
            x0 = x0 + ks[(i + 1) % 3]
            x1 = x1 + ks[(i + 2) % 3] + np.uint32(i + 1)
    return x0, x1


def _iota_2x32(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Counters 0, 1, 2, ... laid out in `shape`, as 64-bit indices split into (high, low) 32-bit words."""
    n = math.prod(shape)
    idx = np.arange(n, dtype=np.uint64).reshape(shape)
    return (idx >> np.uint64(32)).astype(np.uint32), (idx & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def _halves(key: Key) -> tuple[U32Array, U32Array]:
    """Split a key into its two uint32 words."""
    _check_key(key)
    return key[0], key[1]


def _check_key(key: Key) -> None:
    shape = key.shape if isinstance(key, T) else np.shape(key)
    dt = key.dtype if isinstance(key, T) else np.asarray(key).dtype
    if tuple(shape) != (2,) or np.dtype(dt) != np.uint32:
        raise TypeError(f"a jax.random key must be a uint32 array of shape (2,) (got shape {tuple(shape)}, dtype {dt}). "
                        "Use jax.vmap for arrays of keys")


def _shape(shape: ShapeLike | None) -> tuple[int, ...] | None:
    if shape is None:
        return None
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(s) for s in shape)


def _stack_last(a: U32Array, b: U32Array) -> U32Array:
    """Stack two uint32 arrays on a new last axis (the two words of a key)."""
    if isinstance(a, T) or isinstance(b, T):
        return _t.stack([a, b], axis=-1)
    return _t._c(np.stack([np.asarray(a), np.asarray(b)], axis=-1).astype(np.uint32))


def _out(x):
    return x if isinstance(x, T) else _t._c(x)


# ---------------------------------------------------------------- keys


def PRNGKey(seed: int | T, impl: str | None = None) -> Key:
    """Make a key from an integer seed: [high 32 bits, low 32 bits] (same as JAX)."""
    if impl not in (None, "threefry2x32"):
        raise NotImplementedError("jaxort random only supports threefry2x32")
    if isinstance(seed, T):
        lo = _u32(seed)
        return _t.stack([np.uint32(0), lo])
    s = np.asarray(seed)
    if s.shape:
        raise TypeError("the random seed must be a scalar")
    if not np.issubdtype(s.dtype, np.integer):
        raise TypeError(f"the random seed must be an integer (got {s.dtype})")
    s = int(s)
    if not -(2 ** 31) <= s < 2 ** 31:
        # Truncate to 32 bits, like JAX with x64 disabled.
        s = s & 0xFFFFFFFF
    return _t._c(np.array([0, s & 0xFFFFFFFF], dtype=np.uint32))


key = PRNGKey


def key_data(keys: Key) -> Key:
    return keys


def wrap_key_data(data, impl: str | None = None) -> Key:
    return data if isinstance(data, T) else _t._c(np.asarray(data, dtype=np.uint32))


def split(key: Key, num: ShapeLike = 2) -> U32Array:
    """Split a key into `num` new keys (or an array of keys of shape `num`).
    Each new key is threefry(key, counter) for counters 0 .. num-1."""
    k0, k1 = _halves(key)
    hi, lo = _iota_2x32(_shape(num))
    b0, b1 = _threefry2x32(k0, k1, hi, lo)
    return _stack_last(b0, b1)


def fold_in(key: Key, data: int | T) -> Key:
    """Mix the integer `data` into the key: threefry(key, (0, data))."""
    k0, k1 = _halves(key)
    d = _u32(data)
    if (d.shape if isinstance(d, T) else np.shape(d)) != ():
        raise TypeError("fold_in data must be a scalar")
    b0, b1 = _threefry2x32(k0, k1, np.uint32(0), d)
    return _stack_last(b0, b1)


def _bits32(key: Key, shape: tuple[int, ...]) -> U32Array:
    """32 random bits per element: XOR of the two threefry output words for each counter."""
    k0, k1 = _halves(key)
    hi, lo = _iota_2x32(shape)
    b0, b1 = _threefry2x32(k0, k1, hi, lo)
    return b0 ^ b1


def bits(key: Key, shape: ShapeLike = (), dtype=None) -> U32Array:
    """Uniform random 32-bit unsigned integers (uint32)."""
    if dtype is not None and np.dtype(dtype) != np.uint32:
        raise NotImplementedError("bits only supports uint32")
    return _out(_bits32(key, _shape(shape)))


# ---------------------------------------------------------------- continuous distributions


def _f32(x):
    if isinstance(x, T):
        return _t._cast(x, F32)
    return np.asarray(x, dtype=np.float32)


def _check_float(dtype) -> None:
    if dtype is not None and np.dtype(dtype).kind != "f":
        raise TypeError("the dtype of this distribution must be floating point")


def uniform(key: Key, shape: ShapeLike = (), dtype=None, minval=0.0, maxval=1.0):
    """Uniform on [minval, maxval). Like JAX, the top 23 random bits fill the float32 mantissa."""
    _check_float(dtype)
    shape = _shape(shape)
    minval, maxval = _f32(minval), _f32(maxval)
    # Keep the top 23 bits -> integer in [0, 2^23) -> float in [0, 1).
    b = _bits32(key, shape) >> 9
    floats = _t._cast(b, F32) if isinstance(b, T) else np.asarray(b).astype(np.float32)
    floats = floats * np.float32(2.0 ** -23)
    out = _t.maximum(minval, _fma(floats, maxval - minval, minval))
    return _t.broadcast_to(out, shape) if _t.shape(out) != shape else _out(out)


def _fma(a, b, c):
    """a * b + c rounded once (XLA fuses it into a multiply-add, so we match that)."""
    f64 = np.dtype("float64")
    if any(isinstance(x, T) for x in (a, b, c)):
        a, b, c = (_t._cast(x, f64) if isinstance(x, T) else np.asarray(x, f64) for x in (a, b, c))
        return _t._cast(a * b + c, F32)
    return (np.asarray(a, f64) * np.asarray(b, f64) + np.asarray(c, f64)).astype(np.float32)


_ERFINV_LT5 = (2.81022636e-08, 3.43273939e-07, -3.5233877e-06, -4.39150654e-06, 0.00021858087,
               -0.00125372503, -0.00417768164, 0.246640727, 1.50140941)
_ERFINV_GE5 = (-0.000200214257, 0.000100950558, 0.00134934322, -0.00367342844, 0.00573950773,
               -0.0076224613, 0.00943887047, 1.00167406, 2.83297682)


def _erfinv(x):
    """Inverse error function (same single-precision approximation as XLA; M. Giles' formula)."""
    f = np.float32
    w = -_t.log1p(-x * x)
    lt = w < f(5.0)
    w = _t.where(lt, w - f(2.5), _t.sqrt(_t.maximum(w, f(0.0))) - f(3.0))
    p = _t.where(lt, f(_ERFINV_LT5[0]), f(_ERFINV_GE5[0]))
    for a, b in zip(_ERFINV_LT5[1:], _ERFINV_GE5[1:]):
        p = _t.where(lt, f(a), f(b)) + p * w
    return _t.where(_t.abs(x) == f(1.0), x * f(np.inf), p * x)


def normal(key, shape=(), dtype=None):
    """Standard normal. As in JAX, transforms a uniform sample on (-1, 1) with sqrt(2)*erfinv."""
    _check_float(dtype)
    lo = np.nextafter(np.float32(-1.0), np.float32(0.0))
    with np.errstate(all="ignore"):
        u = uniform(key, shape, None, lo, 1.0)
        return _out(np.float32(np.sqrt(2)) * _erfinv(u))


def truncated_normal(key, lower, upper, shape=None, dtype=None):
    """Standard normal truncated to [lower, upper] (same formula as JAX)."""
    _check_float(dtype)
    shape = tuple(np.broadcast_shapes(_t.shape(lower), _t.shape(upper))) if shape is None else _shape(shape)
    f = np.float32
    sqrt2 = f(np.sqrt(2))
    lower, upper = _f32(lower), _f32(upper)
    with np.errstate(all="ignore"):
        a = _t._erf(lower / sqrt2)
        b = _t._erf(upper / sqrt2)
        u = uniform(key, shape, None, a, b)
        out = sqrt2 * _erfinv(u)
        # JAX moves the bounds one ulp inward with nextafter (for traced values the bounds themselves are used)
        lo = lower if isinstance(lower, T) else np.nextafter(lower, f(np.inf))
        hi = upper if isinstance(upper, T) else np.nextafter(upper, f(-np.inf))
        return _out(_t.clip(out, lo, hi))


def exponential(key, shape=(), dtype=None):
    _check_float(dtype)
    u = uniform(key, shape)
    return _out(-_t.log1p(-u))


def gumbel(key, shape=(), dtype=None, mode=None):
    _check_float(dtype)
    if mode not in (None, "low"):
        raise NotImplementedError("gumbel only supports mode='low'")
    tiny = np.finfo(np.float32).tiny
    u = uniform(key, shape, None, tiny, 1.0)
    return _out(-_t.log(-_t.log(u)))


def laplace(key, shape=(), dtype=None):
    _check_float(dtype)
    u = uniform(key, shape, None, -1.0 + np.finfo(np.float32).epsneg, 1.0)
    return _out(_t.sign(u) * _t.log1p(-_t.abs(u)))


def logistic(key, shape=(), dtype=None):
    _check_float(dtype)
    x = uniform(key, shape, None, np.finfo(np.float32).tiny, 1.0)
    return _out(_t.log(x) - _t.log1p(-x))


def cauchy(key, shape=(), dtype=None):
    _check_float(dtype)
    u = uniform(key, shape, None, np.finfo(np.float32).eps, 1.0)
    x = np.float32(np.pi) * (u - np.float32(0.5))
    return _out(_t.sin(x) / _t.cos(x))


def multivariate_normal(key, mean, cov, shape=None, dtype=None, method="cholesky"):
    """Multivariate normal. cov must be a concrete (not traced) value (the Cholesky factorization is done in NumPy)."""
    _check_float(dtype)
    if isinstance(cov, T):
        raise NotImplementedError("multivariate_normal does not yet support a traced cov")
    if method != "cholesky":
        raise NotImplementedError("multivariate_normal only supports method='cholesky'")
    cov = np.asarray(cov, dtype=np.float32)
    mshape = _t.shape(mean)
    n = mshape[-1]
    if shape is None:
        shape = np.broadcast_shapes(tuple(mshape[:-1]), cov.shape[:-2])
    factor = np.linalg.cholesky(cov).astype(np.float32)
    z = normal(key, tuple(shape) + (n,))
    # einsum('...ij,...j->...i', factor, z)
    return _out(mean + _t.sum(factor * _t.expand_dims(z, -2), axis=-1))


# ---------------------------------------------------------------- discrete distributions


def bernoulli(key, p=0.5, shape=None):
    shape = _shape(shape) if shape is not None else tuple(_t.shape(p))
    return _out(uniform(key, shape) < _f32(p))


def rademacher(key, shape=(), dtype=None):
    b = _t.array(bernoulli(key, 0.5, shape), dtype=np.int32)
    out = 2 * b - 1
    return _out(out.astype(dtype) if dtype is not None else out)


def categorical(key, logits, axis=-1, shape=None, replace=True, mode=None):
    """Categorical distribution (add Gumbel noise and take argmax, same as JAX)."""
    if not replace:
        raise NotImplementedError("categorical does not yet support replace=False")
    lshape = tuple(_t.shape(logits))
    axis = axis % len(lshape)
    batch_shape = lshape[:axis] + lshape[axis + 1:]
    shape = batch_shape if shape is None else _shape(shape)
    if tuple(shape[len(shape) - len(batch_shape):]) != batch_shape:
        raise ValueError(f"categorical shape {shape} must end with the logits batch shape {batch_shape}")
    cat_axis = len(shape) - len(batch_shape) + axis
    g_shape = tuple(shape[:cat_axis]) + (lshape[axis],) + tuple(shape[cat_axis:])
    g = gumbel(key, g_shape, mode=mode)
    return _out(_t.argmax(g + _t.broadcast_to(_f32(logits), g_shape), axis=cat_axis))


def randint(key, shape, minval, maxval, dtype=None):
    """Integers in [minval, maxval) (as in JAX, takes the remainder of 64 random bits)."""
    if dtype is not None and np.dtype(dtype).kind not in "iu":
        raise TypeError("the dtype of randint must be an integer type")
    shape = _shape(shape)
    k1, k2 = (lambda ks: (ks[0], ks[1]))(split(key))
    higher, lower = _bits32(k1, shape), _bits32(k2, shape)
    minval = _t.array(minval, dtype=np.int32) if isinstance(minval, T) else np.asarray(np.clip(minval, -2**31, 2**31 - 1), np.int32)
    maxval = _t.array(maxval, dtype=np.int32) if isinstance(maxval, T) else np.asarray(np.clip(maxval, -2**31, 2**31 - 1), np.int32)
    with np.errstate(over="ignore"):
        span = _u32(maxval - minval)
        span = _t.where(maxval <= minval, np.uint32(1), span)
        span = _u32(span)
        multiplier = np.uint32(2 ** 16) % span
        multiplier = _u32(multiplier * multiplier) % span
        offset = _u32((higher % span) * multiplier + (lower % span)) % span
        if isinstance(offset, T):
            off = _t._cast(offset, I32)
        else:
            off = np.asarray(offset).astype(np.int32)
        out = minval + off
    out = _t.broadcast_to(out, shape) if tuple(_t.shape(out)) != shape else out
    return _out(out)


def choice(key, a, shape=(), replace=True, p=None, axis=0):
    """Choose from a (range(a) if a is an int). replace=False is not yet supported."""
    if not replace:
        raise NotImplementedError("choice does not yet support replace=False")
    shape = _shape(shape)
    arr = a if isinstance(a, T) else np.asarray(a)
    ndim = _t.ndim(arr)
    if ndim == 0:
        n = int(arr)
    else:
        n = _t.shape(arr)[axis]
    if p is None:
        ind = randint(key, shape, 0, n)
    else:
        pc = _t.cumsum(_f32(p))
        r = pc[-1] * (np.float32(1) - uniform(key, shape))
        # searchsorted(pc, r) (side='left'): number of entries in pc smaller than r
        ind = _t.sum(_t.expand_dims(pc, 0) < _t.expand_dims(_t.reshape(r, (-1,)), 1), axis=1)
        ind = _t.reshape(_t.array(ind, dtype=np.int32), shape)
    if ndim == 0:
        return _out(ind)
    if axis % ndim != 0:
        raise NotImplementedError("choice only supports axis=0")
    if isinstance(arr, T):
        return arr[ind]
    return _t._c(arr)[ind]
