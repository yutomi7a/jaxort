"""Stand-in for `jax.random`.

Produces the same random numbers as JAX (threefry2x32, with the counter layout used when
`jax_threefry_partitionable=True`) using only 32-bit unsigned integer additions, XORs and shifts.
A traced key (inside `jit`) records ONNX uint32 ops; a concrete key is computed eagerly with NumPy.
Either way the bit stream is identical to real JAX. The bits-to-float conversion also follows JAX,
so `uniform` matches JAX exactly and `normal` etc. match up to ~2e-5 rounding differences.

A key is a uint32 array of shape (2,). `key(seed)` returns the same thing as `PRNGKey(seed)`.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from typing import cast

import numpy as np

from . import _gamma_grad, _linalg
from . import _trace as core
from ._trace import F32, I32, U32, Array, ArrayLike, DTypeLike, ShapeLike, Traced

__all__ = [
    "PRNGKey",
    "bernoulli",
    "beta",
    "bits",
    "categorical",
    "cauchy",
    "choice",
    "dirichlet",
    "exponential",
    "fold_in",
    "gamma",
    "gumbel",
    "key",
    "key_data",
    "laplace",
    "loggamma",
    "logistic",
    "multivariate_normal",
    "normal",
    "poisson",
    "rademacher",
    "randint",
    "split",
    "shuffle",
    "truncated_normal",
    "uniform",
    "wrap_key_data",
]

# A uint32 array that is either traced (recorded into the ONNX graph) or concrete (NumPy).
U32Array = Traced | np.ndarray
# A key: uint32 array of shape (2,).
Key = Traced | np.ndarray
# The two words of a key, kept apart. For many keys at once each word is an array with one element per key.
KeyWords = tuple[U32Array, U32Array]


# ---------------------------------------------------------------- threefry2x32


def _astype(value: object, dtype: np.dtype) -> Traced | np.ndarray:
    """Convert to `dtype` like `ndarray.astype` (records a Cast for traced values)."""
    if isinstance(value, Traced):
        return core._cast(value, dtype)
    return np.asarray(value).astype(dtype)


def _u32(value: object) -> U32Array:
    """Convert to uint32; negative integers wrap around."""
    return _astype(value, U32)


def _rotl(word: U32Array, distance: int) -> U32Array:
    """Rotate a 32-bit word left by `distance` bits."""
    return (word << distance) | (word >> (32 - distance))


# Rotation amounts, alternating between the two tables every 4 rounds (Salmon et al., 2011).
_ROT = ((13, 15, 26, 6), (17, 29, 16, 24))
# Key-schedule parity constant of Threefish/Threefry.
_KS_PARITY = 0x1BD11BDA


def _threefry2x32(key0: U32Array, key1: U32Array, word0: U32Array, word1: U32Array) -> KeyWords:
    """Threefry-2x32 with 20 rounds, matching `jax._src.prng.threefry2x32`.

    All arguments are uint32 and only need to be broadcast-compatible. Wrap-around on overflow is
    intended (uint32 arithmetic), so NumPy overflow warnings are silenced.
    """
    with np.errstate(over="ignore"):
        # The key schedule is the two key words plus their parity word.
        key_schedule = [key0, key1, key0 ^ key1 ^ _KS_PARITY]
        # Initial key injection.
        word0 = word0 + key_schedule[0]
        word1 = word1 + key_schedule[1]
        # 5 groups of 4 mix rounds; after each group, inject the rotated key plus the group counter.
        for group in range(5):
            for rotation in _ROT[group % 2]:
                word0 = word0 + word1
                word1 = _rotl(word1, rotation)
                word1 = word0 ^ word1
            word0 = word0 + key_schedule[(group + 1) % 3]
            word1 = word1 + key_schedule[(group + 2) % 3] + np.uint32(group + 1)
    return word0, word1


def _iota_2x32(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Counters 0, 1, 2, ... laid out in `shape`, as 64-bit indices split into (high, low) 32-bit words."""
    count = math.prod(shape)
    counters = np.arange(count, dtype=np.uint64).reshape(shape)
    return (counters >> np.uint64(32)).astype(np.uint32), (counters & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def _halves(key: Key) -> KeyWords:
    """Split a key into its two uint32 words."""
    _check_key(key)
    return key[0], key[1]


def _check_key(key: Key) -> None:
    shape = key.shape if isinstance(key, Traced) else np.shape(key)
    dtype = key.dtype if isinstance(key, Traced) else np.asarray(key).dtype
    if tuple(shape) != (2,) or np.dtype(dtype) != np.uint32:
        raise TypeError(f"a jax.random key must be a uint32 array of shape (2,) (got shape {tuple(shape)}, dtype {dtype}). "
                        "Use jax.vmap for arrays of keys")


def _hash_counters(words: KeyWords, shape: tuple[int, ...] = ()) -> KeyWords:
    """threefry(key, counter) for the counters 0, 1, 2, ... laid out in `shape`."""
    return _threefry2x32(*words, *_iota_2x32(shape))


def _split_words(words: KeyWords, num: int) -> list[KeyWords]:
    """`split(key, num)` on key words, as a list of children; splits every key when the words hold many keys."""
    return [_threefry2x32(*words, _u32(0), _u32(child)) for child in range(num)]


def _draw_bits(words: KeyWords, shape: tuple[int, ...] = ()) -> U32Array:
    """32 random bits per element: XOR of the two threefry output words for each counter."""
    bits0, bits1 = _hash_counters(words, shape)
    return bits0 ^ bits1


def _shape(shape: ShapeLike) -> tuple[int, ...]:
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(size) for size in shape)


def _stack_last(first: U32Array, second: U32Array) -> U32Array:
    """Stack two uint32 arrays on a new last axis (the two words of a key)."""
    if isinstance(first, Traced) or isinstance(second, Traced):
        return core.stack([first, second], axis=-1)
    return core._as_constant(np.stack([np.asarray(first), np.asarray(second)], axis=-1).astype(np.uint32))


def _out(value: ArrayLike) -> Array:
    return value if isinstance(value, Traced) else core._as_constant(value)


def _broadcast_out(value: ArrayLike, shape: tuple[int, ...]) -> Array:
    """Broadcast to `shape`, recording nothing when the value already has that shape."""
    return _out(value) if tuple(core.shape(value)) == shape else core.broadcast_to(value, shape)


def _traced_or_numpy(value: ArrayLike) -> Traced | np.ndarray:
    return value if isinstance(value, Traced) else np.asarray(value)


# ---------------------------------------------------------------- keys


def PRNGKey(seed: int | Traced, impl: str | None = None) -> Key:
    """Make a key from an integer seed: [high 32 bits, low 32 bits] (same as JAX)."""
    if impl not in (None, "threefry2x32"):
        raise NotImplementedError("jaxort random only supports threefry2x32")
    if isinstance(seed, Traced):
        # A traced seed is 32-bit, so the high word of the key is 0.
        low_word = _u32(seed)
        return core.stack([np.uint32(0), low_word])
    seed_value = np.asarray(seed)
    if seed_value.shape:
        raise TypeError("the random seed must be a scalar")
    if not np.issubdtype(seed_value.dtype, np.integer):
        raise TypeError(f"the random seed must be an integer (got {seed_value.dtype})")
    seed_value = int(seed_value)
    if not -(2 ** 31) <= seed_value < 2 ** 31:
        # Truncate to 32 bits, like JAX with x64 disabled.
        seed_value = seed_value & 0xFFFFFFFF
    return core._as_constant(np.array([0, seed_value & 0xFFFFFFFF], dtype=np.uint32))


key = PRNGKey


# Keys are plain uint32 arrays here, so wrapping and unwrapping are (almost) no-ops.
def key_data(keys: Key) -> Key:
    return keys


def wrap_key_data(data: ArrayLike, impl: str | None = None) -> Key:
    return data if isinstance(data, Traced) else core._as_constant(np.asarray(data, dtype=np.uint32))


def split(key: Key, num: ShapeLike = 2) -> U32Array:
    """Split a key into `num` new keys (or an array of keys of shape `num`).
    Each new key is threefry(key, counter) for counters 0 .. num-1."""
    return _stack_last(*_hash_counters(_halves(key), _shape(num)))


def fold_in(key: Key, data: int | Traced) -> Key:
    """Mix the integer `data` into the key: threefry(key, (0, data))."""
    words = _halves(key)
    word = _u32(data)
    if (word.shape if isinstance(word, Traced) else np.shape(word)) != ():
        raise TypeError("fold_in data must be a scalar")
    return _stack_last(*_threefry2x32(*words, _u32(0), word))


def bits(key: Key, shape: ShapeLike = (), dtype: DTypeLike | None = None) -> U32Array:
    """Uniform random 32-bit unsigned integers (uint32)."""
    if dtype is not None and np.dtype(dtype) != np.uint32:
        raise NotImplementedError("bits only supports uint32")
    return _out(_draw_bits(_halves(key), _shape(shape)))


# ---------------------------------------------------------------- continuous distributions


def _f32(value: ArrayLike) -> Traced | np.ndarray:
    """Convert to float32 (records a Cast for traced values)."""
    if isinstance(value, Traced):
        return core._cast(value, F32)
    return np.asarray(value, dtype=np.float32)


def _check_float(dtype: DTypeLike | None) -> None:
    if dtype is not None and np.dtype(dtype).kind != "f":
        raise TypeError("the dtype of this distribution must be floating point")


def uniform(key: Key, shape: ShapeLike = (), dtype: DTypeLike | None = None, minval: ArrayLike = 0.0, maxval: ArrayLike = 1.0) -> Array:
    """Uniform on [minval, maxval). Like JAX, the top 23 random bits fill the float32 mantissa."""
    _check_float(dtype)
    out_shape = _shape(shape)
    samples = _uniform_from_bits(_draw_bits(_halves(key), out_shape), _f32(minval), _f32(maxval))
    return _broadcast_out(samples, out_shape)


def _uniform_from_bits(random_bits: U32Array, minval: Traced | np.ndarray | np.float32, maxval: Traced | np.ndarray | np.float32) -> Array:
    """Turn uint32 random bits into floats on [minval, maxval), the way JAX does."""
    # Keep the top 23 bits -> integer in [0, 2^23) -> float in [0, 1).
    floats = _astype(random_bits >> 9, F32) * np.float32(2.0 ** -23)
    # Scale into [minval, maxval); the maximum guards against rounding below minval.
    # An infinite or NaN width (e.g. minval=-3e38, maxval=3e38, or an infinite bound) gives NaN everywhere,
    # like JAX: XLA compiles (x - 1) * width + minval with x in [1, 2) as fma(x, width, -width) + minval,
    # which is inf - inf there. Overflow in the eager computation is expected, so it does not warn.
    with np.errstate(over="ignore", invalid="ignore"):
        width = maxval - minval
        scaled = core.where(core.isfinite(width), _fma(floats, width, minval), np.float32(np.nan))
        return _out(core.maximum(minval, scaled))


def _fma(factor: ArrayLike, multiplier: ArrayLike, addend: ArrayLike) -> Traced | np.ndarray:
    """a * b + c rounded once (XLA fuses it into a multiply-add, so we match that)."""
    float64 = np.dtype("float64")
    if any(isinstance(value, Traced) for value in (factor, multiplier, addend)):
        # Emulate the fused multiply-add: compute in float64 and round to float32 once.
        wide = [core._cast(value, float64) if isinstance(value, Traced) else np.asarray(value, float64) for value in (factor, multiplier, addend)]
        return core._cast(cast(Traced, wide[0] * wide[1] + wide[2]), F32)
    return (np.asarray(factor, float64) * np.asarray(multiplier, float64) + np.asarray(addend, float64)).astype(np.float32)


# Polynomial coefficients for the two ranges of w = -log(1 - x^2): central (w < 5) and tail.
_ERFINV_LT5 = (2.81022636e-08, 3.43273939e-07, -3.5233877e-06, -4.39150654e-06, 0.00021858087,
               -0.00125372503, -0.00417768164, 0.246640727, 1.50140941)
_ERFINV_GE5 = (-0.000200214257, 0.000100950558, 0.00134934322, -0.00367342844, 0.00573950773,
               -0.0076224613, 0.00943887047, 1.00167406, 2.83297682)


def _erfinv(value: Array) -> Array:
    """Inverse error function (same single-precision approximation as XLA; M. Giles' formula)."""
    float32 = np.float32
    log_term = -core.log1p(-value * value)
    is_central = log_term < float32(5.0)
    log_term = core.where(is_central, log_term - float32(2.5), core.sqrt(core.maximum(log_term, float32(0.0))) - float32(3.0))
    # Evaluate both polynomials at once with Horner's method, selecting coefficients elementwise.
    poly = core.where(is_central, float32(_ERFINV_LT5[0]), float32(_ERFINV_GE5[0]))
    for central_coef, tail_coef in zip(_ERFINV_LT5[1:], _ERFINV_GE5[1:]):
        poly = core.where(is_central, float32(central_coef), float32(tail_coef)) + poly * log_term
    return core.where(core.abs(value) == float32(1.0), value * float32(np.inf), poly * value)


# The next float above -1, so that erfinv never sees -1 exactly.
_NORMAL_LOWER_BOUND = np.nextafter(np.float32(-1.0), np.float32(0.0))


def _normal_from_uniform(uniform_samples: Array) -> Array:
    """Standard normal from uniform samples on (-1, 1): sqrt(2) * erfinv."""
    return _out(np.float32(np.sqrt(2)) * _erfinv(uniform_samples))


def normal(key: Key, shape: ShapeLike = (), dtype: DTypeLike | None = None) -> Array:
    """Standard normal. As in JAX, transforms a uniform sample on (-1, 1) with sqrt(2)*erfinv."""
    _check_float(dtype)
    with np.errstate(all="ignore"):
        return _normal_from_uniform(uniform(key, shape, None, _NORMAL_LOWER_BOUND, 1.0))


def truncated_normal(key: Key, lower: ArrayLike, upper: ArrayLike, shape: ShapeLike | None = None, dtype: DTypeLike | None = None) -> Array:
    """Standard normal truncated to [lower, upper] (same formula as JAX)."""
    _check_float(dtype)
    shape = tuple(np.broadcast_shapes(core.shape(lower), core.shape(upper))) if shape is None else _shape(shape)
    float32 = np.float32
    sqrt2 = float32(np.sqrt(2))
    lower, upper = _f32(lower), _f32(upper)
    with np.errstate(all="ignore"):
        erf_lower = core._erf(lower / sqrt2)
        erf_upper = core._erf(upper / sqrt2)
        uniform_samples = uniform(key, shape, None, erf_lower, erf_upper)
        samples = sqrt2 * _erfinv(uniform_samples)
        # JAX moves the bounds one ulp inward with nextafter (for traced values the bounds themselves are used)
        clip_lower = lower if isinstance(lower, Traced) else np.nextafter(lower, float32(np.inf))
        clip_upper = upper if isinstance(upper, Traced) else np.nextafter(upper, float32(-np.inf))
        return _out(core.clip(samples, clip_lower, clip_upper))


def exponential(key: Key, shape: ShapeLike = (), dtype: DTypeLike | None = None) -> Array:
    """Inverse CDF of a uniform sample."""
    _check_float(dtype)
    uniform_samples = uniform(key, shape)
    return _out(-core.log1p(-uniform_samples))


def gumbel(key: Key, shape: ShapeLike = (), dtype: DTypeLike | None = None, mode: str | None = None) -> Array:
    """-log(-log(u)) with u in [tiny, 1) so that the logs stay finite."""
    _check_float(dtype)
    if mode not in (None, "low"):
        raise NotImplementedError("gumbel only supports mode='low'")
    tiny = np.finfo(np.float32).tiny
    uniform_samples = uniform(key, shape, None, tiny, 1.0)
    return _out(-core.log(-core.log(uniform_samples)))


def laplace(key: Key, shape: ShapeLike = (), dtype: DTypeLike | None = None) -> Array:
    """Inverse CDF: sign(u) * log1p(-|u|) for u uniform on (-1, 1)."""
    _check_float(dtype)
    uniform_samples = uniform(key, shape, None, -1.0 + np.finfo(np.float32).epsneg, 1.0)
    return _out(core.sign(uniform_samples) * core.log1p(-core.abs(uniform_samples)))


def logistic(key: Key, shape: ShapeLike = (), dtype: DTypeLike | None = None) -> Array:
    """Inverse CDF: logit of a uniform sample."""
    _check_float(dtype)
    uniform_samples = uniform(key, shape, None, np.finfo(np.float32).tiny, 1.0)
    return _out(core.log(uniform_samples) - core.log1p(-uniform_samples))


def cauchy(key: Key, shape: ShapeLike = (), dtype: DTypeLike | None = None) -> Array:
    """Inverse CDF: tan(pi * (u - 0.5))."""
    _check_float(dtype)
    uniform_samples = uniform(key, shape, None, np.finfo(np.float32).eps, 1.0)
    angle = np.float32(np.pi) * (uniform_samples - np.float32(0.5))
    return _out(core.sin(angle) / core.cos(angle))


def multivariate_normal(key: Key, mean: ArrayLike, cov: ArrayLike, shape: ShapeLike | None = None, dtype: DTypeLike | None = None,
                        method: str = "cholesky") -> Array:
    """Multivariate normal: mean + L z, where L is the Cholesky factor of cov (as jnp.linalg.cholesky, so
    cov may be traced and differentiated) and z is standard normal."""
    _check_float(dtype)
    if method != "cholesky":
        raise NotImplementedError("multivariate_normal only supports method='cholesky'")
    mean_shape, cov_shape = core.shape(mean), core.shape(cov)
    if len(mean_shape) < 1:
        raise ValueError(f"multivariate_normal requires mean.ndim >= 1, got mean.ndim == {len(mean_shape)}")
    if len(cov_shape) < 2:
        raise ValueError(f"multivariate_normal requires cov.ndim >= 2, got cov.ndim == {len(cov_shape)}")
    dim = mean_shape[-1]
    if tuple(cov_shape[-2:]) != (dim, dim):
        raise ValueError(f"multivariate_normal requires cov.shape == (..., n, n) for n={dim}, but got cov.shape == {cov_shape}.")
    if shape is None:
        shape = np.broadcast_shapes(tuple(mean_shape[:-1]), tuple(cov_shape[:-2]))
    cholesky_factor = _linalg.cholesky(cov)
    standard_samples = normal(key, _shape(shape) + (dim,))
    # einsum('...ij,...j->...i', cholesky_factor, standard_samples), as one float32 MatMul like JAX's.
    product = core._batched_matmul(cholesky_factor, core.expand_dims(standard_samples, -1))
    return _out(mean + core.squeeze(product, -1))


# ---------------------------------------------------------------- rejection samplers (gamma family, poisson)


def _check_sample_shape(name: str, shape: tuple[int, ...] | None, *parameter_shapes: tuple[int, ...]) -> tuple[int, ...]:
    """The sample shape: `shape`, which every parameter shape must broadcast to (the default is their broadcast)."""
    if shape is None:
        return tuple(np.broadcast_shapes(*parameter_shapes))
    try:
        broadcast = tuple(np.broadcast_shapes(shape, *parameter_shapes))
    except ValueError:
        broadcast = None
    if broadcast != shape:
        raise ValueError(f"{name} parameter shapes must be broadcast-compatible with shape argument, and the result of "
                         f"broadcasting the shapes must equal the shape argument, but got result {broadcast} for shape "
                         f"argument {shape}.")
    return shape


def _check_exact(name: str, method: str) -> None:
    if method != "exact":
        raise NotImplementedError(f"{name} only supports method='exact'")


def _draw_uniform(words: KeyWords, shape: tuple[int, ...] = ()) -> Array:
    """`uniform(key, shape)` on key words. With the default shape, one sample from every key."""
    return _uniform_from_bits(_draw_bits(words, shape), np.float32(0.0), np.float32(1.0))


def _draw_normal(words: KeyWords) -> Array:
    """One standard normal sample from every key: the same bits as `normal(key, ())`."""
    with np.errstate(all="ignore"):
        return _normal_from_uniform(_uniform_from_bits(_draw_bits(words), _NORMAL_LOWER_BOUND, np.float32(1.0)))


def _carries(*values: ArrayLike) -> list[Traced]:
    """Initial carries of a Loop: concrete values become traced values with a batch axis."""
    batch_ref = core._graph.current.batch_ref
    assert batch_ref is not None, "loop recorded outside a trace"
    return [core._to_traced(value, batch_ref) for value in values]


# Draws one sample per element of a flat float32 vector of distribution parameters.
FlatSampler = Callable[[Key, Array], Array]


def _jit_outside_trace(sampler: FlatSampler) -> FlatSampler:
    """Make a sampler that records Loops callable outside a trace as well, by jitting it there."""
    jitted = core.jit(sampler)

    @functools.wraps(sampler)
    def dispatch(key: Key, parameter: Array) -> Array:
        return (jitted if core._graph.current is None else sampler)(key, parameter)

    return dispatch


def _sample_elementwise(sampler: FlatSampler, key: Key, parameter: ArrayLike, shape: tuple[int, ...], dtype: np.dtype) -> Array:
    """Broadcast `parameter` to `shape` and draw one sample for each element."""
    broadcast = core.broadcast_to(_f32(parameter), shape)
    if math.prod(shape) == 0:
        return _out(core.zeros(shape, dtype=dtype))
    return core.reshape(sampler(key, core.reshape(broadcast, (-1,))), shape)


def _differentiable_gamma(key: Key, alpha: Traced | np.ndarray, log_space: bool) -> Array:
    """`_gamma_sample_values`, differentiable once with respect to alpha (implicit reparameterization, as in JAX)."""
    if not isinstance(alpha, Traced):
        return _gamma_sample_values(key, alpha, log_space)
    fixed_alpha = core._stop_gradient(alpha)
    samples = cast(Traced, _gamma_sample_values(key, fixed_alpha, log_space))

    def no_second_derivative(_cotangent: Traced) -> list[ArrayLike | None]:
        raise NotImplementedError("second derivatives of gamma samples (gamma, loggamma, beta, dirichlet) with respect to "
                                  "their shape parameters are not supported")

    def vjp(cotangent: Traced) -> list[ArrayLike | None]:
        if log_space:
            # d log(x) / da = (dx / da) / x, with x = exp(log x) kept off zero
            positive = core.exp(samples)
            positive = core.where(positive == np.float32(0.0), np.float32(np.finfo(np.float32).tiny), positive)
            derivative = _gamma_grad.random_gamma_grad(fixed_alpha, positive) / positive
        else:
            derivative = _gamma_grad.random_gamma_grad(fixed_alpha, samples)
        # It is computed from values without a gradient path, so without this rule it would pass for a constant.
        return [cotangent * core._with_vjp(derivative, [alpha], no_second_derivative)]

    return core._with_vjp(samples, [alpha], vjp)


def _gamma_sample_values(key: Key, alpha: Traced | np.ndarray, log_space: bool) -> Array:
    """Sample Gamma(alpha) (or its logarithm) for a flat vector of alphas, following `jax._src.random._gamma_one`.

    Element i gets the key `split(key, N)[i]`, so each element consumes exactly the keys it would in JAX.
    """
    one, zero = np.float32(1.0), np.float32(0.0)
    # `key, subkey = split(key)`: the loops use the first child, the final boost uses the second.
    loop_key, boost_key = _split_words(_hash_counters(_halves(key), tuple(core.shape(alpha))), 2)

    # For alpha < 1 sample Gamma(alpha + 1) and multiply by Uniform() ** (1 / alpha) afterwards.
    boost_mask = alpha >= one
    boosted_alpha = core.where(boost_mask, alpha, alpha + one)
    d = boosted_alpha - np.float32(1.0 / 3.0)
    v = _marsaglia_tsang(loop_key, d)
    boost_uniform = _draw_uniform(boost_key)
    if log_space:
        log_samples = core.log1p(-boost_uniform)  # -exponential(subkey)
        # Only elements with alpha < 1 use the reciprocal, so masking it changes nothing. It keeps `Mul(x, Div(1, alpha))` out of
        # the graph: onnxruntime's DivMulFusion and Identity elimination together make such a model fail to load.
        inverse_alpha = core.where(boost_mask, zero, one / alpha)
        log_boost = core.where(boost_mask | (log_samples == zero), zero, log_samples * inverse_alpha)
        return _out((core.log(d) + core.log(v)) + log_boost)
    boost = core.where(boost_mask, one, (one - boost_uniform) ** (one / alpha))
    return _out((d * v) * boost)


def _marsaglia_tsang(words: KeyWords, d: Array) -> Traced:
    """Marsaglia and Tsang rejection sampling: the accepted v of every element, where d * v ~ Gamma(d + 1/3).

    An outer loop redraws (x, v, u) until the sample is accepted, and an inner loop redraws x until
    v = 1 + c x > 0. JAX runs one pair of while loops per element; here one ONNX Loop runs until every element
    is done, and an element that is done keeps its state (see `_loop`).
    """
    one, zero = np.float32(1.0), np.float32(0.0)
    c = np.float32(1.0 / 3.0) / core.sqrt(d)

    def filled(value: float) -> np.ndarray:
        return np.full(core.shape(d), value, np.float32)

    def rejected(state: Sequence[Traced]) -> Traced:
        _, _, x_squared, v, u = state
        # The squeeze test and the log test both fail.
        return (u >= one - np.float32(0.0331) * (x_squared * x_squared)) & \
               (core.log(u) >= x_squared * np.float32(0.5) + d * ((one - v) + core.log(v)))

    def outer_body(_iteration: Traced, state: list[Traced]) -> tuple[list[ArrayLike], list[ArrayLike]]:
        next_key, x_key, u_key = _split_words((state[0], state[1]), 3)

        def inner_body(_iteration: Traced, inner: list[Traced]) -> tuple[list[ArrayLike], list[ArrayLike]]:
            inner_next_key, normal_key = _split_words((inner[0], inner[1]), 2)
            x = _draw_normal(normal_key)
            return [*inner_next_key, x, one + x * c], []

        inner_final, _ = core._loop(None, _carries(*x_key, filled(0.0), filled(-1.0)), inner_body,
                                    while_cond=lambda inner: inner[3] <= zero)
        x, v = inner_final[2], inner_final[3]
        return [*next_key, x * x, (v * v) * v, _draw_uniform(u_key)], []

    # The initial state makes `rejected` true, so the body runs at least once.
    final, _ = core._loop(None, _carries(*words, filled(0.0), filled(1.0), filled(2.0)), outer_body, while_cond=rejected)
    return final[3]


@_jit_outside_trace
def _gamma_samples(key: Key, alpha: Array) -> Array:
    return _differentiable_gamma(key, alpha, log_space=False)


@_jit_outside_trace
def _loggamma_samples(key: Key, alpha: Array) -> Array:
    return _differentiable_gamma(key, alpha, log_space=True)


def _gamma(name: str, sampler: FlatSampler, key: Key, a: ArrayLike, shape: ShapeLike | None, dtype: DTypeLike | None, method: str) -> Array:
    _check_float(dtype)
    _check_exact(name, method)
    _check_key(key)
    sample_shape = _check_sample_shape(name, None if shape is None else _shape(shape), tuple(core.shape(a)))
    return _sample_elementwise(sampler, key, a, sample_shape, F32)


def gamma(key: Key, a: ArrayLike, shape: ShapeLike | None = None, dtype: DTypeLike | None = None, *, method: str = "exact") -> Array:
    """Sample Gamma(a, scale=1) like JAX: Marsaglia and Tsang rejection sampling with the same keys."""
    return _gamma("gamma", _gamma_samples, key, a, shape, dtype, method)


def loggamma(key: Key, a: ArrayLike, shape: ShapeLike | None = None, dtype: DTypeLike | None = None, *, method: str = "exact") -> Array:
    """Sample log(Gamma(a, scale=1)); accurate for samples near 0 (small `a`)."""
    return _gamma("loggamma", _loggamma_samples, key, a, shape, dtype, method)


def beta(key: Key, a: ArrayLike, b: ArrayLike, shape: ShapeLike | None = None, dtype: DTypeLike | None = None, *,
         method: str = "exact") -> Array:
    """Sample Beta(a, b) as a ratio of two log-gamma samples, as JAX does."""
    _check_float(dtype)
    _check_exact("beta", method)
    sample_shape = _check_sample_shape("beta", None if shape is None else _shape(shape), tuple(core.shape(a)), tuple(core.shape(b)))
    key_a, key_b = split(key)
    log_gamma_a = loggamma(key_a, a, sample_shape)
    log_gamma_b = loggamma(key_b, b, sample_shape)
    # Compute gamma_a / (gamma_a + gamma_b) without losing precision.
    log_max = core.maximum(log_gamma_a, log_gamma_b)
    scaled_a = core.exp(log_gamma_a - log_max)
    scaled_b = core.exp(log_gamma_b - log_max)
    return _out(scaled_a / (scaled_a + scaled_b))


def dirichlet(key: Key, alpha: ArrayLike, shape: ShapeLike | None = None, dtype: DTypeLike | None = None) -> Array:
    """Sample Dirichlet(alpha) as the softmax of log-gamma samples along the last axis, as JAX does."""
    _check_float(dtype)
    alpha_shape = tuple(core.shape(alpha))
    if not alpha_shape:
        raise ValueError(f"dirichlet requires alpha.ndim >= 1, got alpha.ndim == {len(alpha_shape)}")
    batch_shape = _check_sample_shape("dirichlet", None if shape is None else _shape(shape), alpha_shape[:-1])
    log_gamma_samples = loggamma(key, alpha, batch_shape + alpha_shape[-1:])
    unnormalized = core.exp(log_gamma_samples - core.max(log_gamma_samples, axis=-1, keepdims=True))
    return _out(unnormalized / core.sum(unnormalized, axis=-1, keepdims=True))


@_jit_outside_trace
def _poisson_samples(key: Key, lam: Array) -> Array:
    """Poisson counts (int32) for a flat vector of rates, following `jax._src.random._poisson_one_key`.

    JAX draws whole arrays from one key stream: Knuth's algorithm for lam < 10, and Hormann's transformed
    rejection (PTRS) for larger rates, each as a while loop that runs until no element is active. Elements that
    are done keep their count, so only the number of iterations depends on the other elements, never a value.
    The loops here are the same two loops: the key words are scalars, the activity of a whole vector is one
    `any`, and `_loop` freezes a loop once that is false.
    """
    words = _halves(key)
    use_knuth = ~core.isfinite(lam) | (lam < np.float32(10.0))
    knuth_rate = core.where(lam < np.float32(10.0), lam, np.float32(0.0))
    # The acceptance probability of the rejection sampler is at most 89%, so an unused element never stalls it.
    rejection_rate = core.where(use_knuth, np.float32(1e5), lam)
    knuth_counts = _poisson_knuth(words, knuth_rate)
    rejection_counts = _poisson_rejection(words, rejection_rate)
    counts = core.where(use_knuth, knuth_counts, rejection_counts)
    return _out(core.where(lam == np.float32(0.0), np.int32(0), counts))


def _poisson_knuth(words: KeyWords, rate: Array) -> Array:
    """Knuth's algorithm: count the uniform samples whose running product stays above exp(-rate)."""
    shape = tuple(core.shape(rate))

    def body(_iteration: Traced, state: list[Traced]) -> tuple[list[ArrayLike], list[ArrayLike]]:
        key0, key1, counts, log_product = state
        next_key, uniform_key = _split_words((key0, key1), 2)
        new_counts = core.where(log_product > -rate, counts + np.int32(1), counts)
        return [*next_key, new_counts, log_product + core.log(_draw_uniform(uniform_key, shape))], []

    final, _ = core._loop(None, _carries(*words, np.zeros(shape, np.int32), np.zeros(shape, np.float32)), body,
                          while_cond=lambda state: core.any(state[3] > -rate))
    return final[2] - np.int32(1)


def _poisson_rejection(words: KeyWords, rate: Array) -> Traced:
    """Hormann's transformed rejection (PTRS), for rates >= 10. The constants are those of the paper, as in JAX."""
    shape = tuple(core.shape(rate))
    log_rate = core.log(rate)
    b = np.float32(0.931) + np.float32(2.53) * core.sqrt(rate)
    a = np.float32(-0.059) + np.float32(0.02483) * b
    inverse_alpha = np.float32(1.1239) + np.float32(1.1328) / (b - np.float32(3.4))
    v_r = np.float32(0.9277) - np.float32(3.6224) / (b - np.float32(2.0))

    def body(_iteration: Traced, state: list[Traced]) -> tuple[list[ArrayLike], list[ArrayLike]]:
        key0, key1, counts, accepted = state
        next_key, u_key, v_key = _split_words((key0, key1), 3)
        u = _draw_uniform(u_key, shape) - np.float32(0.5)
        v = _draw_uniform(v_key, shape)
        u_shifted = np.float32(0.5) - core.abs(u)
        k = core.floor((np.float32(2.0) * a / u_shifted + b) * u + rate + np.float32(0.43))
        s = core.log(v * inverse_alpha / (a / (u_shifted * u_shifted) + b))
        t = -rate + k * log_rate - core._gammaln(k + np.float32(1.0))
        accept_squeeze = (u_shifted >= np.float32(0.07)) & (v <= v_r)
        reject = (k < np.float32(0.0)) | ((u_shifted < np.float32(0.013)) & (v > u_shifted))
        accept = accept_squeeze | (~reject & (s <= t))
        return [*next_key, core.where(accept & ~accepted, k, counts), accepted | accept], []

    final, _ = core._loop(None, _carries(*words, np.full(shape, -1.0, np.float32), np.zeros(shape, np.bool_)), body,
                          while_cond=lambda state: core.any(~state[3]))
    return core._cast(final[2], I32)


def poisson(key: Key, lam: ArrayLike, shape: ShapeLike | None = None, dtype: DTypeLike | None = None, *,
            method: str = "exact") -> Array:
    """Sample Poisson(lam) counts like JAX: Knuth's algorithm below 10, transformed rejection above, with JAX's keys."""
    out_dtype = np.dtype(np.int32 if dtype is None else dtype)
    if out_dtype.kind not in "iu":
        raise TypeError("the dtype of poisson must be an integer type")
    _check_exact("poisson", method)
    _check_key(key)
    lam_shape = tuple(core.shape(lam))
    sample_shape = lam_shape if shape is None else _shape(shape)
    try:
        broadcastable = tuple(np.broadcast_shapes(lam_shape, sample_shape)) == sample_shape
    except ValueError:
        broadcastable = False
    if not broadcastable:
        raise ValueError(f"lam shape must be broadcastable to shape argument; got lam.shape {lam_shape}, shape {sample_shape}")
    return _out(_astype(_sample_elementwise(_poisson_samples, key, lam, sample_shape, I32), out_dtype))


# ---------------------------------------------------------------- discrete distributions


def bernoulli(key: Key, p: ArrayLike = 0.5, shape: ShapeLike | None = None) -> Array:
    """True with probability p."""
    shape = _shape(shape) if shape is not None else tuple(core.shape(p))
    return _out(uniform(key, shape) < _f32(p))


def rademacher(key: Key, shape: ShapeLike = (), dtype: DTypeLike | None = None) -> Array:
    """+1 or -1 with equal probability."""
    coin_flips = core.array(bernoulli(key, 0.5, shape), dtype=np.int32)
    signs = 2 * coin_flips - 1
    return _out(signs.astype(dtype) if dtype is not None else signs)


def categorical(key: Key, logits: ArrayLike, axis: int = -1, shape: ShapeLike | None = None, replace: bool = True,
                mode: str | None = None) -> Array:
    """Categorical distribution (add Gumbel noise and take argmax, same as JAX)."""
    if not replace:
        raise NotImplementedError("categorical does not yet support replace=False")
    logits_shape = tuple(core.shape(logits))
    # Build the noise shape: the requested shape with the category axis inserted where `axis`
    # is in logits, so that argmax over it leaves exactly `shape`.
    axis = axis % len(logits_shape)
    batch_shape = logits_shape[:axis] + logits_shape[axis + 1:]
    shape = batch_shape if shape is None else _shape(shape)
    if tuple(shape[len(shape) - len(batch_shape):]) != batch_shape:
        raise ValueError(f"categorical shape {shape} must end with the logits batch shape {batch_shape}")
    category_axis = len(shape) - len(batch_shape) + axis
    noise_shape = tuple(shape[:category_axis]) + (logits_shape[axis],) + tuple(shape[category_axis:])
    noise = gumbel(key, noise_shape, mode=mode)
    return _out(core.argmax(noise + core.broadcast_to(_f32(logits), noise_shape), axis=category_axis))


def _int32_bound(value: ArrayLike) -> Traced | np.ndarray:
    """A bound of `randint` as int32; concrete values are clipped to the int32 range."""
    if isinstance(value, Traced):
        return core._cast(value, I32)
    return np.asarray(np.clip(value, -2**31, 2**31 - 1), np.int32)


def randint(key: Key, shape: ShapeLike, minval: ArrayLike, maxval: ArrayLike, dtype: DTypeLike | None = None) -> Array:
    """Integers in [minval, maxval) (as in JAX, takes the remainder of 64 random bits)."""
    if dtype is not None and np.dtype(dtype).kind not in "iu":
        raise TypeError("the dtype of randint must be an integer type")
    # JAX combines two 32-bit draws, as if reducing a 64-bit number modulo the span:
    # (high * 2^32 + low) % span, with every step kept inside uint32.
    shape = _shape(shape)
    key_high, key_low = split(key)
    high_bits, low_bits = _draw_bits(_halves(key_high), shape), _draw_bits(_halves(key_low), shape)
    minval, maxval = _int32_bound(minval), _int32_bound(maxval)
    # multiplier ends up as 2^32 mod span. An empty range (maxval <= minval) returns minval.
    with np.errstate(over="ignore"):
        span = _u32(maxval - minval)
        span = core.where(maxval <= minval, np.uint32(1), span)
        span = _u32(span)
        multiplier = np.uint32(2 ** 16) % span
        multiplier = _u32(multiplier * multiplier) % span
        offset = _u32((high_bits % span) * multiplier + (low_bits % span)) % span
        samples = minval + _astype(offset, I32)
    return _broadcast_out(samples, shape)


def choice(key: Key, a: ArrayLike, shape: ShapeLike = (), replace: bool = True, p: ArrayLike | None = None, axis: int = 0) -> Array:
    """Choose from a (range(a) if a is an int), with or without replacement and optionally with weights p."""
    shape = _shape(shape)
    population = _traced_or_numpy(a)
    is_range = core.ndim(population) == 0
    if is_range:
        population_size = int(cast(np.ndarray, population))  # a concrete int: the population is range(a)
    else:
        population_size = core.shape(population)[axis]
        if axis % core.ndim(population) != 0:
            raise NotImplementedError("choice only supports axis=0")
    if replace:
        if p is None:
            indices = randint(key, shape, 0, population_size)
        else:
            indices = _weighted_indices(key, _f32(p), shape)
        return _out(indices) if is_range else _out(population)[indices]
    draws = math.prod(shape)
    if draws > population_size:
        raise ValueError(f"Cannot take a larger sample (size {draws}) than population (size {population_size}) "
                         "when 'replace=False'")
    if p is None:
        # Like JAX: the first `draws` entries of a permutation.
        picked = permutation(key, population_size if is_range else population)[:draws]
    else:
        indices = _weighted_indices_without_replacement(key, _f32(p), population_size, draws)
        picked = indices if is_range else _out(population)[indices]
    return core.reshape(picked, shape + tuple(core.shape(population)[1:]))


def _weighted_indices(key: Key, weights: Traced | np.ndarray, shape: tuple[int, ...]) -> Array:
    """Indices drawn with probability proportional to `weights`, with replacement (inverse-CDF sampling)."""
    cumulative = core.cumsum(weights)
    thresholds = cumulative[-1] * (np.float32(1) - uniform(key, shape))
    # searchsorted(cumulative, thresholds) (side='left'): number of entries in cumulative smaller than each threshold
    indices = core.sum(core.expand_dims(cumulative, 0) < core.expand_dims(core.reshape(thresholds, (-1,)), 1), axis=1)
    return core.reshape(core.array(indices, dtype=np.int32), shape)


def _weighted_indices_without_replacement(key: Key, weights: Traced | np.ndarray, size: int, draws: int) -> ArrayLike:
    """`draws` distinct indices: those with the largest log(weight) + Gumbel noise, as in JAX."""
    if core.shape(weights) != (size,):
        raise ValueError(f"p must have shape ({size},), got {core.shape(weights)}")
    if not isinstance(weights, Traced):
        if np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError("p must contain finite nonnegative values with a positive sum")
        if np.count_nonzero(weights) < draws:
            raise ValueError("Cannot take a sample larger than the number of nonzero probabilities when 'replace=False'")
    log_weights = core.where(weights > 0, core.log(core.where(weights > 0, weights, np.float32(1.0))), np.float32(-np.inf))
    scores = log_weights + gumbel(key, (size,))
    if isinstance(scores, Traced):
        return _top_k_indices(scores, draws, largest=True)
    return np.argsort(-np.asarray(scores), kind="stable")[:draws].astype(np.int32)


def _top_k_indices(values: Traced, k: int, largest: bool) -> Traced:
    """int32 indices of the k largest (or smallest) values along the last axis, best first; ties keep their order."""
    graph = core._graph.current
    top_values, indices = graph.fresh(), graph.fresh()
    graph.nodes.append(("TopK", [values.name, graph.const([k], core.I64)], [top_values, indices],
                        {"axis": -1, "largest": int(largest), "sorted": 1}))
    return core._cast(Traced(indices, values.shape[:-1] + (k,), core.I64), I32)


def _stable_argsort_u32(sort_keys: U32Array) -> np.ndarray | Traced:
    """Stable ascending argsort of uint32 keys along the last axis, as int32 indices.

    Traced keys use TopK of the smallest, which puts the lower index first among equal values (in ONNX, onnxruntime and
    jax-js), so equal keys keep their order like JAX's stable sort. onnxruntime's TopK has no uint32 kernel: the keys are
    shifted into int32 by u - 2^31, which keeps their order (an int64 composite key * n + position would not fit in the
    int32 that jax-js computes in).
    """
    if not isinstance(sort_keys, Traced):
        return np.argsort(np.asarray(sort_keys), axis=-1, kind="stable").astype(np.int32)
    graph = core._graph.current
    wide = core._cast(sort_keys, core.I64)
    shifted = Traced(graph.op("Sub", [wide.name, graph.const(np.int64(2**31))]), sort_keys.shape, core.I64)
    return _top_k_indices(core._cast(shifted, I32), sort_keys.shape[-1], largest=False)


def _shuffle(key: Key, x: ArrayLike, axis: int) -> Array:
    """Shuffle every lane of x along `axis` independently, like JAX's private `_shuffle`.

    Like JAX: ceil(3 * log(size) / log(2**32 - 1)) rounds of a stable sort along the axis, keyed on fresh
    random bits of x's shape (so the bits of a lane depend on where the lane sits in x).
    """
    shape = core.shape(x)
    size = int(np.prod(shape))
    num_rounds = int(np.ceil(3 * np.log(max(1, size)) / np.log(np.iinfo(np.uint32).max)))
    if num_rounds == 0:
        return core.array(x)
    # Carry the positions through the rounds and gather x once at the end.
    order: ArrayLike = np.ascontiguousarray(np.broadcast_to(
        np.arange(shape[axis], dtype=np.int32), tuple(np.delete(shape, axis)) + (shape[axis],)))
    for _ in range(num_rounds):
        key, subkey = split(key)
        sort_keys = core.moveaxis(_draw_bits(_halves(subkey), shape), axis, -1)
        order = core.take_along_axis(order, _stable_argsort_u32(sort_keys), axis=-1)
    return core.take_along_axis(_traced_or_numpy(x), core.moveaxis(order, -1, axis), axis=axis)


def _normalize_axis(axis: int, ndim: int) -> int:
    """`axis` counted from the front."""
    if not -ndim <= axis < ndim:
        raise ValueError(f"axis {axis} is out of bounds for an array of dimension {ndim}")
    return axis % ndim


def permutation(key: Key, x: ArrayLike, axis: int = 0, independent: bool = False) -> Array:
    """Shuffle x along an axis (or return a shuffled arange(x) for an int x), matching JAX bit for bit.

    With independent=True every lane along the axis gets its own permutation; otherwise all lanes share one.
    """
    if core.ndim(x) == 0:
        # A scalar x is a concrete size.
        return _out(_shuffle(key, np.arange(int(cast(int, x)), dtype=np.int32), 0))
    ndim = core.ndim(x)
    axis = _normalize_axis(axis, ndim)
    if independent or ndim == 1:
        return _shuffle(key, x, axis)
    indices = _shuffle(key, np.arange(core.shape(x)[axis], dtype=np.int32), 0)
    return core.take(_traced_or_numpy(x), indices, axis=axis)


def shuffle(key: Key, x: ArrayLike, axis: int = 0) -> Array:
    """Shuffle each lane of x along an axis independently, like the removed ``jax.random.shuffle``.

    Equal to ``permutation(key, x, axis, independent=True)``. For a 1-D array that is the plain permutation.
    """
    ndim = core.ndim(x)
    if ndim == 0:
        raise ValueError("random.shuffle requires an array with at least one dimension")
    return _shuffle(key, x, _normalize_axis(axis, ndim))

