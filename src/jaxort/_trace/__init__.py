"""Core of the jax / jax.numpy stand-in: records computations as an ONNX graph.

memo-lang (pure Python) compiles `@memo` models into `@jax.jit` functions. jaxort's `jit` traces such a function once
per combination of argument types and records computations on argument-dependent values (class `Traced`) as ONNX nodes.
Values that do not depend on the arguments (domains, constants) are computed eagerly with NumPy (class `ConstArray`).
The recorded graph is serialized to an ONNX model (`_onnx.py`) and run with onnxruntime (onnxruntime-web in the browser).
Every recorded value has a leading batch axis B, so the same model computes both a single call (B=1) and
a call mapped with `jax.vmap` (B=N).

The modules, each building on the ones above it (only `_array`'s methods call back down the list):
  _types        Type aliases and dtype rules shared by the whole package.
  _graph        The ONNX graph being recorded.
  _array        The two array types: eager constants (`ConstArray`) and recorded values (`Traced`).
  _primitives   Building blocks that record ONNX nodes: casts, broadcasting elementwise ops, custom gradients.
  _shaping      jnp array construction and shape manipulation.
  _select       `jnp.where` and the functions that only select values.
  _elementwise  jnp elementwise math functions.
  _arithmetic   Division, powers, and the function forms of the operators.
  _reductions   jnp reductions and cumulative sums.
  _products     jnp matrix and vector products.
  _indexing     Indexing and the jnp functions that rearrange elements (Gather).
  _special      Implementations behind jax.nn and jax.scipy.special.
  _control      lax control flow: recording an ONNX Loop.
  _namespace    jnp names that come straight from NumPy.
  _transforms   The jax transforms: jit, vmap and eval_shape.
This file re-exports the names used by the rest of jaxort.
"""
# `_array` has to be imported first: it imports the modules built on it only after defining its classes.
from ._array import ConstArray, Traced, _as_constant  # noqa: F401  # isort: skip

from . import _graph  # noqa: F401
from ._arithmetic import (  # noqa: F401
    _lax_division,
    absolute,
    add,
    bitwise_and,
    bitwise_invert,
    bitwise_not,
    bitwise_or,
    bitwise_xor,
    divide,
    equal,
    float_power,
    floor_divide,
    greater,
    greater_equal,
    invert,
    left_shift,
    less,
    less_equal,
    logical_and,
    logical_or,
    logical_xor,
    mod,
    multiply,
    not_equal,
    positive,
    pow,
    power,
    remainder,
    right_shift,
    subtract,
    true_divide,
)
from ._control import _loop, _to_traced  # noqa: F401
from ._elementwise import (  # noqa: F401
    _rsqrt,
    abs,
    acos,
    acosh,
    arccos,
    arccosh,
    arcsin,
    arcsinh,
    arctan,
    arctan2,
    arctanh,
    asin,
    asinh,
    atan,
    atan2,
    atanh,
    cbrt,
    ceil,
    clip,
    copysign,
    cos,
    cosh,
    deg2rad,
    degrees,
    errstate,
    exp,
    exp2,
    expm1,
    fabs,
    floor,
    fmax,
    fmin,
    fmod,
    heaviside,
    hypot,
    isclose,
    isfinite,
    isinf,
    isnan,
    isneginf,
    isposinf,
    log,
    log10,
    log1p,
    log2,
    logaddexp,
    logaddexp2,
    logical_not,
    maximum,
    minimum,
    negative,
    rad2deg,
    radians,
    reciprocal,
    rint,
    round,
    sign,
    signbit,
    sin,
    sinc,
    sinh,
    sqrt,
    square,
    tan,
    tanh,
    trunc,
)
from ._graph import Graph  # noqa: F401
from ._indexing import (  # noqa: F401
    _take_traced,
    diag,
    diagonal,
    diff,
    flip,
    pad,
    repeat,
    roll,
    split,
    take,
    tile,
    tril,
    triu,
)
from ._namespace import (  # noqa: F401
    _numpy_fallback,
    bool_,
    e,
    float32,
    float_,
    inf,
    int32,
    int64,
    int_,
    nan,
    ndarray,
    pi,
    uint32,
)
from ._primitives import (  # noqa: F401
    _add_leading_axes,
    _batch_const,
    _cast,
    _first_traced,
    _reshape_empty,
    _stop_gradient,
    _with_vjp,
    isscalar,
    ndim,
    shape,
)
from ._products import _batched_matmul, cov, dot, matmul, outer, vdot  # noqa: F401
from ._reductions import (  # noqa: F401
    all,
    amax,
    amin,
    any,
    argmax,
    argmin,
    average,
    bincount,
    count_nonzero,
    cumprod,
    cumsum,
    cumulative_prod,
    cumulative_sum,
    max,
    mean,
    min,
    nanargmax,
    nanargmin,
    nancumprod,
    nancumsum,
    nanmax,
    nanmean,
    nanmin,
    nanprod,
    nanstd,
    nansum,
    nanvar,
    prod,
    ptp,
    std,
    sum,
    var,
)
from ._select import nan_to_num, where  # noqa: F401
from ._shaping import (  # noqa: F401
    array,
    asarray,
    broadcast_arrays,
    broadcast_shapes,
    broadcast_to,
    concatenate,
    expand_dims,
    full,
    full_like,
    linspace,
    moveaxis,
    ones,
    ones_like,
    permute_dims,
    ravel,
    reshape,
    squeeze,
    stack,
    swapaxes,
    transpose,
    zeros,
    zeros_like,
)
from ._special import _betaln, _erf, _factorial, _gammaln, _logsumexp, _sigmoid, _xlog1py, _xlogy  # noqa: F401
from ._transforms import ShapeDtypeStruct, eval_shape, jit, vmap  # noqa: F401
from ._types import (  # noqa: F401
    Array,
    ArrayLike,
    Axis,
    BOOL,
    ConstantLike,
    DTypeLike,
    F32,
    I32,
    I64,
    Shape,
    ShapeLike,
    U32,
    _int_list,
)
