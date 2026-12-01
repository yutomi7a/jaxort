"""Stand-in for `jax.lax` (commonly used functions only).

Control flow (`scan` / `fori_loop` / `while_loop` / `map`) is recorded as an ONNX Loop. When called outside `jit`,
the whole loop is turned into one model (jitted internally), as in JAX. `cond` / `switch` with a traced predicate
compute both branches and select with `where` (same as a vmapped JAX cond). With a concrete predicate, only that branch is called.
"""
import numpy as np

from . import _trace as _t
from ._trace import T
from ._tree import tree_flatten, tree_leaves, tree_map

__all__ = ["scan", "fori_loop", "while_loop", "cond", "switch", "map", "select", "stop_gradient"]


def _traced_any(*trees):
    return any(isinstance(x, T) for tr in trees for x in tree_leaves(tr))


def _ref(*trees):
    """Batch-axis reference for recording a loop. None means the loop may be computed right away as a Python loop."""
    if _t._G is None:
        return None
    for tr in trees:
        for x in tree_leaves(tr):
            if isinstance(x, T):
                return x
    return _t._G.ref


def _auto_jit(fn, *args):
    """Compute a loop called outside jit as a single ONNX model."""
    return _t.jit(fn)(*args)


def _has_leaves(*trees):
    return any(len(tree_leaves(tr)) for tr in trees)


# ---------------------------------------------------------------- scan


def scan(f, init, xs=None, length=None, reverse=False, unroll=1, _split_transpose=False):
    """Repeat `carry, y = f(carry, x)` along the leading axis of xs; return (final carry, stacked ys)."""
    xs_leaves, xtd = tree_flatten(xs)
    if length is None:
        if not xs_leaves:
            raise ValueError("scan: specify length when xs is not given")
        length = int(_t.shape(xs_leaves[0])[0])
    length = int(length)
    for x in xs_leaves:
        if int(_t.shape(x)[0]) != length:
            raise ValueError("scan: leading axis lengths of xs differ")

    if _t._G is None:
        if _has_leaves(init, xs):
            return _auto_jit(lambda c, x: scan(f, c, x, length, reverse), init, xs)
        return _scan_python(f, init, xs, length, reverse)
    ref = _ref(init, xs)
    if ref is None:
        return _scan_python(f, init, xs, length, reverse)

    init_leaves, ctd = tree_flatten(init)
    carries = [_t._to_T(_t._c(c) if not isinstance(c, T) else c, ref) for c in init_leaves]
    ys_td = []

    def body(i, cars):
        idx = (length - 1 - i) if reverse else i
        x = xtd.unflatten([_index(a, idx) for a in xs_leaves])
        carry, y = f(ctd.unflatten(cars), x)
        new, td2 = tree_flatten(carry)
        if td2 != ctd:
            raise TypeError(f"scan: carry structure changed: {ctd} -> {td2}")
        yl, ytd = tree_flatten(y)
        ys_td.append(ytd)
        return new, yl

    final, ys = _t._loop(length, carries, body)
    if reverse:
        ys = [y[::-1] for y in ys]
    return ctd.unflatten(final), ys_td[0].unflatten(ys)


def _index(a, i):
    """a[i] (i is a traced int32 scalar)."""
    if isinstance(a, T):
        return a[i]
    return _t._c(a)[i]


def _scan_python(f, init, xs, length, reverse):
    carry, ys = init, []
    order = range(length - 1, -1, -1) if reverse else range(length)
    for i in order:
        x = tree_map(lambda a: a[i], xs) if xs is not None else None
        carry, y = f(carry, x)
        ys.append(y)
    if reverse:
        ys = ys[::-1]
    if not ys:
        return carry, None
    leaves = [tree_flatten(y)[0] for y in ys]
    td = tree_flatten(ys[0])[1]
    stacked = [_t.stack([lv[k] for lv in leaves]) for k in range(len(leaves[0]))]
    return carry, td.unflatten(stacked)


def map(f, xs):
    """Apply f to each element along the leading axis of xs (implemented with `scan`)."""
    return scan(lambda c, x: (c, f(x)), None, xs)[1]


# ---------------------------------------------------------------- fori_loop / while_loop


def fori_loop(lower, upper, body_fun, init_val, unroll=None):
    """Repeat `val = body_fun(i, val)` for i = lower, ..., upper-1."""
    concrete = not isinstance(lower, T) and not isinstance(upper, T)
    if concrete:
        lo, hi = int(lower), int(upper)
        n = builtins_max(hi - lo, 0)
        if _t._G is None:
            if _has_leaves(init_val):
                return _auto_jit(lambda v: fori_loop(lo, hi, body_fun, v), init_val)
            val = init_val
            for i in range(lo, hi):
                val = body_fun(np.int32(i), val)
            return val
        ref = _ref(init_val)
        if ref is None:
            val = init_val
            for i in range(lo, hi):
                val = body_fun(_t._c(np.int32(i)), val)
            return val
        if n == 0:
            return init_val
        leaves, td = tree_flatten(init_val)
        carries = [_t._to_T(c, ref) for c in leaves]

        def body(i, cars):
            out, td2 = tree_flatten(body_fun(i + lo, td.unflatten(cars)))
            if td2 != td:
                raise TypeError(f"fori_loop: value structure changed: {td} -> {td2}")
            return out, []

        final, _ = _t._loop(n, carries, body)
        return td.unflatten(final)
    # traced trip count: implement with while_loop
    lower = _t.array(lower, dtype=np.int32)
    upper = _t.array(upper, dtype=np.int32)

    def cond_fun(s):
        return s[0] < s[1]

    def body2(s):
        i, u, v = s
        return (i + 1, u, body_fun(i, v))

    return while_loop(cond_fun, body2, (lower, upper, init_val))[2]


builtins_max = max


def while_loop(cond_fun, body_fun, init_val):
    """Repeat `val = body_fun(val)` while `cond_fun(val)` is true."""
    if _t._G is None:
        if _has_leaves(init_val):
            return _auto_jit(lambda v: while_loop(cond_fun, body_fun, v), init_val)
        val = init_val
        while bool(cond_fun(val)):
            val = body_fun(val)
        return val
    ref = _ref(init_val)
    if ref is None:
        val = init_val
        while bool(cond_fun(val)):
            val = body_fun(val)
        return val
    leaves, td = tree_flatten(init_val)
    carries = [_t._to_T(c, ref) for c in leaves]

    def cond(cars):
        c = cond_fun(td.unflatten(cars))
        return _t._to_T(_t.array(c, dtype=bool) if not isinstance(c, T) else c, ref)

    def body(i, cars):
        out, td2 = tree_flatten(body_fun(td.unflatten(cars)))
        if td2 != td:
            raise TypeError(f"while_loop: value structure changed: {td} -> {td2}")
        return out, []

    final, _ = _t._loop(None, carries, body, while_cond=cond)
    return td.unflatten(final)


# ---------------------------------------------------------------- cond / switch / select


def _select_trees(pred, a, b):
    la, ta = tree_flatten(a)
    lb, tb = tree_flatten(b)
    if ta != tb:
        raise TypeError(f"cond: the two branches return different structures: {ta} and {tb}")
    return ta.unflatten([_t.where(pred, x, y) for x, y in zip(la, lb)])


def cond(pred, true_fun, false_fun, *operands, operand=None):
    """true_fun(*operands) if pred is true, else false_fun(*operands)."""
    if operand is not None:
        operands = (operand,)
    if not isinstance(pred, T):
        return true_fun(*operands) if bool(np.asarray(pred)) else false_fun(*operands)
    p = pred if pred.dtype == _t.BOOL else pred != 0
    return _select_trees(p, true_fun(*operands), false_fun(*operands))


def switch(index, branches, *operands, operand=None):
    """branches[index](*operands) (index is clamped to 0 .. len(branches)-1)."""
    if operand is not None:
        operands = (operand,)
    n = len(branches)
    if not isinstance(index, T):
        return branches[int(np.clip(int(np.asarray(index)), 0, n - 1))](*operands)
    idx = _t.clip(_t.array(index, dtype=np.int32), 0, n - 1)
    out = branches[n - 1](*operands)
    for k in range(n - 2, -1, -1):
        out = _select_trees(idx == k, branches[k](*operands), out)
    return out


def select(pred, on_true, on_false):
    return _t.where(pred, on_true, on_false)


def stop_gradient(x):
    """Identity on values; treated as a constant by differentiation."""
    return tree_map(_t._stop_gradient, x)


# ---------------------------------------------------------------- elementwise ops and others

add = lambda x, y: x + y  # noqa: E731
sub = lambda x, y: x - y  # noqa: E731
mul = lambda x, y: x * y  # noqa: E731
div = lambda x, y: x / y  # noqa: E731
rem = lambda x, y: x % y  # noqa: E731
neg = _t.negative
exp, log, log1p, expm1, sqrt, tanh = _t.exp, _t.log, _t.log1p, _t.expm1, _t.sqrt, _t.tanh
sin, cos, abs, sign, floor, ceil, round = _t.sin, _t.cos, _t.abs, _t.sign, _t.floor, _t.ceil, _t.round
max, min, pow, square, erf = _t.maximum, _t.minimum, _t.power, _t.square, _t._erf
logistic = _t._sigmoid
eq = lambda x, y: x == y  # noqa: E731
ne = lambda x, y: x != y  # noqa: E731
lt = lambda x, y: x < y  # noqa: E731
le = lambda x, y: x <= y  # noqa: E731
gt = lambda x, y: x > y  # noqa: E731
ge = lambda x, y: x >= y  # noqa: E731
bitwise_and = lambda x, y: x & y  # noqa: E731
bitwise_or = lambda x, y: x | y  # noqa: E731
bitwise_xor = lambda x, y: x ^ y  # noqa: E731
bitwise_not = lambda x: ~x  # noqa: E731
shift_left = lambda x, y: x << y  # noqa: E731
shift_right_logical = lambda x, y: x >> y  # noqa: E731
reshape = lambda x, new_sizes, dimensions=None: _t.reshape(x, new_sizes)  # noqa: E731
transpose = lambda x, permutation: _t.permute_dims(x, permutation)  # noqa: E731
expand_dims = _t.expand_dims
squeeze = lambda x, dimensions: _t.squeeze(x, tuple(dimensions))  # noqa: E731
concatenate = lambda operands, dimension: _t.concatenate(operands, dimension)  # noqa: E731
dot = _t.dot
cumsum = lambda x, axis=0, reverse=False: _cumsum(x, axis, reverse)  # noqa: E731


def _cumsum(x, axis, reverse):
    if not reverse:
        return _t.cumsum(x, axis)
    return _t.sum(x, axis=axis, keepdims=True) - _t.cumsum(x, axis) + x


def rsqrt(x):
    return 1.0 / _t.sqrt(x)


def integer_pow(x, y):
    out = None
    for _ in range(int(y)):
        out = x if out is None else out * x
    return _t.ones_like(x) if out is None else out


def clamp(min, x, max):  # noqa: A002
    return _t.clip(x, min, max)


def convert_element_type(x, new_dtype):
    return _t.array(x, dtype=new_dtype)


def full(shape, fill_value, dtype=None):
    return _t._c(np.full(shape, fill_value, dtype=dtype or np.asarray(fill_value).dtype))


def full_like(x, fill_value, dtype=None, shape=None):
    shape = _t.shape(x) if shape is None else shape
    return full(shape, fill_value, dtype or (x.dtype if isinstance(x, T) else np.asarray(x).dtype))


def iota(dtype, size):
    return _t._c(np.arange(size, dtype=dtype))


def broadcast(x, sizes):
    return _t.broadcast_to(x, tuple(sizes) + tuple(_t.shape(x)))


def reduce_sum(x, axes):
    return _t.sum(x, axis=tuple(axes))


def reduce_max(x, axes):
    return _t.max(x, axis=tuple(axes))


def reduce_min(x, axes):
    return _t.min(x, axis=tuple(axes))
