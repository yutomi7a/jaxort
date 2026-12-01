"""Reverse-mode automatic differentiation (`jax.grad` and friends).

Walks the recorded ONNX graph backwards and, using a per-op differentiation rule (VJP), appends nodes that compute the gradient.
All rules are written with jaxort traced values (`T`), so the appended nodes are themselves differentiable (e.g. `hessian`).
Differentiation through `lax.scan` and fixed-count `fori_loop` (ONNX Loop) is done by `_loop_vjp`. Differentiation through `while_loop` is not supported (same as JAX).
"""
import numpy as np

from . import _onnx
from . import _trace as _t
from ._trace import F32, I64, T
from ._tree import tree_flatten, tree_unflatten

# Ops whose outputs do not take part in differentiation (zero gradient, or integer / boolean outputs)
_NONDIFF = {
    "Shape", "Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Not", "And", "Or",
    "BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitwiseNot", "BitShift", "ArgMax", "ArgMin", "IsNaN", "IsInf",
    "Floor", "Ceil", "Round", "Sign", "Mod",
}


def _g():
    return _t._G


def _val(name):
    """Look up a value by name: a traced value is a T, a constant is a CArr (without the batch axis)."""
    g = _g()
    if name in g.info:
        shape, dt = g.info[name]
        return T(name, shape, dt)
    if name in g.consts:
        return _t._c(g.consts[name])
    raise NotImplementedError(f"grad: differentiating through value {name} of unknown shape is not supported")


def _isfloat(name):
    info = _g().info.get(name)
    return info is not None and info[1].kind == "f"


def _sum_to(x, shape):
    """Sum over axes that were expanded by broadcasting, so the result has shape `shape` again."""
    shape = tuple(shape)
    if not isinstance(x, T):
        x = np.asarray(x)
        while x.ndim > len(shape):
            x = x.sum(0)
        axes = tuple(i for i, (a, b) in enumerate(zip(x.shape, shape)) if b == 1 and a != 1)
        return _t._c(x.sum(axes, keepdims=True) if axes else x)
    extra = x.ndim - len(shape)
    if extra > 0:
        x = x.sum(axis=tuple(range(extra)))
    axes = tuple(i for i, (a, b) in enumerate(zip(x.shape, shape)) if b == 1 and a != 1)
    if axes:
        x = x.sum(axis=axes, keepdims=True)
    if x.shape != shape:
        x = _t.broadcast_to(x, shape)
    return x


def _shape_of(v):
    return v.shape if isinstance(v, T) else np.shape(v)


def _keep(g, axes, keepdims):
    """Reshape the gradient of a reduction output so that the reduced axes are kept (axes are logical axes)."""
    return g if keepdims else _t.expand_dims(g, axes)


def _reduce_axes(ins, x):
    if len(ins) > 1 and ins[1]:
        return [int(a) - 1 for a in np.atleast_1d(_g().consts[ins[1]])]
    return list(range(x.ndim))


# ---------------------------------------------------------------- per-op rules
# rule(ins, out, attrs, g) -> gradient for each input (None if not needed). g is a T with the same shape as the output.


def _r_add(ins, out, attrs, g):
    a, b = _val(ins[0]), _val(ins[1])
    return [_sum_to(g, _shape_of(a)), _sum_to(g, _shape_of(b))]


def _r_sub(ins, out, attrs, g):
    a, b = _val(ins[0]), _val(ins[1])
    return [_sum_to(g, _shape_of(a)), _sum_to(-g, _shape_of(b))]


def _r_mul(ins, out, attrs, g):
    a, b = _val(ins[0]), _val(ins[1])
    return [_sum_to(g * b, _shape_of(a)), _sum_to(g * a, _shape_of(b))]


def _r_div(ins, out, attrs, g):
    a, b = _val(ins[0]), _val(ins[1])
    return [_sum_to(g / b, _shape_of(a)), _sum_to(-g * a / (b * b), _shape_of(b))]


def _r_pow(ins, out, attrs, g):
    a, b, y = _val(ins[0]), _val(ins[1]), _val(out)
    ga = _sum_to(g * b * _t.power(a, b - 1.0), _shape_of(a))
    gb = None
    if ins[1] in _ACTIVE[-1]:
        gb = _sum_to(_t.where(a == 0, 0.0, g * y * _t.log(_t.where(a == 0, 1.0, a))), _shape_of(b))
    return [ga, gb]


def _r_max(ins, out, attrs, g, less=False):
    a, b = _val(ins[0]), _val(ins[1])
    win = (a < b) if less else (a > b)
    m = _t.where(win, 1.0, _t.where(a == b, 0.5, 0.0))  # ties split the gradient in half (same as JAX)
    return [_sum_to(g * m, _shape_of(a)), _sum_to(g * (1.0 - m), _shape_of(b))]


def _unary(fn):
    return lambda ins, out, attrs, g: [fn(_val(ins[0]), _val(out), g)]


_SQRT_PI = np.float32(2.0 / np.sqrt(np.pi))


def _r_reduce_sum(ins, out, attrs, g):
    x = _val(ins[0])
    axes = _reduce_axes(ins, x)
    return [_t.broadcast_to(_keep(g, axes, attrs.get("keepdims", 1)), x.shape)]


def _r_reduce_minmax(ins, out, attrs, g):
    x, y = _val(ins[0]), _val(out)
    axes = _reduce_axes(ins, x)
    kd = attrs.get("keepdims", 1)
    mask = _t._cast(x == _keep(y, axes, kd), F32)
    cnt = mask.sum(axis=tuple(axes), keepdims=True)
    return [_keep(g, axes, kd) * mask / cnt]


def _r_logsumexp(ins, out, attrs, g):
    x, y = _val(ins[0]), _val(out)
    axes = _reduce_axes(ins, x)
    kd = attrs.get("keepdims", 1)
    return [_keep(g, axes, kd) * _t.exp(x - _keep(y, axes, kd))]


def _r_reshape(ins, out, attrs, g):
    x = _val(ins[0])
    return [_t.reshape(g, x.shape)] + [None] * (len(ins) - 1)


def _r_expand(ins, out, attrs, g):
    x = _val(ins[0])
    return [_sum_to(g, x.shape), None]


def _r_transpose(ins, out, attrs, g):
    perm = [p - 1 for p in attrs["perm"][1:]]
    return [_t.permute_dims(g, list(np.argsort(perm)))]


def _r_gather(ins, out, attrs, g):
    data = _val(ins[0])
    if attrs.get("axis", 0) != 1 or ins[1] not in _g().consts:
        raise NotImplementedError("grad: this Gather (with a traced index) is not supported")
    idx = np.asarray(_g().consts[ins[1]]).reshape(-1)
    K = idx.size
    G = _g()
    g2 = _t.reshape(g, (K,))
    zeros = G.op("Expand", [G.const(np.float32(0)), G.op("Shape", [data.name])])
    ib = G.op("Expand", [G.const(idx[None]), G.op("Shape", [g2.name])])
    out_ = G.op("ScatterElements", [zeros, ib, g2.name], axis=1, reduction="add")
    return [T(out_, data.shape, F32), None]


def _r_scatter(ins, out, attrs, g):
    # Gradient w.r.t. the "updates" input of ScatterElements(0, indices, updates, reduction=add) (second derivative of what _r_gather produces)
    upd = _val(ins[2])
    G = _g()
    out_ = G.op("GatherElements", [g.name, ins[1]], axis=attrs.get("axis", 0))
    return [None, None, T(out_, upd.shape, F32)]


def _r_gather_nd(ins, out, attrs, g):
    data = _val(ins[0])
    M, rest = data.shape[0], data.shape[1:]
    S = g.shape[:g.ndim - len(rest)]
    G = _g()
    sq = T(G.op("Squeeze", [ins[1], G.const([-1], I64)]), S, np.dtype("int64"))
    onehot = _t._cast(_t.expand_dims(sq, -1) == np.arange(M, dtype=np.int64), F32)   # S + (M,)
    oh = _t.reshape(onehot, tuple(S) + (M,) + (1,) * len(rest))
    gg = _t.expand_dims(g, len(S))                                                     # S + (1,) + rest
    gx = (oh * gg).sum(axis=tuple(range(len(S)))) if S else (oh * gg)
    return [gx, None]


def _r_where(ins, out, attrs, g):
    c, a, b = _val(ins[0]), _val(ins[1]), _val(ins[2])
    return [None, _sum_to(_t.where(c, g, 0.0), _shape_of(a)), _sum_to(_t.where(c, 0.0, g), _shape_of(b))]


def _r_concat(ins, out, attrs, g):
    ax = attrs["axis"] - 1
    res, off = [], 0
    for name in ins:
        n = _shape_of(_val(name))[ax]
        key = (slice(None),) * ax + (slice(off, off + n),)
        res.append(g[key])
        off += n
    return res


def _r_cumsum(ins, out, attrs, g):
    ax = int(np.asarray(_g().consts[ins[1]])) - 1
    return [g.sum(axis=ax, keepdims=True) - _t.cumsum(g, ax) + g, None]


def _r_cast(ins, out, attrs, g):
    return [g] if _isfloat(ins[0]) else [None]


_RULES = {
    "Add": _r_add, "Sub": _r_sub, "Mul": _r_mul, "Div": _r_div, "Pow": _r_pow,
    "Max": _r_max, "Min": lambda *a: _r_max(*a, less=True),
    "Neg": _unary(lambda x, y, g: -g),
    "Identity": _unary(lambda x, y, g: g),
    "Cast": _r_cast,
    "Exp": _unary(lambda x, y, g: g * y),
    "Log": _unary(lambda x, y, g: g / x),
    "Sqrt": _unary(lambda x, y, g: g * 0.5 / y),
    "Tanh": _unary(lambda x, y, g: g * (1.0 - y * y)),
    "Sigmoid": _unary(lambda x, y, g: g * y * (1.0 - y)),
    "Erf": _unary(lambda x, y, g: g * _SQRT_PI * _t.exp(-x * x)),
    "Abs": _unary(lambda x, y, g: g * _t.sign(x)),
    "Sin": _unary(lambda x, y, g: g * _t.cos(x)),
    "Cos": _unary(lambda x, y, g: -g * _t.sin(x)),
    "ReduceSum": _r_reduce_sum, "ReduceMax": _r_reduce_minmax, "ReduceMin": _r_reduce_minmax,
    "ReduceLogSumExp": _r_logsumexp,
    "Reshape": _r_reshape, "Unsqueeze": _r_reshape, "Squeeze": _r_reshape,
    "Expand": _r_expand, "Transpose": _r_transpose,
    "Gather": _r_gather, "GatherND": _r_gather_nd, "ScatterElements": _r_scatter,
    "Where": _r_where, "Concat": _r_concat, "CumSum": _r_cumsum,
}

_ACTIVE = []  # sets of names of values involved in the current differentiation (a stack, for nested differentiation)


def _subgraph_refs(attrs):
    refs = set()
    for v in attrs.values():
        if isinstance(v, _onnx.SubGraph):
            for _, ins, _, a in v.nodes:
                refs.update(ins)
                refs |= _subgraph_refs(a)
    return refs


def _backward(start, y, leaves, seed=None, end=None):
    """Walk _G.nodes[start:end] backwards and return the gradients w.r.t. the leaves of y (a list of names).

    seed is the gradient of y (1 if omitted). Appended nodes are added to the end of _G.nodes.
    """
    if not isinstance(y, T):
        return [None] * len(leaves)
    if seed is None:
        seed = _t._batch_const(np.ones(y.shape, np.float32), y)
    return _backward_seeds(start, [(y, seed)], leaves, end)


def _backward_seeds(start, seeds, leaves, end=None):
    """_backward for multiple outputs. seeds: [(output T, its gradient T)]."""
    G = _g()
    nodes = list(G.nodes[start:end])
    active = set(leaves)
    for op, ins, outs, attrs in nodes:
        if op in _NONDIFF:
            continue
        if any(i in active for i in ins) or (op == "Loop" and _subgraph_refs(attrs) & active):
            for o in outs:
                # floating-point values of known shape, and values of unknown shape (Loop outputs etc.)
                if o not in G.nograd and (_isfloat(o) or o not in G.info):
                    active.add(o)
    ct = {}
    for y, s in seeds:
        if isinstance(y, T) and y.name in active and s is not None:
            ct[y.name] = s if y.name not in ct else ct[y.name] + s
    if not ct:
        return [None] * len(leaves)
    ref = seeds[0][0]

    def add(name, gi):
        if name in G.info and _shape_of(gi) != G.info[name][0]:
            raise AssertionError(f"gradient shape mismatch: {name} {G.info[name][0]} {_shape_of(gi)}")
        if not isinstance(gi, T):
            gi = _t._batch_const(np.asarray(gi, np.float32), ref)
        ct[name] = gi if name not in ct else ct[name] + gi

    _ACTIVE.append(active)
    try:
        for op, ins, outs, attrs in reversed(nodes):
            gys = [ct.get(o) for o in outs]
            if all(gy is None for gy in gys):
                continue
            if op == "Transpose" and outs[0] in G.stacked:
                # per-iteration Loop outputs reordered: pass the gradient to the Loop rule as (B, iterations, ...)
                ct[ins[0]] = gys[0]
                continue
            if op == "Loop":
                gins, extra = _loop_vjp(ins, outs, attrs, gys, active)
                for name, gi in extra.items():
                    add(name, gi)
            else:
                rule = _RULES.get(op)
                if rule is None:
                    raise NotImplementedError(f"grad: no differentiation rule for ONNX op {op}")
                gins = rule(ins, outs[0], attrs, gys[0])
            for name, gi in zip(ins, gins):
                if gi is None or name not in active:
                    continue
                add(name, gi)
    finally:
        _ACTIVE.pop()
    return [ct.get(name) for name in leaves]


def _loop_vjp(ins, outs, attrs, gys, active):
    """Reverse-mode differentiation of a Loop (lax.scan / fori_loop).

    1. Recompute the carry of every iteration and stack them (run the forward loop once more).
    2. Run a reverse loop from the last iteration: re-trace and differentiate that iteration's body, and pass the carry gradient to the previous iteration.
       Gradients w.r.t. values the body captures from outside (closures) are accumulated into the reverse loop's carry.
    Same idea as JAX's scan differentiation. while_loop has no fixed iteration count, so (as in JAX) it cannot be reverse-differentiated.
    """
    G = _g()
    meta = G.loops.get(outs[0])
    if meta is None:
        raise NotImplementedError("grad: no information about this loop")
    if meta["while"]:
        raise NotImplementedError("reverse-mode differentiation through while_loop (or fori_loop with a traced trip count) is not supported "
                                  "(JAX cannot do it either). If the trip count is fixed, use fori_loop or scan")
    n, body, carries = meta["n"], meta["body"], meta["carries"]
    nc = len(carries)
    fl = [k for k, c in enumerate(carries) if c.dtype.kind == "f"]   # carries to differentiate (floating point)
    ref = carries[0] if carries else G.ref
    inner = set(meta["inputs"]) | set(_subgraph_outputs(attrs))
    closure = sorted((_subgraph_refs(attrs) & active) - inner)
    for name in closure:
        if name not in G.info:
            raise NotImplementedError(f"grad: shape of value {name} referenced by the loop is unknown")

    def zeros_like_t(shape):
        return _t._batch_const(np.zeros(shape, np.float32), ref)

    # 1. stack the carry at the start of each iteration
    _, stacked = _t._loop(n, carries, lambda i, cars: (body(i, cars)[0], list(cars)))
    ct_final = [gys[k] if gys[k] is not None else zeros_like_t(carries[k].shape) for k in fl]
    ct_ys = list(gys[nc:])
    yshapes = meta["ys"]

    def rbody(it, cars):
        i = (n - 1) - it
        ctc, acc = cars[:len(fl)], cars[len(fl):]
        ci = [s[i] for s in stacked]
        ws = list(ci)
        for k in fl:
            ws[k] = T(_g().op("Identity", [ci[k].name]), ci[k].shape, ci[k].dtype)
        start = len(_g().nodes)
        new, ys = body(i, ws)
        seeds = [(new[k], c) for k, c in zip(fl, ctc)]
        for (shape, dt), y, cy in zip(yshapes, ys, ct_ys):
            if cy is not None and isinstance(y, T) and y.dtype.kind == "f":
                seeds.append((y, cy[i]))
        gs = _backward_seeds(start, seeds, [ws[k].name for k in fl] + closure)
        new_ctc = [g if g is not None else zeros_like_t(ws[k].shape) for g, k in zip(gs[:len(fl)], fl)]
        new_acc = [a if g is None else a + g for a, g in zip(acc, gs[len(fl):])]
        return new_ctc + new_acc, []

    init = ct_final + [zeros_like_t(G.info[name][0]) for name in closure]
    if not init:
        return [None] * len(ins), {}
    final, _ = _t._loop(n, init, rbody)
    gins = [None] * len(ins)
    for j, k in enumerate(fl):
        gins[2 + k] = final[j]
    extra = dict(zip(closure, final[len(fl):]))
    return gins, extra


def _subgraph_outputs(attrs):
    outs = set()
    for v in attrs.values():
        if isinstance(v, _onnx.SubGraph):
            for _, ins, os_, a in v.nodes:
                outs.update(os_)
                outs |= _subgraph_outputs(a)
            outs.update(i[0] for i in v.inputs)
    return outs


# ---------------------------------------------------------------- jax.grad and friends


def _argnums(argnums):
    return (argnums,) if isinstance(argnums, int) else tuple(argnums)


def _prepare_leaves(args, nums):
    """Turn each leaf of the differentiated arguments into a traced value with a fresh name (the gradient is taken w.r.t. that name)."""
    ref = _g().ref
    new, wrt, tds = list(args), [], []
    for i in nums:
        leaves, td = tree_flatten(args[i])
        ws = []
        for x in leaves:
            dt = x.dtype if isinstance(x, T) else np.asarray(x).dtype
            if np.dtype(dt).kind != "f":
                raise TypeError(f"grad can only differentiate floating-point arguments (got {np.dtype(dt)})")
            if not isinstance(x, T):
                if ref is None:
                    raise ValueError("grad: no traced value to differentiate")
                x = _t._batch_const(_t._c(np.asarray(x, np.float32)), ref)
            ws.append(T(_g().op("Identity", [x.name]), x.shape, x.dtype))
        new[i] = td.unflatten(ws)
        wrt.append(ws)
        tds.append(td)
    return new, wrt, tds


def _zeros(w):
    return _t._c(np.zeros(w.shape, np.float32))


def _eager(fn, nums):
    """Called outside jit: record with the arguments as ONNX inputs and compute (the recording is reused per function).

    As in JAX's grad, non-differentiated arguments that are Python numbers (int / float / bool) are passed as concrete values
    (so they can drive recursion depth or a Python `if`). The function is re-recorded for each such value.
    """
    jitted = {}

    def call(*args, **kw):
        if kw:
            return _t.jit(lambda *a: fn(*a, **kw))(*args)
        static = tuple(i for i, a in enumerate(args)
                       if i not in nums and isinstance(a, (bool, int, float)))
        if static not in jitted:
            jitted[static] = _t.jit(fn, static_argnums=static)
        return jitted[static](*args)
    return call


def value_and_grad(fun, argnums=0, has_aux=False, holomorphic=False, allow_int=False, reduce_axes=()):
    """Make a function returning (value of fun, gradient of fun). fun must return a floating-point scalar."""
    nums = _argnums(argnums)

    def traced(*args, **kw):
        new, wrt, tds = _prepare_leaves(args, nums)
        start = len(_g().nodes)
        out = fun(*new, **kw)
        y, aux = out if has_aux else (out, None)
        if _shape_of(y) != ():
            raise TypeError(f"the function passed to grad must return a scalar (got shape {_shape_of(y)})")
        flat = [w.name for ws in wrt for w in ws]
        if isinstance(y, T) and y.dtype.kind != "f":
            raise TypeError("the function passed to grad must return a floating-point value")
        gs = iter(_backward(start, y, flat))
        grads = []
        for ws, td in zip(wrt, tds):
            grads.append(td.unflatten([gi if (gi := next(gs)) is not None else _zeros(w) for w in ws]))
        g = grads[0] if isinstance(argnums, int) else tuple(grads)
        return ((y, aux), g) if has_aux else (y, g)

    eager = _eager(traced, nums)

    def wrapped(*args, **kw):
        if _t._G is None:
            return eager(*args, **kw)
        return traced(*args, **kw)
    wrapped.__name__ = getattr(fun, "__name__", "value_and_grad")
    return wrapped


def grad(fun, argnums=0, has_aux=False, holomorphic=False, allow_int=False, reduce_axes=()):
    """Make a function returning the gradient of fun (reverse-mode automatic differentiation)."""
    vg = value_and_grad(fun, argnums, has_aux)

    def wrapped(*args, **kw):
        if has_aux:
            (_, aux), g = vg(*args, **kw)
            return g, aux
        return vg(*args, **kw)[1]
    wrapped.__name__ = getattr(fun, "__name__", "grad")
    return wrapped


def jacrev(fun, argnums=0, has_aux=False, holomorphic=False, allow_int=False):
    """Jacobian matrix (one reverse pass per output element; suited to small outputs)."""
    nums = _argnums(argnums)

    def traced(*args):
        new, wrt, tds = _prepare_leaves(args, nums)
        start = len(_g().nodes)
        out = fun(*new)
        y, aux = out if has_aux else (out, None)
        ys, ytd = tree_flatten(y)
        flat = [w.name for ws in wrt for w in ws]
        end = len(_g().nodes)
        jac_leaves = []
        for yl in ys:
            per_out = []   # for each output element, the gradient for each input leaf
            yshape = _shape_of(yl)
            n = int(np.prod(yshape))
            rows = []
            for k in range(n):
                seed = np.zeros(n, np.float32)
                seed[k] = 1
                if isinstance(yl, T):
                    s = _t._batch_const(seed.reshape(yshape), yl)
                    gs = _backward(start, yl, flat, s, end)
                else:
                    gs = [None] * len(flat)
                rows.append(gs)
            for j, name in enumerate(flat):
                w = [w for ws in wrt for w in ws][j]
                parts = [r[j] if r[j] is not None else _zeros(w) for r in rows]
                stacked = _t.stack(parts) if parts else _zeros(w)
                per_out.append(_t.reshape(stacked, tuple(yshape) + w.shape))
            it = iter(per_out)
            grads = [td.unflatten([next(it) for _ in ws]) for ws, td in zip(wrt, tds)]
            jac_leaves.append(grads[0] if isinstance(argnums, int) else tuple(grads))
        jac = ytd.unflatten(jac_leaves)
        return (jac, aux) if has_aux else jac

    eager = _eager(traced, nums)

    def wrapped(*args):
        return eager(*args) if _t._G is None else traced(*args)
    return wrapped


jacobian = jacrev
jacfwd = jacrev  # same values (computed with reverse mode)


def hessian(fun, argnums=0, has_aux=False, holomorphic=False):
    return jacrev(jacrev(fun, argnums), argnums)
