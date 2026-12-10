"""Stand-in for `jax.lax` (commonly used functions only).

Control flow (`scan` / `fori_loop` / `while_loop` / `map`) is recorded as an ONNX Loop. When called outside `jit`,
the whole loop is turned into one model (jitted internally), as in JAX. `cond` / `switch` with a traced predicate
compute both branches and select with `where` (same as a vmapped JAX cond). With a concrete predicate, only that branch is called.
"""
import numpy as np

from . import _trace as core
from ._trace import Traced
from ._tree import tree_flatten, tree_leaves, tree_map

__all__ = ["cond", "fori_loop", "map", "scan", "select", "stop_gradient", "switch", "while_loop"]


def _ref(*trees):
    """Batch-axis reference for recording a loop. None means the loop may be computed right away as a Python loop."""
    if core._graph is None:
        return None
    for tree in trees:
        for leaf in tree_leaves(tree):
            if isinstance(leaf, Traced):
                return leaf
    return core._graph.batch_ref


def _auto_jit(func, *args):
    """Compute a loop called outside jit as a single ONNX model."""
    return core.jit(func)(*args)


# A loop whose state has no array leaves has nothing to feed to a model.
def _has_leaves(*trees):
    return any(len(tree_leaves(tree)) for tree in trees)


# ---------------------------------------------------------------- scan


def scan(f, init, xs=None, length=None, reverse=False, unroll=1, _split_transpose=False):
    """Repeat `carry, y = f(carry, x)` along the leading axis of xs; return (final carry, stacked ys)."""
    # Determine the number of iterations and check that all xs agree.
    xs_leaves, xs_treedef = tree_flatten(xs)
    if length is None:
        if not xs_leaves:
            raise ValueError("scan: specify length when xs is not given")
        length = int(core.shape(xs_leaves[0])[0])
    length = int(length)
    for step_input in xs_leaves:
        if int(core.shape(step_input)[0]) != length:
            raise ValueError("scan: leading axis lengths of xs differ")

    # Outside a trace: compile the whole loop. Without any array inputs, or without a batch
    # reference, simply run it in Python.
    if core._graph is None:
        if _has_leaves(init, xs):
            return _auto_jit(lambda carry_in, xs_in: scan(f, carry_in, xs_in, length, reverse), init, xs)
        return _scan_python(f, init, xs, length, reverse)
    batch_ref = _ref(init, xs)
    if batch_ref is None:
        return _scan_python(f, init, xs, length, reverse)

    # Inside a trace: record f once as the body of an ONNX Loop.
    init_leaves, carry_treedef = tree_flatten(init)
    carries = [
        core._to_traced(core._as_constant(leaf) if not isinstance(leaf, Traced) else leaf, batch_ref) for leaf in init_leaves
    ]
    ys_treedefs = []

    # Pick this iteration's slice of xs, call f, and flatten what it returns.
    def body(iteration, carries_in):
        index = (length - 1 - iteration) if reverse else iteration
        step_input = xs_treedef.unflatten([_index(sequence, index) for sequence in xs_leaves])
        carry, step_output = f(carry_treedef.unflatten(carries_in), step_input)
        new_carries, new_treedef = tree_flatten(carry)
        if new_treedef != carry_treedef:
            raise TypeError(f"scan: carry structure changed: {carry_treedef} -> {new_treedef}")
        y_leaves, y_treedef = tree_flatten(step_output)
        ys_treedefs.append(y_treedef)
        return new_carries, y_leaves

    # With reverse=True the outputs come out last-first, so flip them back into xs order.
    final, step_outputs = core._loop(length, carries, body)
    if reverse:
        step_outputs = [stacked_y[::-1] for stacked_y in step_outputs]
    return carry_treedef.unflatten(final), ys_treedefs[0].unflatten(step_outputs)


def _index(sequence, index):
    """sequence[index] (index is a traced int32 scalar)."""
    if isinstance(sequence, Traced):
        return sequence[index]
    return core._as_constant(sequence)[index]


# Plain Python version of scan, used when no loop needs to be recorded.
def _scan_python(f, init, xs, length, reverse):
    carry, step_outputs = init, []
    order = range(length - 1, -1, -1) if reverse else range(length)
    for iteration in order:
        step_input = tree_map(lambda sequence, index=iteration: sequence[index], xs) if xs is not None else None
        carry, step_output = f(carry, step_input)
        step_outputs.append(step_output)
    if reverse:
        step_outputs = step_outputs[::-1]
    if not step_outputs:
        return carry, None
    leaves = [tree_flatten(step_output)[0] for step_output in step_outputs]
    treedef = tree_flatten(step_outputs[0])[1]
    stacked = [core.stack([step_leaves[position] for step_leaves in leaves]) for position in range(len(leaves[0]))]
    return carry, treedef.unflatten(stacked)


def map(f, xs):
    """Apply f to each element along the leading axis of xs (implemented with `scan`)."""
    return scan(lambda carry, element: (carry, f(element)), None, xs)[1]


# ---------------------------------------------------------------- fori_loop / while_loop


def fori_loop(lower, upper, body_fun, init_val, unroll=None):
    """Repeat `val = body_fun(i, val)` for i = lower, ..., upper-1."""
    # Concrete bounds give a fixed trip count, which keeps the loop differentiable.
    concrete = not isinstance(lower, Traced) and not isinstance(upper, Traced)
    if concrete:
        start, stop = int(lower), int(upper)
        num_iters = builtins_max(stop - start, 0)
        if core._graph is None:
            if _has_leaves(init_val):
                return _auto_jit(lambda initial: fori_loop(start, stop, body_fun, initial), init_val)
            value = init_val
            for index in range(start, stop):
                value = body_fun(np.int32(index), value)
            return value
        batch_ref = _ref(init_val)
        if batch_ref is None:
            value = init_val
            for index in range(start, stop):
                value = body_fun(core._as_constant(np.int32(index)), value)
            return value
        if num_iters == 0:
            return init_val
        leaves, treedef = tree_flatten(init_val)
        carries = [core._to_traced(leaf, batch_ref) for leaf in leaves]

        # The loop counter starts at 0, so add the lower bound.
        def body(iteration, carries_in):
            new_leaves, new_treedef = tree_flatten(body_fun(iteration + start, treedef.unflatten(carries_in)))
            if new_treedef != treedef:
                raise TypeError(f"fori_loop: value structure changed: {treedef} -> {new_treedef}")
            return new_leaves, []

        final, _ = core._loop(num_iters, carries, body)
        return treedef.unflatten(final)
    # traced trip count: implement with while_loop
    lower = core.array(lower, dtype=np.int32)
    upper = core.array(upper, dtype=np.int32)

    def cond_fun(state):
        return state[0] < state[1]

    def while_body(state):
        index, bound, value = state
        return (index + 1, bound, body_fun(index, value))

    return while_loop(cond_fun, while_body, (lower, upper, init_val))[2]


# The builtin max, saved because this module defines its own `max` further down.
builtins_max = max


def while_loop(cond_fun, body_fun, init_val):
    """Repeat `val = body_fun(val)` while `cond_fun(val)` is true."""
    if core._graph is None:
        if _has_leaves(init_val):
            return _auto_jit(lambda initial: while_loop(cond_fun, body_fun, initial), init_val)
        value = init_val
        while bool(cond_fun(value)):
            value = body_fun(value)
        return value
    batch_ref = _ref(init_val)
    if batch_ref is None:
        value = init_val
        while bool(cond_fun(value)):
            value = body_fun(value)
        return value
    leaves, treedef = tree_flatten(init_val)
    carries = [core._to_traced(leaf, batch_ref) for leaf in leaves]

    # The loop condition must be a boolean traced value.
    def cond(carries_in):
        result = cond_fun(treedef.unflatten(carries_in))
        return core._to_traced(core.array(result, dtype=bool) if not isinstance(result, Traced) else result, batch_ref)

    def body(iteration, carries_in):
        new_leaves, new_treedef = tree_flatten(body_fun(treedef.unflatten(carries_in)))
        if new_treedef != treedef:
            raise TypeError(f"while_loop: value structure changed: {treedef} -> {new_treedef}")
        return new_leaves, []

    final, _ = core._loop(None, carries, body, while_cond=cond)
    return treedef.unflatten(final)


# ---------------------------------------------------------------- cond / switch / select


# Leafwise `where` over two results with the same structure.
def _select_trees(pred, on_true, on_false):
    true_leaves, true_treedef = tree_flatten(on_true)
    false_leaves, false_treedef = tree_flatten(on_false)
    if true_treedef != false_treedef:
        raise TypeError(f"cond: the two branches return different structures: {true_treedef} and {false_treedef}")
    return true_treedef.unflatten([core.where(pred, true_leaf, false_leaf) for true_leaf, false_leaf in zip(true_leaves, false_leaves)])


def cond(pred, true_fun, false_fun, *operands, operand=None):
    """true_fun(*operands) if pred is true, else false_fun(*operands)."""
    if operand is not None:
        operands = (operand,)
    if not isinstance(pred, Traced):
        return true_fun(*operands) if bool(np.asarray(pred)) else false_fun(*operands)
    # A numeric predicate counts as true when it is non-zero.
    predicate = pred if pred.dtype == core.BOOL else pred != 0
    return _select_trees(predicate, true_fun(*operands), false_fun(*operands))


def switch(index, branches, *operands, operand=None):
    """branches[index](*operands) (index is clamped to 0 .. len(branches)-1)."""
    if operand is not None:
        operands = (operand,)
    num_branches = len(branches)
    if not isinstance(index, Traced):
        return branches[int(np.clip(int(np.asarray(index)), 0, num_branches - 1))](*operands)
    # Start from the last branch and wrap one select per earlier branch around it.
    # Every branch is evaluated.
    clamped = core.clip(core.array(index, dtype=np.int32), 0, num_branches - 1)
    result = branches[num_branches - 1](*operands)
    for branch in range(num_branches - 2, -1, -1):
        result = _select_trees(clamped == branch, branches[branch](*operands), result)
    return result


def select(pred, on_true, on_false):
    return core.where(pred, on_true, on_false)


def stop_gradient(x):
    """Identity on values; treated as a constant by differentiation."""
    return tree_map(core._stop_gradient, x)


# ---------------------------------------------------------------- elementwise ops and others

# jax.lax names that are thin aliases of operators and jnp functions.
add = lambda x, y: x + y
sub = lambda x, y: x - y
mul = lambda x, y: x * y
# div and rem are not `/` and `%`: on integers they truncate toward zero.
div = lambda x, y: core._lax_division(x, y, remainder=False)
rem = lambda x, y: core._lax_division(x, y, remainder=True)
neg = core.negative
exp, log, log1p, expm1, sqrt, tanh = core.exp, core.log, core.log1p, core.expm1, core.sqrt, core.tanh
sin, cos, abs, sign, floor, ceil, round = core.sin, core.cos, core.abs, core.sign, core.floor, core.ceil, core.round
max, min, pow, square, erf = core.maximum, core.minimum, core.power, core.square, core._erf
logistic = core._sigmoid
eq = lambda x, y: x == y
ne = lambda x, y: x != y
lt = lambda x, y: x < y
le = lambda x, y: x <= y
gt = lambda x, y: x > y
ge = lambda x, y: x >= y
bitwise_and = lambda x, y: x & y
bitwise_or = lambda x, y: x | y
bitwise_xor = lambda x, y: x ^ y
bitwise_not = lambda x: ~x
shift_left = lambda x, y: x << y
shift_right_logical = lambda x, y: x >> y
reshape = lambda x, new_sizes, dimensions=None: core.reshape(x, new_sizes)
transpose = lambda x, permutation: core.permute_dims(x, permutation)
expand_dims = core.expand_dims
squeeze = lambda x, dimensions: core.squeeze(x, tuple(dimensions))
concatenate = lambda operands, dimension: core.concatenate(operands, dimension)
dot = core.dot
cumsum = lambda x, axis=0, reverse=False: _cumsum(x, axis, reverse)


# The reversed cumulative sum is total - cumsum + x.
def _cumsum(value, axis, reverse):
    if not reverse:
        return core.cumsum(value, axis)
    return core.sum(value, axis=axis, keepdims=True) - core.cumsum(value, axis) + value


def rsqrt(x):
    return 1.0 / core.sqrt(x)


# Repeated multiplication; `y` must be a concrete non-negative integer.
def integer_pow(x, y):
    result = None
    for _ in range(int(y)):
        result = x if result is None else result * x
    return core.ones_like(x) if result is None else result


def clamp(min, x, max):
    return core.clip(x, min, max)


def convert_element_type(x, new_dtype):
    return core.array(x, dtype=new_dtype)


# Constant constructors (computed with NumPy, so they cannot take traced values).
def full(shape, fill_value, dtype=None):
    return core._as_constant(np.full(shape, fill_value, dtype=dtype or np.asarray(fill_value).dtype))


def full_like(x, fill_value, dtype=None, shape=None):
    shape = core.shape(x) if shape is None else shape
    return full(shape, fill_value, dtype or (x.dtype if isinstance(x, Traced) else np.asarray(x).dtype))


def iota(dtype, size):
    return core._as_constant(np.arange(size, dtype=dtype))


# Adds new leading dimensions of the given sizes.
def broadcast(x, sizes):
    return core.broadcast_to(x, tuple(sizes) + tuple(core.shape(x)))


def reduce_sum(x, axes):
    return core.sum(x, axis=tuple(axes))


def reduce_max(x, axes):
    return core.max(x, axis=tuple(axes))


def reduce_min(x, axes):
    return core.min(x, axis=tuple(axes))
