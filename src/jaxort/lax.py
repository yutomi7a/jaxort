"""Stand-in for `jax.lax` (commonly used functions only).

Control flow (`scan` / `fori_loop` / `while_loop` / `map`) is recorded as an ONNX Loop. When called outside `jit`,
the whole loop is turned into one model (jitted internally), as in JAX. `cond` / `switch` with a traced predicate
compute both branches and select with `where` (same as a vmapped JAX cond). With a concrete predicate, only that branch is called.
"""
from __future__ import annotations

import builtins
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np

from . import _trace as core
from ._trace import (
    Array,
    ArrayLike,
    ConstArray,
    DTypeLike,
    Precision,
    ShapeLike,
    Traced,
)
from ._tree import PyTreeDef, tree_flatten, tree_leaves, tree_map

__all__ = ["Precision", "cond", "dynamic_slice", "fori_loop", "map", "scan", "select", "stop_gradient", "switch",
           "while_loop"]


def _ref(*trees: Any) -> Traced | None:
    """Batch-axis reference for recording a loop. None means the loop may be computed right away as a Python loop."""
    if core._graph.current is None:
        return None
    for tree in trees:
        for leaf in tree_leaves(tree):
            if isinstance(leaf, Traced):
                return leaf
    return core._graph.current.batch_ref


def _auto_jit(func: Callable[..., Any], *args: Any) -> Any:
    """Compute a loop called outside jit as a single ONNX model. Python ints and floats stay Python values inside it,
    so that they stay weakly typed (as inputs of the model they would be int32 or float32 from the start)."""
    leaves, treedef = tree_flatten(args)
    weak = _weak_leaves(leaves)

    strong = [leaf for leaf, is_weak in zip(leaves, weak) if not is_weak]

    def with_weak_leaves(*strong_leaves: Any) -> Any:
        remaining = iter(strong_leaves)
        return func(*treedef.unflatten([leaf if is_weak else next(remaining) for leaf, is_weak in zip(leaves, weak)]))

    if not strong:  # jit traces only with an input: give it one that the loop ignores
        return core.jit(lambda placeholder: with_weak_leaves())(np.float32(0))
    return core.jit(with_weak_leaves)(*strong)


# A loop whose state has no array leaves has nothing to feed to a model.
def _has_leaves(*trees: Any) -> bool:
    return any(len(tree_leaves(tree)) for tree in trees)


# Python ints and floats are weakly typed in JAX (bools are not): a loop promotes such an initial carry to the dtype its
# body gives it, where JAX would (see core._loop).
def _weak_leaves(leaves: Sequence[Any]) -> list[bool]:
    return [isinstance(leaf, (int, float)) and not isinstance(leaf, (bool, np.generic)) for leaf in leaves]


# A loop body must hand its state to the next iteration with the same structure.
def _next_leaves(state: Any, treedef: PyTreeDef, what: str) -> list[Any]:
    leaves, new_treedef = tree_flatten(state)
    if new_treedef != treedef:
        raise TypeError(f"{what} structure changed: {treedef} -> {new_treedef}")
    return leaves


# ---------------------------------------------------------------- scan


def scan(f: Callable[[Any, Any], tuple[Any, Any]], init: Any, xs: Any = None, length: int | None = None, reverse: bool = False,
         unroll: int | bool = 1, _split_transpose: bool = False) -> tuple[Any, Any]:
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
    if core._graph.current is None and _has_leaves(init, xs):
        return _auto_jit(lambda carry_in, xs_in: scan(f, carry_in, xs_in, length, reverse), init, xs)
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
    def body(iteration: Traced, carries_in: list[Traced]) -> tuple[list[Any], list[Any]]:
        index = (length - 1 - iteration) if reverse else iteration
        step_input = xs_treedef.unflatten([_index(sequence, index) for sequence in xs_leaves])
        carry, step_output = f(carry_treedef.unflatten(carries_in), step_input)
        new_carries = _next_leaves(carry, carry_treedef, "scan: carry")
        y_leaves, y_treedef = tree_flatten(step_output)
        ys_treedefs.append(y_treedef)
        return new_carries, y_leaves

    # With reverse=True the outputs come out last-first, so flip them back into xs order.
    final, step_outputs = core._loop(length, carries, body, weak=_weak_leaves(init_leaves), name="scan body")
    if reverse:
        step_outputs = [stacked_y[::-1] for stacked_y in step_outputs]
    return carry_treedef.unflatten(final), ys_treedefs[0].unflatten(step_outputs)


def _index(sequence: ArrayLike, index: Traced) -> Array:
    """sequence[index] (index is a traced int32 scalar)."""
    if isinstance(sequence, Traced):
        return sequence[index]
    return core._as_constant(sequence)[index]


# Plain Python version of scan, used when no loop needs to be recorded.
def _scan_python(f: Callable[[Any, Any], tuple[Any, Any]], init: Any, xs: Any, length: int, reverse: bool) -> tuple[Any, Any]:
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


def map(f: Callable[[Any], Any], xs: Any) -> Any:
    """Apply f to each element along the leading axis of xs (implemented with `scan`)."""
    return scan(lambda carry, element: (carry, f(element)), None, xs)[1]


# ---------------------------------------------------------------- fori_loop / while_loop


def fori_loop(lower: ArrayLike, upper: ArrayLike, body_fun: Callable[[Any, Any], Any], init_val: Any, unroll: int | bool | None = None) -> Any:
    """Repeat `val = body_fun(i, val)` for i = lower, ..., upper-1."""
    # Concrete bounds give a fixed trip count, which keeps the loop differentiable.
    concrete = not isinstance(lower, Traced) and not isinstance(upper, Traced)
    if concrete:
        start, stop = int(lower), int(upper)
        num_iters = builtins.max(stop - start, 0)
        if core._graph.current is None and _has_leaves(init_val):
            return _auto_jit(lambda initial: fori_loop(start, stop, body_fun, initial), init_val)
        batch_ref = _ref(init_val)
        if batch_ref is None:
            # Inside a trace the index is a jnp constant, outside a NumPy scalar.
            as_index = np.int32 if core._graph.current is None else lambda index: core._as_constant(np.int32(index))
            value = init_val
            for index in range(start, stop):
                value = body_fun(as_index(index), value)
            return value
        leaves, treedef = tree_flatten(init_val)
        carries = [core._to_traced(leaf, batch_ref) for leaf in leaves]

        # The loop counter starts at 0, so add the lower bound.
        def body(iteration: Traced, carries_in: list[Traced]) -> tuple[list[Any], list[Any]]:
            state = body_fun(iteration + start, treedef.unflatten(carries_in))
            return _next_leaves(state, treedef, "fori_loop: value"), []

        # recorded for no iterations too: as in JAX, the body decides the dtype of a weakly typed value
        final, _ = core._loop(num_iters, carries, body, weak=_weak_leaves(leaves), name="scan body")
        return treedef.unflatten(final)
    # traced trip count: implement with while_loop
    lower = core.array(lower, dtype=np.int32)
    upper = core.array(upper, dtype=np.int32)

    def cond_fun(state: tuple[Any, Any, Any]) -> Array:
        return state[0] < state[1]

    def while_body(state: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
        index, bound, value = state
        return (index + 1, bound, body_fun(index, value))

    return while_loop(cond_fun, while_body, (lower, upper, init_val))[2]


def while_loop(cond_fun: Callable[[Any], ArrayLike], body_fun: Callable[[Any], Any], init_val: Any) -> Any:
    """Repeat `val = body_fun(val)` while `cond_fun(val)` is true."""
    if core._graph.current is None and _has_leaves(init_val):
        return _auto_jit(lambda initial: while_loop(cond_fun, body_fun, initial), init_val)
    batch_ref = _ref(init_val)
    if batch_ref is None:
        value = init_val
        while bool(cond_fun(value)):
            value = body_fun(value)
        return value
    leaves, treedef = tree_flatten(init_val)
    carries = [core._to_traced(leaf, batch_ref) for leaf in leaves]

    # The loop condition must be a boolean traced value.
    def cond(carries_in: Sequence[Traced]) -> Traced:
        result = cond_fun(treedef.unflatten(carries_in))
        return core._to_traced(core.array(result, dtype=bool) if not isinstance(result, Traced) else result, batch_ref)

    def body(iteration: Traced, carries_in: list[Traced]) -> tuple[list[Any], list[Any]]:
        return _next_leaves(body_fun(treedef.unflatten(carries_in)), treedef, "while_loop: value"), []

    final, _ = core._loop(None, carries, body, while_cond=cond, weak=_weak_leaves(leaves), name="while_loop body")
    return treedef.unflatten(final)


# ---------------------------------------------------------------- cond / switch / select


# Leafwise `where` over two results with the same structure.
def _select_trees(pred: ArrayLike, on_true: Any, on_false: Any) -> Any:
    true_leaves, true_treedef = tree_flatten(on_true)
    false_leaves, false_treedef = tree_flatten(on_false)
    if true_treedef != false_treedef:
        raise TypeError(f"cond: the two branches return different structures: {true_treedef} and {false_treedef}")
    return true_treedef.unflatten([core.where(pred, true_leaf, false_leaf) for true_leaf, false_leaf in zip(true_leaves, false_leaves)])


def cond(pred: ArrayLike, true_fun: Callable[..., Any], false_fun: Callable[..., Any], *operands: Any, operand: Any = None) -> Any:
    """true_fun(*operands) if pred is true, else false_fun(*operands)."""
    if operand is not None:
        operands = (operand,)
    if not isinstance(pred, Traced):
        return true_fun(*operands) if bool(np.asarray(pred)) else false_fun(*operands)
    # A numeric predicate counts as true when it is non-zero.
    predicate = pred if pred.dtype == core.BOOL else pred != 0
    return _select_trees(predicate, true_fun(*operands), false_fun(*operands))


def switch(index: ArrayLike, branches: Sequence[Callable[..., Any]], *operands: Any, operand: Any = None) -> Any:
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


def select(pred: ArrayLike, on_true: ArrayLike, on_false: ArrayLike) -> Array:
    return core.where(pred, on_true, on_false)


def stop_gradient(x: Any) -> Any:
    """Identity on values; treated as a constant by differentiation."""
    return tree_map(core._stop_gradient, x)


# ---------------------------------------------------------------- elementwise ops and others

# jax.lax names that are thin aliases of operators and jnp functions.
# The operator functions apply the Python operator, as the lambdas they replace did (so Python scalars
# give Python results). _operand only tells the type checker that every ArrayLike supports the operators.
def _operand(x: ArrayLike) -> Array:
    return cast("Array", x)


def add(x: ArrayLike, y: ArrayLike) -> Array:
    return _operand(x) + y


def sub(x: ArrayLike, y: ArrayLike) -> Array:
    return _operand(x) - y


def mul(x: ArrayLike, y: ArrayLike) -> Array:
    return _operand(x) * y


# div and rem are not `/` and `%`: on integers they truncate toward zero.
def div(x: ArrayLike, y: ArrayLike) -> Array:
    return core._lax_division(x, y, remainder=False)


def rem(x: ArrayLike, y: ArrayLike) -> Array:
    return core._lax_division(x, y, remainder=True)


neg = core.negative
exp, log, log1p, expm1, sqrt, tanh = core.exp, core.log, core.log1p, core.expm1, core.sqrt, core.tanh
sin, cos, abs, sign, floor, ceil, round = core.sin, core.cos, core.abs, core.sign, core.floor, core.ceil, core.round
tan, sinh, cosh, asin, acos, atan, asinh, acosh, atanh = (core.tan, core.sinh, core.cosh, core.asin, core.acos, core.atan,
                                                           core.asinh, core.acosh, core.atanh)
max, min, pow, square, erf, erfc = core.maximum, core.minimum, core.power, core.square, core._erf, core._erfc
exp2, cbrt, atan2 = core.exp2, core.cbrt, core.arctan2
logistic = core._sigmoid
def eq(x: ArrayLike, y: ArrayLike) -> Array:
    return _operand(x) == y


def ne(x: ArrayLike, y: ArrayLike) -> Array:
    return _operand(x) != y


def lt(x: ArrayLike, y: ArrayLike) -> Array:
    return _operand(x) < y


def le(x: ArrayLike, y: ArrayLike) -> Array:
    return _operand(x) <= y


def gt(x: ArrayLike, y: ArrayLike) -> Array:
    return _operand(x) > y


def ge(x: ArrayLike, y: ArrayLike) -> Array:
    return _operand(x) >= y


def bitwise_and(x: ArrayLike, y: ArrayLike) -> Array:
    return _operand(x) & y


def bitwise_or(x: ArrayLike, y: ArrayLike) -> Array:
    return _operand(x) | y


def bitwise_xor(x: ArrayLike, y: ArrayLike) -> Array:
    return _operand(x) ^ y


def shift_left(x: ArrayLike, y: ArrayLike) -> Array:
    return _operand(x) << y


def shift_right_logical(x: ArrayLike, y: ArrayLike) -> Array:
    value, amount = core._as_constant(x) if not isinstance(x, Traced) else x, core._as_constant(y) if not isinstance(y, Traced) else y
    if value.dtype.kind == "u":
        return value >> amount
    # `>>` on int32 copies the sign bit; shift the same bits as uint32 instead. A negative amount wraps to a huge one, as in XLA.
    return (value.astype(np.uint32) >> amount.astype(np.uint32)).astype(np.int32)


def shift_right_arithmetic(x: ArrayLike, y: ArrayLike) -> Array:
    value = core._as_constant(x) if not isinstance(x, Traced) else x
    return value.astype(np.int32) >> y


def bitwise_not(x: ArrayLike) -> Array:
    return ~_operand(x)


def reshape(x: ArrayLike, new_sizes: Sequence[int], dimensions: Sequence[int] | None = None) -> Array:
    return core.reshape(x, new_sizes)


def transpose(x: ArrayLike, permutation: Sequence[int]) -> Array:
    return core.permute_dims(x, permutation)


expand_dims = core.expand_dims


def squeeze(x: ArrayLike, dimensions: Sequence[int]) -> Array:
    return core.squeeze(x, tuple(dimensions))


def concatenate(operands: Sequence[ArrayLike], dimension: int) -> Array:
    return core.concatenate(operands, dimension)


def dynamic_slice(operand: ArrayLike, start_indices: ArrayLike | Sequence[ArrayLike], slice_sizes: Sequence[int], *,
                  allow_negative_indices: bool | Sequence[bool] = True) -> Array:
    """The block of `slice_sizes` that starts at `start_indices`, which may be traced. As in JAX, a negative start
    counts from the end once, and a start is then clamped so that the block fits: start = clip(start, 0, size of the
    axis - size of the block). Where `allow_negative_indices` is False, a negative known start raises and a negative
    traced one is clamped to 0."""
    value = core.array(operand)
    rank, sizes = value.ndim, [int(size) for size in slice_sizes]
    if isinstance(start_indices, Traced):  # an array of the starts, one per axis
        starts: list[ArrayLike] = [start_indices[dim] for dim in range(start_indices.shape[0])] if start_indices.ndim else [start_indices]
    elif isinstance(start_indices, (list, tuple)):
        starts = list(start_indices)
    else:  # a NumPy array of the starts
        known = np.asarray(start_indices)
        starts = list(known) if known.ndim else [known]
    if len(starts) != rank:
        raise ValueError(f"Length of slice indices must match number of operand dimensions ({len(starts)} vs {tuple(value.shape)})")
    if len(sizes) != rank:
        raise ValueError(f"Length of slice sizes must match number of operand dimensions ({len(sizes)} vs {tuple(value.shape)})")
    if any(not 0 <= size <= dim_size for size, dim_size in zip(sizes, value.shape)):
        raise TypeError("slice slice_sizes must be less than or equal to operand shape, "
                        f"got slice_sizes {tuple(sizes)} for operand shape {tuple(value.shape)}.")
    negatives = [allow_negative_indices] * rank if isinstance(allow_negative_indices, bool) else list(allow_negative_indices)
    for start in starts:
        dtype = start.dtype if isinstance(start, Traced) else np.asarray(start).dtype
        if dtype.kind not in "iu":
            raise TypeError(f"index arguments to dynamic_slice must be integers, got {dtype}")
    # Known starts first, as one slice; then a gather along each axis whose start is traced.
    blocks: list[slice] = []
    for start, size, dim_size, negative in zip(starts, sizes, value.shape, negatives):
        if isinstance(start, Traced):
            blocks.append(slice(None))
            continue
        first = int(np.asarray(start))
        if first < 0 and not negative:
            raise ValueError(f"Index {first} is out of bounds for dimension {dim_size} if allow_negative_indices=False")
        first = first + dim_size if first < 0 else first  # i < 0 -> i + d
        first = builtins.min(builtins.max(first, 0), dim_size - size)  # clip(i, 0, d - s)
        blocks.append(slice(first, first + size))
    value = value[tuple(blocks)]
    for dim, (start, size, dim_size, negative) in enumerate(zip(starts, sizes, value.shape, negatives)):
        if not isinstance(start, Traced):
            continue
        if start.dtype == np.uint32:  # min(u, d) fits in int32, where 2^31 and above would be negative
            start = core.minimum(start, np.uint32(dim_size)).astype(np.int32)
        if negative:
            start = core.where(start < 0, start + dim_size, start)  # i < 0 -> i + d
        start = core.clip(start, 0, dim_size - size)  # clip(i, 0, d - s)
        value = core.take(value, start + np.arange(size, dtype=np.int32), axis=dim, mode="clip")  # y = x[i : i + s]
    return value


dot = core.dot


def cumsum(x: ArrayLike, axis: int = 0, reverse: bool = False) -> Array:
    return _cumsum(x, axis, reverse)


# The reversed cumulative sum is total - cumsum + x.
def _cumsum(value: ArrayLike, axis: int, reverse: bool) -> Array:
    if not reverse:
        return core.cumsum(value, axis)
    return core.sum(value, axis=axis, keepdims=True) - core.cumsum(value, axis) + value


def rsqrt(x: ArrayLike) -> Array:
    return 1.0 / core.sqrt(x)


# Repeated multiplication; `y` must be a concrete non-negative integer.
def integer_pow(x: ArrayLike, y: int) -> Array:
    base, result = _operand(x), None
    for _ in range(int(y)):
        result = base if result is None else result * base
    return core.ones_like(x) if result is None else result


def clamp(min: ArrayLike, x: ArrayLike, max: ArrayLike) -> Array:
    return core.clip(x, min, max)


def convert_element_type(x: ArrayLike, new_dtype: DTypeLike) -> Array:
    return core.array(x, dtype=new_dtype)


# Constant constructors (computed with NumPy, so they cannot take traced values).
def full(shape: ShapeLike, fill_value: ArrayLike, dtype: DTypeLike | None = None) -> ConstArray:
    return core._as_constant(np.full(shape, fill_value, dtype=dtype or np.asarray(fill_value).dtype))


def full_like(x: ArrayLike, fill_value: ArrayLike, dtype: DTypeLike | None = None, shape: ShapeLike | None = None) -> ConstArray:
    shape = core.shape(x) if shape is None else shape
    return full(shape, fill_value, dtype or (x.dtype if isinstance(x, Traced) else np.asarray(x).dtype))


def iota(dtype: DTypeLike, size: int) -> ConstArray:
    return core._as_constant(np.arange(size, dtype=dtype))


# Adds new leading dimensions of the given sizes.
def broadcast(x: ArrayLike, sizes: Sequence[int]) -> Array:
    return core.broadcast_to(x, tuple(sizes) + tuple(core.shape(x)))


def reduce_sum(x: ArrayLike, axes: Sequence[int]) -> Array:
    return core.sum(x, axis=tuple(axes))


def reduce_max(x: ArrayLike, axes: Sequence[int]) -> Array:
    return core.max(x, axis=tuple(axes))


def reduce_min(x: ArrayLike, axes: Sequence[int]) -> Array:
    return core.min(x, axis=tuple(axes))
