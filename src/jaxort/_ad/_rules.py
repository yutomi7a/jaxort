"""The differentiation rule (VJP) of each ONNX op."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np

from .. import _trace as core
from .._trace import F32, I64, Array, Traced
from ._values import _current_graph, _is_float, _needs_grad, _reduce_axes, _restore_axes, _sum_to, _val

# A differentiation rule: (input names, output name, attributes, cotangent of the output) -> the cotangent
# of each input (None where it is not needed).
type Rule = Callable[[list[str], str, dict[str, Any], Traced], list[Array | None]]

# Ops whose outputs do not take part in differentiation (zero gradient, or integer / boolean outputs)
_NONDIFF = {
    "Shape", "Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Not", "And", "Or",
    "BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitwiseNot", "BitShift", "ArgMax", "ArgMin", "IsNaN", "IsInf",
    "Floor", "Ceil", "Round", "Sign",
}


# rule(inputs, output, attrs, cotangent) -> gradient for each input (None if not needed). cotangent is a Traced with the same shape as the output.


# Add / Sub / Mul / Div: the usual calculus rules, summed back to each operand's shape.
def _vjp_add(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs = _val(inputs[0]), _val(inputs[1])
    return [_sum_to(cotangent, core.shape(lhs)), _sum_to(cotangent, core.shape(rhs))]


def _vjp_sub(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs = _val(inputs[0]), _val(inputs[1])
    return [_sum_to(cotangent, core.shape(lhs)), _sum_to(-cotangent, core.shape(rhs))]


def _vjp_mul(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs = _val(inputs[0]), _val(inputs[1])
    return [_sum_to(cotangent * rhs, core.shape(lhs)), _sum_to(cotangent * lhs, core.shape(rhs))]


# JAX's rule: with t = g / y and the quotient q = x / y, x_bar = t and y_bar = -q t. The textbook -g x / y^2 squares y,
# which underflows for |y| < 1e-19 (d(0 / 1e-30)/dy was 0 * inf = nan, JAX: -0) and overflows for |y| > 1.8e19
# (d(1e30 / 1e30)/dy was -0, JAX: -1e-30).
def _vjp_div(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs, quotient = _val(inputs[0]), _val(inputs[1]), _val(output)
    scaled = cotangent / rhs
    return [_sum_to(scaled, core.shape(lhs)), _sum_to(-quotient * scaled, core.shape(rhs))]


# d/dx asinh(x) = rsqrt(x^2 + 1), computed as JAX does: with s = clip(|x| 2^-62, 1, 2^66) (a constant for the
# derivative), (1 / s) rsqrt((x / s)^2 + (1 / s)^2). s is 1 up to |x| = 2^62, so nothing changes there, and above it
# x^2 cannot overflow: rsqrt(x^2 + 1) was 0 from |x| = 1.8e19 on, where the derivative is 1 / |x|.
def _asinh_derivative(operand: Array) -> Array:
    scale = core._stop_gradient(core.clip(core.abs(operand) * np.float32(2.0 ** -62), 1.0, np.float32(2.0 ** 66)))
    inverse_scale = 1.0 / scale
    scaled = operand * inverse_scale
    return inverse_scale * core._rsqrt(scaled * scaled + inverse_scale * inverse_scale)


# fmod(a, b) = a - trunc(a / b) * b, where the truncated quotient is constant. (Integer Mod has no
# gradient and never reaches this rule.)
def _vjp_mod(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    # As in JAX, the quotient is trunc(a / b) of the rounded division, so d/db is -inf for 5 mod 0 and for inf mod 3.
    # (a - fmod(a, b)) / b was nan there, since the remainder is nan.
    lhs, rhs = _val(inputs[0]), _val(inputs[1])
    quotient = core._stop_gradient(core.trunc(lhs / rhs))
    return [_sum_to(cotangent, core.shape(lhs)), _sum_to(-cotangent * quotient, core.shape(rhs))]


# d/da a^b = b * a^(b-1); d/db a^b = a^b * log(a), with log(1) in place of log(0) as in JAX: 0 at a = 0 where 0^b is
# finite, and 0 * inf = nan for b < 0 (it used to be 0 there too). The exponent's gradient is only recorded if the
# exponent takes part in the differentiation.
def _vjp_pow(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs, result = _val(inputs[0]), _val(inputs[1]), _val(output)
    lhs_grad = _sum_to(cotangent * rhs * core.power(lhs, rhs - 1.0), core.shape(lhs))
    rhs_grad = None
    if _needs_grad(inputs[1]):
        rhs_grad = _sum_to(cotangent * (core.log(core.where(lhs == 0, 1.0, lhs)) * result), core.shape(rhs))
    return [lhs_grad, rhs_grad]


# The rule of Max and Min: the gradient goes to the operand equal to the result, and ties split it in half. As in
# JAX, an operand equal to the result receives 1 (0.5 for a tie) and any other 0, so a nan result gives 0 to both
# (comparing the operands instead gave the whole gradient of max(nan, 1) to the 1).
def _vjp_extremum(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs, result = _val(inputs[0]), _val(inputs[1]), _val(output)
    lhs_selected, rhs_selected = lhs == result, rhs == result
    lhs_weight = core.where(lhs_selected, core.where(rhs_selected, 0.5, 1.0), 0.0)
    rhs_weight = core.where(rhs_selected, core.where(lhs_selected, 0.5, 1.0), 0.0)
    return [_sum_to(cotangent * lhs_weight, core.shape(lhs)), _sum_to(cotangent * rhs_weight, core.shape(rhs))]


# Adapt "derivative(operand, result, cotangent)" to the common rule signature.
def _unary(derivative: Callable[[Array, Array, Traced], Array]) -> Rule:
    def rule(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
        return [derivative(_val(inputs[0]), _val(output), cotangent)]
    return rule


# 2 / sqrt(pi), the constant in d/dx erf(x).
_SQRT_PI = np.float32(2.0 / np.sqrt(np.pi))


# Every element of a sum receives the gradient of the sum.
def _vjp_reduce_sum(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    operand = _val(inputs[0])
    axes = _reduce_axes(inputs, operand)
    return [core.broadcast_to(_restore_axes(cotangent, axes, attrs.get("keepdims", 1)), operand.shape)]


# Only the elements equal to the extremum receive gradient; ties share it equally.
def _vjp_reduce_minmax(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    operand, result = _val(inputs[0]), _val(output)
    axes = _reduce_axes(inputs, operand)
    keepdims = attrs.get("keepdims", 1)
    mask = core._cast(cast(Traced, operand == _restore_axes(result, axes, keepdims)), F32)
    tie_count = mask.sum(axis=tuple(axes), keepdims=True)
    return [_restore_axes(cotangent, axes, keepdims) * mask / tie_count]


# d/dx logsumexp(x) = softmax(x), written as exp(x - result).
def _vjp_logsumexp(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    operand, result = _val(inputs[0]), _val(output)
    axes = _reduce_axes(inputs, operand)
    keepdims = attrs.get("keepdims", 1)
    return [_restore_axes(cotangent, axes, keepdims) * core.exp(operand - _restore_axes(result, axes, keepdims))]


# Reshape / Unsqueeze / Squeeze: restore the input shape.
# The target is [-1, *shape] rather than [0, *shape]: vmap's Reshapes change the batch size (B <-> B * n),
# and -1 recovers the operand's batch size from the element count in both cases.
def _vjp_reshape(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    operand = _val(inputs[0])
    graph = _current_graph()
    if 0 in operand.shape:  # no elements to infer from: read the batch size off the operand
        restored = core._reshape_empty(cotangent.name, graph.op("Shape", [inputs[0]], start=0, end=1), operand.shape)
    else:
        restored = graph.op("Reshape", [cotangent.name, graph.const([-1] + list(operand.shape), I64)])
    return [Traced(restored, tuple(operand.shape), cotangent.dtype)] + [None] * (len(inputs) - 1)


# The reverse of broadcasting is summing over the broadcast axes.
def _vjp_expand(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    operand = _val(inputs[0])
    return [_sum_to(cotangent, operand.shape), None]


# Apply the inverse permutation (perm without the batch axis).
def _vjp_transpose(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    perm = [dim - 1 for dim in attrs["perm"][1:]]
    return [core.permute_dims(cotangent, list(np.argsort(perm)))]


def _scatter_add(data: Traced, indices: str, updates: Traced, axis: int) -> Traced:
    """Zeros shaped like `data` with `updates` added at `indices` (the transpose of a gather). Names except `data` and `updates`."""
    graph = _current_graph()
    zeros = graph.op("Expand", [graph.const(np.float32(0)), graph.op("Shape", [data.name])])
    scattered = graph.op("ScatterElements", [zeros, indices, updates.name], axis=axis, reduction="add")
    return Traced(scattered, data.shape, F32)


# Only Gathers with constant indices along a logical axis are differentiable here.
def _vjp_gather(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    data = cast(Traced, _val(inputs[0]))  # it takes part in the differentiation, so it is traced
    graph = _current_graph()
    axis = attrs.get("axis", 0)
    if axis < 1 or inputs[1] not in graph.constants:
        raise NotImplementedError("grad: this Gather (with a traced index) is not supported")
    indices = np.asarray(graph.constants[inputs[1]]).reshape(-1)
    # Merge the index dimensions into one and scatter along the gathered axis. ScatterElements
    # needs indices shaped like the updates, so they are expanded to that shape.
    dim = axis - 1
    flat_cotangent = cast(Traced, core.reshape(cotangent, data.shape[:dim] + (indices.size,) + data.shape[dim + 1:]))
    index_shape = [1] * (data.ndim + 1)
    index_shape[axis] = indices.size
    batched_indices = graph.op("Expand", [graph.const(indices.reshape(index_shape)), graph.op("Shape", [flat_cotangent.name])])
    return [_scatter_add(data, batched_indices, flat_cotangent, axis), None]


# The indices are already shaped like the output, so they can be scattered directly.
def _vjp_gather_elements(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    return [_scatter_add(cast(Traced, _val(inputs[0])), inputs[1], cotangent, attrs.get("axis", 0)), None]


def _vjp_reduce_prod(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    """The derivative is the product of the other elements; written so that zeros do not cause 0/0."""
    operand = _val(inputs[0])
    axes = tuple(_reduce_axes(inputs, operand))
    is_zero = operand == 0
    safe = core.where(is_zero, 1.0, operand)
    nonzero_product = core.prod(safe, axis=axes, keepdims=True)
    zero_count = core._cast(cast(Traced, is_zero), F32).sum(axis=axes, keepdims=True)
    others = core.where(zero_count == 0, nonzero_product / safe, core.where((zero_count == 1) & is_zero, nonzero_product, 0.0))
    return [_restore_axes(cotangent, list(axes), attrs.get("keepdims", 1)) * others, None]


# ScatterElements(data, indices, updates, reduction=add), from x.at[i].add and from the transpose of a gather
# (_scatter_add, whose data is zeros): y = data + scatter(updates), so the data gets the cotangent as it is and each
# update the cotangent at its index.
def _vjp_scatter(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    updates = _val(inputs[2])
    graph = _current_graph()
    gathered = graph.op("GatherElements", [cotangent.name, inputs[1]], axis=attrs.get("axis", 0))
    return [cotangent, None, Traced(gathered, updates.shape, F32)]


# Inverse of _gather_traced's lookup: build a one-hot matrix of the picked rows and
# distribute each cotangent to its row. This needs index_count * row_count memory.
def _vjp_gather_nd(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    data = _val(inputs[0])
    flat_size, trailing_shape = data.shape[0], data.shape[1:]
    index_shape = cotangent.shape[:cotangent.ndim - len(trailing_shape)]
    graph = _current_graph()
    indices = Traced(graph.op("Squeeze", [inputs[1], graph.const([-1], I64)]), index_shape, np.dtype("int64"))
    onehot = core._cast(cast(Traced, core.expand_dims(indices, -1) == np.arange(flat_size, dtype=np.int64)), F32)   # index_shape + (flat_size,)
    onehot_expanded = core.reshape(onehot, tuple(index_shape) + (flat_size,) + (1,) * len(trailing_shape))
    cotangent_expanded = core.expand_dims(cotangent, len(index_shape))                                                     # index_shape + (1,) + trailing_shape
    data_grad = (onehot_expanded * cotangent_expanded).sum(axis=tuple(range(len(index_shape)))) if index_shape else (onehot_expanded * cotangent_expanded)
    return [data_grad, None]


# The gradient flows only into the branch that was selected.
def _vjp_where(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    condition, on_true, on_false = _val(inputs[0]), _val(inputs[1]), _val(inputs[2])
    return [
        None,
        _sum_to(core.where(condition, cotangent, 0.0), core.shape(on_true)),
        _sum_to(core.where(condition, 0.0, cotangent), core.shape(on_false)),
    ]


# Slice the cotangent back into one piece per input.
def _vjp_concat(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    axis = attrs["axis"] - 1
    grads, offset = [], 0
    for name in inputs:
        size = core.shape(_val(name))[axis]
        slices = (slice(None),) * axis + (slice(offset, offset + size),)
        grads.append(cotangent[slices])
        offset += size
    return grads


# The reverse of a cumulative sum is a cumulative sum from the end:
# total - cumsum(g) + g.
def _vjp_cumsum(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    axis = int(np.asarray(_current_graph().constants[inputs[1]])) - 1
    return [cotangent.sum(axis=axis, keepdims=True) - core.cumsum(cotangent, axis) + cotangent, None]


# (A @ B)' = G @ B^T for A and A^T @ G for B, summed over broadcast leading axes. Each product is only
# recorded for an operand that takes part in the differentiation (they cost as much as the forward MatMul).
def _vjp_matmul(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    lhs, rhs = _val(inputs[0]), _val(inputs[1])
    lhs_grad = rhs_grad = None
    if _needs_grad(inputs[0]):
        lhs_grad = _sum_to(core._batched_matmul(cotangent, core.swapaxes(rhs, -1, -2)), core.shape(lhs))
    if _needs_grad(inputs[1]):
        rhs_grad = _sum_to(core._batched_matmul(core.swapaxes(lhs, -1, -2), cotangent), core.shape(rhs))
    return [lhs_grad, rhs_grad]


# A cast from int / bool stops the gradient.
def _vjp_cast(inputs: list[str], output: str, attrs: dict[str, Any], cotangent: Traced) -> list[Array | None]:
    return [cotangent] if _is_float(inputs[0]) else [None]


# ONNX op type -> VJP rule. An op that takes part in differentiation and is missing here
# raises NotImplementedError.
_RULES: dict[str, Rule] = {
    "Add": _vjp_add, "Sub": _vjp_sub, "Mul": _vjp_mul, "Div": _vjp_div, "Mod": _vjp_mod, "Pow": _vjp_pow,
    "Max": _vjp_extremum, "Min": _vjp_extremum,
    "Neg": _unary(lambda operand, result, cotangent: -cotangent),
    "Identity": _unary(lambda operand, result, cotangent: cotangent),
    "Cast": _vjp_cast,
    "Exp": _unary(lambda operand, result, cotangent: cotangent * result),
    "Log": _unary(lambda operand, result, cotangent: cotangent / operand),
    "Sqrt": _unary(lambda operand, result, cotangent: cotangent * 0.5 / result),
    "Tanh": _unary(lambda operand, result, cotangent: cotangent * (1.0 - result * result)),
    "Sigmoid": _unary(lambda operand, result, cotangent: cotangent * result * (1.0 - result)),
    "Erf": _unary(lambda operand, result, cotangent: cotangent * _SQRT_PI * core.exp(-operand * operand)),
    # d|x|/dx = sign(x), taken as +1 at x = 0 (and -0), like JAX (select(x >= 0, 1, -1)).
    "Abs": _unary(lambda operand, result, cotangent: core.where(operand >= 0, cotangent, -cotangent)),
    "Sin": _unary(lambda operand, result, cotangent: cotangent * core.cos(operand)),
    "Cos": _unary(lambda operand, result, cotangent: -cotangent * core.sin(operand)),
    # Written as in JAX (rsqrt(1 - x^2), rsqrt((x - 1)(x + 1)), ...) so that the values at +-1, also of the second
    # derivative (-inf, not -inf * 0 = nan), agree with it.
    "Tan": _unary(lambda operand, result, cotangent: cotangent * (1.0 + result * result)),
    "Sinh": _unary(lambda operand, result, cotangent: cotangent * core.cosh(operand)),
    "Cosh": _unary(lambda operand, result, cotangent: cotangent * core.sinh(operand)),
    "Asin": _unary(lambda operand, result, cotangent: cotangent * core._rsqrt(1.0 - operand * operand)),
    "Acos": _unary(lambda operand, result, cotangent: -cotangent * core._rsqrt(1.0 - operand * operand)),
    "Atan": _unary(lambda operand, result, cotangent: cotangent / (1.0 + operand * operand)),
    "Asinh": _unary(lambda operand, result, cotangent: cotangent * _asinh_derivative(operand)),
    # JAX's rsqrt(x - 1) rsqrt(x + 1): nan below 1, where acosh is nan; rsqrt((x - 1)(x + 1)) was 0.577 at x = -2,
    # and its product overflowed above 1.8e19 (0 instead of 1e-20 at x = 1e20)
    "Acosh": _unary(lambda operand, result, cotangent: cotangent * (core._rsqrt(operand - 1.0) * core._rsqrt(operand + 1.0))),
    "Atanh": _unary(lambda operand, result, cotangent: (1.0 / (1.0 + operand)) * (cotangent / (1.0 - operand))),
    "ReduceSum": _vjp_reduce_sum, "ReduceMax": _vjp_reduce_minmax, "ReduceMin": _vjp_reduce_minmax,
    "ReduceLogSumExp": _vjp_logsumexp, "ReduceProd": _vjp_reduce_prod,
    "Reshape": _vjp_reshape, "Unsqueeze": _vjp_reshape, "Squeeze": _vjp_reshape,
    "Expand": _vjp_expand, "Transpose": _vjp_transpose,
    "Gather": _vjp_gather, "GatherElements": _vjp_gather_elements, "GatherND": _vjp_gather_nd, "ScatterElements": _vjp_scatter,
    "Where": _vjp_where, "Concat": _vjp_concat, "CumSum": _vjp_cumsum, "MatMul": _vjp_matmul,
}
