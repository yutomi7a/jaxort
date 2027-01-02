"""jnp matrix and vector products."""
from __future__ import annotations

import builtins
import enum
from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from . import _graph
from ._array import Traced, _as_constant
from ._primitives import _add_leading_axes, _cast, _first_traced, _promote, ndim, shape
from ._reductions import mean, sum
from ._shaping import array, broadcast_to, concatenate, expand_dims, moveaxis, permute_dims, reshape, squeeze
from ._types import Array, ArrayLike, ConstantLike, F32


class Precision(enum.Enum):
    """`jax.lax.Precision`: how precisely an accelerator computes a float32 product (`precision=` of jnp.dot and the
    like). jax-js computes float32 in float32 whatever is asked for, as JAX does on CPU, so it only checks the value.
    """

    DEFAULT = 0
    HIGH = 1
    HIGHEST = 2

    @classmethod
    def _missing_(cls, value: object) -> Precision | None:
        return _PRECISION_STRINGS.get(value)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}.{self.name}"

    def __str__(self) -> str:
        return self.name


# JAX's names for the precisions (also accepted by Precision(...)).
_PRECISION_STRINGS: dict[object, Precision] = {
    "highest": Precision.HIGHEST, "float32": Precision.HIGHEST, "high": Precision.HIGH, "bfloat16_3x": Precision.HIGH,
    "tensorfloat32": Precision.HIGH, "default": Precision.DEFAULT, "bfloat16": Precision.DEFAULT,
    "fastest": Precision.DEFAULT, None: Precision.DEFAULT}


def _check_precision(precision: Any) -> None:
    """Raise for a `precision=` that JAX rejects: one value for both operands, or a tuple of two of the same kind
    (JAX's products reject a list: it cannot be hashed)."""
    if precision is None or isinstance(precision, Precision) or isinstance(precision, str) and precision in _PRECISION_STRINGS:
        return
    if isinstance(precision, tuple) and len(precision) == 2 and (
            builtins.all(isinstance(value, Precision) for value in precision)
            or builtins.all(isinstance(value, str) and value in _PRECISION_STRINGS for value in precision)):
        return
    raise ValueError("Precision argument must be one of:\n- None,\n"
                     f"- a string in {list(_PRECISION_STRINGS)},\n- a lax.Precision value,\n"
                     f"- a tuple of two lax.Precision values or strings;\nbut got {precision}.\n"
                     "(jaxort has no lax.DotAlgorithm or DotAlgorithmPreset.)")


def dot(a: ArrayLike, b: ArrayLike, *, precision: Any = None, preferred_element_type: Any = None,
        out_sharding: Any = None) -> Array:
    """Vector/matrix product (1-D and 2-D only). A float32 matrix product is one MatMul, the others multiply and sum.

    `precision` is checked and has no other effect (see `Precision`); `preferred_element_type` has none either.
    """
    _check_precision(precision)
    if _first_traced(a, b) is None:
        return _as_constant(np.dot(a, b))
    dtype = _promote(a, b)
    if ndim(a) == 2 and ndim(b) == 2:
        # Checked here because multiply and sum would broadcast an inner axis of size 1.
        if shape(a)[1] != shape(b)[0]:
            raise TypeError(f"matrix product requires inner dimensions to have the same shape, got {shape(a)} and {shape(b)}")
        if dtype == F32:
            return _batched_matmul(a, b)
    return _cast(cast(Traced, _dot(a, b)), dtype)  # result in the promoted dtype of a and b


def _dot(a: ArrayLike, b: ArrayLike) -> Array:
    a, b = cast("Array", a), cast("Array", b)  # at least one is traced, and it handles the other operand
    a_ndim, b_ndim = ndim(a), ndim(b)
    if a_ndim == 0 or b_ndim == 0:  # scalar operand: dot is plain scaling
        return a * b
    if a_ndim == 1 and b_ndim == 1:
        return sum(a * b)  # 1-D . 1-D: sum_i a_i b_i
    if a_ndim == 2 and b_ndim == 1:
        return sum(a * expand_dims(b, 0), axis=1)  # 2-D . 1-D: (A b)_i = sum_j A_ij b_j, via (m, n) * (1, n)
    if a_ndim == 1 and b_ndim == 2:
        return sum(expand_dims(a, 1) * b, axis=0)  # 1-D . 2-D: (a B)_j = sum_i a_i B_ij, via (m, 1) * (m, n)
    if a_ndim == 2 and b_ndim == 2:
        # 2-D . 2-D: (A B)_ik = sum_j A_ij B_jk, via (m, n, 1) * (1, n, p)
        return sum(expand_dims(a, 2) * expand_dims(b, 0), axis=1)
    raise NotImplementedError("jnp.dot on traced values only supports 1-D and 2-D arrays")


def matmul(a: ArrayLike, b: ArrayLike, *, precision: Any = None, preferred_element_type: Any = None,
           out_sharding: Any = None) -> Array:
    _check_precision(precision)
    if _first_traced(a, b) is None:
        return _as_constant(np.matmul(cast("ConstantLike", a), cast("ConstantLike", b)))
    return dot(a, b)


def _batched_matmul(a: ArrayLike, b: ArrayLike) -> Array:
    """a @ b in float32 for operands with at least two axes (the leading axes broadcast), as one ONNX MatMul.

    _dot multiplies and sums, which holds every product a[i, j] * b[j, k] in memory; this does not.
    Differentiable through the MatMul rule in _ad.
    """
    if _first_traced(a, b) is None:
        return _as_constant(np.matmul(np.asarray(cast("ConstantLike", a), np.float32), np.asarray(cast("ConstantLike", b), np.float32)))
    a_shape, b_shape = shape(a), shape(b)
    # (..., m, n) @ (..., n, p) -> (..., m, p)
    output_shape = np.broadcast_shapes(a_shape[:-2], b_shape[:-2]) + (a_shape[-2], b_shape[-1])

    # Traced operands are padded to the output rank so that ONNX broadcasting lines up behind the batch axis.
    def as_input(operand: ArrayLike) -> str:
        if isinstance(operand, Traced):
            return _add_leading_axes(_cast(operand, F32), len(output_shape)).name
        return _graph.current.const(np.asarray(operand), F32)

    # C_ik = sum_j A_ij B_jk for every leading index
    return Traced(_graph.current.op("MatMul", [as_input(a), as_input(b)]), output_shape, F32)


# Dot product of the flattened inputs.
def vdot(a: ArrayLike, b: ArrayLike, *, precision: Any = None, preferred_element_type: Any = None) -> Array:
    # sum_i a_i b_i over the flattened inputs (real only, no conjugation)
    return dot(reshape(a, (-1,)), reshape(b, (-1,)), precision=precision)


# Column of `a` times row of `b`, by broadcasting.
def outer(a: ArrayLike, b: ArrayLike) -> Array:
    if _first_traced(a, b) is None:
        return _as_constant(np.outer(a, b))
    # (a b^T)_ij = a_i b_j, via (m, 1) * (1, n)
    return expand_dims(reshape(a, (-1,)), 1) * expand_dims(reshape(b, (-1,)), 0)


def _variables_in_rows(values: ArrayLike, rowvar: bool) -> Array:
    """float32 array of shape (variables, observations) from a scalar, a vector (one variable) or a matrix."""
    values = _cast(values, F32) if isinstance(values, Traced) else _as_constant(np.asarray(values, np.float32))
    if ndim(values) > 2:
        raise ValueError("m has more than 2 dimensions")
    if ndim(values) < 2:
        return reshape(values, (1, -1))  # one variable
    return permute_dims(values) if not rowvar and shape(values)[0] != 1 else values


def _cov_weights(weights: ArrayLike, name: str, num_observations: int) -> Array:
    if ndim(weights) > 1:
        raise ValueError(f"{name} must be 1-dimensional")
    if shape(weights)[0:1] != (num_observations,):
        raise ValueError(f"incompatible numbers of samples and {name}")
    return _cast(weights, F32) if isinstance(weights, Traced) else _as_constant(np.asarray(weights, np.float32))


def cov(m: ArrayLike, y: ArrayLike | None = None, rowvar: bool = True, bias: bool = False, ddof: int | None = None,
        fweights: ArrayLike | None = None, aweights: ArrayLike | None = None) -> Array:
    """Covariance matrix of the variables in the rows of `m` (the columns with rowvar=False), as in JAX.

    The mean is subtracted first and the products are one MatMul, so it is accurate for data with a large offset."""
    if _first_traced(m, y, fweights, aweights) is None:
        return _as_constant(np.cov(cast("ConstantLike", m), None if y is None else cast("ConstantLike", y), rowvar, bias, ddof,
                                   None if fweights is None else np.asarray(fweights), None if aweights is None else np.asarray(aweights)))
    data = _variables_in_rows(m, rowvar)
    if y is not None:
        data = concatenate([data, _variables_in_rows(y, rowvar)], axis=0)  # (variables of m + variables of y, observations)
    num_observations = shape(data)[1]
    ddof = (0 if bias else 1) if ddof is None else ddof
    weights = None
    if fweights is not None:
        weights = _cov_weights(fweights, "fweights", num_observations)
    if aweights is not None:
        analytic = _cov_weights(aweights, "aweights", num_observations)
        weights = analytic if weights is None else weights * analytic
    if weights is None:
        average, divisor = mean(data, axis=1), num_observations - ddof  # divisor = N - ddof
    else:
        weight_sum = sum(weights)
        average = sum(data * weights, axis=1) / weight_sum  # weighted mean of each variable
        if ddof == 0:
            divisor = weight_sum
        elif aweights is None:
            divisor = weight_sum - ddof
        else:  # as NumPy: sum(w) - ddof * sum(w * aweights) / sum(w)
            divisor = weight_sum - ddof * sum(weights * analytic) / weight_sum
    centered = data - expand_dims(average, 1)  # X: (variables, observations)
    weighted = centered if weights is None else centered * weights
    # C = X (w X)^T / divisor; a single variable gives a scalar (squeeze), as in JAX
    return squeeze(_batched_matmul(centered, permute_dims(weighted)) / divisor)


def _contract(a: Array, b: Array, a_axes: Sequence[int], b_axes: Sequence[int]) -> Array:
    """Sum of a * b over the paired axes; the result has the other axes of a, then those of b."""
    a_free = [dim for dim in range(ndim(a)) if dim not in a_axes]
    b_free = [dim for dim in range(ndim(b)) if dim not in b_axes]
    a_shape, b_shape = shape(a), shape(b)
    for a_dim, b_dim in zip(a_axes, b_axes):
        if a_shape[a_dim] != b_shape[b_dim]:
            raise TypeError(f"tensordot requires contracting dimensions to have the same shape, got {a_shape[a_dim]} and {b_shape[b_dim]}")
    rows = int(np.prod([a_shape[dim] for dim in a_free], dtype=np.int64))
    inner = int(np.prod([a_shape[dim] for dim in a_axes], dtype=np.int64))
    columns = int(np.prod([b_shape[dim] for dim in b_free], dtype=np.int64))
    # A: (rows, inner), B: (inner, columns), C = A B
    left = reshape(permute_dims(a, a_free + list(a_axes)), (rows, inner))
    right = reshape(permute_dims(b, list(b_axes) + b_free), (inner, columns))
    result = _batched_matmul(left, right) if _promote(a, b) == F32 else _dot(left, right)
    return reshape(_cast(cast(Traced, result), _promote(a, b)), tuple(a_shape[dim] for dim in a_free) + tuple(b_shape[dim] for dim in b_free))


def tensordot(a: ArrayLike, b: ArrayLike, axes: int | Sequence[Sequence[int] | int] = 2, *, precision: Any = None,
              preferred_element_type: Any = None, out_sharding: Any = None) -> Array:
    """Sum of products over the given axes: the last `axes` axes of a with the first of b, or explicit pairs."""
    _check_precision(precision)
    if _first_traced(a, b) is None:
        return _as_constant(np.tensordot(cast("ConstantLike", a), cast("ConstantLike", b), axes))
    a, b = array(a), array(b)
    if isinstance(axes, (int, np.integer)):
        if axes < 0 or axes > ndim(a) or axes > ndim(b):
            raise ValueError(f"axes={axes} is not valid for shapes {shape(a)} and {shape(b)}")
        a_axes = list(range(ndim(a) - axes, ndim(a)))
        b_axes = list(range(axes))
    else:
        first, second = axes
        a_axes = [int(first) % ndim(a)] if isinstance(first, (int, np.integer)) else [int(dim) % ndim(a) for dim in first]
        b_axes = [int(second) % ndim(b)] if isinstance(second, (int, np.integer)) else [int(dim) % ndim(b) for dim in second]
        if len(a_axes) != len(b_axes):
            raise ValueError("tensordot axes must have the same length for both arguments")
    return _contract(a, b, a_axes, b_axes)


def inner(a: ArrayLike, b: ArrayLike, *, precision: Any = None, preferred_element_type: Any = None) -> Array:
    """Sum of products over the last axis of both."""
    _check_precision(precision)
    if _first_traced(a, b) is None:
        return _as_constant(np.inner(cast("ConstantLike", a), cast("ConstantLike", b)))
    if ndim(a) == 0 or ndim(b) == 0:
        return cast("Array", a) * cast("Array", b)
    return tensordot(a, b, ((-1,), (-1,)))


def vecdot(x1: ArrayLike, x2: ArrayLike, /, *, axis: int = -1, precision: Any = None, preferred_element_type: Any = None) -> Array:
    """Sum of products along an axis; the other axes broadcast."""
    _check_precision(precision)
    if _first_traced(x1, x2) is None:
        return _as_constant(np.vecdot(cast("ConstantLike", x1), cast("ConstantLike", x2), axis=axis))
    return sum(cast("Array", x1) * cast("Array", x2), axis=axis)


def kron(a: ArrayLike, b: ArrayLike) -> Array:
    """Block matrix whose blocks are the elements of a times b."""
    if _first_traced(a, b) is None:
        return _as_constant(np.kron(cast("ConstantLike", a), cast("ConstantLike", b)))
    a, b = array(a), array(b)
    count = max(ndim(a), ndim(b))
    a_shape = (1,) * (count - ndim(a)) + shape(a)
    b_shape = (1,) * (count - ndim(b)) + shape(b)
    # out[i_0 j_0, i_1 j_1, ...] = a[i] b[j]: a as (a_0, 1, a_1, 1, ...), b as (1, b_0, 1, b_1, ...)
    a_wide = reshape(a, tuple(size for dim in a_shape for size in (dim, 1)))
    b_wide = reshape(b, tuple(size for dim in b_shape for size in (1, dim)))
    return reshape(a_wide * b_wide, tuple(x * y for x, y in zip(a_shape, b_shape)))


def cross(a: ArrayLike, b: ArrayLike, axisa: int = -1, axisb: int = -1, axisc: int = -1, axis: int | None = None) -> Array:
    """Cross product of 3-vectors along an axis; the other axes broadcast."""
    if _first_traced(a, b) is None:
        return _as_constant(np.cross(cast("ConstantLike", a), cast("ConstantLike", b), axisa, axisb, axisc, axis))
    if axis is not None:
        axisa = axisb = axisc = axis
    a, b = moveaxis(array(a), axisa, -1), moveaxis(array(b), axisb, -1)
    if shape(a)[-1] != 3 or shape(b)[-1] != 3:
        raise ValueError(f"Dimension must be 3 for cross products; got {shape(a)[-1]} and {shape(b)[-1]}")
    # c = (a_1 b_2 - a_2 b_1, a_2 b_0 - a_0 b_2, a_0 b_1 - a_1 b_0)
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    parts = [a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0]
    return moveaxis(concatenate([expand_dims(part, -1) for part in parts], axis=-1), -1, axisc)


def trapezoid(y: ArrayLike, x: ArrayLike | None = None, dx: ArrayLike = 1.0, axis: int = -1) -> Array:
    """Integral by the trapezoid rule along an axis."""
    if _first_traced(y, x, dx) is None:
        return _as_constant(np.trapezoid(cast("ConstantLike", y), None if x is None else cast("ConstantLike", x), dx, axis))
    values = moveaxis(array(y), axis, -1)
    if x is None:
        steps = array(dx)
        if ndim(steps) > 0:  # one step per interval along the axis
            steps = moveaxis(expand_dims(steps, tuple(range(ndim(values) - ndim(steps)))), axis, -1)
    else:
        grid = array(x)
        steps = _diff_last(grid) if ndim(grid) == 1 else _diff_last(moveaxis(grid, axis, -1))
    if ndim(steps) == 0 or shape(steps)[-1] == 1:  # constant step: dx (sum(y) - (y_0 + y_n) / 2)
        step = steps if ndim(steps) == 0 else steps[..., 0]
        return step * (sum(values, axis=-1) - 0.5 * (values[..., 0] + values[..., -1]))
    return 0.5 * sum(steps * (values[..., 1:] + values[..., :-1]), axis=-1)  # sum_i dx_i (y_i + y_{i+1}) / 2


def _diff_last(value: Array) -> Array:
    return value[..., 1:] - value[..., :-1]


def corrcoef(x: ArrayLike, y: ArrayLike | None = None, rowvar: bool = True, dtype: Any = None) -> Array:
    """Pearson correlation coefficients: the covariance divided by the standard deviations, clipped to [-1, 1]."""
    from ._elementwise import clip, sqrt
    from ._indexing import diag
    if _first_traced(x, y) is None:
        return _as_constant(np.corrcoef(cast("ConstantLike", x), None if y is None else cast("ConstantLike", y), rowvar))
    covariance = cov(x, y, rowvar)
    if ndim(covariance) == 0:
        return covariance / covariance  # 1, or nan for nan / inf / 0
    deviation = sqrt(diag(covariance))
    return clip(covariance / expand_dims(deviation, 1) / expand_dims(deviation, 0), -1, 1)


# Spell out the "..." of each operand with letters that the subscripts do not use, right-aligned so that they broadcast.
def _einsum_labels(subscripts: str, operands: Sequence[Array]) -> tuple[list[str], str]:
    subscripts = subscripts.replace(" ", "")
    inputs, arrow, output = subscripts.partition("->")
    terms = inputs.split(",")
    if len(terms) != len(operands):
        raise ValueError(f"einsum: {len(terms)} subscript terms for {len(operands)} operands")
    unused = iter(letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" if letter not in subscripts)
    ellipsis_letters: list[str] = []  # letters for the broadcast axes, counted from the last one
    labelled = []
    for term, operand in zip(terms, operands):
        if "..." in term:
            before, after = term.split("...")
            count = ndim(operand) - len(before) - len(after)
            if count < 0:
                raise ValueError(f"einsum: subscripts {term!r} have more axes than the operand has ({ndim(operand)})")
            while len(ellipsis_letters) < count:
                ellipsis_letters.insert(0, next(unused))
            term = before + "".join(ellipsis_letters[len(ellipsis_letters) - count:]) + after
        if len(term) != ndim(operand):
            raise ValueError(f"einsum: subscripts {term!r} do not match an operand with {ndim(operand)} axes")
        labelled.append(term)
    if arrow:
        output = output.replace("...", "".join(ellipsis_letters))
    else:  # implicit output: the broadcast axes, then the labels used once, alphabetically
        once = sorted(label for label in set("".join(labelled)) if "".join(labelled).count(label) == 1 and label not in ellipsis_letters)
        output = "".join(ellipsis_letters) + "".join(once)
    return labelled, output


def einsum(subscripts: str, /, *operands: ArrayLike, optimize: Any = "optimal", precision: Any = None,
           preferred_element_type: Any = None, out_sharding: Any = None) -> Array:
    """Einstein summation with explicit ("ij,jk->ik") or implicit ("ij,jk") output and "...".

    Each operand is transposed to the order of all the labels, multiplied by broadcasting, and the labels that
    are not in the output are summed. A label repeated inside one operand (a diagonal) is not supported."""
    _check_precision(precision)
    if _first_traced(*operands) is None:
        return _as_constant(np.einsum(subscripts, *[np.asarray(item) for item in operands]))
    values = [array(item) for item in operands]
    terms, output = _einsum_labels(subscripts, values)
    for term in terms:
        if len(set(term)) != len(term):
            raise NotImplementedError("jnp.einsum on traced values does not support a label repeated within one operand")
    if len(set(output)) != len(output):
        raise ValueError(f"einsum: output subscripts {output!r} repeat a label")
    sizes: dict[str, int] = {}
    for term, value in zip(terms, values):
        for label, size in zip(term, shape(value)):
            if sizes.setdefault(label, size) != size and 1 not in (sizes[label], size):
                raise ValueError(f"einsum: size of label {label!r} is {sizes[label]} and {size}")
            sizes[label] = builtins.max(sizes[label], size)  # a size-1 axis broadcasts
    if set(output) - set(sizes):
        raise ValueError(f"einsum: output subscripts {output!r} use a label that no input has")
    if len(values) == 2 and _promote(*values) == F32 and all(shape(value) == tuple(sizes[label] for label in term) for term, value in zip(terms, values)):
        return _einsum_pair(terms, values, output, sizes)
    summed = [label for label in sizes if label not in output]
    order = list(output) + summed
    result: Array | None = None
    for term, value in zip(terms, values):
        present = [label for label in order if label in term]
        value = permute_dims(value, [term.index(label) for label in present])  # in the order of `order`
        value = reshape(value, tuple(shape(value)[present.index(label)] if label in present else 1 for label in order))
        result = value if result is None else result * value  # broadcast against the other operands
    result = cast("Array", result)
    if summed:
        result = sum(result, axis=tuple(range(len(output), len(order))))
    output_shape = tuple(sizes[label] for label in output)
    return result if shape(result) == output_shape else broadcast_to(result, output_shape)


# Two float32 operands whose shared axes have equal sizes: one MatMul over (batch, rows, inner) x (batch, inner, columns)
# instead of a product that holds every combination of the axes.
def _einsum_pair(terms: list[str], values: list[Array], output: str, sizes: dict[str, int]) -> Array:
    left_term, right_term = terms
    left, right = values
    # a label only in one operand and not in the output is summed before the product
    for index, (term, value) in enumerate(((left_term, left), (right_term, right))):
        other = right_term if index == 0 else left_term
        lonely = [dim for dim, label in enumerate(term) if label not in other and label not in output]
        if lonely:
            value = sum(value, axis=tuple(lonely))
            term = "".join(label for dim, label in enumerate(term) if dim not in lonely)
        if index == 0:
            left_term, left = term, value
        else:
            right_term, right = term, value
    batch = [label for label in output if label in left_term and label in right_term]
    inner_labels = [label for label in left_term if label in right_term and label not in output]
    left_free = [label for label in left_term if label not in right_term]
    right_free = [label for label in right_term if label not in left_term]

    def size(labels: list[str]) -> int:
        return int(np.prod([sizes[label] for label in labels], dtype=np.int64))

    # A: (batch, rows, inner), B: (batch, inner, columns)
    a = reshape(permute_dims(left, [left_term.index(label) for label in batch + left_free + inner_labels]),
                tuple(sizes[label] for label in batch) + (size(left_free), size(inner_labels)))
    b = reshape(permute_dims(right, [right_term.index(label) for label in batch + inner_labels + right_free]),
                tuple(sizes[label] for label in batch) + (size(inner_labels), size(right_free)))
    product = reshape(_batched_matmul(a, b), tuple(sizes[label] for label in batch + left_free + right_free))
    produced = batch + left_free + right_free
    return permute_dims(product, [produced.index(label) for label in output]) if produced != list(output) else product
