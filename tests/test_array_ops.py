"""Function forms of operators and common array operations, compared against real JAX under jit, vmap and grad."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")

# Shared inputs: mixed signs, negative divisors (to check rounding) and non-finite values.
FLOATS = np.array([[0.5, -1.5, 2.0], [3.0, 0.25, -2.0]], dtype=np.float32)
OTHER = np.array([[1.5, 2.0, -0.5], [3.0, -4.0, 0.75]], dtype=np.float32)
INTS = np.array([-7, -6, -1, 0, 5, 7], dtype=np.int32)
DIVISORS = np.array([2, -3, 4, -5, -2, 7], dtype=np.int32)
SPECIAL = np.array([np.nan, np.inf, -np.inf, 0.0], dtype=np.float32)

# Functions taking two operands, tested by name.
BINARY_FLOAT = ["add", "subtract", "multiply", "divide", "true_divide", "floor_divide", "mod", "remainder", "equal",
                "not_equal", "less", "less_equal", "greater", "greater_equal", "logical_and", "logical_or", "logical_xor"]
BINARY_INT = BINARY_FLOAT + ["bitwise_and", "bitwise_or", "bitwise_xor"]

# name -> (function of (jnp module, value), input)
CASES = {
    "pow": (lambda np_, x: np_.pow(np_.absolute(x), 1.5) + np_.float_power(2.0, x), FLOATS),
    "unary": (lambda np_, x: (np_.positive(x), np_.absolute(x)), FLOATS),
    "invert": (lambda np_, x: (np_.invert(x), np_.bitwise_not(x > 0)), INTS),
    "classify": (lambda np_, x: (np_.isnan(x), np_.isinf(x), np_.isfinite(x)), SPECIAL),
    "prod": (lambda np_, x: (np_.prod(x), np_.prod(x, axis=0), np_.prod(x, axis=1, keepdims=True)), FLOATS),
    "full": (lambda np_, x: (np_.full((2, 3), x[0]), np_.full(3, x[0, 0]), np_.full_like(x, 7)), FLOATS),
    "linspace": (lambda np_, x: (np_.linspace(x[0, 0], 4.0, 5), np_.linspace(x[0], x[1], 4, axis=1),
                                 np_.linspace(0.0, x[1, 0], 4, endpoint=False), np_.linspace(x[0, 0], 1.0, 1),
                                 np_.linspace(x[0, 0], 4.0, 5, retstep=True)), FLOATS),
    "ravel": (lambda np_, x: np_.ravel(x), FLOATS),
    "flip": (lambda np_, x: (np_.flip(x), np_.flip(x, 1)), FLOATS),
    "roll": (lambda np_, x: (np_.roll(x, 2), np_.roll(x, -1, axis=1), np_.roll(x, (1, 2), axis=(0, 1))), FLOATS),
    "repeat": (lambda np_, x: (np_.repeat(x, 2), np_.repeat(x, np.array([1, 0, 2]), axis=1),
                               np_.repeat(x, 2, total_repeat_length=15)), FLOATS),
    "tile": (lambda np_, x: (np_.tile(x, 2), np_.tile(x, (2, 1, 3))), FLOATS),
    "split": (lambda np_, x: (np_.split(x, 3, axis=1), np_.split(x, [1], axis=0)), FLOATS),
    "take": (lambda np_, x: (np_.take(x, np.array([0, 5, -1])), np_.take(x, np.array([[2, 0]]), axis=1),
                             np_.take(x, 1, axis=0)), FLOATS),
    "take_out_of_bounds": (lambda np_, x: tuple(np_.take(x, np.array([-4, 1, 3]), axis=1, mode=mode)
                                                for mode in (None, "clip", "wrap")), FLOATS),
    "pad": (lambda np_, x: (np_.pad(x, 1), np_.pad(x, ((1, 0), (0, 2)), constant_values=3), np_.pad(x, 1, mode="edge"),
                            np_.pad(x, 1, mode="reflect"), np_.pad(x, 1, mode="symmetric"), np_.pad(x, 2, mode="wrap")), FLOATS),
    "diag": (lambda np_, x: (np_.diag(x), np_.diag(x, 1), np_.diag(x[0]), np_.diag(x[0], -2)), FLOATS),
    "triangle": (lambda np_, x: (np_.tril(x), np_.triu(x, 1), np_.triu(x > 0)), FLOATS),
    # x.at[key].set(values) with a static key and a traced array and values (NumPy arrays have no .at, hence asarray)
    "at_set": (lambda np_, x: (np_.asarray(x).at[1].set(x[0]), np_.asarray(x).at[:, 1].set(-1.0), np_.asarray(x).at[0, 2].set(x[1, 0] * 2),
                               np_.asarray(x).at[np.array([1, 1, 0])].set(x[0]), np_.asarray(x).at[..., ::2].set(x[:, :1]),
                               np_.asarray(x).at[1:, 5:].set(7.0), np_.asarray(x).at[np.array([True, False])].set(x[1] + 1)), FLOATS),
    "diff": (lambda np_, x: (np_.diff(x), np_.diff(x, n=2), np_.diff(x, axis=0), np_.diff(x, prepend=0, append=x[:, :1])), FLOATS),
}


def check(name_or_func, value):
    """Compare concrete, jit and vmap results with JAX."""
    func = name_or_func
    values = np.stack([value, value[::-1]])
    # The reference is concrete JAX. The two-element batch for vmap differs per element.
    expected = func(jax.numpy, value)
    assert_tree_close(func(jnp, value), expected)
    assert_tree_close(jaxort.jit(lambda x: func(jnp, x))(value), expected)
    assert_tree_close(jaxort.vmap(lambda x: func(jnp, x))(values), jax.vmap(lambda x: func(jax.numpy, x))(values))


# Array against array, and Python scalar against array (weak typing).
@pytest.mark.parametrize("name", BINARY_FLOAT)
def test_binary_float(name):
    check(lambda np_, x: getattr(np_, name)(x, OTHER), FLOATS)
    check(lambda np_, x: getattr(np_, name)(2.0, x), FLOATS)


@pytest.mark.parametrize("name", BINARY_INT)
def test_binary_int(name):
    check(lambda np_, x: getattr(np_, name)(x, DIVISORS), INTS)


# Integer // must round toward negative infinity, not truncate like ONNX Div.
def test_floor_divide_operator_rounds_down():
    got = jaxort.jit(lambda x: (x // DIVISORS, x // -2, 7 // (x * 2 + 1)))(INTS)
    assert_tree_close(got, (INTS // DIVISORS, INTS // -2, 7 // (INTS * 2 + 1)), exact=True)


# where() with boolean branches, which needs a workaround in onnxruntime.
def test_bool_where():
    check(lambda np_, x: np_.where(x > 0, x > 1, x < -1), FLOATS)


def test_shifts():
    keys = np.array([1, 2, 1024], dtype=np.uint32)
    check(lambda np_, x: (np_.left_shift(x, np.uint32(3)), np_.right_shift(x, np.uint32(1))), keys)


# int32 shifts: `>>` copies the sign bit, and an amount outside [0, 32) gives 0 (or the sign bit), including negative amounts.
SHIFTED = np.array([np.iinfo(np.int32).min, -8, -1, 0, 1, 5, np.iinfo(np.int32).max], dtype=np.int32)
AMOUNTS = np.array([0, 1, 5, 31, 32, 33, 100, -1, -32], dtype=np.int32)
SHIFT_PAIRS = [array.ravel() for array in np.meshgrid(SHIFTED, AMOUNTS)]
# name -> function of (module with .numpy-like shifts and .lax, x, y); module is jaxort or jax
SHIFT_FUNCTIONS = {
    "left_shift": lambda module, x, y: module.numpy.left_shift(x, y),
    "right_shift": lambda module, x, y: module.numpy.right_shift(x, y),
    "operators": lambda module, x, y: (x << y, x >> y),
    "shift_left": lambda module, x, y: module.lax.shift_left(x, y),
    "shift_right_logical": lambda module, x, y: module.lax.shift_right_logical(x, y),
    "shift_right_arithmetic": lambda module, x, y: module.lax.shift_right_arithmetic(x, y),
}


@pytest.mark.parametrize("name", sorted(SHIFT_FUNCTIONS))
def test_int32_shifts(name):
    function = SHIFT_FUNCTIONS[name]
    values, amounts = SHIFT_PAIRS
    expected = function(jax, values, amounts)
    assert_tree_close(function(jaxort, values, amounts), expected, exact=True)  # concrete operands: NumPy
    assert_tree_close(jaxort.jit(lambda x, y: function(jaxort, x, y))(values, amounts), expected, exact=True)  # both traced
    assert_tree_close(jaxort.jit(lambda x: function(jaxort, x, amounts))(values), expected, exact=True)  # traced value
    assert_tree_close(jaxort.jit(lambda y: function(jaxort, values, y))(amounts), expected, exact=True)  # traced amount
    assert_tree_close(jaxort.jit(lambda y: function(jaxort, np.int32(-5), y))(amounts), function(jax, np.int32(-5), amounts), exact=True)
    # the same inputs as a batch of scalars
    assert_tree_close(jaxort.vmap(lambda x, y: function(jaxort, x, y))(values, amounts),
                      jax.vmap(lambda x, y: function(jax, x, y))(values, amounts), exact=True)


# uint32 shifts by an amount of 32 or more give 0 (the shared shift code now handles this explicitly).
def test_uint32_shifts_out_of_range():
    values = np.array([0, 1, 5, 2**31, 2**32 - 1], dtype=np.uint32)
    amounts = np.array([0, 1, 31, 32, 40], dtype=np.uint32)
    grid_values, grid_amounts = [array.ravel() for array in np.meshgrid(values, amounts)]
    for name in ("left_shift", "right_shift"):
        expected = getattr(jax.numpy, name)(grid_values, grid_amounts)
        assert_tree_close(jaxort.jit(lambda x, y: getattr(jnp, name)(x, y))(grid_values, grid_amounts), expected, exact=True)


@pytest.mark.parametrize("name", sorted(CASES))
def test_array_op(name):
    check(*CASES[name])


# take and roll with indices that are themselves arguments, so they differ per batch element.
def test_traced_indices_and_shift():
    func = lambda np_, x, index: (np_.take(x, index, axis=1), np_.take(x, index), np_.take(FLOATS, index, axis=1),
                                  np_.roll(x, index[0], axis=1), np_.roll(x, index[1]))
    indices = np.array([[2, 0], [-1, 9]], dtype=np.int32)
    values = np.stack([FLOATS, OTHER])
    for value, index in zip(values, indices):
        assert_tree_close(jaxort.jit(lambda x, i: func(jnp, x, i))(value, index), func(jax.numpy, value, index))
    assert_tree_close(jaxort.vmap(lambda x, i: func(jnp, x, i))(values, indices),
                      jax.vmap(lambda x, i: func(jax.numpy, x, i))(values, indices))


# x.at[index].set(values) with traced indices: negative ones count from the end, and an index out of range drops the update.
AT_ROW_INDICES = np.array([[1, -1], [0, 5], [-3, 2], [-4, 0]], dtype=np.int32)
AT_FUNCTIONS = {
    "row": lambda module, x, i, j: (module.asarray(x).at[i[0]].set(x[1] * 3), module.asarray(x).at[i[0]].set(-1.0)),
    "element": lambda module, x, i, j: module.asarray(x).at[i[0], i[1]].set(x[0, 0] * 5),
    "element_static_column": lambda module, x, i, j: module.asarray(x).at[i[0], 1].set(9.0),
    "several_rows": lambda module, x, i, j: module.asarray(x).at[i].set(x[0] + 1),
    "several_rows_distinct_values": lambda module, x, i, j: module.asarray(x).at[i[:1]].set(x[1:]),
    "constant_array": lambda module, x, i, j: module.zeros(4).at[i[0]].set(x[0, 0]),
    "integer_array": lambda module, x, i, j: module.arange(4).at[i[1]].set(j),
}


@pytest.mark.parametrize("name", sorted(AT_FUNCTIONS))
def test_at_set_traced_index(name):
    function = AT_FUNCTIONS[name]
    index = np.int32(2)
    for row_indices in AT_ROW_INDICES:
        arguments = (FLOATS, row_indices, index)
        expected = function(jax.numpy, *arguments)
        assert_tree_close(jaxort.jit(lambda x, i, j: function(jnp, x, i, j))(*arguments), expected, exact=True)
    stacked = (np.stack([FLOATS, OTHER] * 2), AT_ROW_INDICES, np.array([3, 1, 0, 2], dtype=np.int32))
    assert_tree_close(jaxort.vmap(lambda x, i, j: function(jnp, x, i, j))(*stacked),
                      jax.vmap(lambda x, i, j: function(jax.numpy, x, i, j))(*stacked), exact=True)


# With repeated indices the last update wins (JAX leaves the order open, but this is what it does on CPU).
def test_at_set_repeated_index_takes_the_last_update():
    updates = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    got = jaxort.jit(lambda x, i, u: jnp.asarray(x).at[i].set(u))(FLOATS, np.array([1, 0, 1], dtype=np.int32), updates)
    np.testing.assert_array_equal(got, np.array([[2.0] * 3, [3.0] * 3], dtype=np.float32))


# The gradient reaches both the array (zero where it was overwritten) and the values (summed over a repeated index).
def test_at_set_grad():
    def loss(module, x, values, i):
        updated = module.asarray(x).at[i].set(values)
        return module.sum(updated * updated * module.arange(1, 7, dtype=np.float32).reshape(2, 3))
    values = np.array([0.5, -2.0, 3.0], dtype=np.float32)
    for index in (0, -1, 1, 5):
        expected = jax.grad(lambda x, v: loss(jax.numpy, x, v, np.int32(index)), argnums=(0, 1))(FLOATS, values)
        got = jaxort.grad(lambda x, v, i: loss(jnp, x, v, i), argnums=(0, 1))(FLOATS, values, np.int32(index))
        assert_tree_close(got, expected, tol=1e-5)


# An index out of bounds reads the nearest element along its own axis, as in JAX. The indices of the leading axes are
# combined into one flat position, so without clamping each one, x[0, 5] on shape (2, 3, 4) read x[1, 2] and x[-3]
# read x[1] (JAX: x[0, 2] and x[0]). Constant indices next to a traced one are clamped too.
OUT_OF_BOUNDS = {
    "second_axis": (lambda module, x, i: x[0, i], [5, -4, 3, -1, 2**31 - 1, -2**31]),
    "first_axis": (lambda module, x, i: x[i], [2, -3, 7, -1]),
    "both_axes": (lambda module, x, i: x[i, i], [4, -5]),
    "constant_out_of_bounds": (lambda module, x, i: x[5, i], [0, 9]),
    "constant_negative": (lambda module, x, i: x[i, -7], [1, -9]),
    "index_array": (lambda module, x, i: x[module.stack([i, i + 1])], [-3, 1, 2]),
    "constant_table": (lambda module, x, i: module.asarray(TABLE)[1, i], [3, -4, 1]),
}
TABLE = np.arange(6, dtype=np.float32).reshape(2, 3)
BLOCK = np.arange(24, dtype=np.float32).reshape(2, 3, 4)


@pytest.mark.parametrize("name", sorted(OUT_OF_BOUNDS))
def test_traced_index_out_of_bounds_is_clamped(name):
    function, indices = OUT_OF_BOUNDS[name]
    # asarray: vmap passes the unmapped x on as a NumPy array, which cannot be indexed with a traced index (nor in JAX)
    ours = lambda x, i: function(jnp, jnp.asarray(x), i)
    theirs = lambda x, i: function(jax.numpy, jax.numpy.asarray(x), i)
    for index in indices:
        index = np.int32(index)
        assert_tree_close(jaxort.jit(ours)(BLOCK, index), jax.jit(theirs)(BLOCK, index), exact=True)
    stacked = np.array(indices, dtype=np.int32)
    assert_tree_close(jaxort.vmap(ours, in_axes=(None, 0))(BLOCK, stacked),
                      jax.vmap(theirs, in_axes=(None, 0))(BLOCK, stacked), exact=True)


# uint32 indices at and above 2^31, which are negative as int32: clamped, filled or dropped like any index out of range.
UINT32_INDICES = np.array([0, 1, 2**31 - 1, 2**31, 2**32 - 1, 2], dtype=np.uint32)
UINT32_INDEXING = {
    "flat": lambda module, x, i: x.ravel()[i],
    "two_axes": lambda module, x, i: x[i, i[::-1]],
    "take": lambda module, x, i: module.take(x, i, axis=2),
    "take_clip": lambda module, x, i: module.take(x, i, axis=2, mode="clip"),
    "take_wrap": lambda module, x, i: module.take(x, i, axis=2, mode="wrap"),
    "take_along_axis": lambda module, x, i: module.take_along_axis(x, i.reshape(1, 1, 6), axis=2),
    "at_set": lambda module, x, i: x.ravel().at[i].set(-1.0),
}


@pytest.mark.parametrize("name", sorted(UINT32_INDEXING))
def test_uint32_indices(name):
    function = UINT32_INDEXING[name]
    assert_tree_close(jaxort.jit(lambda x, i: function(jnp, x, i))(BLOCK, UINT32_INDICES),
                      jax.jit(lambda x, i: function(jax.numpy, x, i))(BLOCK, UINT32_INDICES), exact=True)


# The gradient of a clamped read goes to the element that was read.
def test_traced_index_out_of_bounds_grad():
    for index in (5, -4):
        expected = jax.grad(lambda x: jax.numpy.sum(x[0, np.int32(index)] ** 2))(BLOCK)
        got = jaxort.grad(lambda x, i: jnp.sum(x[0, i] ** 2))(BLOCK, np.int32(index))
        assert_tree_close(got, expected, exact=True)


# x.at[index].add(values): a repeated index adds every update, negative indices count from the end, and an index out
# of range drops its update, also in a constant key. -0.0 + -0.0 stays -0.0, inf is added as it is and int32 wraps.
AT_ADD_X = np.array([[0.5, -0.0, 2.0], [3.0, 0.25, np.inf]], dtype=np.float32)
AT_ADD_VALUES = np.array([1.0, -0.0, 4.0], dtype=np.float32)
AT_ADD_INDICES = np.array([[1, 1], [0, -1], [2, -3], [5, 0], [-7, 1]], dtype=np.int32)
AT_ADD_FUNCTIONS = {
    "row": lambda module, x, v, i: x.at[i[0]].add(v),
    "element": lambda module, x, v, i: x.at[i[0], i[1]].add(v[1]),
    "element_static_column": lambda module, x, v, i: x.at[i[0], 1].add(v[2]),
    "repeated": lambda module, x, v, i: x.ravel().at[i].add(v[:2]),
    "one_value_for_several": lambda module, x, v, i: x.ravel().at[i].add(v[0]),
    "constant_array": lambda module, x, v, i: module.zeros(4).at[i].add(v[:2]),
    "constant_key": lambda module, x, v, i: x.ravel().at[np.array([0, 0, 9, -1])].add(v[0]),
    "static_slice": lambda module, x, v, i: x.at[:, 1].add(v[:2]),
    "static_mask": lambda module, x, v, i: x.at[np.array([True, False])].add(v),
    "integer_array": lambda module, x, v, i: module.arange(6, dtype=np.int32).at[i].add(np.int32(2**31 - 1)),
    "uint32_array": lambda module, x, v, i: module.arange(6, dtype=np.uint32).at[i].add(np.uint32(2**32 - 1)),
}


@pytest.mark.parametrize("name", sorted(AT_ADD_FUNCTIONS))
def test_at_add(name):
    function = AT_ADD_FUNCTIONS[name]
    ours = jaxort.jit(lambda x, v, i: function(jnp, jnp.asarray(x), v, i))
    theirs = jax.jit(lambda x, v, i: function(jax.numpy, jax.numpy.asarray(x), v, i))
    for indices in AT_ADD_INDICES:
        assert_tree_close(ours(AT_ADD_X, AT_ADD_VALUES, indices), theirs(AT_ADD_X, AT_ADD_VALUES, indices), exact=True)
    stacked = (np.stack([AT_ADD_X] * 5), np.stack([AT_ADD_VALUES] * 5), AT_ADD_INDICES)
    assert_tree_close(jaxort.vmap(lambda x, v, i: function(jnp, jnp.asarray(x), v, i))(*stacked),
                      jax.vmap(lambda x, v, i: function(jax.numpy, jax.numpy.asarray(x), v, i))(*stacked), exact=True)


# Without anything traced, NumPy adds (np.add.at): a repeated index adds every update.
def test_at_add_constant():
    got = jnp.zeros(3).at[np.array([0, 0, -1])].add(np.float32(2.0))
    np.testing.assert_array_equal(got, jax.numpy.zeros(3).at[np.array([0, 0, -1])].add(np.float32(2.0)))


# The gradient reaches the array unchanged and each value at its index (zero for a dropped one); second derivatives too.
def test_at_add_grad():
    def loss(module, x, values, i):
        updated = module.asarray(x).at[i].add(values[:2, None] * x[0])
        return module.sum(updated * updated * module.arange(1, 7, dtype=np.float32).reshape(2, 3))
    x = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    for indices in AT_ADD_INDICES:
        expected = jax.grad(lambda x, v: loss(jax.numpy, x, v, indices), argnums=(0, 1))(x, AT_ADD_VALUES)
        got = jaxort.grad(lambda x, v, i: loss(jnp, x, v, i), argnums=(0, 1))(x, AT_ADD_VALUES, indices)
        assert_tree_close(got, expected, tol=1e-6)
        expected = jax.hessian(lambda v: loss(jax.numpy, x, v, indices))(AT_ADD_VALUES)
        assert_tree_close(jaxort.hessian(lambda v: loss(jnp, x, v, indices))(AT_ADD_VALUES), expected, tol=1e-6)


def test_at_add_rejects_booleans_like_jax():
    with pytest.raises(TypeError):
        jax.numpy.zeros(3, bool).at[0].add(True)
    with pytest.raises(TypeError, match="does not accept booleans"):
        jaxort.jit(lambda i: jnp.zeros(3, bool).at[i].add(True))(np.int32(0))
    with pytest.raises(TypeError, match="does not accept booleans"):
        jnp.zeros(3, bool).at[0].add(True)


def test_at_set_errors():
    with pytest.raises(NotImplementedError, match="slices and traced indices"):
        jaxort.jit(lambda x, i: x.at[i, 1:].set(0.0))(FLOATS, np.int32(0))
    with pytest.raises(IndexError, match="too many indices"):
        jaxort.jit(lambda x, i: x.at[i, 0, 0].set(0.0))(FLOATS, np.int32(0))


# Differentiable cases: reuse those above and add operator and traced-index variants.
GRAD_CASES = {
    name: CASES[name][0]
    for name in ("pow", "prod", "full", "linspace", "ravel", "flip", "roll", "repeat", "tile", "split", "take",
                 "take_out_of_bounds", "pad", "diag", "diff", "at_set")
}
GRAD_CASES["triangle"] = lambda np_, x: (np_.tril(x), np_.triu(x, 1))
GRAD_CASES["operators"] = lambda np_, x: (np_.add(x, OTHER), np_.subtract(OTHER, x), np_.multiply(x, x), np_.divide(OTHER, x),
                                          np_.mod(x, OTHER), np_.floor_divide(x, OTHER) * x)
GRAD_CASES["take_traced"] = lambda np_, x: np_.take(x, np_.argmax(x, axis=1), axis=1)
GRAD_CASES["roll_traced"] = lambda np_, x: np_.roll(x, np_.argmax(x))


def scalar_loss(np_, func, x):
    """Weighted sum of squares over every output, so that positions matter."""
    total = 0.0
    for leaf in jax.tree_util.tree_leaves(func(np_, x)):
        weights = np.arange(1, leaf.size + 1, dtype=np.float32).reshape(leaf.shape) / 10
        total = total + np_.sum(leaf * leaf * weights)
    return total


@pytest.mark.parametrize("name", sorted(GRAD_CASES))
def test_grad(name):
    func = GRAD_CASES[name]
    expected = jax.grad(lambda x: scalar_loss(jax.numpy, func, x))(FLOATS)
    assert_tree_close(jaxort.grad(lambda x: scalar_loss(jnp, func, x))(FLOATS), expected, tol=1e-4)


# The gradient of prod must be right with zero, one and two zeros in the input.
@pytest.mark.parametrize("zeros", [0, 1, 2])
def test_prod_grad_and_hessian_with_zeros(zeros):
    value = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    value[:zeros] = 0
    assert_tree_close(jaxort.grad(jnp.prod)(value), jax.grad(jax.numpy.prod)(value))
    if zeros == 0:
        assert_tree_close(jaxort.hessian(jnp.prod)(value), jax.hessian(jax.numpy.prod)(value))


# Repeated indices: gradients must accumulate, also at second order.
def test_take_hessian():
    func = lambda np_, x: np_.sum(np_.take(x, np.array([0, 0, 2])) ** 3)
    value = FLOATS[0]
    assert_tree_close(jaxort.hessian(lambda x: func(jnp, x))(value), jax.hessian(lambda x: func(jax.numpy, x))(value))


# Arrays without elements. ONNX reads a 0 in a Reshape target as "copy this dimension", and onnxruntime's
# optimizer drops an Expand from size 1 to 0, so reshapes and broadcasts of them need care.
NOTHING = np.zeros((3, 0), np.float32)
BATCH_OF_NOTHING = np.zeros((2, 3, 0), np.float32)

# name -> (function of the jax module, arguments)
EMPTY_CASES = {
    "reshape": (lambda lib: lib.jit(lambda x: (x.reshape(0, 3), x.reshape(-1), x.reshape(3, 0, 1))), (NOTHING,)),
    "ravel_grad": (lambda lib: lib.grad(lambda x: lib.numpy.sum(x.ravel())), (NOTHING,)),
    "reshape_grad": (lambda lib: lib.grad(lambda x: lib.numpy.sum(x.reshape(0, 3))), (NOTHING,)),
    "broadcast_to_grad": (lambda lib: lib.grad(lambda x: lib.numpy.sum(lib.numpy.broadcast_to(x, (0,)))), (np.float32(1.5),)),
    "vmap": (lambda lib: lib.jit(lib.vmap(lambda x: (x * 2, x.reshape(0, 3)))), (BATCH_OF_NOTHING,)),
    "vmap_shared": (lambda lib: lib.jit(lib.vmap(lambda x, y: x.sum() + y.sum(), (0, None))), (np.ones((2, 3), np.float32), NOTHING)),
    "vmap_grad": (lambda lib: lib.grad(lambda x: lib.numpy.sum(lib.vmap(lambda row: row * 2)(x))), (BATCH_OF_NOTHING,)),
}


@pytest.mark.parametrize("name", sorted(EMPTY_CASES))
def test_empty_arrays(name):
    make, args = EMPTY_CASES[name]
    assert_tree_close(make(jaxort)(*args), make(jax)(*args))


def test_broadcast_to_empty_rejects_incompatible_shapes():
    with pytest.raises(ValueError):
        jaxort.jit(lambda x: jnp.broadcast_to(x, (0,)))(np.zeros(3, np.float32))


# A traced boolean mask selects a number of elements known only at run time. JAX raises NonConcreteBooleanIndexError
# (an IndexError); jaxort read the mask as the indices 0 and 1, so x[x > 0] of [-1, 2, -3, 4] gave [-1, 2, -1, 2].
_TRACED_MASKS = {
    "traced value, traced mask": lambda np_, x: x[x > 0],
    "constant table, traced mask": lambda np_, x: np_.asarray(np.arange(4.0, dtype=np.float32))[x > 0],
    "traced rows, traced mask": lambda np_, x: np_.stack([x, x])[np_.array([True, False]) & (x[0] > 0)],
    "traced 0-d mask": lambda np_, x: x[x[0] > 0],
    "traced mask with an integer": lambda np_, x: np_.stack([x, x])[x[:2] > 0, 1],
}


@pytest.mark.parametrize("name", _TRACED_MASKS)
def test_traced_boolean_mask_raises_like_jax(name):
    import jax
    func, x = _TRACED_MASKS[name], np.array([-1.0, 2.0, -3.0, 4.0], np.float32)
    with pytest.raises(IndexError):
        jax.jit(lambda value: func(jax.numpy, value))(x)
    with pytest.raises(IndexError, match="boolean indices must be concrete"):
        jaxort.jit(lambda value: func(jnp, value))(x)


# A constant mask has a known length, so it stays allowed on a traced value, as in JAX.
def test_constant_boolean_mask_on_traced_value():
    import jax
    x, mask = np.array([-1.0, 2.0, -3.0, 4.0], np.float32), np.array([True, False, True, True])
    np.testing.assert_array_equal(jaxort.jit(lambda value: value[mask])(x), jax.jit(lambda value: value[mask])(x))
