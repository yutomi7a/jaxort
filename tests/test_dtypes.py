"""Result dtypes and values of operators under jit follow JAX's type promotion (x64 disabled)."""
import itertools

import numpy as np
import pytest

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")

LEFT = {
    "bool": np.array([True, False, True, False]),
    "int32": np.array([3, -2, 0, 5], np.int32),
    "uint32": np.array([3, 2, 0, 5], np.uint32),
    "float32": np.array([1.5, -2.0, 0.5, 3.0], np.float32),
}
# The integer and boolean operands contain zeros, to cover division by zero.
RIGHT = {
    "bool": np.array([True, True, False, False]),
    "int32": np.array([2, -1, 0, 0], np.int32),
    "uint32": np.array([2, 3, 0, 0], np.uint32),
    "float32": np.array([2.0, 3.0, -1.0, 2.0], np.float32),
}
SCALARS = [True, 0, 2, 2.0, np.int32(2), np.float32(2.0)]
BINARY = ["add", "subtract", "multiply", "divide", "power", "floor_divide", "mod", "maximum", "minimum", "equal",
          "not_equal", "less", "less_equal", "greater", "greater_equal"]
UNARY = ["negative", "abs", "square", "sign", "positive", "floor", "ceil", "round", "logical_not"]


def check(func, *args):
    """jaxort must return what JAX returns (dtype and values), or raise TypeError / ValueError where JAX does."""
    try:
        expected = np.asarray(jax.jit(lambda *values: func(jax.numpy, *values))(*args))
    except (TypeError, ValueError):
        with pytest.raises((TypeError, ValueError)):
            jaxort.jit(lambda *values: func(jnp, *values))(*args)
        return
    got = jaxort.jit(lambda *values: func(jnp, *values))(*args)
    assert got.dtype == expected.dtype
    np.testing.assert_allclose(got, expected, rtol=1e-6)


# Negative integer exponents are covered by test_integer_power.
def _skip(name, left, right):
    right = np.asarray(right)
    if name == "power":
        return right.dtype.kind != "f" and np.any(right < 0)
    # float // 0 and % 0 are left out as well
    if name in ("floor_divide", "mod") and "f" in np.asarray(left).dtype.kind + right.dtype.kind:
        return np.any(right == 0)
    return False


@pytest.mark.parametrize("name", BINARY)
def test_binary_arrays(name):
    for left, right in itertools.product(LEFT.values(), RIGHT.values()):
        if not _skip(name, left, right):
            check(lambda np_, a, b: getattr(np_, name)(a, b), left, right)


@pytest.mark.parametrize("name", BINARY)
def test_binary_scalars(name):
    for array, scalar in itertools.product(LEFT.values(), SCALARS):
        if not _skip(name, array, scalar):
            check(lambda np_, a, scalar=scalar: getattr(np_, name)(a, scalar), array)
        if not _skip(name, scalar, array):
            check(lambda np_, a, scalar=scalar: getattr(np_, name)(scalar, a), array)


@pytest.mark.parametrize("name", UNARY)
def test_unary(name):
    for array in LEFT.values():
        check(lambda np_, a: getattr(np_, name)(a), array)


def test_where_dtypes():
    condition = np.array([True, False, True, False])
    for left, right in itertools.product(LEFT.values(), [*RIGHT.values(), *SCALARS]):
        check(lambda np_, c, a, right=right: np_.where(c, a, right), condition, left)


# Values that overflow int32 / uint32 when raised, summed or multiplied.
LARGE = {
    "int32": np.array([[7, -7, 0], [1, -1, 2 ** 30]], np.int32),
    "uint32": np.array([[7, 2 ** 31, 0], [1, 3, 2 ** 32 - 1]], np.uint32),
}


@pytest.mark.parametrize("dtype", LARGE)
def test_integer_power(dtype):
    base = LARGE[dtype]
    for exponent in (0, 1, 2, 31, 40, 70):  # constant exponent
        check(lambda np_, x, exponent=exponent: x ** exponent, base)
    check(lambda np_, x: x ** -1, base)  # both raise TypeError
    # Traced and constant array exponents. Only 0 to 63: outside that range JAX's results are
    # implementation details (jax.numpy.power documents negative ones as implementation-defined).
    for exponent in (0, 2, 31, 63):
        exponents = np.full(base.shape, exponent, np.int32)
        check(lambda np_, x, e: np_.power(x, e), base, exponents)
        check(lambda np_, x, exponents=exponents: x ** exponents, base)
    check(lambda np_, e: np_.power(2, e), np.array([0, 5, 31, 32], np.int32))


@pytest.mark.parametrize("name", BINARY)
def test_binary_large_values(name):
    # Repeated so that onnxruntime's vectorized loops run, which have had bugs that short inputs do not show.
    arrays = [np.tile(array, (1, 11)) for array in LARGE.values()]
    for left, right in itertools.product(arrays, arrays):
        right = np.roll(right, 1, axis=1)
        if not _skip(name, left, right) and name != "power":
            check(lambda np_, a, b: getattr(np_, name)(a, b), left, right)


REDUCTIONS = ["sum", "prod", "max", "min", "mean", "argmax", "argmin", "cumsum", "all", "any"]


@pytest.mark.parametrize("name", REDUCTIONS)
def test_reductions(name):
    for array in [*LEFT.values(), *LARGE.values(), *(np.tile(array, (1, 11)) for array in LARGE.values())]:
        if name == "mean" and np.abs(array.astype(float)).max() > 100:
            continue  # float rounding of large values
        matrix = array.reshape(2, -1)
        check(lambda np_, x: getattr(np_, name)(x), matrix)
        if name != "cumsum":
            check(lambda np_, x: getattr(np_, name)(x, axis=0), matrix)


@pytest.mark.parametrize("name", ["dot", "matmul", "vdot", "outer", "isclose"])
def test_products_and_isclose(name):
    for array in [*LEFT.values(), *LARGE.values()]:
        matrix = array.reshape(2, -1)[:2, :2]
        check(lambda np_, x: getattr(np_, name)(x, x), matrix)


def test_bool_divided_by_scalar():
    values = np.array([True, False])
    for divisor in (0, 0.0, -1, np.nan, 2):
        check(lambda np_, x, divisor=divisor: x / divisor, values)
        check(lambda np_, x, d: np_.divide(x, d), values, np.float32(divisor))


# Constants computed outside a trace must have the same dtypes (and values) as JAX's.
CONSTANTS = {
    "bool": lambda np_: np_.array([True, False, True]),
    "int": lambda np_: np_.arange(3),
    "uint": lambda np_: np_.array([1, 2, 3], np_.uint32),
    "float": lambda np_: np_.arange(3.0),
}
CONSTANT_OPS = {
    "add": lambda a: a + 1, "add_float": lambda a: a + 1.5, "mul": lambda a: a * a, "reflected": lambda a: 2 - a * 1,
    "divide": lambda a: a / 2, "floor_divide": lambda a: a // 2, "zero_division": lambda a: (a * 1) // 0, "mod_zero": lambda a: (a * 1) % 0,
    "power": lambda a: a ** 2, "negate": lambda a: -(a * 1), "compare": lambda a: a == 1, "matmul": lambda a: a @ a,
    "sum": lambda a: a.sum(), "prod": lambda a: a.prod(), "max": lambda a: a.max(), "mean": lambda a: a.mean(), "cumsum": lambda a: a.cumsum(),
}


@pytest.mark.parametrize("name", CONSTANT_OPS)
def test_constants(name):
    for make in CONSTANTS.values():
        expected = np.asarray(CONSTANT_OPS[name](make(jax.numpy)))
        got = CONSTANT_OPS[name](make(jnp))
        assert got.dtype == expected.dtype
        np.testing.assert_allclose(got, expected, rtol=1e-6)


FLOAT_SPECIAL = np.array([7.0, -7.0, 0.0, 1.5, np.inf, -np.inf, np.nan], np.float32)


@pytest.mark.parametrize("name", ["divide", "floor_divide", "mod"])
def test_float_division_by_special_values(name):
    for divisor in (0.0, -0.0, 2.0, -2.0, np.inf, -np.inf, np.nan):
        divisors = np.full(FLOAT_SPECIAL.shape, divisor, np.float32)
        check(lambda np_, a, b: getattr(np_, name)(a, b), FLOAT_SPECIAL, divisors)


def test_mod_gradient():
    x, y = np.array([7.5, -7.5, 2.0], np.float32), np.array([2.0, 2.0, -0.75], np.float32)
    for func in (lambda np_, a, b: np_.sum(a % b), lambda np_, a, b: np_.sum(a // b * a)):
        expected = jax.grad(lambda a, b, func=func: func(jax.numpy, a, b), argnums=(0, 1))(x, y)
        got = jaxort.grad(lambda a, b, func=func: func(jnp, a, b), argnums=(0, 1))(x, y)
        for ours, theirs in zip(got, expected):
            np.testing.assert_allclose(ours, theirs)


@pytest.mark.parametrize("name", ["div", "rem"])
def test_lax_division(name):
    for dtype in ("int32", "uint32", "float32"):
        x = LARGE["uint32"] if dtype == "uint32" else LEFT[dtype]
        y = np.array([[2, 0, 3], [1, 0, 2]], dtype) if dtype == "uint32" else np.array([2, -2, 0, 3], dtype)
        func = getattr(jaxort.lax, name)
        expected = np.asarray(getattr(jax.lax, name)(x, y))
        for got in (jaxort.jit(func)(x, y), func(jnp.array(x), jnp.array(y))):
            assert got.dtype == expected.dtype
            np.testing.assert_allclose(got, expected)


def test_eval_shape_dtypes():
    spec = jaxort.ShapeDtypeStruct((2,), np.int32)
    got = jaxort.eval_shape(lambda x: {"same": x, "float": x / 2, "mask": x > 0, "constant": jnp.zeros(3)}, spec)
    expected = jax.eval_shape(lambda x: {"same": x, "float": x / 2, "mask": x > 0, "constant": jax.numpy.zeros(3)},
                              jax.ShapeDtypeStruct((2,), np.int32))
    for name, value in expected.items():
        assert (got[name].shape, got[name].dtype) == (value.shape, value.dtype), name


# Loops inside eval_shape, with carries, bounds and keyword arguments that come from the ShapeDtypeStructs, the loops
# of linalg and random, and loops under grad and vmap. eval_shape set no batch axis reference, so recording any of them
# raised "AssertionError: loop recorded outside a trace".
def _spec(module, shape, dtype=np.float32):
    return module.ShapeDtypeStruct(shape, dtype)


EVAL_SHAPE_LOOPS = {
    "fori_loop": lambda m: (lambda x: m.lax.fori_loop(0, 3, lambda i, c: c * 2, x), [_spec(m, (2,))], {}),
    "fori_loop_traced_bound": lambda m: (lambda x, n: m.lax.fori_loop(0, n, lambda i, c: c * 2, x),
                                         [_spec(m, (2,)), _spec(m, (), np.int32)], {}),
    "constant_carry": lambda m: (lambda x: m.lax.fori_loop(0, 3, lambda i, c: c + x.sum(), 0.0), [_spec(m, (2,))], {}),
    "while_loop": lambda m: (lambda x: m.lax.while_loop(lambda c: c.sum() < 10, lambda c: c * 2, x), [_spec(m, (3,))], {}),
    "scan": lambda m: (lambda x: m.lax.scan(lambda c, v: (c + v, c * v), 0.0, x), [_spec(m, (5,))], {}),
    "map": lambda m: (lambda x: m.lax.map(lambda v: v * 2, x), [_spec(m, (4, 3))], {}),
    "cholesky": lambda m: (lambda x: m.numpy.linalg.cholesky(x @ x.T + 3 * m.numpy.eye(3)), [_spec(m, (3, 3))], {}),
    "gamma": lambda m: (lambda key, a: m.random.gamma(key, a), [_spec(m, (2,), np.uint32), _spec(m, (4,))], {}),
    "grad_of_scan": lambda m: (m.grad(lambda x: m.lax.scan(lambda c, v: (c * v, None), 1.0, x)[0]), [_spec(m, (5,))], {}),
    "vmap_of_fori_loop": lambda m: (m.vmap(lambda x: m.lax.fori_loop(0, 3, lambda i, c: c * 2, x)), [_spec(m, (4, 2))], {}),
    "keyword": lambda m: (lambda x=None: m.lax.fori_loop(0, 3, lambda i, c: c * 2, x), [], {"x": _spec(m, (2,))}),
}


@pytest.mark.parametrize("name", EVAL_SHAPE_LOOPS)
def test_eval_shape_of_loops(name):
    def described(module):
        function, args, kwargs = EVAL_SHAPE_LOOPS[name](module)
        return [(leaf.shape, leaf.dtype) for leaf in module.tree_util.tree_leaves(module.eval_shape(function, *args, **kwargs))]
    assert described(jaxort) == described(jax)


# INT_MIN // -1 overflows; JAX wraps it to INT_MIN (and INT_MIN % -1 to 0). onnxruntime's integer Div traps with
# SIGFPE there for the elements it does not divide with SIMD (1 to 3 elements, or the 17th), which killed the
# process, and onnxruntime-web raised "divide result unrepresentable". Run in a child process, so that the trap
# fails this test instead of ending the test run.
INT_MIN_SCRIPT = """
import json, sys
import numpy as np
import jaxort, jaxort.numpy as jnp
functions = {"floor_divide": jnp.floor_divide, "mod": jnp.mod, "divmod": lambda a, b: jnp.divmod(a, b)[0],
             "operators": lambda a, b: a // b + a % b, "lax.div": jaxort.lax.div, "lax.rem": jaxort.lax.rem, "fmod": jnp.fmod}
results = {}
for size in (1, 3, 17):
    dividends = np.resize(np.array([-2**31, -2**31, 7, -7, 0, 2**31 - 1], np.int32), size)
    divisors = np.full(size, -1, np.int32)
    for name, function in functions.items():
        results[f"{name} {size}"] = np.asarray(jaxort.jit(function)(dividends, divisors)).tolist()
        results[f"{name} {size} constant divisor"] = np.asarray(jaxort.jit(lambda a: function(a, np.int32(-1)))(dividends)).tolist()
        results[f"{name} {size} constant dividend"] = np.asarray(jaxort.jit(lambda b: function(np.int32(-2**31), b))(divisors)).tolist()
json.dump(results, sys.stdout)
"""


def test_integer_division_overflow():
    import json
    import subprocess
    import sys
    completed = subprocess.run([sys.executable, "-c", INT_MIN_SCRIPT], capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, (completed.returncode, completed.stderr[-2000:])
    got = json.loads(completed.stdout)
    functions = {"floor_divide": jax.numpy.floor_divide, "mod": jax.numpy.mod, "divmod": lambda a, b: jax.numpy.divmod(a, b)[0],
                 "operators": lambda a, b: jax.numpy.asarray(a) // b + jax.numpy.asarray(a) % b, "lax.div": jax.lax.div,
                 "lax.rem": jax.lax.rem, "fmod": jax.numpy.fmod}
    for size in (1, 3, 17):
        dividends = np.resize(np.array([-2**31, -2**31, 7, -7, 0, 2**31 - 1], np.int32), size)
        divisors = np.full(size, -1, np.int32)
        for name, function in functions.items():
            assert got[f"{name} {size}"] == np.asarray(function(dividends, divisors)).tolist(), (name, size)
            assert got[f"{name} {size} constant divisor"] == np.asarray(function(dividends, np.int32(-1))).tolist(), (name, size)
            assert got[f"{name} {size} constant dividend"] == np.asarray(function(np.int32(-2**31), divisors)).tolist(), (name, size)


# With x64 disabled JAX converts int64 / uint64 inputs to int32 / uint32 (wrapping around) before computing. The
# constants of the jnp functions, of ConstArray's operators and of the NumPy fallbacks were computed in int64 and
# narrowed only afterwards: floor_divide(2**40 + 5, 3) was 1431655767 instead of 5 // 3 = 1, the max of
# [2**40 + 5, 2**31 - 1] was 5, and 2**31 < -1 was False. Traced values were already converted first.
WIDE = np.array([-2**63, 2**40 + 5, -7, 2**31, 9, 2**32 + 3, -2**31 - 1], np.int64)
WIDE_DIVISORS = np.array([0, 3, 2, -1, 2**33 + 1, 5, 7], np.int64)
WIDE_FUNCTIONS = {
    "floor_divide": lambda np_, a, b: np_.floor_divide(a, b), "mod": lambda np_, a, b: np_.mod(a, b),
    "fmod": lambda np_, a, b: np_.fmod(a, b), "divmod": lambda np_, a, b: np_.divmod(a, b)[0],
    "right_shift": lambda np_, a, b: np_.right_shift(a, np_.abs(b)), "less": lambda np_, a, b: np_.less(a, b),
    "maximum": lambda np_, a, b: np_.maximum(a, b), "max": lambda np_, a, b: np_.max(a), "argmin": lambda np_, a, b: np_.argmin(a),
    "sign": lambda np_, a, b: np_.sign(a), "sqrt": lambda np_, a, b: np_.sqrt(a), "true_divide": lambda np_, a, b: np_.true_divide(a, b),
    "keyword": lambda np_, a, b: np_.clip(a, min=b),
    "sort (NumPy fallback)": lambda np_, a, b: np_.sort(a), "gcd (NumPy fallback)": lambda np_, a, b: np_.gcd(a, b),
}


@pytest.mark.parametrize("name", WIDE_FUNCTIONS)
def test_wide_integer_constants(name):
    function = WIDE_FUNCTIONS[name]
    for dividends, divisors in ((WIDE, WIDE_DIVISORS), (WIDE.astype(np.uint64), WIDE_DIVISORS.astype(np.uint64))):
        with np.errstate(all="ignore"):
            try:
                expected = np.asarray(function(jax.numpy, dividends, divisors))
            except TypeError:  # JAX rejects some of these for uint32 (np.sign of an unsigned value, for instance)
                continue
            got = np.asarray(function(jnp, dividends, divisors))
        assert got.dtype == expected.dtype, (got.dtype, expected.dtype)
        np.testing.assert_array_equal(got, expected)
        if "fallback" not in name:  # a traced dividend gave JAX's results already
            np.testing.assert_array_equal(jaxort.jit(lambda a, b: function(jnp, a, b))(dividends, divisors), expected)


# ConstArray's arithmetic operators with an int64 NumPy operand, on either side. Its comparisons stay exact, as
# NumPy's: np.testing compares a ConstArray with ==, so a uint32 above 2**31 has to equal the same number in int64.
def test_wide_integer_operators():
    left = jnp.asarray(np.array([7, -7, 1, 2**31 - 1, 5, 9, 3], np.int32))
    jax_left = jax.numpy.asarray(np.asarray(left))
    operators = [lambda a, b: a // b, lambda a, b: b // a, lambda a, b: a % b, lambda a, b: a + b, lambda a, b: a & b,
                 lambda a, b: a >> (b & 31), lambda a, b: divmod(a, b)[1], lambda a, b: a ** (b & 3)]
    for operator in operators:
        with np.errstate(all="ignore"):
            np.testing.assert_array_equal(np.asarray(operator(left, WIDE)), np.asarray(operator(jax_left, WIDE)))
    unsigned = jnp.asarray(np.array([2579123966, 1], np.uint32))
    np.testing.assert_array_equal(np.asarray(unsigned == np.array([2579123966, 1])), [True, True])
    np.testing.assert_array_equal(unsigned, [2579123966, 1])
