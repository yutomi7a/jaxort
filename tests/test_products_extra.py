"""matmul, dot, tensordot, inner, vecdot, kron, cross, trapezoid, corrcoef and einsum against real JAX (values and gradients)."""
import numpy as np
import pytest
from _compare import assert_tree_close

import jaxort
import jaxort.numpy as jnp

jax = pytest.importorskip("jax")

rng = np.random.default_rng(0)
A = rng.normal(size=(3, 4)).astype(np.float32)
B = rng.normal(size=(4, 5)).astype(np.float32)
C = rng.normal(size=(2, 3, 4)).astype(np.float32)
D = rng.normal(size=(2, 4, 5)).astype(np.float32)
V3 = rng.normal(size=(5, 3)).astype(np.float32)
W3 = rng.normal(size=(5, 3)).astype(np.float32)
V = rng.normal(size=6).astype(np.float32)
W = rng.normal(size=6).astype(np.float32)


def compare(function, *arguments, tol=1e-5):
    """Concrete, jit and vmap (over a batch of two) results of `function(module, *arguments)` against JAX."""
    expected = function(jax.numpy, *arguments)
    assert_tree_close(jaxort.jit(lambda *values: function(jnp, *values))(*arguments), expected, tol=tol)
    assert_tree_close(function(jnp, *arguments), expected, tol=tol)
    batch = [np.stack([argument, argument[::-1] * 2]) for argument in arguments]
    assert_tree_close(jaxort.vmap(lambda *values: function(jnp, *values))(*batch), jax.vmap(lambda *values: function(jax.numpy, *values))(*batch), tol=tol)


CASES = {
    "matmul": (lambda m, a, b: (a @ b, m.matmul(a, b), m.dot(a, b), a @ a.T, a[:1] @ b, a @ b[:, :1], a[:, :1] @ b[:1]), (A, B)),
    "tensordot": (lambda m, a, b, c, d: (m.tensordot(a, b, axes=1), m.tensordot(c, d, axes=([2], [1])), m.tensordot(c, d, axes=([0, 2], [0, 1])),
                                         m.tensordot(a, a, axes=2), m.tensordot(a, b, axes=0), m.tensordot(c, a, axes=(2, 1)),
                                         m.tensordot(a, c, axes=([0, 1], [1, 2]))), (A, B, C, D)),
    "inner": (lambda m, a, b, c, d: (m.inner(a, a), m.inner(a[0], a[1]), m.inner(c, a), m.inner(2.0, a), m.inner(a, 3.0)), (A, B, C, D)),
    "vecdot": (lambda m, a, b, c, d: (m.vecdot(a, a), m.vecdot(a, a, axis=0), m.vecdot(c, a, axis=-1), m.vecdot(a[0], a[1])), (A, B, C, D)),
    "kron": (lambda m, a, b, c, d: (m.kron(a, b), m.kron(a[0], b), m.kron(c, a), m.kron(a[0], a[1]), m.kron(a, 2.0), m.kron(c, d)), (A, B, C, D)),
    "cross": (lambda m, v, w: (m.cross(v, w), m.cross(v[0], w), m.cross(v, w[1]), m.cross(v.T, w.T, axis=0), m.cross(v.T, w, axisa=0, axisc=0)), (V3, W3)),
    "trapezoid": (lambda m, a, b: (m.trapezoid(a), m.trapezoid(a, axis=0), m.trapezoid(a, dx=0.5), m.trapezoid(a, x=a[0] ** 2 + m.arange(4.0) * 5),
                                   m.trapezoid(a, x=m.cumsum(a * a + 1, axis=0), axis=0)), (A, B)),
    "corrcoef": (lambda m, a, b: (m.corrcoef(a), m.corrcoef(a, rowvar=False), m.corrcoef(a, a[::-1] * 2 + 1), m.corrcoef(a[0], a[1])), (A, B)),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_products(name):
    function, arguments = CASES[name]
    compare(function, *arguments, tol=2e-5)


EINSUMS = [
    ("ij,jk->ik", A, B), ("ij,jk", A, B), ("ij,kj->ik", A, A), ("ij,ij->", A, A), ("ij,ij->i", A, A), ("ij->ji", A), ("ij->", A), ("ij->j", A), 
    ("i,i", V, W), ("i,j->ij", V, W), ("i,j->ji", V, W), ("bij,bjk->bik", C, D), ("bij,bjk->ik", C, D), ("bij,jk->bik", C, B), ("bij,jk", C, B),
    ("...ij,...jk->...ik", C, D), ("...ij,jk->...ik", C, B), ("ij,...jk->...ik", A, D), ("...i,...i->...", C, C), ("ba,ab", A, A.T), ("bij->bji", C),
    ("i,i,i->i", V, W, V), ("ij,jk,kl->il", A, B, B.T), ("abc,cba->", C, C.transpose(2, 1, 0)), ("ij,i->j", A, A[:, 0]), ("i,ij->", A[:, 0], A), ("ab,bc,cd->ad", A, B, B.T),
    ("...->...", C), ("a...,a...->a...", C, C), ("ij,jk->ikj", A, B), ("bij,bkj->bik", C, C),
]


@pytest.mark.parametrize("case", EINSUMS, ids=lambda case: case[0])
def test_einsum(case):
    subscripts, *operands = case
    compare(lambda m, *values: m.einsum(subscripts, *values), *operands, tol=2e-5)


def test_einsum_broadcasts_size_one_axes():
    compare(lambda m, a, b: (m.einsum("ij,ij->ij", a, b), m.einsum("ij,kj->ik", a, b), m.einsum("ij,ij->i", a, b)), A, A[:1])


def test_einsum_with_constants():
    expected = np.einsum("ij,jk->ik", A, B)
    np.testing.assert_allclose(jaxort.jit(lambda a: jnp.einsum("ij,jk->ik", a, B))(A), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(jaxort.jit(lambda b: jnp.einsum("ij,jk->ik", A, b))(B), expected, rtol=1e-5, atol=1e-6)
    assert_tree_close(jnp.einsum("ij,jk->ik", A, B), expected, tol=1e-5)


def test_integer_products():
    integers = np.arange(12, dtype=np.int32).reshape(3, 4) - 5
    for name, function in (("matmul", lambda m, x: x @ x.T), ("mixed", lambda m, x: x @ (x.T * m.float32(0.5))),
                           ("tensordot", lambda m, x: m.tensordot(x, x, axes=([1], [1]))), ("einsum", lambda m, x: m.einsum("ij,kj->ik", x, x)),
                           ("inner", lambda m, x: m.inner(x, x)), ("kron", lambda m, x: m.kron(x, x[:1])), ("cross", lambda m, x: m.cross(x[:, :3], x[::-1, 1:]))):
        got = jaxort.jit(lambda x: function(jnp, x))(integers)
        expected = function(jax.numpy, integers)
        assert got.dtype == expected.dtype, name
        np.testing.assert_array_equal(got, expected, err_msg=name)


EDGE = np.array([[0.0, -0.0, 1.0, np.inf], [np.nan, 1.0, -1.0, 2.0], [1e20, -1e20, 1e-20, 0.5]], dtype=np.float32)


def test_edge_values():
    with np.errstate(all="ignore"):
        for function in (lambda m, x: x @ x.T, lambda m, x: x.T @ x, lambda m, x: m.tensordot(x, x, axes=([1], [1])), lambda m, x: m.einsum("ij,kj->ik", x, x), lambda m, x: m.kron(x, x[:1]),
                         lambda m, x: m.trapezoid(x), lambda m, x: m.cross(x[:, :3], x[::-1, 1:]), lambda m, x: m.corrcoef(x[:, :3])):
            assert_tree_close(jaxort.jit(lambda x: function(jnp, x))(EDGE), function(jax.numpy, EDGE), tol=1e-5)


@pytest.mark.parametrize("name", ["matmul", "tensordot", "inner", "vecdot", "kron", "cross", "trapezoid", "corrcoef"])
def test_product_gradients(name):
    function, arguments = CASES[name]

    def loss(module, *values):
        leaves = jax.tree_util.tree_leaves(function(module, *values))
        return sum(module.sum(leaf * leaf * (index + 1)) for index, leaf in enumerate(leaves))
    for position in range(len(arguments)):
        got = jaxort.grad(lambda *values: loss(jnp, *values), argnums=position)(*arguments)
        expected = jax.grad(lambda *values: loss(jax.numpy, *values), argnums=position)(*arguments)
        assert_tree_close(got, expected, tol=2e-4)


@pytest.mark.parametrize("case", [EINSUMS[0], EINSUMS[12], EINSUMS[16], EINSUMS[22], EINSUMS[23]], ids=lambda case: case[0])
def test_einsum_gradients(case):
    subscripts, *operands = case
    loss = lambda module, *values: module.sum(module.einsum(subscripts, *values) ** 2)
    for position in range(len(operands)):
        got = jaxort.grad(lambda *values: loss(jnp, *values), argnums=position)(*operands)
        assert_tree_close(got, jax.grad(lambda *values: loss(jax.numpy, *values), argnums=position)(*operands), tol=2e-4)
    # second derivative
    first = operands[0]
    assert_tree_close(jaxort.hessian(lambda x: loss(jnp, x, *operands[1:]))(first), jax.hessian(lambda x: loss(jax.numpy, x, *operands[1:]))(first), tol=1e-3)


def test_matrix_product_second_derivative():
    loss = lambda module, a, b: module.sum(module.sin(a @ b) @ module.ones((5, 2)))
    for position in (0, 1):
        got = jaxort.hessian(lambda *values: loss(jnp, *values), argnums=position)(A, B)
        assert_tree_close(got, jax.hessian(lambda *values: loss(jax.numpy, *values), argnums=position)(A, B), tol=1e-4)


# Multiplying and summing would need memory for every product: 4 GB for two 1000 x 1000 matrices.
@pytest.mark.parametrize("function", [lambda a, b: a @ b, jnp.matmul, jnp.dot, lambda a, b: a @ B, lambda a, b: A @ b],
                         ids=["operator", "matmul", "dot", "constant_rhs", "constant_lhs"])
def test_matrix_product_does_not_expand(function):
    onnx = pytest.importorskip("onnx")
    ops = [node.op_type for node in onnx.load_from_string(jaxort.jit(function).export_onnx(A, B)).graph.node]
    assert ops.count("MatMul") == 1
    assert not {"Mul", "ReduceSum"} & set(ops)


def test_matrix_product_without_elements():
    for a, b in ((A[:, :0], B[:0]), (A[:0], B), (A, B[:, :0])):
        assert_tree_close(jaxort.jit(lambda x, y: x @ y)(a, b), a @ b, exact=True)


# An inner axis of size 1 must not broadcast.
@pytest.mark.parametrize("dtype", [np.float32, np.int32])
@pytest.mark.parametrize("shapes", [((2, 3), (4, 5)), ((2, 1), (3, 4)), ((2, 3), (1, 4))], ids=str)
def test_matrix_product_shape_mismatch(shapes, dtype):
    a, b = (np.ones(shape, dtype) for shape in shapes)
    for module, package in ((jax.numpy, jax), (jnp, jaxort)):
        for function in (module.matmul, module.dot):
            with pytest.raises(TypeError, match="same shape"):
                package.jit(function)(a, b)


def test_errors():
    with pytest.raises(NotImplementedError, match="repeated"):
        jaxort.jit(lambda x: jnp.einsum("ii->i", x))(A[:3, :3])
    with pytest.raises(ValueError, match="do not match"):
        jaxort.jit(lambda x: jnp.einsum("ijk->ij", x))(A)
    with pytest.raises(ValueError, match="no input"):
        jaxort.jit(lambda x: jnp.einsum("ij->ik", x))(A)
    with pytest.raises(ValueError, match="size of label"):
        jaxort.jit(lambda x, y: jnp.einsum("ij,ij->", x, y))(A, B[:3, :3])
    with pytest.raises(TypeError, match="same shape"):
        jaxort.jit(lambda x, y: jnp.tensordot(x, y, axes=([1], [0])))(A, A)
    with pytest.raises(ValueError, match="Dimension must be 3"):
        jaxort.jit(lambda x: jnp.cross(x, x))(A)
