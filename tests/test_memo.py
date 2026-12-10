"""Run real memo-lang on top of jaxort and compare with hand-computed values."""
import importlib
import sys
import textwrap

import numpy as np
import pytest

pytest.importorskip("memo", reason="memo-lang is not installed")

# A small Rational Speech Acts model (literal listener L0, speaker S1, listener L1).
MODEL = '''
from enum import IntEnum
import jax
import jax.numpy as np
from memo import memo

class O(IntEnum):
    A = 0; B = 1; C = 2

class U(IntEnum):
    X = 0; Y = 1; Z = 2

MEANING = [[1, 1, 0], [0, 1, 1], [0, 0, 1]]

@jax.jit
def meaning(u, o):
    return np.array(MEANING)[u, o]

@memo
def L0[_u: U, _o: O]():
    listener: knows(_u)
    listener: chooses(o in O, wpp=meaning(_u, o))
    return Pr[listener.o == _o]

@memo
def S1[_o: O, _u: U](alpha):
    speaker: knows(_o)
    speaker: chooses(u in U, wpp=exp(alpha * log(L0[u, _o]())))
    return Pr[speaker.u == _u]

@memo
def L1[_u: U, _o: O](alpha):
    listener: knows(_u)
    listener: thinks[
        speaker: chooses(o in O, wpp=1),
        speaker: chooses(u in U, wpp=S1[o, u](alpha))
    ]
    listener: observes [speaker.u] is _u
    listener: chooses(o in O, wpp=Pr[speaker.o == o])
    return Pr[listener.o == _o]
'''


# The same three distributions computed directly in NumPy.
def reference(alpha):
    meaning_matrix = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=float)
    L0 = meaning_matrix / meaning_matrix.sum(axis=1, keepdims=True)  # [u, o]
    with np.errstate(divide="ignore"):
        unnormalized = np.exp(alpha * np.log(L0.T))  # [o, u]
    S1 = unnormalized / unnormalized.sum(axis=1, keepdims=True)
    L1 = S1.T / S1.T.sum(axis=1, keepdims=True)  # [u, o]
    return L0, S1, L1


@pytest.fixture
def models(installed, tmp_path):
    # memo reads the model source, so write it to a file and import it
    path = tmp_path / "rsa_model.py"
    path.write_text(textwrap.dedent(MODEL))
    sys.path.insert(0, str(tmp_path))
    try:
        yield importlib.import_module("rsa_model")
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("rsa_model", None)


# After install(), `import jax` returns jaxort.
def test_memo_uses_jaxort(models, installed):
    import jax

    assert jax is installed


@pytest.mark.parametrize("alpha", [1.0, 2.5])
def test_rsa(models, alpha):
    L0, S1, L1 = reference(alpha)
    np.testing.assert_allclose(models.L0(), L0, atol=1e-6)
    np.testing.assert_allclose(models.S1(alpha), S1, atol=1e-6)
    np.testing.assert_allclose(models.L1(alpha), L1, atol=1e-6)


# vmap over the rationality parameter of a compiled model.
def test_vmap_over_memo_model(models, installed):
    alphas = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    got = installed.vmap(models.L1)(alphas)
    np.testing.assert_allclose(got, np.stack([reference(alpha_value)[2] for alpha_value in alphas]), atol=1e-6)
