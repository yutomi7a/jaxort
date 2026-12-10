# ruff: noqa: F821, UP049  (memo DSL: names are not Python bindings)
from enum import IntEnum

import jax
import jax.numpy as np
from memo import memo


# Three utterances / objects used by the RSA model.
class O(IntEnum):
    A = 0
    B = 1
    C = 2


class U(IntEnum):
    X = 0
    Y = 1
    Z = 2


# Truth table: whether utterance u is true of object o.
@jax.jit
def meaning(u, o):
    return np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]])[u, o]


# Literal listener: chooses an object in proportion to the truth of the utterance.
@memo
def L0[_u: U, _o: O]():
    listener: knows(_u)
    listener: chooses(o in O, wpp=meaning(_u, o))
    return Pr[listener.o == _o]


# Speaker: chooses an utterance by how likely the literal listener is to get the object,
# sharpened by the rationality alpha.
@memo
def S1[_o: O, _u: U](alpha):
    speaker: knows(_o)
    speaker: chooses(u in U, wpp=exp(alpha * log(L0[u, _o]())))
    return Pr[speaker.u == _u]


# Pragmatic listener: reasons about which object would make the speaker say u.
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
