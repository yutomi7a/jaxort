"""Derivative of a Gamma sample with respect to its shape parameter (`jax.lax.random_gamma_grad`).

A sample x ~ Gamma(a) is a function of a through the equation P(a, x) = u, where P is the regularized lower
incomplete gamma function and u is fixed. Implicit differentiation gives dx/da = -(dP/da) / (dP/dx), and
dP/dx is the density E / x with E = x^a e^-x / Gamma(a). Both P and Q = 1 - P are E times a series or a continued
fraction, so E cancels and only logarithms and the digamma function are left:

    x < 1 or x < a:  dx/da = -(x / a) * B,   B = sum_{n >= 0} U_n (c - h_n)
                     U_n = x^n / ((a + 1) ... (a + n)),  h_n = sum_{j = 1..n} 1 / (a + j),  c = log x - digamma(a + 1)
    otherwise:       dx/da = x * (K (log x - digamma(a)) + dK/da)
                     K = the continued fraction of Q / E, differentiated along Cephes' `igamc` recurrence.

The series is rewritten with digamma(a + 1) so that the terms 1/a of digamma(a) and of the first series term cancel
exactly; without that, a = 1e-30 overflows float32. The same two regions and the iteration cap of 2000 are used by
XLA, which backs `jax.lax.random_gamma_grad`.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import _trace as core
from ._trace import Array, Traced

_MAX_ITERATIONS = 10000
_EPSILON = np.float32(1.2e-7)
# Cephes rescales the convergents of the continued fraction when they get this large (and by its inverse).
_BIG = np.float32(4.503599627370496e15)
_BIG_INVERSE = np.float32(2.220446049250313e-16)


def _digamma_positive(value: Array) -> Array:
    """digamma for value > 0 in float32: shift up to at least 6 with the recurrence, then the asymptotic series."""
    shifted = value
    reciprocal_sum = np.float32(0.0)
    for _ in range(6):
        below = shifted < np.float32(6.0)
        reciprocal_sum = reciprocal_sum + core.where(below, np.float32(1.0) / shifted, np.float32(0.0))
        shifted = core.where(below, shifted + np.float32(1.0), shifted)
    inverse = np.float32(1.0) / shifted
    inverse_squared = inverse * inverse
    series = inverse_squared * (np.float32(-1.0 / 12.0) + inverse_squared * (np.float32(1.0 / 120.0) + inverse_squared * (
        np.float32(-1.0 / 252.0) + inverse_squared * (np.float32(1.0 / 240.0) + inverse_squared * np.float32(-1.0 / 132.0)))))
    return core.log(shifted) - np.float32(0.5) * inverse + series - reciprocal_sum


def random_gamma_grad(alpha: Array, sample: Array) -> Array:
    """dx/dalpha of a Gamma(alpha) sample x, like `jax.lax.random_gamma_grad`, for flat float32 vectors inside a trace.

    NaN unless 0 < alpha < inf and 0 <= sample < inf; 0 at sample = 0.
    """
    graph = core._graph.current
    assert graph is not None and graph.batch_ref is not None
    batch_ref = graph.batch_ref
    one, zero = np.float32(1.0), np.float32(0.0)

    def carried(value: Array | np.ndarray) -> Traced:
        return core._to_traced(value, batch_ref)

    positive = (sample > zero) & (alpha > zero) & core.isfinite(alpha) & core.isfinite(sample)
    # Lanes outside the domain compute with harmless values and are replaced by NaN or 0 at the end.
    a = core.where(positive, alpha, one)
    x = core.where(positive, sample, one)
    log_x = core.log(x)
    use_series = (x < one) | (x < a)
    series_c = log_x - _digamma_positive(a + one)
    # log x - digamma(a) = log x - digamma(a + 1) + 1 / a
    continued_fraction_l = series_c + one / a

    # Series: state (U_n, h_n, B_n, last term, n).
    def series_body(_iteration: Traced, state: list[Traced]) -> tuple[list[Array], list[Array]]:
        term_factor, harmonic, total, _, index = state
        index = index + one
        term_factor = term_factor * x / (a + index)
        harmonic = harmonic + one / (a + index)
        term = term_factor * (series_c - harmonic)
        return [term_factor, harmonic, total + term, term, index], []

    def series_active(state: Sequence[Traced]) -> Array:
        _, _, total, term, index = state
        converged = core.abs(term) <= _EPSILON * (core.abs(total) + core.abs(series_c))
        return use_series & ~converged & (index < np.float32(_MAX_ITERATIONS))

    series_state, _ = core._loop(
        None, [carried(np.ones(core.shape(a), np.float32)), carried(np.zeros(core.shape(a), np.float32)), carried(series_c),
               carried(np.full(core.shape(a), np.inf, np.float32)), carried(np.zeros(core.shape(a), np.float32))],
        series_body, while_cond=series_active)
    series_result = -(x / a) * series_state[2]

    # Continued fraction (Cephes igamc), with every quantity differentiated with respect to a alongside:
    # state (y, z, k, pkm2, qkm2, pkm1, qkm1, dpkm2, dqkm2, dpkm1, dqkm1, ans, dans, change, count). The derivatives of
    # y and z with respect to a are both -1.
    start_z = x + (one - a) + one
    start_q = start_z * x
    start_ans = (x + one) / start_q
    start_dans = start_ans * x / start_q

    def fraction_body(_iteration: Traced, state: list[Traced]) -> tuple[list[Array], list[Array]]:
        y, z, count, p2, q2, p1, q1, dp2, dq2, dp1, dq1, ans, dans, _ = state
        count = count + one
        y = y + one
        z = z + np.float32(2.0)
        yc = y * count
        dyc = -count
        p = p1 * z - p2 * yc
        q = q1 * z - q2 * yc
        dp = dp1 * z - p1 - dp2 * yc - p2 * dyc
        dq = dq1 * z - q1 - dq2 * yc - q2 * dyc
        nonzero = q != zero
        safe_q = core.where(nonzero, q, one)
        ratio = p / safe_q
        # d(p / q) = (dp - ratio dq) / q; the textbook form needs q * q, which overflows float32
        dratio = (dp - ratio * dq) / safe_q
        scale = core.abs(ratio) * core.abs(continued_fraction_l) + core.abs(dratio)
        change = core.where(nonzero, (core.abs(ratio - ans) * core.abs(continued_fraction_l) + core.abs(dratio - dans))
                            / core.maximum(scale, np.float32(1e-30)), one)
        ans = core.where(nonzero, ratio, ans)
        dans = core.where(nonzero, dratio, dans)
        # Cephes rescales the convergents so they do not overflow; the ratios and their derivatives are unchanged.
        rescale = core.abs(p) > _BIG
        factor = core.where(rescale, _BIG_INVERSE, one)
        return [y, z, count, p1 * factor, q1 * factor, p * factor, q * factor, dp1 * factor, dq1 * factor, dp * factor,
                dq * factor, ans, dans, change], []

    def fraction_active(state: Sequence[Traced]) -> Array:
        return ~use_series & (state[13] > _EPSILON) & (state[2] < np.float32(_MAX_ITERATIONS))

    def full(value: np.float32 | Array) -> Traced:
        return carried(core.broadcast_to(value, core.shape(a)) if not isinstance(value, Traced) else value)

    fraction_state, _ = core._loop(
        None, [full(one - a), full(start_z), full(zero), full(one), full(x), full(x + one), full(start_q), full(zero), full(zero),
               full(zero), full(-x), full(start_ans), full(start_dans), full(one)],
        fraction_body, while_cond=fraction_active)
    fraction_result = x * (fraction_state[11] * continued_fraction_l + fraction_state[12])

    result = core.where(use_series, series_result, fraction_result)
    nan = np.float32(np.nan)
    result = core.where(sample == zero, zero, core.where(positive, result, nan))
    # sample == 0 is 0 for every alpha > 0 (also infinity) and NaN for alpha <= 0 or NaN
    return core.where((sample == zero) & ~(alpha > zero), nan, result)
