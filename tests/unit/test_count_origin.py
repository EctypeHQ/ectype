"""The origin of a shifted count under the fourth form (ADR-0031, count columns).

A negative binomial is ``shift + NB(r, mu)``; its origin was the column's minimum stepped onto a
coarse grid. Fitted on values brought in by rank, the minimum is the ``m``-th lowest value, so
a Poisson(5) column of 200 rows under ``strict`` got its origin at 2 (the 20th lowest value)
and never generated 0 or 1 (generated over source standard deviation 0.878, against 0.950 on
the base engine). For a non-negative column the family is now fitted at both origins, the
coarse-grid shift and 0, and origin 0 is kept unless the shifted fit is better by more than
``0.5 ln(n)`` in a likelihood censored at the rank-only range. ``research`` is unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ectype.fingerprint.disclosure import rank_only, resolve_policy
from ectype.models.marginals import NegBinomMarginal, _count_shift


def _ranked(values: np.ndarray, policy: str) -> np.ndarray:
    return rank_only(values.astype(float), resolve_policy(policy))


@pytest.mark.parametrize("policy,n", [("strict", 200), ("standard", 400)])
def test_a_count_that_starts_at_zero_keeps_origin_zero(policy, n):
    a = _ranked(np.random.default_rng([n, 4, 13, 7]).poisson(5, n), policy)
    assert _count_shift(a, resolve_policy(policy)) > 0         # the premise: m-th lowest > 0
    m = NegBinomMarginal.fit(a, policy=policy)
    assert m.shift == 0.0
    assert float(m.ppf(np.array([1e-3]))[0]) < float(a.min())   # it generates below the m-th


@pytest.mark.parametrize("policy,n", [("strict", 200), ("standard", 100), ("standard", 400)])
def test_a_truly_offset_count_keeps_its_shifted_origin(policy, n):
    """Restated by the release review's decision (2026-11-28, item 1 (b)): the origin is the multiple
    of the coarse grid's step from 0 to the coarse shift with the best censored likelihood, no
    longer the coarse shift itself (52 / 52 / 51 before, 50 / 51 / 50 now; the fabricated
    origin is 50)."""
    pol = resolve_policy(policy)
    a = _ranked(50 + np.random.default_rng([n, 2, 13]).poisson(5, n), policy)
    m = NegBinomMarginal.fit(a, policy=policy)
    coarse = _count_shift(a, pol)
    assert 0 < m.shift <= coarse
    fits = {s: NegBinomMarginal._fit_at(a, float(s), pol) for s in np.arange(1.0, coarse + 1)}
    best = max(fits, key=lambda s: (fits[s].censored_loglik(a), -s))
    assert m.shift == best
    # independent of the implementation: near the fabricated origin, and better than origin 0
    # by more than the rule's 0.5 ln n
    assert m.shift >= 45
    zero = NegBinomMarginal._fit_at(a, 0.0, pol)
    assert m.censored_loglik(a) - zero.censored_loglik(a) > 0.5 * math.log(a.size)


def test_the_censored_likelihood_counts_the_end_rows_as_tail_probabilities():
    from scipy import stats
    a = np.array([2.0, 2, 2, 3, 4, 5, 6, 6])
    m = NegBinomMarginal(shift=0.0, r=3.0, mu=4.0)
    expect = (3 * stats.nbinom.logcdf(2, 3.0, m.p) + 2 * stats.nbinom.logsf(5, 3.0, m.p)
              + float(np.sum(stats.nbinom.logpmf([3, 4, 5], 3.0, m.p))))
    assert m.censored_loglik(a) == pytest.approx(expect)
    # a shifted origin at the lowest value: the end rows' P(X <= lo) is the mass at the origin
    s = NegBinomMarginal(shift=2.0, r=3.0, mu=2.0)
    assert math.isfinite(s.censored_loglik(a))


def test_research_keeps_the_origin_as_before():
    """Under ``research`` nothing is brought in: the origin is the coarse-grid shift."""
    a = 3.0 + np.random.default_rng(1).poisson(1, 300).astype(float)
    pol = resolve_policy("research")
    m = NegBinomMarginal.fit(a, policy=pol)
    assert m.shift == _count_shift(a, pol) == 3.0
    ref = NegBinomMarginal._fit_at(a, 3.0, pol)
    assert (m.r, m.mu) == (ref.r, ref.mu)
