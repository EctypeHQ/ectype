"""One censored likelihood for the count families (ADR-0031, count columns).

Under a minimum above 1 a count family is fitted on rank-only values: the ``m - 1`` most
extreme rows on each side sit at the ``m``-th value. Fitted as if they were values, the piles
at the ends made a Poisson's rate and a negative binomial's ``r`` and ``mu`` describe brought-in
values. They are now fitted by the likelihood censored at the rank-only range, the one the
origin choice, the hold-out score and the body check already read: rows at the lowest value
count as ``P(X <= lo)``, rows at the highest as ``P(X >= hi)``, the others by the mass function.

The origin of the negative binomial is chosen among the multiples of the coarse grid's step
from 0 to the coarse shift (all of them up to 64, else the two ends); origin 0 is kept unless
the best shifted fit gains more than ``0.5 ln n`` in that likelihood. Where the column's lower
bound holds as hard (at least ``m`` rows on it, fewer below), the origin is that bound.
``research`` keeps the plain likelihood and the coarse-grid origin (bit for bit).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import optimize, stats

from ectype.fingerprint.disclosure import rank_only, resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.models.marginals import NegBinomMarginal, PoissonMarginal, _count_shift
from ectype.types import LogicalType, Role


def _ranked(values: np.ndarray, policy: str) -> np.ndarray:
    return rank_only(np.asarray(values, dtype=float), resolve_policy(policy))


def _poisson_cll(lam: float, a: np.ndarray) -> float:
    lo, hi = float(a.min()), float(a.max())
    body = a[(a > lo) & (a < hi)]
    return (float(np.sum(stats.poisson.logpmf(body, lam)))
            + np.count_nonzero(a == lo) * float(stats.poisson.logcdf(lo, lam))
            + np.count_nonzero(a == hi) * float(stats.poisson.logsf(hi - 1, lam)))


def _nb_cll(r: float, mu: float, shift: float, a: np.ndarray) -> float:
    return NegBinomMarginal(shift=shift, r=r, mu=mu).censored_loglik(a)


@pytest.mark.parametrize("policy,n,seed", [("strict", 200, 1), ("standard", 100, 2),
                                           ("standard", 400, 3)])
def test_poisson_rate_maximises_the_censored_likelihood(policy, n, seed):
    a = _ranked(np.random.default_rng([n, seed, 31]).poisson(5, n), policy)
    lam = PoissonMarginal.fit(a, policy=policy).lam
    best = optimize.minimize_scalar(lambda t: -_poisson_cll(math.exp(t), a),
                                    bounds=(-3.0, 4.0), method="bounded",
                                    options={"xatol": 1e-9}).x
    assert lam == pytest.approx(math.exp(best), rel=2e-3)
    assert abs(lam - float(a.mean())) > 2e-3 * lam          # not the plain mean of the piles


@pytest.mark.parametrize("policy,n,seed", [("strict", 200, 1), ("standard", 100, 2),
                                           ("standard", 400, 3)])
def test_negbinom_parameters_maximise_the_censored_likelihood(policy, n, seed):
    a = _ranked(np.random.default_rng([n, seed, 37]).negative_binomial(2, 0.25, n), policy)
    m = NegBinomMarginal.fit(a, policy=policy)
    assert m.shift == 0.0
    res = optimize.minimize(lambda t: -_nb_cll(math.exp(t[0]), math.exp(t[1]), 0.0, a),
                            x0=np.log([2.0, 6.0]), method="Nelder-Mead",
                            options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000})
    r, mu = np.exp(res.x)
    assert m.r == pytest.approx(r, rel=5e-3)
    assert m.mu == pytest.approx(mu, rel=5e-3)


def test_the_origin_is_the_best_multiple_of_the_grid_step():
    """35 + Poisson(30): the coarse shift is 50 on a grid of 10; the origin is the multiple of
    10 from 0 to 50 with the best censored likelihood (origin 0 unless the gain exceeds
    ``0.5 ln n``)."""
    pol = resolve_policy("standard")
    a = _ranked(35 + np.random.default_rng(5).poisson(30, 400), "standard")
    coarse = _count_shift(a, pol)
    m = NegBinomMarginal.fit(a, policy=pol)
    fits = {s: NegBinomMarginal._fit_at(a, float(s), pol) for s in np.arange(0.0, coarse + 1, 10.0)}
    ll = {s: f.censored_loglik(a) for s, f in fits.items()}
    best = max((s for s in ll if s > 0), key=lambda s: (ll[s], -s))
    want = best if ll[best] - ll[0.0] > 0.5 * math.log(a.size) else 0.0
    assert m.shift == want
    assert 0.0 < m.shift < coarse                                # the premise of this table


def _col(lo: float | None) -> ColumnSchema:
    return ColumnSchema(name="k", logical_type=LogicalType.DISCRETE, role=Role.FEATURE,
                        physical_dtype="Int64", integer_valued=True, min_value=lo)


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_hard_lower_bound_is_the_origin(policy):
    """At least ``m`` rows on the stored minimum and fewer below it: the bound holds as hard,
    the origin is that bound and nothing is generated below it."""
    pol = resolve_policy(policy)
    m_ = pol.min_category_support
    v = 3 + np.random.default_rng(9).negative_binomial(4, 0.4, 400).astype(float)
    v[: m_ + 2] = 3.0                                            # a heap on the minimum
    a = _ranked(v, policy)
    m = NegBinomMarginal.fit(a, column=_col(3.0), policy=pol)
    assert m.shift == 3.0
    assert float(m.ppf(np.array([1e-9]))[0]) >= 3.0


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_bound_held_by_fewer_than_m_rows_is_no_origin(policy):
    pol = resolve_policy(policy)
    v = 3 + np.random.default_rng(9).negative_binomial(4, 0.4, 400).astype(float)
    v[v == 3.0] = 4.0
    v[: pol.min_category_support - 1] = 3.0                      # m - 1 rows on the bound
    a = _ranked(v, policy)
    m = NegBinomMarginal.fit(a, column=_col(3.0), policy=pol)
    plain = NegBinomMarginal.fit(a, column=_col(None), policy=pol)
    assert (m.shift, m.r, m.mu) == (plain.shift, plain.r, plain.mu)


def test_research_keeps_the_plain_likelihood():
    pol = resolve_policy("research")
    a = np.random.default_rng(4).poisson(5, 300).astype(float)
    assert PoissonMarginal.fit(a, policy=pol).lam == pytest.approx(float(a.mean()), rel=1e-5)
    b = 3.0 + np.random.default_rng(1).negative_binomial(3, 0.4, 300).astype(float)
    m = NegBinomMarginal.fit(b, column=_col(3.0), policy=pol)
    assert m.shift == _count_shift(b, pol)


def _profiled(v: np.ndarray, policy: str) -> ColumnSchema:
    import polars as pl

    from ectype.profiling.structural import profile_structure
    df = pl.DataFrame({"k": v.astype(np.int64)})
    return profile_structure(df, policy=resolve_policy(policy))[0]


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_the_poisson_is_no_candidate_where_a_lower_bound_above_zero_holds_hard(policy):
    """A household size, 1 + Poisson(2): the stored minimum 1 holds as hard. The Poisson's
    origin is 0, so it is left out with the reason recorded; nothing is generated below 1."""
    from ectype.profiling.univariate import fit_marginal

    pol = resolve_policy(policy)
    v = 1 + np.random.default_rng(21).poisson(2, 400).astype(float)
    col = _profiled(v, policy)
    assert col.min_value == 1.0
    model, diag = fit_marginal(v, col, pol, np.random.default_rng(0))
    assert "poisson" not in diag["candidates"]
    assert "holds as hard" in diag["not_candidates"]["poisson"]
    assert float(np.asarray(model.ppf(np.array([1e-12])))[0]) >= 1.0


def test_under_research_the_poisson_stays_a_candidate():
    from ectype.profiling.univariate import fit_marginal

    v = 1 + np.random.default_rng(21).poisson(2, 400).astype(float)
    _, diag = fit_marginal(v, _profiled(v, "research"), resolve_policy("research"),
                           np.random.default_rng(0))
    assert "poisson" in diag["candidates"] and "not_candidates" not in diag


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_the_origin_at_a_hard_bound_is_the_same_for_far_rows_and_their_tail_control(policy):
    """3 + a negative binomial with a heap on 3: ``m - 1`` rows far below (at 0) and the same
    rows just below the bound (at 2) give the same column bound, origin and parameters."""
    from ectype.fingerprint.core import ArrayStore
    from ectype.profiling.univariate import fit_marginal

    pol = resolve_policy(policy)
    k = pol.min_category_support - 1
    base = 3 + np.random.default_rng(9).negative_binomial(4, 0.4, 400).astype(float)
    base[k:k + pol.min_category_support + 2] = 3.0
    got = []
    for low in (0.0, 2.0):
        v = base.copy()
        v[:k] = low
        col = _profiled(v, policy)
        model, diag = fit_marginal(v, col, pol, np.random.default_rng(0))
        spec = model.to_spec(ArrayStore(), "k")
        got.append((col.min_value, diag["chosen"], spec.params))
    assert got[0] == got[1]
    assert got[0][0] == 3.0
    if got[0][1] == "negbinom":
        assert got[0][2]["shift"] == 3.0
