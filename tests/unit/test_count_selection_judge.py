"""The selection's judge of a finite support (ADR-0031, "Small tables" and counts).

``discrete_empirical`` stores only the values held by at least ``m`` rows, and gives the rows of
the others to the nearest kept value. Scored on held-out values brought to that same nearest
value, it was judged on values collapsed by its own storage rule: it won the observed-shares
check against the count families and narrowed count columns (Poisson(5), 100 rows: generated
over source standard deviation 0.798 on the base engine, 0.674 after the fourth form). A
held-out value is now scored where it is: a value off the stored support has no mass there.
Under ``research`` (every value is kept) nothing changes.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.profiling.univariate import fit_marginal
from ectype.types import LogicalType, Role


def _col() -> ColumnSchema:
    return ColumnSchema(name="k", logical_type=LogicalType.DISCRETE, role=Role.FEATURE,
                        physical_dtype="Int64")


def test_a_held_out_value_off_the_stored_support_has_no_mass_in_the_score():
    from ectype.models.marginals import DiscreteEmpiricalMarginal
    from ectype.profiling.univariate import _evaluate

    # 4 is held by 4 rows, fewer than the minimum: not stored, its rows go to a neighbour
    train = np.repeat([2.0, 3, 4, 5, 6, 7], [12, 18, 4, 14, 29, 13])
    model = DiscreteEmpiricalMarginal.fit(train, column=_col(), policy="standard",
                                          rng=np.random.default_rng(0))
    assert 4.0 not in model.values
    # ten held-out rows at 4, the minimum: scored where they are, with no mass
    hold = np.concatenate([np.full(10, 4.0), [3.0, 5, 6, 6, 7]])
    before = _evaluate(model, "discrete_empirical", train.size, hold, _col())
    now = _evaluate(model, "discrete_empirical", train.size, hold, _col(), at_values=True)
    assert math.isfinite(before["mean_loglik"]) and now["mean_loglik"] == -math.inf
    # fewer than the minimum off the support are none (third form): one planted row there
    # flips nothing, the score is as before
    for few in (np.array([3.0, 4, 5, 6, 6, 7]), np.concatenate([np.full(9, 4.0), [5.0, 6]])):
        assert _evaluate(model, "discrete_empirical", train.size, few, _col(),
                         at_values=True)["mean_loglik"] == pytest.approx(
            _evaluate(model, "discrete_empirical", train.size, few, _col())["mean_loglik"])


def test_a_count_family_is_judged_on_its_tails_brought_in_as_the_held_out_values_are():
    """The held-out values are brought to the training split's rank-only range, which piles
    their outermost values at its ends; a count family's 1% and 99% quantiles beyond those
    ends are compared with the piles. The family is now judged on its quantiles brought to the
    same range: on 100 rows of Poisson(5) it was refused for a tail error of 1 (allowed 0.25)
    and the finite support was used."""
    r = np.random.default_rng(3)
    x = r.poisson(5, 100).astype(float)
    model, diag = fit_marginal(x, _col(), "standard", np.random.default_rng(0))
    for fam in ("poisson", "negbinom"):
        assert not any("tail error" in reason
                       for reason in diag["candidates"][fam]["reject_reasons"]), fam
    assert model.kind in ("poisson", "negbinom")


def test_research_scores_the_finite_support_as_before():
    r = np.random.default_rng(3)
    x = r.poisson(5, 100).astype(float)
    _, diag = fit_marginal(x, _col(), resolve_policy("research"), np.random.default_rng(0))
    assert math.isfinite(diag["candidates"]["discrete_empirical"]["mean_loglik"])


def test_the_held_out_rows_at_the_ends_are_scored_as_the_mass_at_or_beyond_them():
    """Held-out values are brought to the training split's rank-only range: the rows at its
    ends are the rows at or beyond them. A discrete column's candidates score them as
    ``P(X <= lo)`` and ``P(X >= hi)``; scored as point masses, a family with tails lost to the
    finite support (strict, Poisson(5), 200 rows: the finite support in 21 of 40 tables, 0.661
    of the source's spread, against 0.950 on the base engine)."""
    from scipy import stats

    from ectype.models.marginals import PoissonMarginal
    from ectype.profiling.univariate import _evaluate

    model = PoissonMarginal(lam=5.0)
    hold = np.array([2.0, 2, 2, 3, 4, 5, 6, 9, 9])
    out = _evaluate(model, "poisson", 160, hold, _col(), 20, at_values=True, within=(2.0, 9.0),
                    censored=True)
    expect = (3 * stats.poisson.logcdf(2, 5.0) + 2 * stats.poisson.logsf(8, 5.0)
              + float(np.sum(stats.poisson.logpmf([3, 4, 5, 6], 5.0)))) / hold.size
    assert out["mean_loglik"] == pytest.approx(expect)
    plain = _evaluate(model, "poisson", 160, hold, _col(), 20, at_values=True,
                      within=(2.0, 9.0))
    assert plain["mean_loglik"] < out["mean_loglik"]


@pytest.mark.parametrize("seed", [0, 2])
def test_a_poisson_column_under_strict_keeps_its_family(seed):
    import polars as pl

    import ectype

    r = np.random.default_rng([200, seed, 13, 7])
    df = pl.DataFrame({"x": r.normal(100, 15, 200), "k": r.poisson(5, 200).astype(np.int64)})
    fp = ectype.Profiler("strict", seed=0).fit(df)
    spec = fp.manifest.model.marginals["k"]
    assert spec.kind in ("poisson", "negbinom"), spec.kind
    g = ectype.Generator(fp).generate(5000, seed=1)["k"].to_numpy()
    assert g.std() / df["k"].std() > 0.9
