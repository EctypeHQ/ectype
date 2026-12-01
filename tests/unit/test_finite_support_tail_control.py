"""A finite support and a small table's summary, by rank only (ADR-0031, fourth form).

A finite support in which no value holds ``m`` rows stores group values: consecutive values
merged into groups of at least ``m`` rows. The value of a group was the mean of its rows'
values, so the end group's value included the ``m - 1`` most extreme rows (``strict``, 150 rows
of twice a Poisson(30): 728 with 19 rows at 1000, 17620 at 25000, 84 to 100 for the tail
controls). On a small table the support is replaced by a summary when its spread falls below
``SUMMARY_MIN_SPREAD`` of the data's, and the data's was the raw standard deviation, far rows
included (``standard`` 60 rows: the far rows gave a summary, the tail controls a support).

Now a group's value is the mean of its rows' rank-only values, and the yardstick of the switch
is the scale the summary stores: the standard deviation of the rank-only values corrected for
the bringing in (``_winsorised_scale``). The correction is made per side, and only where the
end is not a heap: where at least ``m`` rows hold the ``m``-th lowest (highest) value, fewer
than ``m`` rows lie beyond it, which the rule reads as none (as ``bound_holds`` does), so
bringing them in took nothing away on that side. A column of values 4, 5 and 6, each held by
10 to 15 of 40 rows, has no tail beyond either end, and corrected as if it had one its summary
generated 1.17 to 1.36 times the source's spread.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import coarsen, rank_only, resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.models.marginals import (
    WINSOR_DRAWS,
    DiscreteEmpiricalMarginal,
    EmpiricalMarginal,
    MixedMarginal,
    SummaryMarginal,
    _winsorised_scale,
    _winsorised_sd_factor,
)
from ectype.types import LogicalType, Role


def _col(name: str, kind: LogicalType, **kw) -> ColumnSchema:
    return ColumnSchema(name=name, logical_type=kind, role=Role.FEATURE, **kw)


#: column -> (schema, values, far values, tail-control offsets beyond the others' maximum,
#: the column's step for far rows on distinct values)
_COLS = {
    "continuous": (_col("c", LogicalType.CONTINUOUS, physical_dtype="Float64", decimals=2),
                   lambda r, n: np.round(r.lognormal(3, 0.5, n), 2),
                   [1e4, 10000.01, 12345.67, 500.5], [0.01, 0.07, 1.0], 0.01),
    "discrete": (_col("k", LogicalType.DISCRETE, physical_dtype="Int64", integer_valued=True),
                 lambda r, n: np.where(r.random(n) < 0.7, 0, r.poisson(4, n) + 1).astype(float),
                 [1000.0, 1001.0, 25000.0], [1.0, 2.0, 5.0], 1.0),
    "even": (_col("e", LogicalType.DISCRETE, physical_dtype="Int64", integer_valued=True),
             lambda r, n: (2 * r.poisson(30, n)).astype(float),
             [1000.0, 1001.0, 25000.0], [2.0, 10.0, 24.0], 2.0),
    "hundreds": (_col("h", LogicalType.CONTINUOUS, physical_dtype="Float64", decimals=0),
                 lambda r, n: (100 * np.round(r.lognormal(2, 0.6, n))).astype(float),
                 [1e6, 1e6 + 1, 123456.0], [100.0, 300.0, 1000.0], 100.0),
    "date": (_col("d", LogicalType.DATETIME, physical_dtype="Date", is_date=True),
             lambda r, n: (19000 + np.round(r.normal(0, 200, n))).astype(float),
             [40000.0, 40001.0, 25000.0], [10.0, 11.0, 1.0], 1.0),
}
_KINDS = {"mixed": MixedMarginal, "summary": SummaryMarginal, "empirical": EmpiricalMarginal,
          "discrete_empirical": DiscreteEmpiricalMarginal}


def _stored(cls, v, col, pol):
    m = cls.fit(v, column=col, policy=pol, rng=np.random.default_rng(0))
    store = ArrayStore()
    spec = m.to_spec(store, "x")
    return (spec.kind, spec.params,
            {a: store.get(ref).tolist() for a, ref in spec.arrays.items()})


def _chosen(v, col, pol):
    from ectype.profiling.univariate import fit_marginal

    model, diag = fit_marginal(v, col, pol, np.random.default_rng(0))
    store = ArrayStore()
    spec = model.to_spec(store, "x")
    return (diag["chosen"], spec.kind, spec.params,
            {a: store.get(ref).tolist() for a, ref in spec.arrays.items()})


def _tables(name, n, pol, tied=True):
    """The far values and their tail controls: the ``m - 1`` rows on one value (far out, and
    just beyond the others' maximum), on ``m - 1`` distinct values (far out, and just beyond),
    and tied at the others' maximum where that is a tail control: as many rows tied as leave
    fewer than ``m`` on that value, the others just beyond (with ``m`` rows on one value the
    third form lets the model store that value; the release review's decision of 2026-11-28)."""
    _, f, fars, offsets, step = _COLS[name]
    base = f(np.random.default_rng([n, 7]), n)
    m = pol.min_category_support
    k = m - 1
    top = np.sort(base[k:])[-1]
    tables = []
    for value in [*fars, *(top + o for o in offsets)]:
        v = base.copy()
        v[:k] = value
        tables.append(v)
    tied_ok, tied = tied, m - 1 - int(np.count_nonzero(base[k:] == top))
    if tied > 0 and tied_ok:
        v = base.copy()
        v[:k] = top + offsets[0]
        v[:min(tied, k)] = top
        tables.append(v)
    for start in (fars[0], top + offsets[0]):
        v = base.copy()
        v[:k] = start + step * np.arange(k)
        tables.append(v)
    return tables


@pytest.mark.parametrize("policy,n", [("standard", 60), ("strict", 150)])
def test_a_finite_support_of_group_values_is_the_same_for_a_far_value_and_its_tail_control(
        policy, n):
    pol = resolve_policy(policy)
    col = _COLS["even"][0]
    seen = [_stored(DiscreteEmpiricalMarginal, v, col, pol) for v in _tables("even", n, pol)]
    assert all(s == seen[0] for s in seen[1:])


@pytest.mark.parametrize("policy", ["strict", "standard"])
@pytest.mark.parametrize("name", list(_COLS))
@pytest.mark.parametrize("n", [60, 150, 400])
def test_far_values_on_one_or_on_distinct_values_store_what_their_tail_controls_store(
        policy, name, n):
    """Every model kind and the selection (the chosen kind and its stored model)."""
    pol = resolve_policy(policy)
    col = _COLS[name][0]
    tables = _tables(name, n, pol)
    kinds = [c for kn, c in _KINDS.items()
             if kn != "discrete_empirical" or name in ("discrete", "even")]
    for cls in kinds:
        seen = [_stored(cls, v, col, pol) for v in tables]
        assert all(s == seen[0] for s in seen[1:]), cls.__name__
    seen = [_chosen(v, col, pol) for v in tables]
    assert all(s == seen[0] for s in seen[1:]), [s[0] for s in seen]


def test_mixed_stores_for_the_valid_tied_control_what_it_stores_for_far_rows():
    """The slab's quantile grid spread the rows of each value over its rounding cell by the
    count on the raw value, so the m-th value's cell held 1 row for far rows and 9 for the
    valid tied control (continuous, standard, 150 rows: the quantile at 1 - m / n 52.5107
    against 52.5104; 10 of 30 cells and 6 selections differed, the same at d006fb2). The
    spread rows are now the rank-only values."""
    bad = []
    for policy in ("standard", "strict"):
        pol = resolve_policy(policy)
        for name in _COLS:
            for n in (60, 150, 400):
                col = _COLS[name][0]
                tables = _tables(name, n, pol)
                seen = [_stored(MixedMarginal, v, col, pol) for v in tables]
                chosen = [_chosen(v, col, pol) for v in tables]
                if not (all(s == seen[0] for s in seen) and all(c == chosen[0] for c in chosen)):
                    bad.append((policy, name, n))
    assert not bad, bad


def _factor_at_d006fb2(n: int, m: int) -> float:
    """``_winsorised_sd_factor`` as it was: both sides brought in."""
    z = np.sort(np.random.default_rng([n, m, 31]).standard_normal((WINSOR_DRAWS, n)), axis=1)
    w = np.clip(z, z[:, m - 1:m], z[:, n - m:n - m + 1])
    return round(float(np.mean(np.std(w, axis=1, ddof=1))), 3)


def _one_side_factor(n: int, m: int, low: bool) -> float:
    z = np.sort(np.random.default_rng([n, m, 31]).standard_normal((WINSOR_DRAWS, n)), axis=1)
    w = (np.clip(z, z[:, m - 1:m], None) if low
         else np.clip(z, None, z[:, n - m:n - m + 1]))
    return round(float(np.mean(np.std(w, axis=1, ddof=1))), 3)


def test_the_factor_of_both_sides_is_as_before_and_one_side_is_simulated_on_that_side():
    for n, m in ((40, 10), (60, 10), (150, 20)):
        assert _winsorised_sd_factor(n, m, True, True) == _factor_at_d006fb2(n, m)
        assert _winsorised_sd_factor(n, m, True, False) == _one_side_factor(n, m, True)
        assert _winsorised_sd_factor(n, m, False, True) == _one_side_factor(n, m, False)
        assert _winsorised_sd_factor(n, m, False, False) == 1.0
        assert (_winsorised_sd_factor(n, m, True, True) < _winsorised_sd_factor(n, m, True, False)
                < 1.0)


def _summary_scale(v, pol):
    return SummaryMarginal.fit(v, policy=pol, rng=np.random.default_rng(0)).scale


def _expected(v, pol, low: bool, high: bool) -> float:
    a = rank_only(np.asarray(v, dtype=float), pol)
    from ectype.fingerprint.disclosure import coarse_summary

    log = SummaryMarginal.fit(v, policy=pol, rng=np.random.default_rng(0)).log_scale
    _, scale = coarse_summary(a, pol, log_scale=log)
    three = pol.model_copy(update={"significant_digits": min(pol.significant_digits, 3)})
    return coarsen(scale / _winsorised_sd_factor(a.size, pol.min_category_support, low, high),
                   three)


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_the_scale_of_a_summary_is_corrected_on_the_sides_without_a_heap(policy):
    """No heap: both sides corrected, the scale as at d006fb2. A heap (at least ``m`` rows of
    the column on the ``m``-th value) at one end: that side is not corrected; at both: no
    correction. ``m - 1`` rows on the lowest value are no heap."""
    pol = resolve_policy(policy)
    m = pol.min_category_support
    n = 5 * m
    r = np.random.default_rng([n, 5])
    none = np.round(r.normal(100, 15, n), 1)
    lo, hi = np.floor(none.min()) - 1.0, np.ceil(none.max()) + 1.0
    v_low, v_high, v_both, v_tie = none.copy(), none.copy(), none.copy(), none.copy()
    v_low[:2 * m] = lo                                     # 2 m rows on the lowest value
    v_high[:2 * m] = hi
    v_both[:2 * m] = lo
    v_both[2 * m:4 * m] = hi
    v_tie[:m - 1] = lo                                     # m - 1 rows on it: no heap
    # the scale of a column without a heap is the one stored at d006fb2
    a = rank_only(none, pol)
    from ectype.fingerprint.disclosure import coarse_summary

    log = SummaryMarginal.fit(none, policy=pol, rng=np.random.default_rng(0)).log_scale
    _, raw = coarse_summary(a, pol, log_scale=log)
    three = pol.model_copy(update={"significant_digits": min(pol.significant_digits, 3)})
    assert _summary_scale(none, pol) == coarsen(raw / _factor_at_d006fb2(n, m), three)
    assert _summary_scale(none, pol) == _expected(none, pol, True, True)
    assert _summary_scale(v_tie, pol) == _expected(v_tie, pol, True, True)
    assert _summary_scale(v_low, pol) == _expected(v_low, pol, False, True)
    assert _summary_scale(v_high, pol) == _expected(v_high, pol, True, False)
    assert _summary_scale(v_both, pol) == _expected(v_both, pol, False, False)
    assert _winsorised_scale(10.0, n, pol, (False, False)) == 10.0


#: 40 rows, values 4, 5 and 6 held by 10 to 15 rows each (``fixture40.py``): (scale, seed)
_FEW_VALUED = [(0.9, 7), (0.9, 13), (0.9, 18), (0.9, 22), (1.0, 13), (1.0, 22), (1.0, 29)]


def _few_valued(scale: float, seed: int) -> pl.DataFrame:
    r = np.random.default_rng([40, seed, 99])
    z = r.normal(size=40)
    k = np.clip(np.round(5 + scale * z + r.normal(0, 0.3, 40)), 0, None).astype(np.int64)
    return pl.DataFrame({"x": 100 + 15 * z, "k": k})


@pytest.mark.parametrize("scale,seed", _FEW_VALUED)
def test_a_few_valued_small_column_keeps_its_finite_support_and_its_spread(scale, seed):
    """At d006fb2 five of these seven were summaries generating 1.17 to 1.36 times the
    source's spread: the column has a heap at both ends and no tail beyond them. Its finite
    support keeps the spread of what the rule keeps: the values held by fewer than ``m`` rows
    (3, 7, 8) are merged into the nearest kept one, as before (generated over the source's
    own standard deviation 0.65 to 0.89; over that of its rank-only values 0.98 to 0.99)."""
    df = _few_valued(scale, seed)
    fp = ectype.Profiler("standard", seed=0).fit(df)
    assert fp.manifest.model.marginals["k"].kind == "discrete_empirical"
    g = ectype.Generator(fp).generate(5000, seed=1)
    kept = rank_only(df["k"].to_numpy().astype(float), resolve_policy("standard"))
    assert 0.9 < float(g["k"].std()) / float(kept.std(ddof=1)) < 1.1


def _three_valued(seed: int, n: int = 80) -> pl.DataFrame:
    r = np.random.default_rng([n, seed, 98])
    z = r.normal(size=n)
    w = z + r.normal(0, 0.4, n)
    k = (4 + (w > -0.3).astype(int) + (w > 0.3).astype(int)).astype(np.int64)
    return pl.DataFrame({"x": 100 + 15 * z, "k": k})


@pytest.mark.parametrize("seed", range(5))
def test_a_few_valued_small_column_with_heaps_at_both_ends_keeps_its_finite_support(seed):
    """80 rows (``standard``, a small table), values 4, 5, 6 with at least 25 rows on each end
    value: a heap at each end; the support is kept with its spread."""
    from ectype.fingerprint.disclosure import needs_coarse_summary

    pol = resolve_policy("standard")
    df = _three_valued(seed)
    k = df["k"].to_numpy()
    assert needs_coarse_summary(k.size, pol)
    assert min(np.count_nonzero(k == 4), np.count_nonzero(k == 6)) >= 25   # the premise
    fp = ectype.Profiler("standard", seed=0).fit(df)
    assert fp.manifest.model.marginals["k"].kind == "discrete_empirical"
    g = ectype.Generator(fp).generate(5000, seed=1)
    assert 0.9 < float(g["k"].std()) / float(df["k"].std()) < 1.1


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_small_column_without_a_value_held_by_m_rows_is_a_summary_with_its_spread(policy):
    """``4 m`` rows of whole numbers around 100 (sd 15), no value held by ``m`` rows, 20
    tables: every one a summary, generated over source sd 1.03 (standard) and 1.02 (strict) on
    average (d006fb2: a finite support of group values, 0.89 and 0.88)."""
    pol = resolve_policy(policy)
    n = 4 * pol.min_category_support
    col = _COLS["discrete"][0]
    ratios = []
    for seed in range(20):
        v = np.round(np.random.default_rng([n, seed]).normal(100, 15, n))
        model = DiscreteEmpiricalMarginal.fit(v, column=col, policy=pol,
                                              rng=np.random.default_rng(0))
        assert model.kind == "summary"
        g = model.sample(20000, np.random.default_rng(1))
        ratios.append(float(np.std(g)) / float(np.std(v, ddof=1)))
    assert 0.95 < float(np.mean(ratios)) < 1.08
