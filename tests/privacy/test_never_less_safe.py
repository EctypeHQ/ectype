"""Never less safe (ADR-0029, section 9): what the support layer keeps under unit counting is a
subset of what it keeps under row counting, or lies inside it, for any layout of units. And
with one row per unit, or no unit, every result is today's function's result."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ectype.fingerprint import disclosure as D

support = pytest.importorskip("ectype.fingerprint.support")
Support = support.Support

POLICIES = [D.resolve_policy(p) for p in ("strict", "standard", "research")]


@st.composite
def layouts(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Values, labels and units of up to 600 rows; units own from 1 to many rows."""
    n = draw(st.integers(5, 600))
    seed = draw(st.integers(0, 2**31 - 1))
    rng = np.random.default_rng(seed)
    n_units = draw(st.integers(1, n))
    skew = draw(st.floats(0.0, 3.0))
    p = np.exp(-skew * np.linspace(0, 1, n_units) * np.log(n_units + 1))
    units = rng.choice(n_units, n, p=p / p.sum())
    n_labels = draw(st.integers(1, 30))
    labels = rng.integers(0, n_labels, n)
    values = np.round(rng.lognormal(0, 1, n), draw(st.integers(0, 3)))
    return values, labels, units, draw(st.integers(0, 2))


@settings(max_examples=150, deadline=None)
@given(layouts())
def test_categories_are_a_subset(case: tuple[np.ndarray, np.ndarray, np.ndarray, int]) -> None:
    _, labels, units, k = case
    pol = POLICIES[k]
    names, counts = np.unique(labels.astype(str), return_counts=True)
    row_kept = set(D.pool_categories(names, counts, pol)[0]) - {D.OTHER}
    sup = Support(pol, units=units)
    unit_kept = set(sup.pool_categories(names, counts, row_labels=labels.astype(str))[0]) \
        - {D.OTHER}
    assert unit_kept <= row_kept


@settings(max_examples=150, deadline=None)
@given(layouts())
def test_clip_bounds_lie_inside(case: tuple[np.ndarray, np.ndarray, np.ndarray, int]) -> None:
    values, _, units, k = case
    pol = POLICIES[k]
    lo_r, hi_r = D.clip_bounds(values, pol)
    lo_u, hi_u = Support(pol, units=units).clip_bounds(values)
    if np.isnan(lo_u) or np.isnan(hi_u):
        # no value has the minimum of units on both sides: no bound (coarser than any)
        assert np.isnan(lo_u) and np.isnan(hi_u)
        return
    assert lo_r <= lo_u <= hi_u <= hi_r


@settings(max_examples=150, deadline=None)
@given(layouts())
def test_quantile_levels_are_a_subset(case: tuple[np.ndarray, np.ndarray, np.ndarray, int]
                                      ) -> None:
    values, _, units, k = case
    pol = POLICIES[k]
    row = D.quantile_levels(values.size, pol)
    unit = Support(pol, units=units).quantile_levels(values)
    assert set(np.round(unit, 12)) <= set(np.round(row, 12))


@settings(max_examples=150, deadline=None)
@given(layouts())
def test_unit_support_never_exceeds_rows(case: tuple[np.ndarray, np.ndarray, np.ndarray, int]
                                         ) -> None:
    _, labels, units, k = case
    sup = Support(POLICIES[k], units=units)
    by_units = sup.per_code(labels, int(labels.max()) + 1)
    by_rows = np.bincount(labels, minlength=int(labels.max()) + 1)
    assert np.all(by_units <= by_rows)


@settings(max_examples=60, deadline=None)
@given(layouts())
def test_one_row_per_unit_is_the_row(case: tuple[np.ndarray, np.ndarray, np.ndarray, int]
                                     ) -> None:
    values, labels, _, k = case
    pol = POLICIES[k]
    names, counts = np.unique(labels.astype(str), return_counts=True)
    for sup in (Support(pol), Support(pol, units=np.arange(values.size))):
        assert not sup.counts_units
        assert sup.clip_bounds(values) == D.clip_bounds(values, pol)
        assert np.array_equal(sup.quantile_levels(values), D.quantile_levels(values.size, pol))
        got = sup.pool_categories(names, counts, row_labels=labels.astype(str))
        want = D.pool_categories(names, counts, pol)
        assert all(np.array_equal(a, b) for a, b in zip(got[:2], want[:2])) and got[2] == want[2]


def test_bounded_policy_is_stricter() -> None:
    pol = D.resolve_policy("standard")
    units = np.repeat(np.arange(20), np.arange(1, 21))           # the largest owns 20 rows
    b = Support(pol, units=units).bounded_policy()
    assert b.min_category_support == 200 and b.rare_cell_min == 200
    assert Support(pol).bounded_policy() == pol
    research = D.resolve_policy("research")
    assert Support(research, units=units).bounded_policy() == research


def test_labels_rare_by_rows_are_in_no_target_under_units() -> None:
    """A label of 1 to m-1 rows is named by no pair target, by rows and by units, also when
    unit counting pools more labels with it (found in the 0.4-R1 read-out; the columns were
    left out whole until ADR-0031, whose remainder rule replaced that)."""
    import polars as pl

    from ectype.fingerprint.schema import ColumnSchema
    from ectype.fingerprint.targets import build_targets
    from ectype.types import LogicalType, Role

    pol = D.resolve_policy("standard")
    # label "r" on 3 rows (rare by rows); labels "a".."d" each on 15 rows of one unit
    labels = ["r"] * 3 + [x for x in "abcd" for _ in range(15)] + ["y", "z"] * 150
    units = np.array([1000, 1001, 1002] + [i for i in range(4) for _ in range(15)]
                     + list(range(100, 400)))
    df = pl.DataFrame({"c": labels, "d": (["p"] * 3 + ["q", "p", "p"] * 120)})
    cols = [ColumnSchema(name=c, logical_type=LogicalType.CATEGORICAL, role=Role.FEATURE,
                         physical_dtype="String") for c in ("c", "d")]

    def named(support: Support | None) -> set[str]:
        out: set[str] = set()
        for part in build_targets(df, cols, pol, seed=0, n_boot=2, rank_only=9,
                                  support=support):
            for t in part.targets:
                if t.metric == "bivariate.contingency":
                    out |= {str(x[t.columns.index("c")]) for x in t.value["cells"]}
        return out

    by_rows, by_units = named(None), named(Support(pol, units=units))
    assert by_rows == {"a", "b", "c", "d", "y", "z"}      # three rows of "r" are none
    assert by_units == {"y", "z"}                         # 63 rows of 7 units are none


@settings(max_examples=100, deadline=None)
@given(layouts())
def test_fast_paths_count_what_counting_counts(case: tuple[np.ndarray, np.ndarray, np.ndarray,
                                                            int]) -> None:
    """The fit-time paths of the layer (a vectorised label lookup, a sort in place of the
    hash path of ``np.unique``, intervals of at least ``m * r`` rows taken as ``m`` units)
    give exactly the results of the plain counts they replace."""
    values, labels, units, p = case
    pol = POLICIES[p]
    sup = Support(pol, units=units)
    names = np.array([f"L{i}" for i in range(int(labels.max()) + 3)] + ["L0"])  # a repeat
    rl = np.array([f"L{i}" for i in labels])
    rl[::7] = "nobody"
    idx = {v: i for i, v in enumerate(names)}
    codes = np.array([idx.get(v, -1) for v in rl])
    assert np.array_equal(sup.per_label(rl, names), sup.per_code(codes, names.size))
    if sup.units is None:
        return
    pairs = codes[codes >= 0] * (int(units.max()) + 1) + units[codes >= 0]
    plain = np.bincount(np.unique(pairs) // (int(units.max()) + 1), minlength=names.size)
    assert np.array_equal(sup.per_code(codes, names.size), plain[:names.size])
    slow = Support(pol, units=units)
    slow._r = units.size + 1                    # (no interval reaches m * r rows: counting)
    assert np.array_equal(sup.quantile_levels(values), slow.quantile_levels(values))
