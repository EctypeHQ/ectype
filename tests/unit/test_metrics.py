"""Known-answer tests for the metric registry (M8)."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import OTHER, POLICIES
from ectype.fingerprint.schema import ColumnSchema
from ectype.types import LogicalType as LT
from ectype.validation.metrics import (  # noqa: F401
    bivariate,
    missingness,
    multivariate,
    univariate,
)
from ectype.validation.metrics.base import METRICS

POL = POLICIES["standard"]

EXPECTED = {
    "univariate.wasserstein", "univariate.ks", "univariate.mean_std", "univariate.tail",
    "univariate.frequencies", "univariate.missing_rate", "bivariate.spearman",
    "bivariate.pearson", "bivariate.kendall", "bivariate.cramers_v",
    "bivariate.correlation_ratio", "bivariate.mutual_info", "bivariate.contingency",
    "multivariate.energy", "multivariate.c2st", "missingness.co_missing",
    "univariate.granularity",
}


def col(name: str, lt: LT, dtype: str = "Float64") -> ColumnSchema:
    return ColumnSchema(name=name, logical_type=lt, physical_dtype=dtype)


def M(kind: str):
    return METRICS.get(kind)()


def num_df(n: int, seed: int, shift: float = 0.0, scale: float = 1.0) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    return pl.DataFrame({"x": r.normal(size=n) * scale + shift})


def corr_df(n: int, seed: int, rho: float) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    z = r.normal(size=n)
    y = rho * z + np.sqrt(1 - rho**2) * r.normal(size=n)
    return pl.DataFrame({"x": z, "y": np.exp(y)})


def cat_pair_df(n: int, seed: int, dep: float) -> pl.DataFrame:
    """With probability ``dep`` b copies a, otherwise independent."""
    r = np.random.default_rng(seed)
    labs = np.array(["p", "q", "r", "s"])
    a = r.integers(0, 4, n)
    b = np.where(r.random(n) < dep, a, r.integers(0, 4, n))
    return pl.DataFrame({"a": labs[a], "b": labs[b]})


def catnum_df(n: int, seed: int, effect: float) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    g = r.integers(0, 3, n)
    return pl.DataFrame({"g": np.array(["u", "v", "w"])[g], "y": g * effect + r.normal(size=n)})


X = col("x", LT.CONTINUOUS)
Y = col("y", LT.CONTINUOUS)
A = col("a", LT.CATEGORICAL, "String")
B = col("b", LT.CATEGORICAL, "String")
G = col("g", LT.CATEGORICAL, "String")


# ---------------------------------------------------------------------------------------------


def test_all_kinds_registered_with_family_equal_kind():
    assert EXPECTED <= set(METRICS)
    for k in EXPECTED:
        cls = METRICS.get(k)
        assert cls.kind == k and cls.family == k


@pytest.mark.parametrize("kind", ["univariate.wasserstein", "univariate.ks",
                                  "univariate.mean_std", "univariate.tail"])
def test_univariate_numeric_identical_and_monotone(kind):
    m = M(kind)
    ref = m.measure(num_df(5000, 1), [X], POL)
    json.dumps(ref)
    assert m.distance(ref, ref) == pytest.approx(0.0, abs=1e-12)
    ds = [m.distance(ref, m.measure(num_df(5000, 1, shift=s), [X], POL))
          for s in (0.0, 0.2, 0.5, 1.0)]
    assert ds[0] == pytest.approx(0.0, abs=1e-9)
    assert all(d1 < d2 for d1, d2 in zip(ds, ds[1:])), ds


def test_wasserstein_scale_free_and_fresh_sample_small():
    m = M("univariate.wasserstein")
    ref = m.measure(num_df(20000, 1, scale=1000.0), [X], POL)
    fresh = m.measure(num_df(20000, 2, scale=1000.0), [X], POL)
    assert m.distance(ref, fresh) < 0.03


def test_univariate_frequencies_identical_and_monotone():
    m = M("univariate.frequencies")
    r = np.random.default_rng(0)
    labs = np.array(["a", "b", "c"])

    def mk(p):
        return pl.DataFrame({"a": labs[r.choice(3, 20000, p=p)]})

    ref = m.measure(mk([0.5, 0.3, 0.2]), [A], POL)
    assert m.distance(ref, ref) == 0.0
    ds = [m.distance(ref, m.measure(mk(p), [A], POL))
          for p in ([0.5, 0.3, 0.2], [0.4, 0.35, 0.25], [0.2, 0.3, 0.5])]
    assert ds[0] < 0.02 < ds[1] < ds[2]
    assert ds[2] == pytest.approx(0.3, abs=0.02)


def test_frequencies_label_alignment_across_category_sets():
    m = M("univariate.frequencies")
    ref = m.measure(pl.DataFrame({"a": ["x"] * 50 + ["y"] * 50}), [A], POL)
    # same distribution, different order of appearance
    same = m.measure(pl.DataFrame({"a": ["y"] * 50 + ["x"] * 50}), [A], POL)
    assert m.distance(ref, same) == 0.0
    # a label unseen by the reference counts as zero reference mass
    new = m.measure(pl.DataFrame({"a": ["x"] * 50 + ["z"] * 50}), [A], POL)
    assert m.distance(ref, new) == pytest.approx(0.5)
    # booleans key on labels too
    bcol = col("a", LT.BOOLEAN, "Boolean")
    r1 = m.measure(pl.DataFrame({"a": [True] * 30 + [False] * 70}), [bcol], POL)
    r2 = m.measure(pl.DataFrame({"a": [False] * 70 + [True] * 30}), [bcol], POL)
    assert set(r1["labels"]) == {"True", "False"} and m.distance(r1, r2) == 0.0


def test_frequencies_pool_rare_labels_into_other():
    m = M("univariate.frequencies")
    data = ["a"] * 100 + ["b"] * 50 + ["r1"] * 6 + ["r2"] * 4 + [None] * 10
    v = m.measure(pl.DataFrame({"a": data}), [A], POL)
    assert v["labels"] == ["a", "b", OTHER]
    assert sum(v["probs"]) == pytest.approx(1.0)
    # a candidate whose rare labels differ maps them into the reference's __other__
    cand = m.measure(pl.DataFrame({"a": ["a"] * 100 + ["b"] * 50 + ["r9"] * 10}), [A],
                     POLICIES["research"])
    assert m.distance(v, cand) < 1e-3


def test_policy_compliance_no_small_categories_or_cells():
    r = np.random.default_rng(3)
    n = 3000
    labs = np.array([f"L{i}" for i in range(30)])
    p = np.r_[np.full(5, 0.18), np.full(25, 0.1 / 25)]
    df = pl.DataFrame({"a": labs[r.choice(30, n, p=p)], "b": labs[r.choice(30, n, p=p)]})
    for pol in (POLICIES["standard"], POLICIES["strict"]):
        f = M("univariate.frequencies").measure(df, [A], pol)
        counts = df["a"].value_counts()
        cmap = dict(zip(counts["a"].to_list(), counts["count"].to_list()))
        for lab, pr in zip(f["labels"], f["probs"]):
            if lab != OTHER:
                assert cmap[lab] >= pol.min_category_support
                assert pr * n >= pol.min_category_support * (1 - 1e-4)
        ct = M("bivariate.contingency").measure(df, [A, B], pol)
        json.dumps(ct)
        for la, lb, pr in ct["cells"]:
            assert pr * n >= pol.rare_cell_min * (1 - 1e-4)
            for lab, c in ((la, "a"), (lb, "b")):
                if lab != OTHER:
                    assert int((df[c] == lab).sum()) >= pol.min_category_support
        q = M("univariate.wasserstein").measure(pl.DataFrame({"x": r.normal(size=300)}), [X],
                                                pol)
        # each stored quantile summarises >= min_category_support rows
        assert len(q["quantiles"]) - 1 <= 300 // pol.min_category_support
        lo, hi = pol.tail_clip
        assert q["levels"][0] >= lo and q["levels"][-1] <= hi


@pytest.mark.parametrize("kind", ["bivariate.spearman", "bivariate.pearson",
                                  "bivariate.kendall", "bivariate.mutual_info"])
def test_numeric_correlations_monotone_under_decorrelation(kind):
    m = M(kind)
    ref = m.measure(corr_df(4000, 1, 0.8), [X, Y], POL)
    assert isinstance(ref, float) and ref > 0.1
    assert m.distance(ref, ref) == 0.0
    ds = [m.distance(ref, m.measure(corr_df(4000, 2, rho), [X, Y], POL))
          for rho in (0.8, 0.6, 0.3, 0.0)]
    assert ds[0] < 0.05
    assert all(d1 < d2 for d1, d2 in zip(ds, ds[1:])), ds


def test_spearman_known_answers_and_nulls():
    m = M("bivariate.spearman")
    x = np.arange(100.0)
    df = pl.DataFrame({"x": x, "y": x**3})
    assert m.measure(df, [X, Y], POL) == pytest.approx(1.0)
    assert m.measure(df.with_columns(-pl.col("y")), [X, Y], POL) == pytest.approx(-1.0)
    dfn = pl.DataFrame({"x": [1.0, 2.0, None, 4.0, 5.0, 6.0], "y": [1.0, 2.0, 3.0, None, 5.0, 6]})
    assert m.measure(dfn, [X, Y], POL) == pytest.approx(1.0)
    # constant column -> 0, not NaN
    assert m.measure(pl.DataFrame({"x": x, "y": np.ones(100)}), [X, Y], POL) == 0.0


@pytest.mark.parametrize("kind", ["bivariate.cramers_v", "bivariate.contingency",
                                  "bivariate.mutual_info"])
def test_categorical_association_monotone(kind):
    m = M(kind)
    ref = m.measure(cat_pair_df(5000, 1, 0.7), [A, B], POL)
    assert m.distance(ref, ref) == 0.0
    ds = [m.distance(ref, m.measure(cat_pair_df(5000, 2, dep), [A, B], POL))
          for dep in (0.7, 0.5, 0.25, 0.0)]
    assert ds[0] < 0.05
    assert all(d1 < d2 for d1, d2 in zip(ds, ds[1:])), ds


def test_cramers_v_known_answer():
    m = M("bivariate.cramers_v")
    v = m.measure(cat_pair_df(5000, 1, 1.0), [A, B], POL)
    assert v == pytest.approx(1.0)


def test_correlation_ratio_monotone_and_order_free():
    m = M("bivariate.correlation_ratio")
    ref = m.measure(catnum_df(5000, 1, 1.0), [G, Y], POL)
    assert ref == pytest.approx(m.measure(catnum_df(5000, 1, 1.0), [Y, G], POL))
    ds = [m.distance(ref, m.measure(catnum_df(5000, 2, e), [G, Y], POL))
          for e in (1.0, 0.6, 0.3, 0.0)]
    assert ds[0] < 0.05
    assert all(d1 < d2 for d1, d2 in zip(ds, ds[1:])), ds


def test_applies_to_rules():
    D = col("d", LT.DATETIME, "Datetime(time_unit='us', time_zone=None)")
    Bo = col("b", LT.BOOLEAN, "Boolean")
    sp, cv = METRICS.get("bivariate.spearman"), METRICS.get("bivariate.cramers_v")
    cr, mi = METRICS.get("bivariate.correlation_ratio"), METRICS.get("bivariate.mutual_info")
    assert sp.applies_to((X, D)) and sp.applies_to((X, Bo)) and not sp.applies_to((X, A))
    assert cv.applies_to((A, B)) and cv.applies_to((A, Bo)) and not cv.applies_to((A, X))
    assert cr.applies_to((A, X)) and cr.applies_to((X, A)) and not cr.applies_to((A, B))
    assert all(mi.applies_to(p) for p in ((X, Y), (A, B), (A, X), (Bo, D)))
    assert METRICS.get("univariate.frequencies").applies_to((Bo,))
    assert not METRICS.get("univariate.wasserstein").applies_to((A,))


def test_datetime_and_boolean_values():
    m = M("bivariate.pearson")
    n = 500
    r = np.random.default_rng(0)
    t = pl.Series("d", r.integers(0, 10**6, n)).cast(pl.Datetime("us"))
    D = col("d", LT.DATETIME, "Datetime(time_unit='us', time_zone=None)")
    df = pl.DataFrame({"d": t, "x": t.cast(pl.Int64).cast(pl.Float64) * 2.0})
    assert m.measure(df, [D, X], POL) == pytest.approx(1.0)
    Bo = col("b", LT.BOOLEAN, "String")
    dfb = pl.DataFrame({"b": ["yes", "no"] * 50, "x": [1.0, 0.0] * 50})
    assert abs(m.measure(dfb, [Bo, X], POL)) == pytest.approx(1.0)


def test_missing_rate_and_co_missing():
    mr = M("univariate.missing_rate")
    df = pl.DataFrame({"x": [None] * 100 + [1.0] * 900})
    v = mr.measure(df, [X], POL)
    assert v == pytest.approx(0.1)
    assert mr.distance(v, mr.measure(pl.DataFrame({"x": [1.0] * 1000}), [X], POL)) == \
        pytest.approx(0.1)
    cm = M("missingness.co_missing")
    r = np.random.default_rng(0)

    def mk(link):
        mx = r.random(5000) < 0.2
        my = np.where(r.random(5000) < link, mx, r.random(5000) < 0.2)
        return pl.DataFrame({"x": np.where(mx, np.nan, 1.0), "y": np.where(my, None, 1.0)})

    ref = cm.measure(mk(1.0), [X, Y], POL)
    json.dumps(ref)
    assert ref["both"] == pytest.approx(0.2, abs=0.02)
    ds = [cm.distance(ref, cm.measure(mk(lk), [X, Y], POL)) for lk in (1.0, 0.5, 0.0)]
    assert ds[0] < 0.03 < ds[1] < ds[2]
    # rare co-missing count is suppressed
    tiny = pl.DataFrame({"x": [None] * 3 + [1.0] * 997, "y": [None] * 3 + [1.0] * 997})
    assert cm.measure(tiny, [X, Y], POL)["both"] == 0.0


def test_metrics_drop_nulls():
    df = pl.DataFrame({"x": [1.0, 2.0, None, 3.0] * 100})
    full = pl.DataFrame({"x": [1.0, 2.0, 3.0] * 100})
    for k in ("univariate.wasserstein", "univariate.mean_std", "univariate.ks"):
        m = M(k)
        assert m.distance(m.measure(full, [X], POL), m.measure(df, [X], POL)) < 1e-9


def test_contingency_label_alignment():
    m = M("bivariate.contingency")
    d1 = pl.DataFrame({"a": ["x", "y"] * 100, "b": ["u", "v"] * 100})
    d2 = pl.DataFrame({"a": ["y", "x"] * 100, "b": ["v", "u"] * 100})
    assert m.distance(m.measure(d1, [A, B], POL), m.measure(d2, [A, B], POL)) == 0.0
    d3 = pl.DataFrame({"a": ["x", "z"] * 100, "b": ["u", "v"] * 100})
    assert m.distance(m.measure(d1, [A, B], POL), m.measure(d3, [A, B], POL)) == \
        pytest.approx(0.5)


# ---- multivariate (data-requiring) ------------------------------------------------------------


def mv_df(n, seed, shift=0.0, rho=0.7):
    r = np.random.default_rng(seed)
    z = r.normal(size=n)
    y = rho * z + np.sqrt(1 - rho**2) * r.normal(size=n)
    g = np.where(z + r.normal(size=n) > 0, "hi", "lo")
    return pl.DataFrame({"x": z + shift, "y": y, "g": g})


@pytest.mark.parametrize("kind", ["multivariate.energy", "multivariate.c2st"])
def test_multivariate_requires_data_and_monotone(kind):
    m = M(kind)
    assert METRICS.get(kind).requires_data is True
    cols = [X, Y, G]
    with pytest.raises(NotImplementedError):
        m.measure(mv_df(100, 0), cols, POL)
    ref = mv_df(3000, 1)
    same = m.compare_samples(ref, ref, cols, np.random.default_rng(0))
    assert same < 0.05
    ds = [m.compare_samples(ref, mv_df(3000, 2, shift=s), cols, np.random.default_rng(0))
          for s in (0.0, 0.3, 1.0)]
    assert ds[0] < 0.08
    assert ds[0] < ds[1] < ds[2], ds


def test_c2st_detects_categorical_shift():
    m = M("multivariate.c2st")
    r = np.random.default_rng(5)

    def mk(p):
        return pl.DataFrame({"g": np.where(r.random(3000) < p, "hi", "lo"),
                             "x": r.normal(size=3000)})

    ref = mk(0.5)
    d_same = m.compare_samples(ref, mk(0.5), [G, X], np.random.default_rng(0))
    d_shift = m.compare_samples(ref, mk(0.8), [G, X], np.random.default_rng(0))
    assert d_same < 0.08 < d_shift


# -- granularity (ADR-0007) -----------------------------------------------------------------


K = col("k", LT.DISCRETE, "Int64")


def amounts_df(n: int, seed: int) -> pl.DataFrame:
    """Zero-inflated, heaped, heavy-tailed integer amounts with thousands of distinct values."""
    r = np.random.default_rng(seed)
    x = np.rint(r.lognormal(7.6, 1.2, n))
    kind = r.random(n)
    heap = (kind >= 0.18) & (kind < 0.40)
    x[heap] = r.choice([1000.0, 1500.0, 2000.0, 3000.0, 5000.0, 10000.0], int(heap.sum()))
    x[kind < 0.18] = 0.0
    return pl.DataFrame({"k": x.astype(np.int64)})


def collapse(df: pl.DataFrame, bins: int = 100) -> pl.DataFrame:
    """Every value moved to the median of its percentile bin: all the quantiles stay where
    they are, but about a hundred values stand in for thousands (what a capped finite support
    does to a many-valued column)."""
    x = df["k"].to_numpy().astype(float)
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    out = x.copy()
    for b in np.unique(which):
        out[which == b] = np.median(x[which == b])
    return pl.DataFrame({"k": np.rint(out).astype(np.int64)})


def test_rarefied_distinct_known_answers():
    f = univariate.rarefied_distinct
    assert f(np.ones(1000), 100) == pytest.approx(100.0)          # all distinct: m of m
    assert f(np.array([500, 500]), 1) == pytest.approx(1.0)
    assert f(np.array([500, 500]), 10) == pytest.approx(2 - 2 * 0.5 ** 10, rel=0.02)
    assert f(np.array([3, 2, 1]), 6) == 3.0 and f(np.array([3, 2, 1]), 60) == 3.0
    # exact against the definition: P(value absent) = C(n - c, m) / C(n, m)
    from math import comb
    counts, m = np.array([7, 5, 3, 1, 1]), 4
    exact = sum(1 - comb(17 - c, m) / comb(17, m) for c in counts.tolist())
    assert f(counts, m) == pytest.approx(exact, rel=1e-12)
    # and against subsampling
    r = np.random.default_rng(0)
    x = r.zipf(1.6, 5000)
    c = np.unique(x, return_counts=True)[1]
    sim = np.mean([np.unique(r.choice(x, 500, replace=False)).size for _ in range(300)])
    assert f(c, 500) == pytest.approx(sim, rel=0.02)


def test_granularity_identical_and_independent_of_sample_size():
    m = M("univariate.granularity")
    ref = m.measure(amounts_df(24000, 1), [K], POL)
    json.dumps(ref)
    assert m.distance(ref, ref) == 0.0
    assert ref["sizes"] == [10, 100, 1000] and ref["atoms"][0] == 0.0
    assert set(ref["atoms"][:7]) == {0.0, 1000.0, 1500.0, 2000.0, 3000.0, 5000.0, 10000.0}
    # a fresh sample, and a four times smaller one (a holdout), are close
    assert m.distance(ref, m.measure(amounts_df(24000, 2), [K], POL)) < 0.04
    small = m.measure(amounts_df(6000, 3), [K], POL)
    assert small["sizes"] == [10, 100]
    assert m.distance(ref, small) < 0.05 and m.distance(small, ref) < 0.05


def test_granularity_makes_a_collapsed_support_obvious():
    """The failure the metric exists for: every quantile is right, but 100 values stand in for
    thousands (a distance near 0.5 against a tolerance of 0.05)."""
    m = M("univariate.granularity")
    real = amounts_df(24000, 1)
    fake = collapse(real)
    assert real["k"].n_unique() > 4000 and fake["k"].n_unique() <= 101
    assert np.quantile(fake["k"], [0.1, 0.5, 0.9]) == pytest.approx(
        np.quantile(real["k"], [0.1, 0.5, 0.9]), rel=0.05)
    assert M("univariate.ks").distance(M("univariate.ks").measure(real, [K], POL),
                                       M("univariate.ks").measure(fake, [K], POL)) < 0.05
    ref, cand = m.measure(real, [K], POL), m.measure(fake, [K], POL)
    assert m._distinct_distance(ref, cand) > 0.3
    assert m.distance(ref, cand) > 0.3 and m.default_tolerance == 0.05
    assert m.distance(m.measure(real.head(6000), [K], POL), cand) > 0.1    # also vs a holdout


def test_granularity_flags_a_missing_spike_and_ignored_rounding():
    m = M("univariate.granularity")
    r = np.random.default_rng(4)
    real = amounts_df(24000, 1)
    ref = m.measure(real, [K], POL)
    x = real["k"].to_numpy().astype(float)
    # the zeros spread over small values: the quantiles barely move, the spike is gone
    no_spike = np.where(x == 0, r.integers(1, 30, x.size), x)
    cand = m.measure(pl.DataFrame({"k": no_spike.astype(np.int64)}), [K], POL)
    assert m._atom_distance(ref, cand) > 0.15                    # the spike held 18% of the rows
    assert m.distance(ref, cand) > 0.15
    # a source recorded in hundreds against arbitrary integers
    hundreds = pl.DataFrame({"k": (np.rint(r.lognormal(9, 1, 20000) / 100) * 100).astype(np.int64)})
    integers = pl.DataFrame({"k": np.rint(r.lognormal(9, 1, 20000)).astype(np.int64)})
    a, b = m.measure(hundreds, [K], POL), m.measure(integers, [K], POL)
    shares = dict(zip(a["exponents"], a["round"]))
    assert shares[0] == shares[1] == shares[2] == 1.0 and shares[3] < 0.2
    assert m._round_distance(a, b) > 0.85 and m.distance(a, b) > 0.85
    # decimals: prices in cents against whole numbers
    cents = pl.DataFrame({"x": np.round(r.lognormal(3, 1, 20000), 2)})
    whole = pl.DataFrame({"x": np.round(r.lognormal(3, 1, 20000))})
    a, b = m.measure(cents, [X], POL), m.measure(whole, [X], POL)
    assert dict(zip(a["exponents"], a["round"]))[-2] == 1.0
    assert m._round_distance(a, b) > 0.85


def test_granularity_summary_is_policy_safe():
    m = M("univariate.granularity")
    r = np.random.default_rng(5)
    for pol in (POLICIES["standard"], POLICIES["strict"]):
        k = pol.min_category_support
        base = amounts_df(12000, 6)["k"].to_numpy().astype(float)
        rare = np.r_[np.full(k - 1, 4242.0), np.full(3, 700000.0), [123456789.0]]
        x = np.r_[base, rare]
        value = m.measure(pl.DataFrame({"k": x.astype(np.int64)}), [K], pol)
        json.dumps(value)
        support = dict(zip(*np.unique(x, return_counts=True)))
        assert len(value["atoms"]) <= 40 and len(value["atoms"]) == len(value["atom_shares"])
        assert all(support[a] >= k for a in value["atoms"])        # only supported values
        assert not {4242.0, 700000.0, 123456789.0} & set(value["atoms"])
        assert "123456789" not in json.dumps(value)
        assert all(v == round(v, 3) for v in value["distinct"])
        # a round share that would stand for a handful of rows is not reported
        shares = dict(zip(value["exponents"], value["round"]))
        n_nonzero = int((x != 0).sum())
        assert int(((x != 0) & (x % 100000 == 0)).sum()) < k and shares[5] == 0.0
        assert shares[0] == 1.0 and 0.0 < shares[3] < 1.0
        assert shares[3] * n_nonzero >= k
    # ... nor is the absence of a handful of rows: 3 odd values among multiples of ten
    tens = np.r_[r.integers(1, 5000, 4000) * 10.0, [7.0, 13.0, 101.0]]
    value = m.measure(pl.DataFrame({"k": tens.astype(np.int64)}), [K], POL)
    assert dict(zip(value["exponents"], value["round"]))[1] == 1.0


def test_granularity_applies_to_numbers_only_and_handles_degenerate_input():
    cls = METRICS.get("univariate.granularity")
    assert cls.applies_to((K,)) and cls.applies_to((X,))
    assert not cls.applies_to((A,)) and not cls.applies_to((col("t", LT.DATETIME, "Date"),))
    assert not cls.applies_to((col("b", LT.BOOLEAN, "Boolean"),)) and not cls.applies_to((X, Y))
    m = cls()
    empty = m.measure(pl.DataFrame({"x": pl.Series([None, None], dtype=pl.Float64)}), [X], POL)
    assert m.distance(empty, empty) == 0.0
    few = m.measure(pl.DataFrame({"x": [1.5, 2.5, 2.5, None]}), [X], POL)
    assert few["sizes"] == [] and few["atoms"] == []
    json.dumps([empty, few])
    assert m.distance(few, m.measure(num_df(5000, 1), [X], POL)) < 0.05   # nothing to compare
    cont = m.measure(num_df(5000, 1), [X], POL)
    assert cont["distinct"] == [1.0, 1.0] and cont["atoms"] == [] and max(cont["round"]) == 0.0
