"""Regression tests for reviewed bugs in marginals, vines, univariate/structural/constraint
profiling, disclosure clipping and the profiler front end."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ectype.errors import ProfilingError
from ectype.fingerprint.disclosure import (
    clip_bounds,
    quantile_levels,
    resolve_policy,
    support_clip_levels,
)
from ectype.generation.generator import Generator
from ectype.io.values import numeric_rule, numeric_style
from ectype.models import marginals as M
from ectype.models.base import marginal_from_spec
from ectype.models.vines import pair_h, pair_hinv
from ectype.profiler import Profiler
from ectype.profiling.constraints import suggest_constraints
from ectype.profiling.structural import (
    NUMERIC_PARSE,
    NUMERIC_PARSE_PERCENT,
    parse_numeric_strings,
    profile_structure,
)
from ectype.profiling.univariate import fit_categorical, fit_marginal
from ectype.types import LogicalType, Role

# --- 1. rare boolean levels / pooled diagnostic -------------------------------------------------


def test_rare_boolean_level_is_raised_to_support_minimum():
    pol = resolve_policy("strict")
    flag = np.zeros(500, bool)
    flag[17] = True
    s = pl.Series("flag", flag)
    col = profile_structure(pl.DataFrame({"flag": s}), policy=pol)[0]
    # one True is fewer than the minimum: none, so the flag is the constant False it then is
    # (ADR-0031; before, its count was raised to the support minimum)
    assert col.role == "constant"


def test_common_boolean_unchanged():
    s = pl.Series("flag", np.arange(1000) % 4 == 0)
    col = profile_structure(pl.DataFrame({"flag": s}), policy="standard")[0]
    m = fit_categorical(s, col, "standard")
    assert m.probs.tolist() == pytest.approx([0.75, 0.25])
    assert m.n_pooled == 0


def test_pooled_categories_diagnostic_populated():
    rng = np.random.default_rng(4)
    n = 2000
    city = np.array([f"city{int(i)}" for i in np.floor(rng.pareto(1.2, n) * 3)])
    flag = np.zeros(n, bool)
    flag[3] = True
    fp = Profiler("standard", seed=0, suggest_constraints=False).fit(
        pl.DataFrame({"city": city, "flag": flag, "x": rng.normal(size=n)}))
    pooled = fp.manifest.disclosure_diagnostics.pooled_categories
    assert pooled.get("city", 0) > 0
    assert "flag" not in pooled           # one True is none: the flag is a constant (ADR-0031)


# --- 2. natural support of non-negative columns -------------------------------------------------


def test_nonnegative_column_with_zeros_never_negative():
    rng = np.random.default_rng(7)
    x = np.round(rng.exponential(50.0, 20000), 2)
    x[:3] = 0.0
    df = pl.DataFrame({"amount": x, "z": rng.normal(size=x.size)})
    for pol in ("standard", "strict"):
        fp = Profiler(policy=pol, seed=0, suggest_constraints=False).fit(df)
        syn = Generator.from_fingerprint(fp).generate(20000, seed=1)
        assert syn["amount"].min() >= 0.0


def test_gamma_and_lognormal_shift_nonnegative():
    pol = resolve_policy("standard")
    rng = np.random.default_rng(3)
    x = rng.exponential(1.0, 5000) + 0.5
    for cls in (M.GammaMarginal, M.LognormalMarginal):
        m = cls.fit(x, policy=pol)
        loc = m.params().get("loc", m.params().get("shift"))
        assert loc >= 0.0
        assert m.ppf(np.array([1e-12])).min() >= 0.0
    with pytest.raises(ValueError):
        M.GammaMarginal.fit(np.r_[0.0, x], policy=pol)   # exact zero: no valid loc >= 0


def test_normal_ppf_respects_natural_bounds_and_round_trips():
    from ectype.fingerprint.core import ArrayStore

    m = M.NormalMarginal.fit(np.random.default_rng(0).uniform(0, 3, 500), policy="standard")
    assert m.ppf(np.array([1e-12, 0.5])).min() >= 0.0
    store = ArrayStore()
    back = M.NormalMarginal.from_spec(m.to_spec(store, "m."), store)
    assert back.lower_bound == 0.0 and math.isinf(back.upper_bound)
    unbounded = M.NormalMarginal.fit(np.random.default_rng(0).normal(size=500))
    assert "lower_bound" not in unbounded.to_spec(store, "u.").params


def test_uniform_support_nonnegative():
    x = np.random.default_rng(1).uniform(0, 10, 300)
    m = M.UniformMarginal.fit(x, policy="standard")
    assert m.lo >= 0.0


# --- 3. small-table clip bounds ----------------------------------------------------------------


def test_small_table_clip_bounds_keep_support_beyond():
    pol = resolve_policy("standard")
    rng = np.random.default_rng(9)
    x = np.round(rng.lognormal(11, 0.5, 40), 0)
    x[0] = 2_450_000.0
    lo, hi = clip_bounds(x, pol)
    s = np.sort(x)
    assert hi < 1_000_000
    assert np.sum(x > hi) >= pol.min_category_support - 1
    assert hi in s and lo in s                       # order statistics, not interpolated


def test_large_table_clip_bounds_unchanged():
    pol = resolve_policy("standard")
    x = np.random.default_rng(0).normal(size=5000)
    lo, hi = clip_bounds(x, pol)
    assert lo == pytest.approx(np.quantile(x, 0.005), rel=1e-5)
    assert hi == pytest.approx(np.quantile(x, 0.995), rel=1e-5)
    assert support_clip_levels(5000, pol) == pol.tail_clip
    assert quantile_levels(5000, pol)[0] == pol.tail_clip[0]


def test_small_table_quantile_levels_widened():
    pol = resolve_policy("standard")
    lv = quantile_levels(150, pol)
    assert lv[0] == pytest.approx(10 / 150) and lv[-1] == pytest.approx(1 - 10 / 150)
    research = resolve_policy("research")
    assert support_clip_levels(40, research) == (0.0, 1.0)


# --- 4. negative binomial shift ---------------------------------------------------------------


def test_negbinom_shift_does_not_reveal_minimum():
    rng = np.random.default_rng(3)
    x = (rng.negative_binomial(3, 0.2, 5000) + 123457).astype(float)
    for name in ("standard", "strict"):
        nb = M.NegBinomMarginal.fit(x, policy=name)
        assert nb.shift <= x.min()
        assert nb.shift % 10 == 0 and nb.shift != x.min()
    counts = rng.negative_binomial(3, 0.2, 5000).astype(float)
    assert M.NegBinomMarginal.fit(counts, policy="standard").shift == 0.0


# --- 5. structural typing ---------------------------------------------------------------------


def _types(df: pl.DataFrame) -> dict:
    return {c.name: c for c in profile_structure(df, policy="standard")}


def test_sorted_measurement_is_not_identifier():
    rng = np.random.default_rng(0)
    price = np.sort(rng.integers(100, 10_000_000, 5000))
    cols = _types(pl.DataFrame({"price_sorted": price, "row_id": np.arange(5000) * 7 + 3}))
    assert cols["price_sorted"].role == Role.FEATURE
    assert cols["row_id"].role == Role.IDENTIFIER


def test_numeric_strings_parse_as_numbers():
    rng = np.random.default_rng(0)
    n = 3000
    df = pl.DataFrame({
        "pct": [f"{v:.1f}%" for v in rng.uniform(0, 100, n)],
        "num": [("N/A" if rng.random() < .05 else f"{v:.2f}") for v in rng.normal(50, 10, n)],
        "mixed": [("abc" if i == 5 else f"{v:.2f}") for i, v in enumerate(rng.normal(size=n))],
    })
    cols = _types(df)
    assert cols["pct"].logical_type == LogicalType.CONTINUOUS
    assert cols["pct"].pattern == NUMERIC_PARSE_PERCENT
    # the parse rule, then the written form (ADR-0022): missing values are written "N/A"
    assert numeric_rule(cols["num"].pattern) == NUMERIC_PARSE
    assert numeric_style(cols["num"].pattern)[2] == "N/A"
    assert cols["num"].null_fraction > 0.02
    assert cols["num"].physical_dtype == "String"
    # one "abc" is fewer than the minimum: an empty cell of a numeric column (ADR-0031)
    assert cols["mixed"].pattern == NUMERIC_PARSE
    s = pl.Series([" 1.5", "N/A", None, "2%", "-", "null"])
    assert parse_numeric_strings(s, NUMERIC_PARSE_PERCENT).to_list() == [1.5, None, None, 2.0,
                                                                          None, None]


def test_zip_codes_are_categorical_or_hinted():
    rng = np.random.default_rng(0)
    zips = rng.choice(np.arange(1000, 99999), 400)
    df = pl.DataFrame({"zip_str": [f"{z:05d}" for z in rng.choice(zips, 5000)],
                       "zip_int": rng.choice(zips, 5000)})
    cols = _types(df)
    assert cols["zip_str"].logical_type == LogicalType.CATEGORICAL
    assert cols["zip_str"].role == Role.FEATURE
    assert any("categorical" in n for n in cols["zip_int"].notes)


def test_string_boolean_records_source_labels():
    cols = _types(pl.DataFrame({"f": ["Y", "N", "N", "Y"] * 10,
                                "g": ["false", "TRUE"] * 20}))
    assert cols["f"].bool_labels == ("N", "Y")
    assert cols["g"].bool_labels == ("false", "TRUE")


# --- 6. bound confidence ----------------------------------------------------------------------


def test_bound_not_high_confidence_when_population_violates_it():
    confs = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        df = pl.DataFrame({"amount": np.round(rng.lognormal(2.5, 1, 300), 2)})
        cols = profile_structure(df, policy="standard")
        confs += [s.confidence for s in suggest_constraints(df, cols, "standard", seed=0)
                  if s.expression == "amount >= 1"]
    assert all(c < 0.99 for c in confs)


def test_true_bound_on_large_table_is_high_confidence():
    rng = np.random.default_rng(0)
    df = pl.DataFrame({"amount": np.round(rng.exponential(10.0, 20000), 2) + 0.01})
    cols = profile_structure(df, policy="standard")
    sug = {s.expression: s for s in suggest_constraints(df, cols, "standard", seed=0)}
    # fewer violating rows than the minimum are none: an exact rule reads as exact (ADR-0031),
    # and its text says it may have fewer than the minimum of exceptions
    assert sug["amount > 0"].confidence >= 0.99
    assert "all but fewer than 10" in sug["amount > 0"].evidence["description"]


# --- 7. profiler edge tables ------------------------------------------------------------------


def test_single_row_table_is_profiling_error():
    with pytest.raises(ProfilingError, match="row"):
        Profiler(seed=0).fit(pl.DataFrame({"a": [1.5], "b": ["x"]}))


def test_mixed_object_pandas_column():
    df = pd.DataFrame({"m": [1, "two", 3.0, None] * 30, "x": np.arange(120.0)})
    fp = Profiler(seed=0).fit(df)
    syn = Generator.from_fingerprint(fp).generate(10, seed=1)
    assert syn.height == 10


def test_float_nan_is_missing():
    rng = np.random.default_rng(4)
    n = 5000
    x = rng.normal(size=n)
    y = np.where(x > 0.8, np.nan, 0.6 * x + 0.8 * rng.normal(size=n))
    fp = Profiler(seed=0, suggest_constraints=False).fit(pl.DataFrame({"x": x, "y": y}))
    syn = Generator.from_fingerprint(fp).generate(n, seed=2)
    miss = (syn["y"].is_null() | syn["y"].is_nan()).to_numpy()
    hi = (syn["x"] > 0.8).to_numpy()
    assert miss[hi].mean() > 0.5 > miss[~hi].mean()


# --- 8. datetime range ------------------------------------------------------------------------


def test_synthetic_dates_stay_near_source_range():
    rng = np.random.default_rng(4)
    n = 20000
    d0 = date(2020, 1, 1)
    days = [d0 + timedelta(days=int(v)) for v in rng.integers(0, 1500, n)]
    df = pl.DataFrame({"day": days, "x": rng.normal(size=n)})
    fp = Profiler(seed=0, suggest_constraints=False).fit(df)
    syn = Generator.from_fingerprint(fp).generate(n, seed=2)
    assert syn["day"].min() >= d0 - timedelta(days=30)
    assert syn["day"].max() <= df["day"].max() + timedelta(days=30)


def test_bounded_empirical_tails_truncated():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 5000)
    col = profile_structure(pl.DataFrame({"p": x}), policy="standard")[0]
    m, _ = fit_marginal(x, col, "standard", rng, candidates=["empirical"])
    s = m.ppf(np.array([1e-12, 1 - 1e-12]))
    assert s[0] >= 0.0 and s[1] <= 1.0


# --- 9. Frank h-inverse -----------------------------------------------------------------------


@pytest.mark.parametrize("theta", [30.0, -30.0, 5.0, 0.3])
def test_frank_hinv_precise(theta):
    p = np.random.default_rng(3).uniform(0.001, 0.999, 5000)
    v = np.random.default_rng(4).uniform(0.001, 0.999, 5000)
    back = pair_h("frank", 0, pair_hinv("frank", 0, p, v, theta, 0.0), v, theta, 0.0)
    assert np.max(np.abs(back - p)) < 1e-10


def test_marginal_spec_round_trip_unaffected():
    fp = Profiler(seed=0, suggest_constraints=False).fit(
        pl.DataFrame({"a": np.random.default_rng(0).uniform(0, 5, 400)}))
    spec = fp.manifest.model.marginals["a"]
    m = marginal_from_spec(spec, fp.arrays)
    assert m.ppf(np.array([1e-12])).min() >= 0.0
