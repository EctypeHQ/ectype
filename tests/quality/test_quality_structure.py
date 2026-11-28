"""The stored record is a function of stored counts (ADR-0027, section 4): a column with fewer
than m filled values is, for every check and status, an entirely empty column."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

import ectype

POLICIES = {"strict": 20, "standard": 10}


def _table(filled: int, n: int = 2000) -> pl.DataFrame:
    rng = np.random.default_rng(6)
    d = [None] * n
    x = [None] * n
    t = [None] * n
    for i in range(filled):
        d[i] = f"2024-01-{1 + i % 28:02d}"
        x[i] = float(i + 1)
        t[i] = f"word{i}"
    return pl.DataFrame({"g": rng.choice(list("abc"), n), "y": np.round(rng.normal(size=n), 3),
                         "d": pl.Series(d, dtype=pl.String).str.to_date(),
                         "x": pl.Series(x, dtype=pl.Float64), "t": pl.Series(t, dtype=pl.String)})


def _record(df: pl.DataFrame, policy: str) -> str:
    rec = ectype.Profiler(policy=policy, seed=0).fit(df).quality.to_dict()
    return json.dumps(rec, sort_keys=True)


@pytest.mark.parametrize("policy", sorted(POLICIES))
def test_a_few_values_in_empty_columns_change_nothing_stored(policy):
    m = POLICIES[policy]
    empty = _record(_table(0), policy)
    for k in (1, m - 1):
        assert _record(_table(k), policy) == empty, (policy, k)


def _days(moved: int, n_days: int = 30, per_day: int = 80) -> pl.DataFrame:
    """A daily table with one empty day (day 12); ``moved`` rows of day 20 moved into it."""
    rng = np.random.default_rng(4)
    day = np.repeat(np.arange(n_days), per_day)
    day = day[day != 12]
    day[np.flatnonzero(day == 20)[:moved]] = 12
    dates = pl.Series(np.datetime64("2024-03-01") + day.astype("timedelta64[D]")).cast(pl.Date)
    return pl.DataFrame({"day": dates, "y": np.round(rng.normal(size=day.size), 3)})


@pytest.mark.parametrize("policy", sorted(POLICIES))
def test_a_period_with_fewer_than_m_rows_reads_as_a_gap(policy):
    m = POLICIES[policy]
    empty = _record(_days(0), policy)
    for k in (1, m - 1):
        assert _record(_days(k), policy) == empty, (policy, k)
    cov = [f for f in json.loads(empty)["findings"] if f["check"] == "coverage_gaps"]
    assert cov and f"fewer than {m} rows" in cov[0]["text"], cov
