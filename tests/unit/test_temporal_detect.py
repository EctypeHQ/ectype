"""Temporal shape detection (M18) and the temporal generation contract."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest
from scipy.signal import lfilter

from ectype.errors import ProfilingError, ScenarioError
from ectype.temporal.contract import TemporalRequest, time_index
from ectype.temporal.detect import (
    detect_periods,
    detect_temporal_shape,
    infer_cadence,
    parse_duration,
)

D0 = dt.date(2021, 1, 1)


def _days(n: int, start: dt.date = D0) -> pl.Series:
    return pl.date_range(start, start + dt.timedelta(days=n - 1), "1d", eager=True)


def series_df(n: int = 300, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame({"day": _days(n), "sales": rng.normal(100, 5, n),
                         "flag": rng.integers(0, 2, n)})


def panel_df(n: int = 200, k: int = 6, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame({
        "store": np.repeat([f"s{i:02d}" for i in range(k)], n),
        "region": np.repeat(["north", "south"] * (k // 2), n),
        "day": pl.concat([_days(n)] * k),
        "sales": rng.normal(100, 5, n * k),
    })


def events_df(n: int = 600, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t = (np.cumsum(rng.exponential(90.0, n)) * 1e6).astype(np.int64) + 1_600_000_000_000_000
    return pl.DataFrame({"ts": pl.Series(t).cast(pl.Datetime("us")),
                         "amount": rng.gamma(2.0, 10.0, n),
                         "user": rng.integers(0, 300, n)})


def cross_df(n: int = 500, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame({"birth_date": pl.Series(rng.integers(-5000, 15000, n)).cast(pl.Date),
                         "income": rng.lognormal(10, 1, n),
                         "segment": rng.choice(["a", "b", "c"], n)})


# ---------------------------------------------------------------------------------------------
# shape detection
# ---------------------------------------------------------------------------------------------


def test_series_detected() -> None:
    s = detect_temporal_shape(series_df())
    assert s.shape == "series"
    assert s.time_col == "day" and s.entity_col is None
    assert s.cadence == "1d"
    assert s.regularity == 1.0 and s.n_gaps == 0 and s.n_duplicate_timestamps == 0
    assert s.confidence > 0.9


def test_series_with_gaps_and_unsorted_rows() -> None:
    df = series_df(400)
    keep = np.ones(400, bool)
    keep[[50, 51, 200, 300]] = False
    df = df.filter(pl.Series(keep)).sample(fraction=1.0, shuffle=True, seed=3)
    s = detect_temporal_shape(df)
    assert s.shape == "series"
    assert s.cadence == "1d"
    assert s.n_gaps == 3
    assert 0.98 < s.regularity < 1.0
    assert any("not in time order" in n for n in s.notes)


def test_hourly_and_monthly_cadence() -> None:
    h = pl.DataFrame({"t": pl.datetime_range(dt.datetime(2022, 1, 1), dt.datetime(2022, 1, 20),
                                             "1h", eager=True)})
    m = pl.DataFrame({"t": pl.date_range(D0, dt.date(2025, 12, 1), "1mo", eager=True)})
    q = pl.DataFrame({"t": pl.datetime_range(dt.datetime(2022, 1, 1),
                                             dt.datetime(2022, 1, 2), "15m", eager=True)})
    assert detect_temporal_shape(h).cadence == "1h"
    sm = detect_temporal_shape(m)
    assert sm.shape == "series" and sm.cadence == "1mo" and sm.regularity == 1.0
    assert detect_temporal_shape(q).cadence == "15m"


def test_panel_detected_and_entity_chosen() -> None:
    s = detect_temporal_shape(panel_df())
    assert s.shape == "panel"
    assert s.time_col == "day"
    assert s.entity_col == "store"          # "region" still has duplicate timestamps
    assert s.cadence == "1d"
    assert s.n_entities == 6
    assert s.n_duplicate_timestamps == 0
    assert s.confidence > 0.9


def test_panel_entity_override() -> None:
    s = detect_temporal_shape(panel_df(), entity_col="region")
    assert s.shape == "panel" and s.entity_col == "region"
    assert s.n_duplicate_timestamps > 0
    assert s.confidence < 0.7


def test_events_detected() -> None:
    s = detect_temporal_shape(events_df())
    assert s.shape == "events"
    assert s.time_col == "ts"
    assert s.cadence is None                # irregular: no meaningful cadence
    assert s.regularity < 0.3
    assert s.monotonicity == 1.0


def test_cross_sectional_with_dates() -> None:
    s = detect_temporal_shape(cross_df())
    assert s.shape == "cross_sectional"
    assert s.time_col == "birth_date"
    assert s.monotonicity < 0.7


def test_cross_sectional_without_dates() -> None:
    s = detect_temporal_shape(pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": list("abcd")}))
    assert s.shape == "cross_sectional" and s.time_col is None and s.confidence == 1.0


def test_time_column_auto_choice_and_override() -> None:
    df = series_df().with_columns(
        signup=pl.Series(np.random.default_rng(1).integers(0, 20000, 300)).cast(pl.Date))
    s = detect_temporal_shape(df)
    assert s.time_col == "day" and s.shape == "series"
    assert set(s.candidates) >= {"day", "signup"}
    s2 = detect_temporal_shape(df, time_col="signup")
    assert s2.time_col == "signup" and s2.shape == "cross_sectional"


def test_bad_overrides_raise() -> None:
    with pytest.raises(ProfilingError, match="not found"):
        detect_temporal_shape(series_df(), time_col="nope")
    with pytest.raises(ProfilingError, match="pl.Date or pl.Datetime"):
        detect_temporal_shape(series_df(), time_col="sales")


def test_shape_to_dict_is_plain() -> None:
    d = detect_temporal_shape(panel_df()).to_dict()
    assert d["shape"] == "panel" and isinstance(d["candidates"], dict)


def test_infer_cadence_duplicates() -> None:
    t = np.array([0, 0, 1, 2, 2, 3, 4, 5], dtype=np.int64) * 3_600_000_000
    c = infer_cadence(t)
    assert c.cadence == "1h" and c.n_duplicates == 2 and c.regularity == 1.0


# ---------------------------------------------------------------------------------------------
# period detection
# ---------------------------------------------------------------------------------------------


def test_detect_periods_daily_weekly_yearly() -> None:
    rng = np.random.default_rng(4)
    n = 1096
    t = np.arange(n)
    r = lfilter([1.0], [1.0, -0.6, -0.2], rng.normal(size=n + 100))[100:]
    y = 0.05 * t + 3 * np.cos(2 * np.pi * t / 7) + 8 * np.sin(2 * np.pi * t / 365.25) + r
    assert detect_periods(y, cadence="1d") == [7.0, 365.25]
    # unsnapped estimates are close to the truth
    raw = detect_periods(y)
    assert len(raw) == 2 and abs(raw[0] - 7) < 0.1 and abs(raw[1] - 365.25) < 15
    # pure red noise: no periods
    assert detect_periods(r, cadence="1d") == []


def test_detect_periods_drops_harmonics() -> None:
    t = np.arange(24 * 60)
    prof = np.where(t % 24 < 6, 5.0, 0.0)       # square wave: many harmonics of 24
    rng = np.random.default_rng(0)
    assert detect_periods(prof + rng.normal(0, 0.5, t.size), cadence="1h") == [24.0]


# ---------------------------------------------------------------------------------------------
# contract
# ---------------------------------------------------------------------------------------------


def test_request_defaults_and_resolution() -> None:
    r = TemporalRequest(periods=30)
    assert r.mode == "new_period" and r.count_policy == "fixed" and r.n_entities is None
    assert r.n_periods() == 30
    assert r.with_entities(4).n_entities == 4          # None: as many as the source
    assert r.with_entities(None).n_entities == 1       # model without entities
    assert TemporalRequest(periods=3, n_entities=2).with_entities(4).n_entities == 2
    with pytest.raises(ScenarioError, match="defaults to the source"):
        TemporalRequest(n_rows=25).with_entities(2)
    assert TemporalRequest(n_rows=60, n_entities=3).n_periods() == 20
    assert TemporalRequest(mode="resample").n_periods(default=7) == 7
    idx = TemporalRequest(start=D0, end=dt.date(2021, 1, 10), freq="1d").index(D0, "1d")
    assert idx.len() == 10 and idx.dtype == pl.Date


def test_request_consistent_fixed_count() -> None:
    r = TemporalRequest(start=D0, end=dt.date(2021, 1, 10), freq="1d", n_rows=30, n_entities=3)
    assert r.n_rows == 30


@pytest.mark.parametrize("kwargs, match", [
    ({"periods": 10, "n_rows": 25, "n_entities": 1}, "conflicts with periods x n_entities"),
    ({"periods": 10, "n_rows": 30, "n_entities": 2}, "conflicts with periods x n_entities"),
    ({"n_rows": 25, "n_entities": 2}, "not a multiple"),
    ({"start": D0, "end": dt.date(2021, 1, 10), "freq": "1d", "periods": 5}, "spans 10 periods"),
    ({"start": D0, "end": dt.date(2021, 1, 10), "freq": "1d", "n_rows": 11, "n_entities": 1},
     "conflicts with 10 periods"),
    ({"start": dt.date(2021, 2, 1), "end": D0, "periods": 3}, "before start"),
    ({"end": D0, "periods": 3}, "requires 'start'"),
    ({"periods": 3, "freq": "1 day"}, "invalid duration"),
    ({"periods": 3, "freq": "0d"}, "must be positive"),
    ({"count_policy": "natural", "n_rows": 10}, "contradicts count_policy"),
    ({}, "needs a length"),
    ({"periods": 0}, "periods"),
    ({"periods": 5, "mode": "forecast"}, "mode"),
    ({"periods": 5, "bogus": 1}, "bogus"),
])
def test_request_rejects_inconsistent(kwargs: dict, match: str) -> None:
    with pytest.raises(ScenarioError, match=match):
        TemporalRequest(**kwargs)


def test_resample_needs_no_length() -> None:
    assert TemporalRequest(mode="resample").periods is None


def test_time_index_calendar_and_subday() -> None:
    m = time_index(dt.datetime(2021, 1, 31), "1mo", periods=4)
    assert [d.month for d in m.to_list()] == [1, 2, 3, 4]
    h = time_index(D0, "6h", periods=5)
    assert h.dtype == pl.Datetime("us") and h[-1] == dt.datetime(2021, 1, 2)
    assert time_index(D0, "1d", end=dt.date(2021, 1, 3)).len() == 3


def test_parse_duration() -> None:
    assert parse_duration("2h30m") == [(2, "h"), (30, "m")]
    with pytest.raises(ValueError):
        parse_duration("2 hours")
