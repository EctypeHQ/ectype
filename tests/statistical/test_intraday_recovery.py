"""Generated timestamps keep the structure of their time of day (ADR-0018).

A fabricated table with a known day: trips that start at the two peaks of a working day and
across the middle of the day at weekends, 30% of the start times rounded to the quarter hour
by the person who wrote them down, every value on whole seconds; the end of each trip a gamma
duration later (the planner models it as ``start + gap``); a booking date stored as a
timestamp at midnight; and a clock time written as ``HHMM`` with 20% of the values on the half
hour. "Before" is the same fingerprint without its ``model.intraday`` specs, so the two
outputs differ by this change only.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.generation.generator import Generator
from ectype.profiler import Profiler

pytestmark = pytest.mark.slow

N = 20_000
T0 = np.datetime64("2024-01-01T00:00:00", "us")          # a Monday
HEAP = 0.30
HALF_HOUR = 0.20


def _table(n: int, seed: int) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    days = r.integers(0, 182, n)
    weekend = np.mod(days, 7) >= 5
    peak = np.where(r.random(n) < 0.5, r.normal(8.5, 1.0, n), r.normal(17.5, 1.2, n))
    hour = np.where(weekend, r.normal(13.5, 2.5, n), peak)
    sec = np.clip(hour * 3600, 0, 86_399).astype(np.int64)
    heaped = r.random(n) < HEAP
    sec = np.where(heaped, (np.rint(sec / 900) * 900).astype(np.int64) % 86_400, sec)
    start = T0 + days.astype("timedelta64[D]") + sec.astype("timedelta64[s]")
    gap = r.gamma(2.0, 400.0, n).astype(np.int64) + 30
    minutes = np.clip(r.normal(13 * 60, 180, n), 0, 1439).astype(np.int64)
    minutes = np.where(r.random(n) < HALF_HOUR, minutes // 30 * 30, minutes)
    return pl.DataFrame({
        "start": start.astype("datetime64[us]"),
        "end": (start + gap.astype("timedelta64[s]")).astype("datetime64[us]"),
        "booked": (T0 + r.integers(0, 365, n).astype("timedelta64[D]")).astype(
            "datetime64[us]"),
        "clock": minutes // 60 * 100 + minutes % 60,
        "amount": np.round(r.lognormal(3.0, 1.0, n), 2),
    })


def _tv(a: np.ndarray, b: np.ndarray, bins: int) -> float:
    pa = np.bincount(a, minlength=bins) / a.size
    pb = np.bincount(b, minlength=bins) / b.size
    return float(0.5 * np.abs(pa - pb).sum())


def _hour(s: pl.Series) -> np.ndarray:
    return s.dt.hour().cast(pl.Int64).to_numpy()


def _week_hour(s: pl.Series) -> np.ndarray:
    return ((s.dt.weekday().cast(pl.Int64) - 1) * 24 + s.dt.hour().cast(pl.Int64)).to_numpy()


def _quarter(s: pl.Series) -> float:
    return float(((s.dt.minute() % 15 == 0) & (s.dt.second() == 0)).mean() or 0.0)


@pytest.fixture(scope="module")
def runs() -> dict[str, pl.DataFrame]:
    src = _table(N, seed=0)
    hold = _table(N, seed=99)
    fp = Profiler(seed=0).fit(src)
    plain = fp.copy()
    plain.manifest.model.intraday = []
    return {"source": src, "holdout": hold, "fp": fp,                     # type: ignore[dict-item]
            "after": Generator(fp).generate(N, seed=1),
            "before": Generator(plain).generate(N, seed=1)}


def test_what_is_found(runs):
    specs = {s.column: s for s in runs["fp"].manifest.model.intraday}
    start = specs["start"]
    assert start.step == 1_000_000 and start.slots == 7
    (level, weight), = start.levels
    assert level == 900 * 1_000_000 and abs(weight - HEAP) < 0.02
    assert specs["booked"].step == 86_400 * 1_000_000
    assert specs["end"].base == "start"
    (lv, w), = specs["clock"].levels
    assert lv == 30 and abs(w - HALF_HOUR) < 0.02


def test_the_shape_of_the_day_is_recovered(runs):
    src, hold, before, after = (runs[k] for k in ("source", "holdout", "before", "after"))
    for c in ("start", "end"):
        noise = _tv(_hour(src[c]), _hour(hold[c]), 24)
        assert _tv(_hour(src[c]), _hour(before[c]), 24) > 0.2
        assert _tv(_hour(src[c]), _hour(after[c]), 24) < noise + 0.02
        wnoise = _tv(_week_hour(src[c]), _week_hour(hold[c]), 168)
        assert _tv(_week_hour(src[c]), _week_hour(after[c]), 168) < wnoise + 0.03


def test_heaping_step_and_midnight_are_recovered(runs):
    src, before, after = runs["source"], runs["before"], runs["after"]
    assert abs(_quarter(after["start"]) - _quarter(src["start"])) < 0.02
    assert _quarter(before["start"]) < 0.01
    assert abs(_quarter(after["end"]) - _quarter(src["end"])) < 0.01
    for c in ("start", "end", "booked"):
        assert (after[c].dt.microsecond() == 0).all()
        assert (before[c].dt.microsecond() == 0).mean() < 0.05
    assert (after["booked"].dt.hour() == 0).all() and (after["booked"].dt.minute() == 0).all()
    clock = after["clock"].to_numpy()
    assert np.all(clock % 100 < 60) and clock.min() >= 0 and clock.max() <= 2359
    assert np.mean(before["clock"].to_numpy() % 100 >= 60) > 0.05       # 7.8% here
    half = np.mean(clock % 100 % 30 == 0)
    real = np.mean(src["clock"].to_numpy() % 100 % 30 == 0)
    assert abs(half - real) < 0.03


def test_durations_and_order_are_kept(runs):
    src, before, after = runs["source"], runs["before"], runs["after"]

    def dur(df: pl.DataFrame) -> np.ndarray:
        return (df["end"] - df["start"]).dt.total_seconds().to_numpy()

    assert (dur(after) >= 0).all()
    levels = [0.05, 0.25, 0.5, 0.75, 0.95]
    q_src, q_before, q_after = (np.quantile(dur(x), levels) for x in (src, before, after))
    # the gap the model drew is kept up to the step: the trips are as long as before
    assert np.all(np.abs(q_after - q_before) <= 2.0)
    assert np.all(np.abs(q_after - q_src) / q_src < 0.08)
    # the date part is the model's: same days as before the change
    assert np.array_equal(after["booked"].dt.date().to_numpy(),
                          before["booked"].dt.date().to_numpy())
    assert np.array_equal(after["start"].dt.date().to_numpy(),
                          before["start"].dt.date().to_numpy())
