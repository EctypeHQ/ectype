"""A season that is a short peak (a holiday) is found on three or four cycles (0.3.3).

Up to 0.3.2 ``detect_periods`` compared a period's FFT peak with the bins beside it, where a
short peak's own harmonics lie, and found no season in weekly sales with a holiday peak."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.temporal.detect import _fft_periods, detect_periods, whole_fractions
from ectype.temporal.panel import PanelModel

YEAR = 52.1775
SHAPES = {
    "smooth": lambda w: np.sin(2 * np.pi * w / 52),
    "holiday": lambda w: np.exp(-0.5 * ((w - 49) / 1.5) ** 2),
    "holiday and spring": lambda w: (np.exp(-0.5 * ((w - 49) / 1.5) ** 2)
                                     + 0.9 * np.exp(-0.5 * ((w - 23) / 6) ** 2)),
    "five-week step": lambda w: (w >= 47) * 0.65,
}


def _ar(rng: np.random.Generator, n: int, phi: float, sd: float = 1.0) -> np.ndarray:
    e = rng.normal(0, sd, n + 100)
    y = np.zeros(n + 100)
    for i in range(1, n + 100):
        y[i] = phi * y[i - 1] + e[i]
    return y[100:]


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("n", [156, 207, 260])
def test_a_yearly_season_is_found_whatever_its_shape(shape: str, n: int) -> None:
    for seed in range(5):
        y = SHAPES[shape](np.arange(n) % 52) + _ar(np.random.default_rng(seed), n, 0.5, 0.02)
        assert detect_periods(y, cadence="1w", max_periods=2) == [YEAR]


def test_a_yearly_peak_in_daily_data_beside_a_weekly_pattern() -> None:
    t = np.arange(4 * 365)
    peak = 6 * np.exp(-0.5 * (((t % 365.25) - 340) / 9) ** 2)
    y = peak + 1.0 * np.sin(2 * np.pi * t / 7) + _ar(np.random.default_rng(1), t.size, 0.3, 0.4)
    assert detect_periods(y, cadence="1d") == [7.0, 365.25]


def test_a_daily_pattern_is_not_taken_for_a_weekly_one() -> None:
    t = np.arange(24 * 7 * 8)
    y = np.where(t % 24 == 9, 5.0, 0.0) + np.random.default_rng(0).normal(0, 0.5, t.size)
    assert detect_periods(y, cadence="1h") == [24.0]


@pytest.mark.parametrize("kind, limit", [("noise", 2), ("ar", 6), ("trend", 1), ("shift", 11)])
def test_series_without_a_season_stay_without_one(kind: str, limit: int) -> None:
    """No more finds in 200 series than 0.3.2 has on the same ones (``limit``)."""
    n, found = 208, 0
    u = np.arange(n) / n
    for seed in range(200):
        rng = np.random.default_rng([seed, 5])
        y = {"noise": lambda: rng.normal(size=n), "ar": lambda: _ar(rng, n, 0.5),
             "trend": lambda: 30 * u ** 2 + rng.normal(size=n),
             "shift": lambda: 8.0 * (u > rng.uniform(0.15, 0.85)) + _ar(rng, n, 0.5)}[kind]()
        found += bool(detect_periods(y, cadence="1w", max_periods=2))
    assert found <= limit


def test_the_same_series_gives_the_same_answer() -> None:
    y = SHAPES["holiday"](np.arange(207) % 52) + _ar(np.random.default_rng(3), 207, 0.4, 0.2)
    assert len({tuple(detect_periods(y, cadence="1w")) for _ in range(3)}) == 1


@pytest.mark.parametrize("y", [np.zeros(208), np.ones(208), np.arange(208.0),
                               np.r_[np.zeros(200), 1e9, np.zeros(7)], np.full(208, np.nan)])
def test_degenerate_series_have_no_season(y: np.ndarray) -> None:
    assert detect_periods(y, cadence="1w") == []


def test_a_panel_keeps_its_holiday() -> None:
    rng = np.random.default_rng(0)
    n, weeks = 80, 207
    w = np.arange(weeks) % 52
    days = [dt.date(2022, 1, 3) + dt.timedelta(weeks=int(i)) for i in range(weeks)]
    df = pl.concat([pl.DataFrame({
        "store": [f"S{e:03d}"] * weeks, "week": days,
        "sales": np.exp(rng.normal(7.8, 1.0) + SHAPES["holiday"](w)
                        + _ar(rng, weeks, 0.4, 0.3)).round(2)}) for e in range(n)])
    fp = ectype.Profiler(seed=1, temporal={"time_col": "week", "entity_col": "store",
                                           "value_cols": ["sales"]}).fit(df)
    assert fp.manifest.temporal.model_dump()["periods"] == [pytest.approx(YEAR, rel=0.01)]
    out = ectype.generate_temporal(fp, mode="resample", count_policy="natural", seed=3)

    def lift(d: pl.DataFrame) -> float:
        total = d.group_by("week").agg(pl.col("sales").sum()).sort("week")["sales"].to_numpy()
        k = np.arange(total.size) % 52
        return float(total[(k >= 48) & (k <= 50)].mean() / total[(k >= 27) & (k <= 38)].mean())

    assert lift(df) > 2.0
    assert lift(out) == pytest.approx(lift(df), rel=0.25)


@pytest.mark.parametrize("n, period, cadence", [(156, 52, "1w"), (208, 52, "1w"),
                                                (60, 12, "1mo"), (96, 12, "1mo")])
def test_fewer_rows_than_the_minimum_make_no_season(n: int, period: int, cadence: str) -> None:
    """Nine extreme values on the same steps of every cycle, with a minimum of ten (ADR-0031)."""
    cycles = n // period
    at = [c * period + period - 3 + j for c in range(cycles) for j in range(9 // cycles)]
    unguarded = guarded = 0
    for seed in range(40):
        y = np.random.default_rng([seed, n]).standard_t(4, n)
        y[at] = 8.0
        known = {"1w": YEAR, "1mo": 12.0}[cadence]
        unguarded += known in detect_periods(y, cadence=cadence)
        guarded += known in detect_periods(y, cadence=cadence, min_rows=10)
    assert unguarded > 0          # the plant is one the test without a minimum takes
    # (up to 0.3.3 the FFT's own finds had no guard: 11 of the 40 monthly series of 96 steps)
    assert guarded <= 1


@pytest.mark.parametrize("n, period, cadence", [(60, 12.0, "1mo"), (96, 12.0, "1mo"),
                                                (120, 7.0, "1d"), (208, YEAR, "1w")])
@pytest.mark.parametrize("min_rows", [10, 20])
def test_a_season_of_many_rows_stands_without_the_strongest(n: int, period: float, cadence: str,
                                                            min_rows: int) -> None:
    """The guard costs the FFT at most 2 finds in 40 of a season that every step shows."""
    before = after = 0
    for seed in range(40):
        rng = np.random.default_rng([seed, n])
        y = (3.0 if n == 60 else 2.0) * np.sin(2 * np.pi * np.arange(n) / period) + rng.standard_t(4, n)
        before += period in _fft_periods(y, max_periods=3, cadence=cadence, min_cycles=2.0,
                                         threshold=25.0)
        after += period in detect_periods(y, cadence=cadence, min_rows=min_rows)
    assert before >= 28
    assert after >= before - 2


@pytest.mark.parametrize("entities", [12, 30])
def test_planted_rows_make_no_season_in_a_panel_and_a_holiday_does(entities: int) -> None:
    weeks = 156
    days = [dt.date(2022, 1, 3) + dt.timedelta(weeks=i) for i in range(weeks)]
    peak = np.exp(SHAPES["holiday"](np.arange(weeks) % 52))

    def periods(y: np.ndarray) -> list[float]:
        df = pl.DataFrame({"e": np.repeat([f"E{i:03d}" for i in range(entities)], weeks),
                           "w": days * entities, "y": y.ravel()})
        return PanelModel().fit(df, "w", "e", ["y"], policy="standard", seed=1).periods

    for seed in range(6):
        rng = np.random.default_rng([seed, entities])
        y = np.exp(rng.normal(7, 1, (entities, 1)) + rng.normal(0, 0.3, (entities, weeks)))
        z = y.copy()
        for q in range(9):
            z[q // 3 if seed % 2 else 0, 49 + q % 3 + 52 * (q // 3)] = 1e9
        assert periods(z) == []
        assert periods(y * peak) == [pytest.approx(YEAR, rel=0.01)]


@pytest.mark.parametrize("december", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("n", [60, 96, 128])
def test_a_quarter_is_kept_beside_a_year(december: float, n: int) -> None:
    """Quarterly filers with a higher December: the yearly season does not take the quarter's
    place."""
    w = np.arange(n) % 12
    for seed in range(5):
        y = 6 * ((w % 3 == 2) + december * (w == 11)) + _ar(np.random.default_rng(seed), n, 0.3)
        assert any(abs(p - 3.0) < 0.05 for p in detect_periods(y, cadence="1mo"))


def test_one_peak_a_year_has_no_quarter() -> None:
    w = np.arange(96) % 12
    for seed in range(10):
        y = 8.0 * (w == 11) + _ar(np.random.default_rng(seed), 96, 0.3)
        assert detect_periods(y, cadence="1mo") == [12.0]


def test_a_panel_keeps_its_quarter_and_its_december() -> None:
    n, months = 40, 96
    rng = np.random.default_rng(0)
    w = np.arange(months) % 12
    days = [dt.date(2016 + i // 12, 1 + i % 12, 1) for i in range(months)]
    shape = 0.8 * (w % 3 == 2) + 0.6 * (w == 11)
    y = np.exp(rng.normal(7, 1, (n, 1)) + shape + rng.normal(0, 0.2, (n, months)))
    df = pl.DataFrame({"e": np.repeat([f"E{i:03d}" for i in range(n)], months),
                       "m": days * n, "y": y.ravel()})
    m = PanelModel().fit(df, "m", "e", ["y"], policy="standard", seed=1)
    assert [round(p) for p in m.periods] == [3, 12]
    curve = m.global_["y"](np.arange(months, dtype=np.float64))
    assert np.corrcoef(curve, shape)[0, 1] > 0.95


def test_a_quarter_beside_a_year_is_a_quarter_of_it() -> None:
    assert whole_fractions([3.0015, 12.0], 128, "1mo") == [3.0, 12.0]
    assert whole_fractions([2.7, 12.0], 128, "1mo") == [2.7, 12.0]
    assert whole_fractions([3.0015], 128, "1mo") == [3.0015]
    for n in range(800, 2000, 50):
        assert whole_fractions([7.0, 365.25], n, "1d") == [7.0, 365.25]
