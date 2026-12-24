"""A column window's bound is the date by which ``m`` entities have a value in the column
(ruling of the release coordinator, 2026-11-28, on the threshold review of the fill): the
``m``-th earliest first value and the ``m``-th latest last value, so that fewer than ``m``
entities never decide where a bound lies. One entity whose column starts long before the
others does not move the stored window, the section's text or the generated rows' block of
empty periods; what it holds before the bound is generated inside the window or not at all.
Under ``research`` (minimum 1) the earliest and latest values decide, as before."""

from __future__ import annotations

import datetime as dt
import json
import warnings

import numpy as np
import polars as pl
import pytest
from fill_tables import finding, months

import ectype
from ectype.fingerprint.disclosure import resolve_policy
from ectype.temporal.regular import RegularSeriesModel
from ectype.temporal.skeleton import column_windows, fit_grid

POL = resolve_policy("standard")
BLOCK = dt.date(2019, 1, 1)          # finding C: retailers empty before 2019 (period 108)


def planted(df: pl.DataFrame, n: int, since: dt.date, *, end: dt.date | None = None
            ) -> pl.DataFrame:
    """``retailers`` given values on the first ``n`` entities from ``since`` (and, with
    ``end``, cut on every other entity after ``end``)."""
    ents = sorted(df["entity"].unique().to_list())[:n]
    early = pl.col("entity").is_in(ents) & (pl.col("period") >= since)
    out = df.with_columns(pl.when(early & pl.col("retailers").is_null())
                          .then(pl.col("beds") * 0.5).otherwise(pl.col("retailers"))
                          .alias("retailers"))
    if end is not None:
        out = out.with_columns(pl.when(~pl.col("entity").is_in(ents) & (pl.col("period") > end))
                               .then(None).otherwise(pl.col("retailers")).alias("retailers"))
    return out


def windows(df: pl.DataFrame, policy=POL):
    clock = RegularSeriesModel()
    grid = fit_grid(df, "period", "entity", ["beds", "retailers"], clock)
    return column_windows(grid, ["beds", "retailers"], clock, policy)


def test_one_early_entity_does_not_move_the_bound() -> None:
    df, _ = finding("C")
    assert windows(df)["retailers"].first_date == BLOCK
    # one entity (and nine) with retailers from 2012: the bound stays at 2019
    for n in (1, 9):
        assert windows(planted(df, n, dt.date(2012, 1, 1)))["retailers"].first_date == BLOCK
    # ten entities from 2012 (m under standard): they set the bound
    assert windows(planted(df, 10, dt.date(2012, 1, 1)))["retailers"].first_date \
        == dt.date(2012, 1, 1)


def test_the_bound_is_the_m_th_earliest_first_value() -> None:
    df, _ = finding("C")
    ents = sorted(df["entity"].unique().to_list())
    cal = months(120)                       # finding C: 2010-01 to 2019-12, block to 108
    # entity i (i < 12) has retailers from period 108 - 6 (i + 1): 102, 96, ..., 36; the
    # 10th earliest first value is entity 2's, period 90
    out = df
    for i in range(12):
        since = cal[108 - 6 * (i + 1)]
        out = out.with_columns(pl.when((pl.col("entity") == ents[i]) & (pl.col("period") >= since)
                                       & pl.col("retailers").is_null())
                               .then(pl.col("beds") * 0.5).otherwise(pl.col("retailers"))
                               .alias("retailers"))
    assert windows(out)["retailers"].first_date == cal[90]
    assert windows(out, resolve_policy("research"))["retailers"].first_date == cal[36]


def test_one_late_entity_does_not_move_the_last_bound() -> None:
    df, _ = finding("C")
    # every entity's retailers end in mid-2018 ... except one, which goes on to the end
    base = planted(df, 0, BLOCK).with_columns(
        pl.when(pl.col("period") > dt.date(2017, 12, 1)).then(None)
        .otherwise(pl.col("beds") * 0.5).alias("retailers"))
    assert windows(base)["retailers"].last_date == dt.date(2017, 12, 1)
    ents = sorted(df["entity"].unique().to_list())
    one = base.with_columns(pl.when(pl.col("entity") == ents[0]).then(pl.col("beds") * 0.5)
                            .otherwise(pl.col("retailers")).alias("retailers"))
    assert windows(one)["retailers"].last_date == dt.date(2017, 12, 1)
    # under research the one entity decides: no block at the end, so no window
    assert "retailers" not in windows(one, resolve_policy("research"))


def _fit(df: pl.DataFrame) -> ectype.Fingerprint:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                               temporal={"time_col": "period", "entity_col": "entity",
                                         "value_cols": ["beds", "retailers"],
                                         "model": "fill"}).fit(df)


@pytest.fixture(scope="module")
def fits() -> tuple[ectype.Fingerprint, ectype.Fingerprint]:
    df, _ = finding("C")
    return _fit(df), _fit(planted(df, 1, dt.date(2012, 1, 1)))


def test_the_fill_section_and_text_do_not_move(fits) -> None:
    plain, plant = (fp.manifest.temporal.model_dump(mode="json") for fp in fits)
    assert plant["column_windows"] == plain["column_windows"] == [
        {"column": "retailers", "first": "2019-01-01", "last": None}]
    assert plant["description"] == plain["description"]
    text = json.dumps(plant)
    assert "2012-01-01" not in text


def test_the_generated_block_does_not_move(fits) -> None:
    _, plant = fits
    for s in (0, 1, 2):
        out = ectype.generate_temporal(plant, seed=s)
        early = out.filter(pl.col("period") < BLOCK)
        late = out.filter(pl.col("period") >= BLOCK)
        assert float(early["retailers"].is_null().mean()) == 1.0
        assert float(late["retailers"].is_null().mean()) == 0.0
        assert np.isfinite(late["retailers"].to_numpy()).all()


def test_a_missing_cell_is_null_never_nan(fits) -> None:
    """A cell the fill leaves empty is null in the output, not NaN (before: the relative
    back-transform turned the fill's nulls into NaN, which ``is_null`` does not see)."""
    plain, _ = fits
    for s in (0, 1, 2):
        out = ectype.generate_temporal(plain, seed=s)
        for c in ("beds", "retailers"):
            assert int(out[c].is_nan().sum()) == 0, (c, s)


def test_inside_the_window_no_entity_is_left_empty(fits) -> None:
    """The fill knows where a column's window is (a conditioning column built from the
    stored window, like the season): the source has no empty cell inside the window, and
    no generated entity is left empty there (before: an entity drawn empty at the window's
    first period stayed empty, 10 of 60 entities on seed 0)."""
    plain, _ = fits
    sec = plain.manifest.temporal.model_dump(mode="json")
    assert sec["conditioning"]["roles"].get("win_retailers") == "window"
    for s in (0, 1, 2):
        late = ectype.generate_temporal(plain, seed=s).filter(pl.col("period") >= BLOCK)
        empty = late["retailers"].is_null() | late["retailers"].is_nan()
        assert float(empty.mean()) <= 0.01, s
