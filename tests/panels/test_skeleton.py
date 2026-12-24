"""The skeleton of a panel (``temporal/skeleton.py``, ADR-0030 plan step 3): the grid,
lifetimes and gaps of the 0.2 panel model, and the column windows of decision 7.

That the move out of ``PanelModel`` changed nothing is ``test_panel_output_hashes.py``; here
the parts are checked on their own, on fabricated panels.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest
from panel_tables import PANELS

from ectype.errors import ProfilingError
from ectype.fingerprint.disclosure import resolve_policy
from ectype.temporal.contract import TemporalRequest
from ectype.temporal.panel import PanelModel
from ectype.temporal.regular import RegularSeriesModel
from ectype.temporal.skeleton import (
    ColumnWindow,
    alive_cells,
    column_windows,
    draw_lifetimes,
    fit_grid,
    lifetimes_and_gaps,
    output_keys,
)

POL = resolve_policy("standard")


def _months(start: dt.date, n: int) -> list[dt.date]:
    return [dt.date(start.year + (start.month - 1 + k) // 12, (start.month - 1 + k) % 12 + 1, 1)
            for k in range(n)]


def _block_panel(n_ent: int = 60, n_months: int = 120, *, empty_before: dt.date | None = None,
                 empty_from: dt.date | None = None, late: int = 0, seed: int = 0
                 ) -> pl.DataFrame:
    """Finding C's shape: ``beds`` on every row, ``retailers`` empty on every row before
    ``empty_before`` (and from ``empty_from``); the first ``late`` entities start at
    ``empty_before``, the others at the window's start."""
    rng = np.random.default_rng(seed)
    months = _months(dt.date(2015, 1, 1), n_months)
    rows = []
    for i in range(n_ent):
        for m in months:
            if empty_before is not None and i < late and m < empty_before:
                continue
            beds = float(rng.poisson(80))
            gone = (empty_before is not None and m < empty_before) or (
                empty_from is not None and m >= empty_from)
            rows.append((f"f{i:03d}", m, beds, None if gone else float(rng.poisson(12))))
    return pl.DataFrame(rows, schema={"facility": pl.String, "month": pl.Date,
                                      "beds": pl.Float64, "retailers": pl.Float64},
                        orient="row")


def _grid(df: pl.DataFrame):
    clock = RegularSeriesModel()
    return fit_grid(df, "month", "facility", ["beds", "retailers"], clock), clock


def test_a_block_every_entity_shares_is_a_column_window():
    df = _block_panel(empty_before=dt.date(2019, 1, 1))
    grid, clock = _grid(df)
    assert clock.n_steps == 120 and clock.start == dt.date(2015, 1, 1)
    windows = column_windows(grid, ["beds", "retailers"], clock, POL)
    assert set(windows) == {"retailers"}
    w = windows["retailers"]
    assert (w.first, w.last) == (48, None) and w.first_date == dt.date(2019, 1, 1)
    assert w.to_dict() == {"column": "retailers", "first": "2019-01-01", "last": None}
    assert ColumnWindow.from_dict(w.to_dict(), clock) == w
    np.testing.assert_array_equal(w.outside(np.array([0, 47, 48, 119])),
                                  [True, True, False, False])
    # a block at the end of the window, and one at both ends
    df = _block_panel(empty_from=dt.date(2023, 7, 1))
    grid, clock = _grid(df)
    w = column_windows(grid, ["beds", "retailers"], clock, POL)["retailers"]
    assert (w.first, w.last, w.last_date) == (None, 101, dt.date(2023, 6, 1))
    df = _block_panel(empty_before=dt.date(2016, 1, 1), empty_from=dt.date(2024, 1, 1))
    grid, clock = _grid(df)
    w = column_windows(grid, ["beds", "retailers"], clock, POL)["retailers"]
    assert (w.first, w.last) == (12, 107)
    assert ColumnWindow.from_dict(w.to_dict(), clock) == w


def test_a_window_needs_enough_entities_on_each_side():
    # 8 facilities: fewer than min_category_support (10 under standard) on either side
    df = _block_panel(n_ent=8, empty_before=dt.date(2019, 1, 1))
    grid, clock = _grid(df)
    assert column_windows(grid, ["beds", "retailers"], clock, POL) == {}
    research = column_windows(grid, ["beds", "retailers"], clock, resolve_policy("research"))
    assert research["retailers"].first == 48
    # 60 facilities, of which 55 open in 2019: 5 alive before the date, too few
    df = _block_panel(empty_before=dt.date(2019, 1, 1), late=55)
    grid, clock = _grid(df)
    assert column_windows(grid, ["beds", "retailers"], clock, POL) == {}
    df = _block_panel(empty_before=dt.date(2019, 1, 1), late=50)          # 10 before: enough
    grid, clock = _grid(df)
    assert column_windows(grid, ["beds", "retailers"], clock, POL)["retailers"].first == 48
    # no block, and a column with no value at all: no window
    df = _block_panel().with_columns(pl.lit(None, dtype=pl.Float64).alias("retailers"))
    grid, clock = _grid(df)
    assert column_windows(grid, ["beds", "retailers"], clock, POL) == {}


def test_the_grid_refuses_what_the_panel_model_refused():
    df = _block_panel(n_ent=5, n_months=24)
    weeks = pl.DataFrame({"facility": np.repeat([f"f{i}" for i in range(5)], 20),
                          "month": pl.date_range(dt.date(2024, 1, 6), dt.date(2024, 5, 18),
                                                 "1w", eager=True).to_list() * 5,
                          "beds": np.ones(100), "retailers": np.ones(100)})
    assert _grid(weeks)[1].n_steps == 20
    off = weeks.with_columns(pl.when((pl.col("facility") == "f0")
                                     & (pl.col("month") == dt.date(2024, 2, 3)))
                             .then(pl.col("month") + pl.duration(days=3))
                             .otherwise(pl.col("month")).alias("month"))
    with pytest.raises(ProfilingError, match="not aligned"):
        _grid(off)
    with pytest.raises(ProfilingError, match="panel too small"):
        _grid(df.filter(pl.col("facility") <= "f001"))
    with pytest.raises(ProfilingError, match="too few within-entity"):
        _grid(df.filter(pl.col("month") <= dt.date(2015, 3, 1)))


@pytest.mark.parametrize("name", ["retail", "tickets"])
def test_the_parts_are_the_panel_models(name):
    """Fitted on their own, the grid, lifetimes and gaps are what the panel model stores; drawn
    on their own, the alive cells and keys are the ones its output has."""
    build, t, e, v = PANELS[name]
    df = build(0)
    pm = PanelModel().fit(df, t, e, v, POL, seed=1)
    clock = RegularSeriesModel()
    grid = fit_grid(df, t, e, v, clock)
    assert (grid.n_steps, grid.n_entities) == (pm.n_steps, pm.n_entities)
    assert (clock.cadence, clock.start, clock.end) == (pm.cadence, pm.start, pm.end)
    lifetimes, gap_rate = lifetimes_and_gaps(grid, POL)
    assert gap_rate == pm.gap_rate
    assert lifetimes.keys() == pm.lifetimes.keys()
    for k, val in lifetimes.items():
        if isinstance(val, dict):
            assert val == pm.lifetimes[k]
        else:
            np.testing.assert_array_equal(np.asarray(val), np.asarray(pm.lifetimes[k]))
    req = TemporalRequest(mode="resample", count_policy="natural")
    out = pm.generate(req, 5)
    idx, _ = pm._window(req)
    K, n_ent = idx.len(), pm.n_entities
    first, length = draw_lifetimes(lifetimes, req, K, n_ent, 5)
    _, alive = alive_cells(first, length, K, gap_rate, req, 5)
    _, _, keys = output_keys(alive, idx, e, t, pm.entity_dtype)
    assert pl.DataFrame(keys).equals(out.select(e, t))
    # another stream key (the fill's, ADR-0030 section 4) draws other lifetimes
    other, _ = draw_lifetimes(lifetimes, req, K, n_ent, 5, key=("panel", "fill"))
    again, _ = draw_lifetimes(lifetimes, req, K, n_ent, 5, key=("panel", "fill"))
    np.testing.assert_array_equal(other, again)
    if lifetimes.get("shares", {}).get("late", 0) > 0:
        assert not np.array_equal(other, first)
