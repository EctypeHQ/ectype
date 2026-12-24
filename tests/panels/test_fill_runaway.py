"""The runaway test of ADR-0030 (section 7.4, plan step 4) on ``retail_tx``: over 20 seeds the
largest value over its entity's median, divided by the source's, stays near 1 for the relative
fill (prototype F2rb: 0.87 traffic, 0.99 transactions) and within ADR-0026's factor 2. (What a
raw fill does, a rejected design whose behaviour depends on the counting unit, is a recorded
measurement, ``internal/measurements/0.4-panel-fill/runaway_fill.py``, not an assertion.)"""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import polars as pl
from panel_tables import retail_tx_panel

import ectype

MAX_OVER_MEDIAN_FACTOR = 2.0
COLUMNS = ("traffic", "transactions")


def max_over_median(df: pl.DataFrame, e: str, c: str) -> float:
    d = df.select(e, pl.col(c).cast(pl.Float64).alias("y"))
    g = d.group_by(e).agg(med=pl.col("y").median(), n=pl.len())
    d = d.join(g.filter((pl.col("n") >= 3) & (pl.col("med") > 0)), on=e)
    return float((d["y"] / d["med"]).max())


@cache
def worst() -> dict[str, float]:
    src = retail_tx_panel(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                             temporal={"time_col": "week", "entity_col": "store",
                                       "value_cols": list(COLUMNS), "model": "fill"}).fit(src)
    outs = [ectype.generate_temporal(fp, seed=s) for s in range(20)]
    return {c: max(max_over_median(o, "store", c) for o in outs)
            / max_over_median(src, "store", c) for c in COLUMNS}


def test_the_relative_fill_stays_near_one() -> None:
    w = worst()
    assert all(v <= MAX_OVER_MEDIAN_FACTOR for v in w.values()), w
    assert all(0.5 <= v <= 1.5 for v in w.values()), w
    assert np.isfinite(list(w.values())).all()


@cache
def worst_windowed() -> tuple[dict[str, float], int]:
    """The same on ``retail_tx`` with ``transactions`` empty for every store in its first 30
    weeks (a column window, ``win_transactions``; ``retail_tx`` itself has none)."""
    src = retail_tx_panel(0)
    first = src["week"].unique().sort()[30]
    src = src.with_columns(pl.when(pl.col("week") >= first).then(pl.col("transactions"))
                           .otherwise(None).alias("transactions"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                             temporal={"time_col": "week", "entity_col": "store",
                                       "value_cols": list(COLUMNS), "model": "fill"}).fit(src)
    windows = fp.manifest.temporal.model_dump(mode="json")["column_windows"]
    outs = [ectype.generate_temporal(fp, seed=s) for s in range(20)]
    return ({c: max(max_over_median(o, "store", c) for o in outs)
             / max_over_median(src, "store", c) for c in COLUMNS}, len(windows))


def test_the_relative_fill_stays_near_one_with_a_column_window() -> None:
    w, n_windows = worst_windowed()
    assert n_windows == 1
    assert all(v <= MAX_OVER_MEDIAN_FACTOR for v in w.values()), w
    assert all(0.5 <= v <= 1.5 for v in w.values()), w
