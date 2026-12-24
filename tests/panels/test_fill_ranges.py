"""The range a fill clips its output to is the fingerprint's own column bounds, read from one
place (ruling of the release coordinator, 2026-11-28): the section stores no copy of them,
and the fill read from a fingerprint clips to exactly the bounds of its column schemas, at
every level. At a level that counts entities (the panel's entity a privacy unit), each bound
has at least ``m`` entities at or beyond it."""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import polars as pl
import pytest
from panel_tables import retail_panel

import ectype
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.levels import LEVELS, counts_units
from ectype.temporal.pipeline import _model_from_fp

COLUMNS = ["traffic", "traffic_days"]


@cache
def fitted(level: str) -> tuple[ectype.Fingerprint, pl.DataFrame]:
    df = retail_panel(0, n_stores=40)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(seed=1, effort="fast", suggest_temporal=False, policy=level,
                             temporal={"time_col": "week", "entity_col": "store",
                                       "value_cols": COLUMNS, "model": "fill"}).fit(df)
    return fp, df


@pytest.mark.parametrize("level", LEVELS)
def test_the_section_stores_no_copy_of_the_bounds(level: str) -> None:
    fp, _ = fitted(level)
    assert "ranges" not in fp.manifest.temporal.model_dump(mode="json")


@pytest.mark.parametrize("level", LEVELS)
def test_the_fill_clips_to_the_fingerprints_own_bounds(level: str) -> None:
    fp, _ = fitted(level)
    model = _model_from_fp(fp)
    cols = {c.name: c for c in fp.manifest.columns}
    for c in COLUMNS:
        if c not in model.row_cols:
            continue
        want = (cols[c].min_value, cols[c].max_value)
        assert model.ranges.get(c, (None, None)) == want, (level, c)


@pytest.mark.parametrize("level", [lv for lv in LEVELS if counts_units(lv)])
def test_at_an_entity_counting_level_each_bound_has_m_entities(level: str) -> None:
    fp, df = fitted(level)
    m = int(resolve_policy(level).min_category_support)
    model = _model_from_fp(fp)
    for c in COLUMNS:
        lo, hi = model.ranges.get(c, (None, None))
        x = df.select("store", pl.col(c).cast(pl.Float64)).drop_nulls()
        v, e = x[c].to_numpy(), x["store"].to_numpy()
        if lo is not None:
            assert np.unique(e[v <= lo]).size >= m, (level, c, "min", lo)
        if hi is not None:
            assert np.unique(e[v >= hi]).size >= m, (level, c, "max", hi)
