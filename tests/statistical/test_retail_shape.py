"""Stores of two
seasons in one weekly panel. Readings of the total alone do not see that a model blends them."""

from __future__ import annotations

import functools

import polars as pl
import pytest
import retail_shape as shape

import ectype


@functools.cache
def _generated(model: str, seed: int) -> pl.DataFrame:
    options = {"time_col": "week", "entity_col": "store", "model": model}
    fp = ectype.Profiler("standard", seed=0, temporal=options).fit(shape.panel(seed))
    return ectype.generate_temporal(fp, seed=1)


def test_the_readings_know_the_source():
    for seed in (0, 1):
        source, fresh = shape.panel(seed), shape.panel(seed + 100)
        assert shape.season_groups(source) == (0.5, 0.5, 0.0) == shape.season_groups(fresh)
        assert abs(shape.seasonal_acf(source) - shape.seasonal_acf(fresh)) < 0.05


@pytest.mark.parametrize("seed", [0, 1])
def test_the_fill_keeps_the_season_groups(seed):
    """With the column that tells the groups apart; every column is taken by default."""
    source, got = shape.panel(seed), _generated("fill", seed)
    assert set(got.columns) == set(source.columns)
    assert shape.seasonal_acf(got) > shape.seasonal_acf(source) - 0.12
    holiday, summer, both = shape.season_groups(got)
    assert abs(holiday - 0.5) < 0.15 and abs(summer - 0.5) < 0.15
    assert both < 0.05


@pytest.mark.xfail(strict=True, reason="the panel model has one seasonal shape for all entities "
                   "(ADR-0030); model='fill' reads the group")
def test_the_panel_model_keeps_the_season_groups():
    assert shape.season_groups(_generated("ar", 0))[2] < 0.05
