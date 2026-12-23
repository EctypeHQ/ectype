"""The fit says when a key of an entity group belongs to two values of an attribute (0.3.3).

One site code used by two regions: the group gives the code one region, and the other
region's rows under it are not generated. Up to 0.3.2 the fit said nothing."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.profiling.entity import plan_entities


def _stores(shared: bool, dirt: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    site, region = [], []
    for s in range(60):
        site += [f"L{s:02d}"] * 100
        region += ["NORTH" if s % 6 == 0 else "SOUTH"] * 100
    site += ["SHARED" if shared else "SHARED-C"] * 60 + ["SHARED" if shared else "SHARED-U"] * 60
    region += ["NORTH"] * 60 + ["SOUTH"] * 60
    c = np.array(region)
    for i in rng.choice(6000, dirt, replace=False):        # scattered wrong entries
        c[i] = "NORTH" if c[i] == "SOUTH" else "SOUTH"
    return pl.DataFrame({"site": site, "region": c, "sales": rng.lognormal(7, 1, len(site))})


def _said(df: pl.DataFrame, **kw: object) -> list[str]:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ectype.fit(df, name="x", temporal=None, suggest_temporal=False, **kw)
    return [str(x.message) for x in w if "belong to more than one" in str(x.message)]


@pytest.mark.parametrize("kw", [{}, {"entities": {"site": ["region"]}}],
                         ids=["detected", "declared"])
def test_a_key_shared_by_two_regions_is_named(kw: dict[str, object]) -> None:
    said = _said(_stores(shared=True), **kw)
    assert len(said) == 1
    assert "1 value(s) of 'site' ('SHARED') belong to more than one 'region'" in said[0]
    assert "1.0% of the rows" in said[0]


def test_separate_keys_and_scattered_dirt_say_nothing() -> None:
    assert _said(_stores(shared=False)) == []
    assert _said(_stores(shared=False, dirt=15)) == []


def test_a_second_value_below_the_minimum_is_not_quoted() -> None:
    df = _stores(shared=False)
    row = pl.DataFrame({"site": ["L03"] * 9, "region": ["NORTH"] * 9, "sales": [100.0] * 9})
    assert _said(pl.concat([df.filter(pl.col("site") != "L03"),
                            df.filter(pl.col("site") == "L03").head(12), row])) == []


def test_nothing_of_the_warning_is_stored() -> None:
    df = _stores(shared=True)
    cols = ectype.fit(df, name="x", temporal=None, suggest_temporal=False).manifest.columns
    plan = plan_entities(df, cols, "standard")
    assert len(plan.shared_keys) == 1
    assert "belong to more than one" not in str(plan.diagnostics)
