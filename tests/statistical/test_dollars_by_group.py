"""The dollars of a small, high-value group, on a fabricated table: 199 retail
stores and one direct location per country, whose levels lie far above the stores'. In 0.3.3 the
stored tail and the tree both moved the direct locations' money."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype

#: total of the whole table, and of the large and the small direct location, over the source's
WHOLE, LARGE, SMALL = (0.93, 1.07), (0.8, 1.15), (0.8, 1.45)


def _table(seed: int, stores: int = 199, departments: int = 60, weeks: int = 25) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    places = [(f"L{s:03d}", "CAN" if s % 12 == 0 else "USA", "Retail", r.normal(0, 0.5))
              for s in range(stores)]
    places += [("DIRECT-C", "CAN", "Direct", 2.2), ("DIRECT-U", "USA", "Direct", 4.3)]
    level = r.normal(0, 1, departments)
    week = np.arange(27, 27 + weeks)
    n = departments * weeks
    out = []
    for place, country, channel, at in places:
        y = np.exp(7 + at + level[:, None] + r.normal(0, 0.3, (departments, 1))
                   + 0.65 * (week >= 47) + r.normal(0, 0.4, (departments, weeks)))
        out.append(pl.DataFrame({
            "week": np.tile(week, departments), "country": [country] * n,
            "channel": [channel] * n, "loc": [place] * n,
            "sub": np.repeat([f"D{d:02d}" for d in range(departments)], weeks),
            "sales": y.ravel().round(2)}))
    return pl.concat(out)


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_small_groups_total_is_near_its_own(seed: int) -> None:
    df = _table(seed)
    fp = ectype.fit(df, name="t", policy="standard", temporal=None, suggest_temporal=False)
    out = ectype.Generator(fp).generate(df.height, seed=1)

    def ratio(*where: pl.Expr) -> float:
        a, b = (x.filter(*where)["sales"].sum() if where else x["sales"].sum()
                for x in (df, out))
        return float(b / a)

    direct = pl.col("channel") == "Direct"
    got = (ratio(), ratio(direct, pl.col("country") == "USA"),
           ratio(direct, pl.col("country") == "CAN"))
    for value, (low, high) in zip(got, (WHOLE, LARGE, SMALL), strict=True):
        assert low <= value <= high, got
