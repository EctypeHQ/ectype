"""Local lines of the fill under entity counting (ADR-0030 section 8.6, ADR-0029 section 4;
ruling of 2026-11-28), on a fabricated panel with plants.

The plants: ``k`` full-history stores of ``retail`` (111 stores, 147 weeks) whose traffic
alternates between 1.3 and 0.7 times their level, so every row of theirs lies exactly on
their own line ``r_t = 2 - r_{t-1}`` (slope -1 along the lag; the stores' own lines run at
about +0.9), against the same panel with those stores ordinary. The rows of the plants enter
leaves of the fill's chain with other stores; what the rule must give: no stored line along
the lag follows them, every stored line has ``u_min`` entities behind the rows its trimmed
fit kept and no ``u_min - 1`` of them hold the majority of those rows, and the plants'
course is not found in the output beyond a tenth of its share in the source.

(The tenth is a measured bound, not the rule: the output's alternating rows come from the
leaves' densities, not from the lines, and are the same without any line: 0.0016 and 0.0045
of the rows at 3 and 9 plants before the rule, 0.0015 and 0.0044 after it.)
"""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import polars as pl
import pytest
from panel_tables import retail_panel

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import resolve_policy
from ectype.temporal.contract import TemporalRequest
from ectype.temporal.fill import FillModel

POL = resolve_policy("standard")
U_MIN = max(POL.min_category_support, POL.rare_cell_min)
D = 0.3


def planted(k: int) -> pl.DataFrame:
    df = retail_panel(0)
    n = df.group_by("store").len()
    plants = sorted(n.filter(pl.col("len") == 147)["store"].to_list())[:k]
    if not plants:
        return df
    lv = df.filter(pl.col("store").is_in(plants)).group_by("store").agg(
        pl.col("traffic").cast(pl.Float64).mean().alias("lv"))
    alt = pl.when(pl.col("r") % 2 == 0).then(1 + D).otherwise(1 - D)
    return (df.join(lv, on="store", how="left")
            .with_columns(r=pl.int_range(pl.len()).over("store"))
            .with_columns(traffic=pl.when(pl.col("lv").is_not_null())
                          .then((pl.col("lv") * alt).round(0)).otherwise(pl.col("traffic"))
                          .cast(pl.Int64))
            .drop("lv", "r"))


def zigzag(df: pl.DataFrame) -> float:
    """Share of rows at 1 -+ D of their store's mean after a row at 1 +- D (within 0.05)."""
    x = (df.sort("store", "week")
         .with_columns(r=pl.col("traffic") / pl.col("traffic").mean().over("store"))
         .with_columns(p=pl.col("r").shift(1).over("store")))
    near = (lambda c, v: (pl.col(c) - v).abs() < 0.05)  # noqa: E731
    hit = (near("r", 1 - D) & near("p", 1 + D)) | (near("r", 1 + D) & near("p", 1 - D))
    return float(x.select(hit.mean()).item())


@cache
def fitted(k: int) -> FillModel:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return FillModel().fit(planted(k), "week", "store", ["traffic", "traffic_days"], POL,
                               seed=1, effort="fast", keep_fit_state=True)


def lag_slopes(model: FillModel) -> np.ndarray:
    from ectype.generation.generator import Generator

    joint = Generator(model.fit_frames["fill"][0]).joint
    assert joint is not None
    cols = list(joint.columns)
    ds = joint._runtime[cols.index("traffic")].ds
    return np.asarray(ds.line_slope[ds.line_col == cols.index("lag_traffic")])


def test_without_plants_the_fill_has_lines_along_the_lag() -> None:
    """The rule gives the fill its lines back under entity counting (none before it)."""
    slopes = lag_slopes(fitted(0))
    assert slopes.size >= 2 and np.all(slopes > 0.5)


@pytest.mark.parametrize("k", [1, 3, U_MIN - 1])
def test_no_stored_line_follows_the_plants(k: int) -> None:
    slopes = lag_slopes(fitted(k))
    assert np.all(slopes > 0.5), slopes            # the plants' line runs at -1


@pytest.mark.parametrize("k", [0, 1, 3, U_MIN - 1])
def test_every_stored_line_has_the_rule_behind_it(k: int) -> None:
    rec = fitted(k).fit_frames["fill"][0].fit_state["chain"]["lines"]
    stored = [r for r in rec if r["stored"]]
    assert stored
    assert all(r["kept"] and r["units"] >= U_MIN and r["top_share"] <= 0.5 for r in stored)


@pytest.mark.parametrize("k", [1, 3, U_MIN - 1])
def test_the_plants_course_is_not_reproduced(k: int) -> None:
    store = ArrayStore()
    model = FillModel.from_section(fitted(k).to_section(store), store, POL)
    req = TemporalRequest(mode="resample", count_policy="natural")
    out = np.mean([zigzag(model.generate(req, s, workers=1)) for s in (0, 1)])
    assert out <= 0.1 * zigzag(planted(k))
