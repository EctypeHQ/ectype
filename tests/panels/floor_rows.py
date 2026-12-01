"""Row plants for the panel stage of ADR-0031 with rows counted (the default at ``standard``
and ``strict``): each plant changes ``k`` rows (cells) of a fabricated panel of
``floor_tables.floor_panel`` (79, 10 or 3 shops), however few entities the panel has. No real
data.

Cells are taken in a fixed order: the ``j``-th planted cell is in the ``(j mod n)``-th entity
from the last (in key order) and in the ``(j div n)``-th period from the plant's first period,
so that on 79 shops every planted row is in another entity and on 3 shops they fill a few
periods. ``k`` and ``k + 1`` differ by one row.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import polars as pl
from floor_tables import ENTITY, START, TIME, floor_panel


def _week(i: int) -> dt.date:
    return START + dt.timedelta(weeks=i)


def _ents(df: pl.DataFrame) -> list[str]:
    return df[ENTITY].unique().sort().to_list()[::-1]


def cells(df: pl.DataFrame, k: int, week0: int) -> list[tuple[str, dt.date]]:
    """The ``k`` planted cells: (entity, week), from ``week0`` on."""
    ents = _ents(df)
    return [(ents[j % len(ents)], _week(week0 + j // len(ents))) for j in range(k)]


def _key_in(picks: list[tuple[str, dt.date]]) -> pl.Expr:
    key = pl.concat_str([pl.col(ENTITY), pl.col(TIME).cast(pl.String)], separator="|")
    return key.is_in(pl.Series([f"{e}|{w.isoformat()}" for e, w in picks],
                               dtype=pl.String).implode())


def _sel(df: pl.DataFrame, k: int, week0: int) -> pl.Expr:
    return _key_in(cells(df, k, week0))


def _row_of(df: pl.DataFrame, ent: str) -> pl.DataFrame:
    return df.filter(pl.col(ENTITY) == ent).sort(TIME).head(1)


def before(df: pl.DataFrame, k: int, out: int = 1) -> pl.DataFrame:
    """``k`` rows before all others, ``out`` periods out (an ordinary row's values, of the
    entity it is in); with more rows than entities, further periods out."""
    if not k:
        return df
    ents = _ents(df)
    extra = [_row_of(df, ents[j % len(ents)]).with_columns(
        pl.lit(_week(-out - j // len(ents))).alias(TIME)) for j in range(k)]
    return pl.concat([df, *extra]).sort(ENTITY, TIME)


def after(df: pl.DataFrame, k: int, out: int = 1) -> pl.DataFrame:
    """The mirror of :func:`before`."""
    if not k:
        return df
    n = df[TIME].n_unique()
    ents = _ents(df)
    extra = [_row_of(df, ents[j % len(ents)]).with_columns(
        pl.lit(_week(n - 1 + out + j // len(ents))).alias(TIME)) for j in range(k)]
    return pl.concat([df, *extra]).sort(ENTITY, TIME)


def short_lived(df: pl.DataFrame, k: int, m: int) -> pl.DataFrame:
    """``k`` more entities with fewer than ``m`` rows in all (each of them ``max(1, min(4,
    (m - 1) // k))`` consecutive weeks in the middle, ordinary values)."""
    if not k:
        return df
    r = max(1, min(4, (m - 1) // k))
    n = df[TIME].n_unique()
    base = _row_of(df, _ents(df)[0])
    extra = [pl.concat([base.with_columns(pl.lit(f"X{j:03d}").alias(ENTITY),
                                          pl.lit(_week(n // 2 - 2 + i)).alias(TIME))
                        for i in range(r)]) for j in range(k)]
    return pl.concat([df, *extra]).sort(ENTITY, TIME)


def missing(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` missing cells inside lifetimes, from week 20."""
    return df.filter(~_sel(df, k, 20)) if k else df


def outage(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """An outage of ``k`` rows: zero sales in runs of three weeks (weeks 30 to 32 of one
    entity, then the next), more entities' runs from week 34 when every entity has one."""
    if not k:
        return df
    ents = _ents(df)
    picks = []
    for j in range(k):
        run, pos = divmod(j, 3)
        picks.append((ents[run % len(ents)], _week(30 + 4 * (run // len(ents)) + pos)))
    return df.with_columns(pl.when(_key_in(picks)).then(0.0).otherwise(pl.col("sales"))
                           .alias("sales"))


def far_cells(df: pl.DataFrame, k: int, factor: float = 1e6) -> pl.DataFrame:
    """``k`` cells of ``sales`` at ``factor`` times their own value, from week 40."""
    sel = _sel(df, k, 40)
    return df.with_columns(pl.when(sel).then(pl.col("sales") * factor)
                           .otherwise(pl.col("sales")).alias("sales"))


def far_cells_reference(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """The tail control of :func:`far_cells`: the same cells at the largest ``sales`` the
    other rows hold."""
    sel = _sel(df, k, 40)
    top = float(df.filter(~sel)["sales"].max())
    return df.with_columns(pl.when(sel).then(pl.lit(top)).otherwise(pl.col("sales"))
                           .alias("sales"))


def far_margin(df: pl.DataFrame, k: int, shift: float = 1e6) -> pl.DataFrame:
    """``k`` cells of ``margin`` (a signed column) shifted by ``shift``, from week 45."""
    sel = _sel(df, k, 45)
    return df.with_columns(pl.when(sel).then(pl.col("margin") + shift)
                           .otherwise(pl.col("margin")).alias("margin"))


def far_margin_reference(df: pl.DataFrame, k: int) -> pl.DataFrame:
    sel = _sel(df, k, 45)
    top = float(df.filter(~sel)["margin"].max())
    return df.with_columns(pl.when(sel).then(pl.lit(top)).otherwise(pl.col("margin"))
                           .alias("margin"))


def off_grid(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` rows three days off the weekly grid, from week 25."""
    sel = _sel(df, k, 25)
    return df.with_columns(pl.when(sel).then(pl.col(TIME) + pl.duration(days=3))
                           .otherwise(pl.col(TIME)).alias(TIME)).sort(ENTITY, TIME)


def duplicated(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` cells held twice, from week 25."""
    return pl.concat([df, df.filter(_sel(df, k, 25))]).sort(ENTITY, TIME) if k else df


def rare_state(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``days = 5`` (no other row has it) in ``k`` cells, from week 10."""
    return df.with_columns(pl.when(_sel(df, k, 10)).then(5).otherwise(pl.col("days"))
                           .alias("days"))


#: plant(df, k, m) -> df
ROW_PLANTS: dict[str, Callable[[pl.DataFrame, int, int], pl.DataFrame]] = {
    "before": lambda df, k, m: before(df, k),
    "after": lambda df, k, m: after(df, k),
    "short": short_lived,
    "missing": lambda df, k, m: missing(df, k),
    "outage": lambda df, k, m: outage(df, k),
    "far_cells": lambda df, k, m: far_cells(df, k),
    "far_margin": lambda df, k, m: far_margin(df, k),
    "off_grid": lambda df, k, m: off_grid(df, k),
    "duplicated": lambda df, k, m: duplicated(df, k),
    "rare_state": lambda df, k, m: rare_state(df, k),
}

#: the fourth form's tail controls: plant(df, k, far) and its reference(df, k)
FAR_PLANTS = {"far_cells": (far_cells, far_cells_reference),
              "far_margin": (far_margin, far_margin_reference)}

BASES = {79: floor_panel(), 10: floor_panel(n_ent=10), 3: floor_panel(n_ent=3)}


def many_short(n_long: int = 60, n_short: int = 300, rows: int = 5) -> pl.DataFrame:
    """A panel of ``n_long`` shops alive in all 67 weeks beside ``n_short`` shops alive for
    ``rows`` consecutive weeks each (fewer rows than the minimum under either policy),
    starting at weeks 1 to 61 in a fixed order (week ``1 + 13 j mod 61`` for the ``j``-th),
    ordinary values (those of :func:`floor_tables.floor_panel`)."""
    df = floor_panel(n_ent=n_long + n_short)
    ents = df[ENTITY].unique().sort().to_list()
    keep = [pl.col(ENTITY).is_in(pl.Series(ents[:n_long]).implode())]
    for j, e in enumerate(ents[n_long:]):
        w0 = 1 + (13 * j) % 61
        keep.append((pl.col(ENTITY) == e) & (pl.col(TIME) >= _week(w0))
                    & (pl.col(TIME) < _week(w0 + rows)))
    return df.filter(pl.any_horizontal(keep)).sort(ENTITY, TIME)


__all__ = ["BASES", "FAR_PLANTS", "ROW_PLANTS", "after", "before", "cells", "many_short"]
