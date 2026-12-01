"""Fabricated panels and plants for the panel stage of ADR-0031 (fewer than the policy's
minimum of rows, periods or entities decide nothing that is stored or generated). No real
data: every value is drawn from a seeded generator here.

:func:`floor_panel` is a balanced weekly panel of 79 shops over 67 weeks: ``sales`` (positive, right-skewed,
lognormal shop levels, multiplicative AR(1) noise, two decimals), ``margin`` (a thin share
of sales plus noise: it changes sign) and ``days`` (days open: 7, and 6 on about 3% of the
rows, a discrete state). A plant
(:data:`PLANTS`) changes it in ``k`` rows, periods or entities; :func:`planted` applies one.
The entities a plant touches are fixed (the last ones in key order), so that ``k`` and
``k + 1`` plants differ by one entity.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import numpy as np
import polars as pl

#: a Monday
START = dt.date(2024, 1, 1)
N_ENT = 79
N_STEPS = 67
TIME, ENTITY = "week", "shop"
VALUES = ["sales", "margin", "days"]


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    e = rng.normal(0.0, sd * np.sqrt(1.0 - phi * phi), n)
    out = np.empty(n)
    out[0] = rng.normal(0.0, sd)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + e[i]
    return out


def floor_panel(n_ent: int = N_ENT, n_steps: int = N_STEPS, seed: int = 0) -> pl.DataFrame:
    """The balanced panel: ``n_ent`` shops over ``n_steps`` weeks, one row per shop and
    week."""
    rng = np.random.default_rng(seed)
    rows: list[pl.DataFrame] = []
    weeks = [START + dt.timedelta(weeks=i) for i in range(n_steps)]
    for s in range(n_ent):
        level = np.exp(np.log(5_000.0) + 0.5 * rng.standard_normal())
        sales = level * np.exp(_ar1(rng, n_steps, 0.8, 0.2))
        margin = rng.normal(0.03, 0.02) * sales + level * _ar1(rng, n_steps, 0.3, 0.03)
        rows.append(pl.DataFrame({
            ENTITY: [f"E{s:03d}"] * n_steps, TIME: weeks,
            "sales": np.round(sales, 2), "margin": np.round(margin, 2),
            "days": np.where(rng.random(n_steps) < 0.03, 6, 7).astype(np.int64)}))
    return pl.concat(rows).sort(ENTITY, TIME)


def _last(df: pl.DataFrame, k: int) -> list[str]:
    ents = df[ENTITY].unique().sort().to_list()
    return ents[len(ents) - k:] if k else []


def _week(i: int) -> dt.date:
    return START + dt.timedelta(weeks=i)


def _copy_rows(df: pl.DataFrame, ent: str, weeks: list[dt.date]) -> pl.DataFrame:
    """Rows for ``ent`` at ``weeks`` with the values of its first row (an ordinary row)."""
    first = df.filter(pl.col(ENTITY) == ent).sort(TIME).head(1)
    return pl.concat([first.with_columns(pl.lit(w).alias(TIME)) for w in weeks])


# ---- plants: (df, k) -> df ------------------------------------------------------------------


def one_period_before(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` entities are alive one period before all others (one row each at week -1)."""
    extra = [_copy_rows(df, e, [_week(-1)]) for e in _last(df, k)]
    return pl.concat([df, *extra]).sort(ENTITY, TIME) if extra else df


def one_period_after(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` entities are alive one period after all others."""
    n = df[TIME].n_unique()
    extra = [_copy_rows(df, e, [_week(n)]) for e in _last(df, k)]
    return pl.concat([df, *extra]).sort(ENTITY, TIME) if extra else df


def short_lived(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` more entities, each alive for 4 weeks in the middle of the window."""
    if not k:
        return df
    n = df[TIME].n_unique()
    rng = np.random.default_rng(11)
    extra = []
    for j in range(k):
        w0 = n // 2 - 2
        extra.append(pl.DataFrame({
            ENTITY: [f"X{j:03d}"] * 4, TIME: [_week(w0 + i) for i in range(4)],
            "sales": np.round(5_000.0 * np.exp(0.1 * rng.standard_normal(4)), 2),
            "margin": np.round(150.0 + 100.0 * rng.standard_normal(4), 2),
            "days": np.full(4, 7, dtype=np.int64)}))
    return pl.concat([df, *extra]).sort(ENTITY, TIME)


def start_late(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` entities start late: their first 30 weeks are removed."""
    late = _last(df, k)
    return df.filter(~(pl.col(ENTITY).is_in(late) & (pl.col(TIME) < _week(30))))


def end_early(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` entities end early: their last 30 weeks are removed."""
    n = df[TIME].n_unique()
    early = _last(df, k)
    return df.filter(~(pl.col(ENTITY).is_in(early) & (pl.col(TIME) >= _week(n - 30))))


def missing_periods(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` missing periods inside lifetimes (one in each of ``k`` entities, week 20)."""
    ents = _last(df, k)
    return df.filter(~(pl.col(ENTITY).is_in(ents) & (pl.col(TIME) == _week(20))))


def outage(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """An outage (three weeks of zero sales) in each of ``k`` entities."""
    ents = _last(df, k)
    sel = pl.col(ENTITY).is_in(ents) & pl.col(TIME).is_in([_week(30), _week(31), _week(32)])
    return df.with_columns(pl.when(sel).then(0.0).otherwise(pl.col("sales")).alias("sales"))


def _median(df: pl.DataFrame, col: str) -> pl.DataFrame:
    return df.group_by(ENTITY).agg(pl.col(col).median().alias("med"))


def far_level(df: pl.DataFrame, k: int, factor: float = 1e6) -> pl.DataFrame:
    """``k`` entities with a level of ``sales`` ``factor`` times their own."""
    sel = pl.col(ENTITY).is_in(_last(df, k))
    return df.with_columns(pl.when(sel).then(pl.col("sales") * factor)
                           .otherwise(pl.col("sales")).alias("sales"))


def far_level_reference(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """The same ``k`` entities with ``sales`` scaled by the smallest whole factor that brings
    their median to at least the largest median the other entities hold (the fourth form's
    reference of :func:`far_level`; a whole factor keeps the column's two decimals)."""
    ents = _last(df, k)
    med = _median(df, "sales")
    top = float(med.filter(~pl.col(ENTITY).is_in(ents))["med"].max())
    df = df.join(med, on=ENTITY)
    return df.with_columns(pl.when(pl.col(ENTITY).is_in(ents))
                           .then(pl.col("sales") * (top / pl.col("med")).ceil())
                           .otherwise(pl.col("sales")).alias("sales")).drop("med")


def far_shift(df: pl.DataFrame, k: int, shift: float = 1e6) -> pl.DataFrame:
    """``k`` entities with ``margin`` (a signed column) shifted by ``shift``."""
    sel = pl.col(ENTITY).is_in(_last(df, k))
    return df.with_columns(pl.when(sel).then(pl.col("margin") + shift)
                           .otherwise(pl.col("margin")).alias("margin"))


def far_shift_reference(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """The same ``k`` entities with ``margin`` shifted (by a whole number of cents) so that
    their median is at least the largest median the other entities hold."""
    ents = _last(df, k)
    med = _median(df, "margin")
    top = float(med.filter(~pl.col(ENTITY).is_in(ents))["med"].max())
    df = df.join(med, on=ENTITY)
    return df.with_columns(pl.when(pl.col(ENTITY).is_in(ents))
                           .then(pl.col("margin") + ((top - pl.col("med")) * 100).ceil() / 100)
                           .otherwise(pl.col("margin")).alias("margin")).drop("med")


def _central(df: pl.DataFrame, k: int, band: int = 20) -> list[str]:
    """``k`` entities neither among the ``band`` highest or lowest in level (median of log
    sales) nor in spread (median absolute deviation): entities whose level and spread the
    fourth form over entities leaves as they are under both policies."""
    g = (df.with_columns(z=pl.col("sales").log())
         .with_columns(loc=pl.col("z").median().over(ENTITY))
         .group_by(ENTITY).agg(pl.col("loc").first(),
                               (pl.col("z") - pl.col("loc")).abs().median().alias("sp"))
         .sort(ENTITY))
    n = g.height
    lr = g["loc"].rank("ordinal").to_numpy()
    sr = g["sp"].rank("ordinal").to_numpy()
    ok = (lr > band) & (lr <= n - band) & (sr > band) & (sr <= n - band)
    ents = [e for e, o in zip(g[ENTITY].to_list(), ok, strict=True) if o]
    return ents[len(ents) - k:] if k else []


def far_value(df: pl.DataFrame, k: int, factor: float = 1e6) -> pl.DataFrame:
    """One far value (``sales`` ``factor`` times its own) in one period of each of ``k``
    entities of ordinary level and spread (:func:`_central`)."""
    sel = pl.col(ENTITY).is_in(_central(df, k)) & (pl.col(TIME) == _week(40))
    return df.with_columns(pl.when(sel).then(pl.col("sales") * factor)
                           .otherwise(pl.col("sales")).alias("sales"))


def far_value_reference(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """The same cells set to the largest ``sales`` the other rows hold."""
    sel = pl.col(ENTITY).is_in(_central(df, k)) & (pl.col(TIME) == _week(40))
    top = float(df.filter(~sel)["sales"].max())
    return df.with_columns(pl.when(sel).then(pl.lit(top)).otherwise(pl.col("sales"))
                           .alias("sales"))


def off_grid(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` rows moved off the weekly grid (three days later), one in each of ``k``
    entities."""
    ents = _last(df, k)
    sel = pl.col(ENTITY).is_in(ents) & (pl.col(TIME) == _week(25))
    return df.with_columns(pl.when(sel).then(pl.col(TIME) + pl.duration(days=3))
                           .otherwise(pl.col(TIME)).alias(TIME)).sort(ENTITY, TIME)


def duplicated(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` rows duplicated (one (entity, week) cell twice in each of ``k`` entities)."""
    ents = _last(df, k)
    dup = df.filter(pl.col(ENTITY).is_in(ents) & (pl.col(TIME) == _week(25)))
    return pl.concat([df, dup]).sort(ENTITY, TIME) if k else df


def rare_state(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """A rare value of the state column: ``days = 5`` in one week of each of ``k``
    entities."""
    ents = _last(df, k)
    sel = pl.col(ENTITY).is_in(ents) & (pl.col(TIME) == _week(10))
    return df.with_columns(pl.when(sel).then(5).otherwise(pl.col("days")).alias("days"))


PLANTS: dict[str, Callable[[pl.DataFrame, int], pl.DataFrame]] = {
    "before": one_period_before,
    "after": one_period_after,
    "short": short_lived,
    "late": start_late,
    "early": end_early,
    "missing": missing_periods,
    "outage": outage,
    "far_level": far_level,
    "far_shift": far_shift,
    "far_value": far_value,
    "off_grid": off_grid,
    "duplicated": duplicated,
    "rare_state": rare_state,
}


def planted(plant: str | None, k: int, base: pl.DataFrame | None = None) -> pl.DataFrame:
    df = floor_panel() if base is None else base
    return df if plant is None or k == 0 else PLANTS[plant](df, k)


def option(value_cols: list[str] | None = None) -> dict[str, object]:
    return {"time_col": TIME, "entity_col": ENTITY,
            "value_cols": list(VALUES if value_cols is None else value_cols)}


#: the fourth form's references: the same rows or entities set to the most extreme value or
#: level the others hold
REFERENCES: dict[str, Callable[[pl.DataFrame, int], pl.DataFrame]] = {
    "far_level": far_level_reference,
    "far_shift": far_shift_reference,
    "far_value": far_value_reference,
}


__all__ = ["REFERENCES", "ENTITY", "N_ENT", "N_STEPS", "PLANTS", "START", "TIME", "VALUES", "floor_panel",
           "option", "planted"]
