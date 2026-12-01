"""Fabricated event tables and single series for the panel stage of ADR-0031, with plants.
No real data: every value is drawn from a seeded generator here.

* :func:`event_table`: visits of customers over 120 days: a type (``A``, ``B``, ``C``, a
  Markov chain in which ``C`` never follows ``A``) and an amount (lognormal).
* :func:`daily_series`: one daily series of 400 days with a weekly cycle and AR(1) noise.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import numpy as np
import polars as pl

T0 = dt.datetime(2024, 1, 1)
EV_TIME, EV_ENTITY = "at", "customer"
#: transition probabilities (rows: from A, B, C): C never follows A
_P = np.array([[0.6, 0.4, 0.0], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4]])
_TYPES = np.array(["A", "B", "C"])


def event_table(n_ent: int = 41, days: int = 120, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_ent):
        rate = np.exp(np.log(0.6) + 0.4 * rng.standard_normal())       # events a day
        n = max(5, int(rng.poisson(rate * days)))
        t = np.sort(rng.random(n) * days * 86_400.0)
        s = np.empty(n, dtype=np.int64)
        s[0] = rng.integers(0, 3)
        for i in range(1, n):
            s[i] = rng.choice(3, p=_P[s[i - 1]])
        rows.append(pl.DataFrame({
            EV_ENTITY: [f"C{e:03d}"] * n,
            EV_TIME: [T0 + dt.timedelta(seconds=float(x)) for x in t],
            "kind": _TYPES[s].tolist(),
            "amount": np.round(np.exp(3.0 + 0.5 * rng.standard_normal(n)), 2)}))
    return pl.concat(rows).sort(EV_ENTITY, EV_TIME)


def _last(df: pl.DataFrame, col: str, k: int) -> list[str]:
    ents = df[col].unique().sort().to_list()
    return ents[len(ents) - k:] if k else []


def rare_type(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` events (the last event of ``k`` customers) of a type no other event has."""
    df = df.with_row_index("__i")
    last = df.group_by(EV_ENTITY).agg(pl.col("__i").max())
    pick = last.filter(pl.col(EV_ENTITY).is_in(_last(df, EV_ENTITY, k)))["__i"]
    return df.with_columns(pl.when(pl.col("__i").is_in(pick)).then(pl.lit("Z"))
                           .otherwise(pl.col("kind")).alias("kind")).drop("__i")


def rare_transition(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` transitions from ``A`` to ``C`` (none in the source): in ``k`` customers, the
    first event that follows an ``A`` (and is followed by a ``C`` or ends the sequence, so no
    other transition is new) is made a ``C``."""
    out = []
    want = set(_last(df, EV_ENTITY, k))
    for (ent,), g in df.group_by([EV_ENTITY], maintain_order=True):
        kinds = g["kind"].to_list()
        if ent in want:
            for i in range(1, len(kinds)):
                nxt = kinds[i + 1] if i + 1 < len(kinds) else None
                if kinds[i - 1] == "A" and kinds[i] != "C" and nxt in (None, "C", "A", "B"):
                    # C -> next must be a transition the source has (C -> A, B, C all are)
                    kinds[i] = "C"
                    break
        out.append(g.with_columns(pl.Series("kind", kinds)))
    return pl.concat(out)


def early_event(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` customers have one event 30 days before every other event."""
    extra = []
    for ent in _last(df, EV_ENTITY, k):
        first = df.filter(pl.col(EV_ENTITY) == ent).head(1)
        extra.append(first.with_columns(pl.col(EV_TIME) - pl.duration(days=30)))
    return pl.concat([df, *extra]).sort(EV_ENTITY, EV_TIME) if extra else df


def far_amount(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` events (the first of ``k`` customers) with an amount 1e6 times its own."""
    df = df.with_row_index("__i")
    first = df.group_by(EV_ENTITY).agg(pl.col("__i").min())
    pick = first.filter(pl.col(EV_ENTITY).is_in(_last(df, EV_ENTITY, k)))["__i"]
    return df.with_columns(pl.when(pl.col("__i").is_in(pick)).then(pl.col("amount") * 1e6)
                           .otherwise(pl.col("amount")).alias("amount")).drop("__i")


def far_gap(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` customers whose last event is moved 60 days later (one far gap each)."""
    df = df.with_row_index("__i")
    last = df.group_by(EV_ENTITY).agg(pl.col("__i").max())
    pick = last.filter(pl.col(EV_ENTITY).is_in(_last(df, EV_ENTITY, k)))["__i"]
    return df.with_columns(pl.when(pl.col("__i").is_in(pick))
                           .then(pl.col(EV_TIME) + pl.duration(days=60))
                           .otherwise(pl.col(EV_TIME)).alias(EV_TIME)).drop("__i")


EVENT_PLANTS: dict[str, Callable[[pl.DataFrame, int], pl.DataFrame]] = {
    "rare_type": rare_type, "rare_transition": rare_transition, "early_event": early_event,
    "far_amount": far_amount, "far_gap": far_gap,
}

SR_TIME = "day"


def daily_series(days: int = 400, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    e = np.zeros(days)
    for i in range(1, days):
        e[i] = 0.6 * e[i - 1] + rng.normal(0, 8)
    y = 200 + 0.05 * t + 25 * np.sin(2 * np.pi * t / 7) + e
    return pl.DataFrame({SR_TIME: [T0.date() + dt.timedelta(days=int(i)) for i in t],
                         "visits": np.round(y, 1)})


def sr_before(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` rows before the series (``k`` days earlier, ordinary values)."""
    first = df.head(1)
    extra = [first.with_columns(pl.col(SR_TIME) - pl.duration(days=i + 1)) for i in range(k)]
    return pl.concat([*extra, df]).sort(SR_TIME) if k else df


def sr_missing(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` missing days (every 17th day from day 100)."""
    drop = [T0.date() + dt.timedelta(days=100 + 17 * i) for i in range(k)]
    return df.filter(~pl.col(SR_TIME).is_in(drop))


def sr_duplicated(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` days with a second, different row."""
    pick = df.slice(50, k).with_columns(pl.col("visits") + 30.0)
    return pl.concat([df, pick]).sort(SR_TIME) if k else df


def sr_far(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """``k`` values 1e6 times their own (every 23rd day from day 60)."""
    days = [T0.date() + dt.timedelta(days=60 + 23 * i) for i in range(k)]
    return df.with_columns(pl.when(pl.col(SR_TIME).is_in(days)).then(pl.col("visits") * 1e6)
                           .otherwise(pl.col("visits")).alias("visits"))


SERIES_PLANTS: dict[str, Callable[[pl.DataFrame, int], pl.DataFrame]] = {
    "before": sr_before, "missing": sr_missing, "duplicated": sr_duplicated, "far": sr_far,
}

__all__ = ["EVENT_PLANTS", "EV_ENTITY", "EV_TIME", "SERIES_PLANTS", "SR_TIME", "daily_series",
           "event_table"]
