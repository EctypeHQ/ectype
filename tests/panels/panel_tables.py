"""Fabricated panels for the panel-robustness work (ADR-0026). No real data: every value is
drawn from a seeded generator here.

* :func:`retail_panel` reproduces the shape of a weekly store-traffic table that a user
  reported (111 stores x 147 weeks ending on a Saturday, unbalanced, lognormal store levels,
  multiplicative AR(1) noise, optional annual season, late openers, three very short stores,
  runs of zero weeks for counter outages, a few partial weeks with proportionally lower
  traffic, whole-number columns).
* :func:`retail_tx_panel`: the same with ``transactions``, a bounded share of traffic
  (conversion between 2% and 150%), both whole numbers.
* :func:`temperature_panel`: daily temperatures by station, additive and symmetric, negative
  values ordinary, a strong annual cycle.
* :func:`tickets_panel`: daily tickets per team, small Poisson counts with many zeros that
  are ordinary values (not outages).
* :func:`branch_panel`: weekly revenue and profit by branch; revenue positive and
  right-skewed, profit a thin margin of it that changes sign.

``PANELS`` maps a name to ``(builder, time_col, entity_col, value_cols)``.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl

#: a Saturday
RETAIL_START = dt.date(2023, 1, 7)


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    """Stationary AR(1) of length ``n`` with marginal standard deviation ``sd``."""
    e = rng.normal(0.0, sd * np.sqrt(1.0 - phi * phi), n)
    out = np.empty(n)
    out[0] = rng.normal(0.0, sd)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + e[i]
    return out


def retail_panel(seed: int = 0, *, n_stores: int = 111, n_weeks: int = 147,
                 season: float = 0.0, n_late: int = 7, outage_share: float = 0.005,
                 n_partial: int = 18, days_dtype: Any = pl.Float64,
                 traffic_dtype: Any = pl.Int64) -> pl.DataFrame:
    """Weekly store traffic. ``season`` is the peak-to-trough ratio of an annual factor
    minus one (0.3: the peak week is 30% above the trough week); 0 gives none.

    ``traffic_days`` is held as ``days_dtype`` (whole numbers either way; ``Float64`` by
    default, as in a table read from a file that writes ``7.0``)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_weeks)
    # store levels: lognormal with a slightly heavy right tail (90th / 10th of store means
    # about 3.3, a few large stores)
    z = rng.standard_normal(n_stores)
    log_level = np.log(8_000.0) + 0.37 * z + 0.09 * np.maximum(z, 0.0) ** 3
    # annual factor, multiplicative, peak-to-trough (1 + season)
    amp = 0.5 * np.log1p(season)
    seas = amp * np.sin(2 * np.pi * t / 52.1775 + 1.3)
    rows: list[tuple[str, int, float, float]] = []
    late = set(rng.choice(np.arange(3, n_stores), size=n_late, replace=False).tolist())
    # three very short histories (rows), on a panel of 10 stores or more
    short = {0: 4, 1: 9, 2: 15} if n_stores >= 10 else {}
    for s in range(n_stores):
        if s in short:
            k = short[s]
            first = int(rng.integers(n_weeks // 3, n_weeks - k))
        elif s in late:
            first = int(rng.integers(20, 120))
            k = n_weeks - first
        else:
            first, k = 0, n_weeks
        tt = t[first: first + k]
        slope = rng.normal(0.0, 0.0025)            # small drift per week on the log scale
        noise = _ar1(rng, k, 0.97, 0.36) + rng.normal(0.0, 0.025, k)
        y = np.exp(log_level[s] + seas[tt] + slope * (tt - tt.mean()) + noise)
        # rare promotions / events: a week several times the store's typical level
        spike = rng.random(k) < 0.0015
        y = np.where(spike, y * rng.uniform(2.0, 3.2, k), y)
        if s == 0 and short:
            # 4 rows, 2 of them zero (counter not yet running), then two climbing weeks
            y = np.array([0.0, 0.0, 2_000.0, 5_000.0])
        for i in range(k):
            rows.append((f"S{s:03d}", int(tt[i]), float(y[i]), 7.0))
    df = pl.DataFrame(rows, schema=["store", "step", "traffic", "traffic_days"],
                      orient="row")
    n = df.height
    traffic = df["traffic"].to_numpy().copy()
    days = df["traffic_days"].to_numpy().copy()
    store = df["store"].to_numpy()
    # zero runs (outages, closures) on stores with a full history: runs of 1 to 5 weeks
    target = int(round(outage_share * n))
    eligible = np.flatnonzero(~np.isin(store, [f"S{s:03d}" for s in short]))
    placed = 0
    runs = [5] + [int(x) for x in rng.choice([1, 1, 1, 2, 2, 3, 4], 200)]
    for r in runs:
        if placed >= target:
            break
        r = min(r, target - placed)
        i = int(rng.choice(eligible))
        seg = np.arange(i, i + r)
        if seg[-1] >= n or len(set(store[seg])) > 1 or np.any(traffic[seg] == 0):
            continue
        traffic[seg] = 0.0
        placed += r
    # partial weeks (opening or closing days): days 1..6 and proportionally lower traffic
    cand = np.flatnonzero((traffic > 0) & ~np.isin(store, [f"S{s:03d}" for s in short]))
    part = rng.choice(cand, size=n_partial, replace=False)
    d = rng.integers(1, 7, n_partial).astype(np.float64)
    days[part] = d
    traffic[part] = traffic[part] * d / 7.0
    df = df.with_columns(
        week=pl.lit(RETAIL_START) + pl.duration(weeks=pl.col("step")),
        traffic=pl.Series(np.round(traffic)).cast(traffic_dtype),
        traffic_days=pl.Series(days).cast(days_dtype),
    )
    return df.select("store", "week", "traffic", "traffic_days").sort("store", "week")


def retail_tx_panel(seed: int = 0, **kwargs: Any) -> pl.DataFrame:
    """:func:`retail_panel` with ``transactions``: traffic times a conversion rate that is a
    store level (median 30%) with slow persistent wander, kept between 2% and 150% (a counter
    that undercounts can see more transactions than visitors), both whole numbers. An outage
    week has zero of both."""
    df = retail_panel(seed, **kwargs)
    rng = np.random.default_rng(seed + 10_000)
    stores = df["store"].unique(maintain_order=True).to_list()
    conv = []
    for s in stores:
        k = int((df["store"] == s).sum())
        base = np.log(0.3) + 0.35 * rng.standard_normal()
        conv.append(np.exp(base + _ar1(rng, k, 0.8, 0.12)))
    c = np.clip(np.concatenate(conv), 0.02, 1.5)
    traffic = df["traffic"].cast(pl.Float64).to_numpy()
    tx = np.round(traffic * c)
    # the rounded ratio of a small week can leave the range: keep every row inside it
    tx = np.where(traffic > 0, np.clip(tx, np.ceil(0.02 * traffic), np.floor(1.5 * traffic)), 0)
    return df.with_columns(transactions=pl.Series(tx).cast(pl.Int64))


def temperature_panel(seed: int = 0, *, n_stations: int = 30, n_days: int = 800,
                      season: float = 9.0) -> pl.DataFrame:
    """Daily mean temperature (degrees C, one decimal) by station: station offsets N(0, 4),
    an annual cycle of amplitude ``season``, AR(1) weather (lag 0.75, sd 3.0). Additive and
    symmetric; values below zero are ordinary."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    seas = season * np.sin(2 * np.pi * t / 365.25 - 1.9)
    start = dt.date(2022, 1, 1)
    out = []
    for s in range(n_stations):
        y = 9.0 + rng.normal(0.0, 4.0) + seas + _ar1(rng, n_days, 0.75, 3.0)
        out.append(pl.DataFrame({
            "station": [f"W{s:03d}"] * n_days,
            "date": pl.date_range(start, start + dt.timedelta(days=n_days - 1), eager=True),
            "temp": np.round(y, 1)}))
    return pl.concat(out)


def tickets_panel(seed: int = 0, *, n_teams: int = 50, n_days: int = 300) -> pl.DataFrame:
    """Daily support tickets per team: Poisson counts with a team rate (lognormal, median
    1.2 a day), fewer at weekends, and a slowly varying load; about 30% of the rows are zero
    and the zeros are ordinary values."""
    rng = np.random.default_rng(seed)
    start = dt.date(2024, 1, 1)                       # a Monday
    t = np.arange(n_days)
    week = np.where(t % 7 >= 5, 0.35, 1.0)
    out = []
    for s in range(n_teams):
        rate = np.exp(np.log(1.2) + 0.6 * rng.standard_normal())
        load = np.exp(_ar1(rng, n_days, 0.9, 0.25))
        y = rng.poisson(rate * week * load)
        out.append(pl.DataFrame({
            "team": [f"T{s:03d}"] * n_days,
            "day": pl.date_range(start, start + dt.timedelta(days=n_days - 1), eager=True),
            "tickets": y.astype(np.int64)}))
    return pl.concat(out)


def branch_panel(seed: int = 0, *, n_branches: int = 80, n_weeks: int = 104) -> pl.DataFrame:
    """Weekly revenue and profit by branch. Revenue: lognormal branch levels (sd 0.5 on the
    log scale), multiplicative AR(1) noise. Profit: a branch margin N(4%, 3%) of revenue plus
    additive noise, so it changes sign on about a fifth of the rows."""
    rng = np.random.default_rng(seed)
    start = dt.date(2023, 1, 2)
    t = np.arange(n_weeks)
    out = []
    for s in range(n_branches):
        level = np.exp(np.log(50_000.0) + 0.5 * rng.standard_normal())
        rev = level * np.exp(_ar1(rng, n_weeks, 0.8, 0.12))
        margin = rng.normal(0.04, 0.03)
        profit = margin * rev + level * _ar1(rng, n_weeks, 0.3, 0.03)
        out.append(pl.DataFrame({
            "branch": [f"B{s:03d}"] * n_weeks,
            "week": [start + dt.timedelta(weeks=int(i)) for i in t],
            "revenue": np.round(rev, 2),
            "profit": np.round(profit, 2)}))
    return pl.concat(out)


PANELS: dict[str, tuple[Callable[..., pl.DataFrame], str, str, list[str]]] = {
    "retail": (retail_panel, "week", "store", ["traffic", "traffic_days"]),
    "retail_tx": (retail_tx_panel, "week", "store", ["traffic", "transactions"]),
    "temperature": (temperature_panel, "date", "station", ["temp"]),
    "tickets": (tickets_panel, "day", "team", ["tickets"]),
    "branch": (branch_panel, "week", "branch", ["revenue", "profit"]),
}

__all__ = ["PANELS", "RETAIL_START", "branch_panel", "retail_panel", "retail_tx_panel", "temperature_panel",
           "tickets_panel"]
