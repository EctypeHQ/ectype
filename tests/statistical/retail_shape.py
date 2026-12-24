"""Fabricated retail tables of many stores in two seasons, and the readings the
other fixtures lack. No number is taken from any real table."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

WEEKS = 207


def panel(seed: int, entities: int = 120, weeks: int = WEEKS) -> pl.DataFrame:
    """Weekly units of two groups of stores: a holiday peak, and a spring and summer season."""
    r = np.random.default_rng(seed)
    t = np.arange(weeks)
    week = t % 52
    holiday = np.exp(-0.5 * ((week - 48) / 1.6) ** 2)
    summer = np.exp(-0.5 * ((week - 24) / 7.0) ** 2)
    rows = []
    for e in range(entities):
        group = "holiday" if e % 2 == 0 else "summer"
        shape = 1.1 * holiday if group == "holiday" else 0.9 * summer
        level = r.normal(5.0, 0.6)
        y = np.exp(level + shape + r.normal(0, 0.18, weeks))
        rows.append(pl.DataFrame({"store": [f"s{e:03d}"] * weeks, "group": [group] * weeks,
                                  "week": [date(2020, 1, 6) + timedelta(weeks=int(i)) for i in t],
                                  "units": np.round(y, 2)}))
    return pl.concat(rows)


def _logs(df: pl.DataFrame) -> np.ndarray:
    """Entities x weeks, in logs, of the entities with a value in every week."""
    out = []
    for _, part in df.sort("week").group_by("store", maintain_order=True):
        y = part["units"].to_numpy().astype(float)
        if y.size == WEEKS and np.isfinite(y).all():
            out.append(np.log(np.maximum(y, 1e-6)))
    return np.asarray(out)


def seasonal_acf(df: pl.DataFrame, lag: int = 52) -> float:
    """The median over entities of the autocorrelation at the seasonal lag."""
    return float(np.median([np.corrcoef(y[lag:], y[:-lag])[0, 1] for y in _logs(df)]))


def season_groups(df: pl.DataFrame) -> tuple[float, float, float]:
    """Each entity by its own series: the shares whose holiday weeks alone, and whose summer
    weeks alone, stand at least 0.4 (in logs) above the weeks of neither season; and the share
    with both."""
    y = _logs(df)
    week = np.arange(y.shape[1]) % 52
    peak, warm = np.abs(week - 48) <= 1, np.abs(week - 24) <= 6
    rest = ~(np.abs(week - 48) <= 5) & ~(np.abs(week - 24) <= 16)
    base = np.median(y[:, rest], axis=1)
    a = np.median(y[:, peak], axis=1) - base > 0.4
    b = np.median(y[:, warm], axis=1) - base > 0.4
    return float((a & ~b).mean()), float((b & ~a).mean()), float((a & b).mean())
