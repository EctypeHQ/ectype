"""Two more fabricated panels for the grid-then-fill prototype (ADR-0030). No real data: every
value is drawn here from a seeded generator, like ``tests/panels/panel_tables.py``.

* :func:`promo_panel`: weekly store traffic with a **categorical row column** (``promo``:
  none, flyer, tv; a persistent per-store chain, traffic higher in promotion weeks) and an
  entity attribute (``region``, which moves the store's level).
* :func:`two_kind_panel`: weekly sales and staff of **two kinds of entity** (``format``:
  kiosk or hyper, two hundred times apart in sales), a second attribute (``region``), a small
  whole-number measure (``staff``) that follows the kind. The shape on which one normal over
  entity levels fails (ADR-0026, BLS).

``PROTO_PANELS`` maps a name to ``(builder, time_col, entity_col, value_cols, attributes)``.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import numpy as np
import polars as pl

START = dt.date(2023, 1, 7)


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    e = rng.normal(0.0, sd * np.sqrt(1.0 - phi * phi), n)
    out = np.empty(n)
    out[0] = rng.normal(0.0, sd)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + e[i]
    return out


def promo_panel(seed: int = 0, *, n_stores: int = 80, n_weeks: int = 120) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    regions = np.array(["north", "south", "east", "west"])
    shift = {"north": 0.0, "south": 0.25, "east": -0.2, "west": 0.1}
    uplift = {"none": 1.0, "flyer": 1.25, "tv": 1.6}
    rows = []
    for s in range(n_stores):
        reg = regions[s % 4]
        lvl = np.log(5_000.0) + shift[reg] + 0.35 * rng.standard_normal()
        noise = _ar1(rng, n_weeks, 0.9, 0.2)
        state = "none"
        for w in range(n_weeks):
            u = rng.random()
            if state == "none":
                state = "flyer" if u < 0.08 else ("tv" if u < 0.11 else "none")
            elif u > 0.7:                        # a promotion lasts about three weeks
                state = "none"
            y = np.exp(lvl + noise[w]) * uplift[state]
            rows.append((f"P{s:03d}", START + dt.timedelta(weeks=w), reg, state,
                         int(round(y))))
    return pl.DataFrame(rows, schema=["store", "week", "region", "promo", "traffic"],
                        orient="row").with_columns(pl.col("traffic").cast(pl.Int64))


def two_kind_panel(seed: int = 0, *, n_entities: int = 120, n_weeks: int = 104
                   ) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    regions = np.array(["r1", "r2", "r3", "r4", "r5"])
    rows = []
    for s in range(n_entities):
        hyper = rng.random() < 0.4
        fmt = "hyper" if hyper else "kiosk"
        reg = regions[int(rng.integers(0, 5))]
        lvl = (np.log(60_000.0) if hyper else np.log(300.0)) + 0.3 * rng.standard_normal()
        staff_lvl = (60.0 if hyper else 2.0) * np.exp(0.15 * rng.standard_normal())
        noise = _ar1(rng, n_weeks, 0.9, 0.15)
        snoise = _ar1(rng, n_weeks, 0.95, 0.08)
        for w in range(n_weeks):
            sales = round(float(np.exp(lvl + noise[w])), 2)
            staff = max(1, int(round(staff_lvl * np.exp(snoise[w]))))
            rows.append((f"K{s:03d}", START + dt.timedelta(weeks=w), fmt, reg, sales, staff))
    return pl.DataFrame(rows, schema=["shop", "week", "format", "region", "sales", "staff"],
                        orient="row").with_columns(pl.col("staff").cast(pl.Int64))


def _retail_n(n: int) -> Callable[..., pl.DataFrame]:
    """``retail_panel`` of ``tests/panels`` with ``n`` stores (fewer entities)."""
    def build(seed: int = 0) -> pl.DataFrame:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests" / "panels"))
        from panel_tables import retail_panel
        return retail_panel(seed, n_stores=n)
    return build


PROTO_PANELS: dict[str, tuple[Callable[..., pl.DataFrame], str, str, list[str], list[str]]] = {
    "promo": (promo_panel, "week", "store", ["traffic", "promo"], ["region"]),
    "two_kind": (two_kind_panel, "week", "shop", ["sales", "staff"], ["format", "region"]),
    "retail_n20": (_retail_n(20), "week", "store", ["traffic", "traffic_days"], []),
    "retail_n40": (_retail_n(40), "week", "store", ["traffic", "traffic_days"], []),
}
