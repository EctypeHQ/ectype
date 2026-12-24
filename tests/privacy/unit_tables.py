"""Fabricated tables with planted records for the privacy-unit work (ADR-0029). No real data:
every value is drawn from a seeded generator here.

:func:`planted_table` builds a table of orders in which customers (the privacy unit) own from
1 to several hundred rows each, and plants rare records held by a chosen number of dedicated
plant customers:

* ``segment``: the category label ``"PLANTSEG"`` (the other labels are common);
* ``qty``: the discrete value ``777`` (the other values are a few common codes);
* ``amount``: the largest values of the table, ``5,000,000`` to ``5,100,000`` (the others
  stay below ``60,000``): an extreme run;
* ``channel`` and ``region``: the joint cell ``("web", "north")``; both labels are common,
  the pair occurs on plant rows only;
* ``lat`` and ``lon``: one repeated coordinate, ``(47.123456, 8.654321)``; the others are
  spread over a region;
* ``ref_code``: a formatted identifier, ``"QX#" + 7 digits`` on plant rows; the others are
  ``"AB-" + 6 digits``.

With ``plant_units=1`` one customer holds every plant on ``plant_rows`` rows (24 by
default): a support of 10 is met by rows and not by units. With 9, 10 or 11 plant customers
each holds the plants on ``rows_each`` rows (3 by default).

``unit_kind`` is ``"int"`` (``customer_id`` 1, 2, ...), ``"text"`` (``"C00017"``) or
``"int_nulls"`` (about 2% of ordinary rows have no customer). ``second_unit=True`` adds
``store_id``, a second unit column; with ``plant_split="stores"`` the plant rows belong to many
customers but one store.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

PLANT_LABEL = "PLANTSEG"
PLANT_VALUE = 777
PLANT_AMOUNT = (5_000_000.0, 5_100_000.0)
ORDINARY_AMOUNT_MAX = 60_000.0
PLANT_CELL = ("web", "north")
PLANT_POINT = (47.123456, 8.654321)
PLANT_CODE_PREFIX = "QX#"

SEGMENTS = ["retail", "wholesale", "online", "partner", "staff"]
QTY_CODES = [1, 2, 3, 5, 10, 12, 20, 24, 50, 100]
CHANNELS = ["web", "store", "phone"]
REGIONS = ["north", "south", "east", "west"]


def _unit_sizes(rng: np.random.Generator, n_units: int, max_rows: int) -> np.ndarray:
    """Rows per ordinary customer: log-uniform from 1 to ``max_rows``."""
    return np.clip(np.round(np.exp(rng.uniform(0.0, np.log(max_rows), n_units))), 1,
                   max_rows).astype(np.int64)


def planted_table(seed: int = 0, *, n_units: int = 160, max_rows: int = 300,
                  plant_units: int = 1, plant_rows: int = 24, rows_each: int = 3,
                  unit_kind: str = "int", second_unit: bool = False,
                  plant_split: str = "customers") -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    sizes = _unit_sizes(rng, n_units, max_rows)
    unit = np.repeat(np.arange(1, n_units + 1), sizes)
    n = unit.size
    # ordinary rows: every label is common, the pair (web, north) never occurs
    segment = rng.choice(SEGMENTS, n, p=[0.4, 0.2, 0.2, 0.15, 0.05])
    qty = rng.choice(QTY_CODES, n)
    amount = np.round(np.exp(rng.normal(6.0, 1.0, n)), 2)
    amount = np.minimum(amount, ORDINARY_AMOUNT_MAX - 1.0)
    channel = rng.choice(CHANNELS, n, p=[0.45, 0.35, 0.20])
    region = np.where(channel == "web", rng.choice(REGIONS[1:], n),
                      rng.choice(REGIONS, n, p=[0.4, 0.2, 0.2, 0.2]))
    # each customer orders around a home location
    home_lat = rng.uniform(45.8, 47.8, n_units + 1)
    home_lon = rng.uniform(6.0, 10.5, n_units + 1)
    lat = np.round(home_lat[unit] + rng.normal(0, 0.05, n), 6)
    lon = np.round(home_lon[unit] + rng.normal(0, 0.05, n), 6)
    code = np.array([f"AB-{v:06d}" for v in rng.choice(10**6, n, replace=False)])
    store = rng.integers(1, 41, n)

    # the plant rows
    if plant_units == 1:
        p_unit = np.full(plant_rows, n_units + 1)
    else:
        p_unit = np.repeat(np.arange(n_units + 1, n_units + 1 + plant_units), rows_each)
    k = p_unit.size
    if second_unit and plant_split == "stores":
        # many customers (ordinary ones), one store
        p_unit = rng.choice(np.arange(1, n_units + 1), k, replace=False)
        p_store = np.full(k, 99)
    else:
        p_store = rng.integers(1, 41, k)
    p_lat = np.full(k, PLANT_POINT[0])
    p_lon = np.full(k, PLANT_POINT[1])
    p_code = np.array([f"{PLANT_CODE_PREFIX}{v:07d}" for v in rng.choice(10**7, k,
                                                                          replace=False)])
    frame: dict[str, Any] = {
        "customer_id": np.concatenate([unit, p_unit]),
        "segment": np.concatenate([segment, np.full(k, PLANT_LABEL)]),
        "qty": np.concatenate([qty, np.full(k, PLANT_VALUE)]).astype(np.int64),
        "amount": np.concatenate([amount, np.round(rng.uniform(*PLANT_AMOUNT, k), 2)]),
        "channel": np.concatenate([channel, np.full(k, PLANT_CELL[0])]),
        "region": np.concatenate([region, np.full(k, PLANT_CELL[1])]),
        "lat": np.concatenate([lat, p_lat]),
        "lon": np.concatenate([lon, p_lon]),
        "ref_code": np.concatenate([code, p_code]),
    }
    if second_unit:
        frame["store_id"] = np.concatenate([store, p_store]).astype(np.int64)
    order = rng.permutation(n + k)
    df = pl.DataFrame({c: v[order] for c, v in frame.items()})
    if unit_kind == "text":
        df = df.with_columns(pl.format("C{}", pl.col("customer_id").cast(pl.String)
                                       .str.zfill(5)).alias("customer_id"))
    elif unit_kind == "int_nulls":
        plant = (df["segment"] == PLANT_LABEL).to_numpy()
        drop = (rng.random(df.height) < 0.02) & ~plant
        df = df.with_columns(pl.when(pl.Series(drop)).then(None)
                             .otherwise(pl.col("customer_id")).alias("customer_id"))
    elif unit_kind != "int":
        raise ValueError(f"unknown unit_kind {unit_kind!r}")
    return df


def plant_rows_mask(df: pl.DataFrame) -> np.ndarray:
    return (df["segment"] == PLANT_LABEL).to_numpy()
