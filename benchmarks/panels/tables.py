"""Public panel-shaped tables for the panel-suggestion measurements (ADR-0020).

Each loader returns the whole table as it is used here: one entity column, one time column
(``pl.Date``) and the table's other columns. :func:`split_entities` then draws whole entities
with a seed into a training table and an entity-disjoint holdout, each of at most ``max_rows``
rows. Nothing here prints a cell value.

The data folder is passed on the command line (``--data``); its layout is that of the public
collection the benchmark notes describe (``<theme>/<dataset>/<file>``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl


@dataclass(frozen=True)
class PanelTable:
    name: str
    entity: str
    time: str
    load: Callable[[Path], pl.DataFrame]


def _epa(root: Path) -> pl.DataFrame:
    """EPA AQS daily PM2.5, 2023: one row per monitor per day (monitor = state, county,
    site and instrument number). The file has a second row per monitor and day for the
    second pollutant standard; the first in file order is kept."""
    path = root / "time-and-linked" / "epa-aqs-daily-pm25-2023" / "daily_88101_2023.csv"
    codes = {c: pl.String for c in ("State Code", "County Code", "Site Num", "Parameter Code",
                                     "Method Code")}
    df = pl.read_csv(path, schema_overrides=codes, try_parse_dates=True,
                     infer_schema_length=50_000)
    df = df.with_columns(
        monitor=pl.concat_str(["State Code", "County Code", "Site Num",
                               pl.col("POC").cast(pl.String)], separator="-"),
        date=pl.col("Date Local").cast(pl.Date))
    df = df.unique(subset=["monitor", "date"], keep="first", maintain_order=True)
    return df.drop("Date Local").sort(["monitor", "date"])


def _bls(root: Path) -> pl.DataFrame:
    """BLS LAUS, state-level monthly series (seasonally adjusted): one row per series per
    month. The month is built from ``year`` and ``period`` (M01..M12)."""
    path = root / "time-and-linked" / "bls-laus-states-monthly" / "la.data.3.AllStatesS.tsv"
    df = pl.read_csv(path, separator="\t", infer_schema_length=0)
    df = df.rename({c: c.strip() for c in df.columns}).with_columns(pl.all().str.strip_chars())
    df = df.with_columns(
        date=pl.date(pl.col("year").cast(pl.Int32),
                     pl.col("period").str.slice(1).cast(pl.Int8), 1),
        value=pl.col("value").cast(pl.Float64, strict=False),
        footnote_codes=pl.when(pl.col("footnote_codes") == "").then(None)
        .otherwise(pl.col("footnote_codes")))
    return df.drop("year", "period").sort(["series_id", "date"])


def _statcan(root: Path) -> pl.DataFrame:
    """Statistics Canada CPI (18-10-0004), long monthly panel: one row per series
    (``VECTOR``) per month."""
    path = root / "linked-and-panels" / "statcan-cpi-18100004" / "18100004.csv"
    df = pl.read_csv(path, infer_schema_length=50_000)
    df = df.rename({df.columns[0]: "REF_DATE"} if df.columns[0].endswith("REF_DATE") else {})
    df = df.with_columns(date=pl.col("REF_DATE").str.to_date("%Y-%m"))
    return df.drop("REF_DATE").sort(["VECTOR", "date"])


TABLES: dict[str, PanelTable] = {
    "epa-pm25": PanelTable("epa-pm25", "monitor", "date", _epa),
    "bls-laus": PanelTable("bls-laus", "series_id", "date", _bls),
    "statcan-cpi": PanelTable("statcan-cpi", "VECTOR", "date", _statcan),
}


def split_entities(df: pl.DataFrame, entity: str, seed: int, max_rows: int
                   ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Whole entities in a seeded random order: the first ones fill the training table up to
    ``max_rows`` rows, the next ones the holdout."""
    sizes = df.group_by(entity).len().sort(entity)
    order = np.random.default_rng(seed).permutation(sizes.height)
    keys = sizes[entity].to_list()
    counts = sizes["len"].to_numpy()
    train: list[object] = []
    hold: list[object] = []
    n_train = n_hold = 0
    for i in order:
        if n_train + counts[i] <= max_rows:
            train.append(keys[i])
            n_train += int(counts[i])
        elif n_hold + counts[i] <= max_rows:
            hold.append(keys[i])
            n_hold += int(counts[i])
        if n_train > 0.98 * max_rows and n_hold > 0.98 * max_rows:
            break
    return (df.filter(pl.col(entity).is_in(train)), df.filter(pl.col(entity).is_in(hold)))
