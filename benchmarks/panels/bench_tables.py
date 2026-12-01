"""The seven development panels of the panel benchmark, prepared as ``PROTOCOL.md`` states.

Every loader returns one long table with the columns ``entity`` (text), ``period``
(``pl.Date``), the table's entity attributes and its measures, one row per entity and period
(source duplicates resolved as stated per table), sorted by entity and period. A
:class:`BenchTable` also records the cadence, the measures, the attributes and the rules that
are checked on it. :func:`pool` draws the entity sample of the protocol and :func:`split`
the per-seed division into training and holdout entities.

The data folder (``--data``, the ``business-panels`` folder of the public collection) is read
as data only. Nothing here prints a cell value.
"""

from __future__ import annotations

import datetime as dt
import io
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

#: the seed of the entity sample (``pool``); the per-seed split uses the run seed
POOL_SEED = 20261128
#: at most this many rows in the entity sample of a table
POOL_ROWS = 60_000
#: share of the sampled entities that go to training in every split
TRAIN_SHARE = 2 / 3


@dataclass(frozen=True)
class Rule:
    """A row rule ``lhs <op> rhs`` between two measures (``rhs`` may be a sum of measures);
    rows with a null in any column of the rule are not counted."""

    name: str
    lhs: str
    op: str  # "<=" or "=="
    rhs: tuple[str, ...]


@dataclass(frozen=True)
class BenchTable:
    name: str
    folder: str
    cadence: str  # "daily", "weekly", "monthly", "quarterly"
    measures: tuple[str, ...]
    attributes: tuple[str, ...]
    load: Callable[[Path], pl.DataFrame]
    rules: tuple[Rule, ...] = field(default_factory=tuple)


def _first_per_cell(df: pl.DataFrame) -> pl.DataFrame:
    """One row per (entity, period): the first in file order (``_row`` is the file order)."""
    return (df.sort("_row").unique(subset=["entity", "period"], keep="first",
                                   maintain_order=True)
            .drop("_row").sort("entity", "period"))


def _co_retail(root: Path) -> pl.DataFrame:
    path = root / "co-retail-city-industry-monthly" / "co_retail_reports_by_industry_and_city.csv"
    df = pl.read_csv(path, infer_schema_length=0).with_row_index("_row")
    df = df.filter(pl.col("naicsCode") != "Total")
    df = df.with_columns(
        entity=pl.concat_str(["city", "naicsCode"], separator="|"),
        period=pl.date(pl.col("year").cast(pl.Int32), pl.col("month").cast(pl.Int8), 1),
        **{c: pl.col(c).cast(pl.Int64, strict=False)
           for c in ("numberOfRetailers", "numberOfReturns", "retailSales")})
    df = df.select("_row", "entity", "period", "city", "naicsCode", "numberOfRetailers",
                   "numberOfReturns", "retailSales")
    return _first_per_cell(df)


def _ct_prison(root: Path) -> pl.DataFrame:
    path = root / "ct-prison-daily-population" / "ct_doc_facility_daily_population.csv"
    df = pl.read_csv(path, infer_schema_length=0).with_row_index("_row")
    df = df.select(
        "_row",
        entity=pl.col("Facility Name").str.strip_chars(),
        period=pl.col("Date").str.to_date("%m/%d/%Y"),
        accused=pl.col("Accused/Other Status Count").cast(pl.Int64, strict=False),
        sentenced=pl.col("Sentenced Status Count").cast(pl.Int64, strict=False),
        total=pl.col("Total Facility Population Count").cast(pl.Int64, strict=False))
    df = df.filter(pl.col("period") >= dt.date(2019, 1, 1))
    return _first_per_cell(df)


_MONTHS = {m: i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September",
     "October", "November", "December"])}
_BRANCHES = ("MAIN", "BAKER", "BLUEBONNET", "CARVER", "CENTRAL", "DELMONT GARDENS",
             "EDEN PARK", "FAIRWOOD", "GREENWELL SPRINGS", "JONES CREEK", "PRIDE",
             "RIVER CENTER", "SCOTLANDVILLE", "SOUTH", "ZACHARY")


def _ebrp_long(path: Path, measure: str) -> pl.DataFrame:
    df = pl.read_csv(path, infer_schema_length=0)
    df = df.with_columns(period=pl.date(pl.col("YEAR").cast(pl.Int32),
                                        pl.col("MONTH").str.strip_chars()
                                        .replace_strict(_MONTHS, return_dtype=pl.Int8), 1))
    long = df.select("period", *_BRANCHES).unpivot(index="period", variable_name="entity",
                                                    value_name=measure)
    return long.with_columns(pl.col(measure).cast(pl.Int64, strict=False))


def _ebrp(root: Path) -> pl.DataFrame:
    base = root / "ebrp-library-branch-monthly"
    circ = _ebrp_long(base / "ebrp_library_circulation.csv", "circulation")
    gate = _ebrp_long(base / "ebrp_library_gate_counts.csv", "gate_count")
    df = circ.join(gate, on=["entity", "period"], how="inner")
    df = df.filter(pl.col("circulation").is_not_null() | pl.col("gate_count").is_not_null())
    return df.select("entity", "period", "circulation", "gate_count").sort("entity", "period")


def _eurostat(root: Path) -> pl.DataFrame:
    path = root / "eurostat-tourism-nights-nuts2-monthly" / "tour_occ_nin2m.tsv"
    df = pl.read_csv(path, separator="\t", infer_schema_length=0, quote_char=None)
    key = df.columns[0]
    df = df.rename({c: c.strip() for c in df.columns[1:]})
    years = [c for c in df.columns[1:]]
    parts = pl.col(key).str.split(",")
    df = df.with_columns(c_resid=parts.list.get(1), month=parts.list.get(3),
                         unit=parts.list.get(4), geo=parts.list.get(5))
    df = df.filter((pl.col("unit") == "NR") & (pl.col("month") != "TOTAL")
                   & pl.col("c_resid").is_in(["DOM", "FOR"])
                   & (pl.col("geo").str.len_chars() == 4)
                   & ~pl.col("geo").str.slice(0, 2).is_in(["EU", "EA"]))
    long = df.select("c_resid", "geo", "month", *years).unpivot(
        index=["c_resid", "geo", "month"], variable_name="year", value_name="cell")
    long = long.with_columns(
        nights=pl.col("cell").str.strip_chars().str.split(" ").list.get(0)
        .cast(pl.Float64, strict=False),
        period=pl.date(pl.col("year").cast(pl.Int32),
                       pl.col("month").str.slice(1).cast(pl.Int8), 1))
    long = long.filter(pl.col("nights").is_not_null())
    long = long.with_columns(entity=pl.concat_str(["c_resid", "geo"], separator="|"),
                             country=pl.col("geo").str.slice(0, 2),
                             nights=pl.col("nights").round(0).cast(pl.Int64))
    return long.select("entity", "period", "c_resid", "country", "nights").sort(
        "entity", "period")


_FDIC_MEASURES = ("ASSET", "DEP", "EQ", "LNLSNET", "NETINC", "INTINC", "EINTEXP", "NONII",
                  "NONIX", "NUMEMP", "ROA")


def _fdic(root: Path) -> pl.DataFrame:
    path = root / "fdic-bank-quarterly" / "fdic_bank_financials_quarterly.csv"
    # the file is 47 API responses written one after the other: the last row of each response
    # runs into the first row of the next (no line break after the quoted state code)
    raw = re.sub(rb'("[A-Z]{2}")(\d)', rb"\1\n\2", path.read_bytes())
    df = pl.read_csv(io.BytesIO(raw), infer_schema_length=0).with_row_index("_row")
    df = df.select(
        "_row", entity=pl.col("CERT").str.strip_chars(),
        period=pl.col("REPDTE").str.strip_chars().str.to_date("%Y%m%d"),
        STALP=pl.col("STALP"),
        **{c: pl.col(c).cast(pl.Int64, strict=False) for c in _FDIC_MEASURES if c != "ROA"},
        ROA=pl.col("ROA").cast(pl.Float64, strict=False))
    return _first_per_cell(df).select("entity", "period", "STALP", *_FDIC_MEASURES)


_NY_MEASURES = {
    "Nursing Home Beds": "nh_beds",
    "Nursing Home Beds Available": "nh_beds_available",
    "Ventilator Beds": "vent_beds",
    "Ventilator Beds Available": "vent_beds_available",
    "Adult Day Health Care Slots": "adhc_slots",
    "Adult Day Health Care Slots Available": "adhc_slots_available",
}


def _ny(root: Path) -> pl.DataFrame:
    path = root / "ny-nursing-home-weekly-census" / "ny_nursing_home_weekly_bed_census.csv"
    cols = ["Facility ID", "County", "Area Office", "Census Date", *_NY_MEASURES]
    lf = pl.scan_csv(path, infer_schema_length=0).select(cols).with_row_index("_row")
    lf = lf.with_columns(
        period=pl.col("Census Date").str.slice(0, 10).str.to_date("%m/%d/%Y"))
    lf = lf.filter(pl.col("period") >= dt.date(2023, 1, 1))
    df = lf.collect()
    df = df.select("_row", entity=pl.col("Facility ID").str.strip_chars(), period="period",
                   county=pl.col("County"), area_office=pl.col("Area Office"),
                   **{v: pl.col(k).cast(pl.Int64, strict=False)
                      for k, v in _NY_MEASURES.items()})
    return _first_per_cell(df)


def _tx_scan(root: Path) -> pl.LazyFrame:
    path = root / "tx-mixed-beverage-receipts" / "tx_mixed_beverage_receipts_2021on.csv"
    lf = pl.scan_csv(path, infer_schema_length=0).with_row_index("_row")
    return lf.with_columns(entity=pl.concat_str(
        ["taxpayer_id", "location_number", "tabc_permit_number"], separator="|"))


def _tx(root: Path, keep: list[str] | None = None) -> pl.DataFrame:
    """``keep``: the sampled entities (the table has 2.4 million rows; only the sample is
    read into memory)."""
    lf = _tx_scan(root)
    if keep is not None:
        lf = lf.filter(pl.col("entity").is_in(keep))
    lf = lf.select(
        "_row", "entity",
        period=pl.col("obligation_end_date").str.slice(0, 10).str.to_date("%Y-%m-%d"),
        location_county=pl.col("location_county"),
        inside_city_limits=pl.col("inside_city_limits"),
        total_sales_receipts=pl.col("total_sales_receipts").cast(pl.Float64, strict=False),
        total_taxable_sales_receipts=pl.col("total_taxable_sales_receipts")
        .cast(pl.Float64, strict=False))
    return _first_per_cell(lf.collect())


TABLES: dict[str, BenchTable] = {t.name: t for t in (
    BenchTable("co-retail", "co-retail-city-industry-monthly", "monthly",
               ("numberOfRetailers", "numberOfReturns", "retailSales"),
               ("city", "naicsCode"), _co_retail,
               (Rule("retailers_le_returns", "numberOfRetailers", "<=",
                     ("numberOfReturns",)),)),
    BenchTable("ct-prison", "ct-prison-daily-population", "daily",
               ("accused", "sentenced", "total"), (), _ct_prison,
               (Rule("total_is_sum", "total", "==", ("accused", "sentenced")),)),
    BenchTable("ebrp-library", "ebrp-library-branch-monthly", "monthly",
               ("circulation", "gate_count"), (), _ebrp),
    BenchTable("eurostat-nights", "eurostat-tourism-nights-nuts2-monthly", "monthly",
               ("nights",), ("c_resid", "country"), _eurostat),
    BenchTable("fdic-banks", "fdic-bank-quarterly", "quarterly", _FDIC_MEASURES, ("STALP",),
               _fdic,
               (Rule("deposits_le_assets", "DEP", "<=", ("ASSET",)),
                Rule("loans_le_assets", "LNLSNET", "<=", ("ASSET",)),
                Rule("equity_le_assets", "EQ", "<=", ("ASSET",)),
                Rule("int_expense_le_int_income", "EINTEXP", "<=", ("INTINC",)))),
    BenchTable("ny-nursing", "ny-nursing-home-weekly-census", "weekly",
               tuple(_NY_MEASURES.values()), ("county", "area_office"), _ny,
               (Rule("nh_available_le_beds", "nh_beds_available", "<=", ("nh_beds",)),
                Rule("vent_available_le_beds", "vent_beds_available", "<=", ("vent_beds",)),
                Rule("adhc_available_le_slots", "adhc_slots_available", "<=",
                     ("adhc_slots",)))),
    BenchTable("tx-beverage", "tx-mixed-beverage-receipts", "monthly",
               ("total_sales_receipts", "total_taxable_sales_receipts"),
               ("location_county", "inside_city_limits"), _tx,
               (Rule("taxable_le_total", "total_taxable_sales_receipts", "<=",
                     ("total_sales_receipts",)),)),
)}


def choose_entities(sizes: pl.DataFrame, max_rows: int = POOL_ROWS,
                    seed: int = POOL_SEED) -> list[str]:
    """Entities (``sizes``: columns ``entity``, ``len``) in a seeded random order, kept while
    the running row total stays within ``max_rows``; an entity that would pass it is skipped
    and the next one tried."""
    sizes = sizes.sort("entity")
    order = np.random.default_rng(seed).permutation(sizes.height)
    keys = sizes["entity"].to_list()
    counts = sizes["len"].to_numpy()
    out: list[str] = []
    total = 0
    for i in order:
        if total + int(counts[i]) <= max_rows:
            out.append(keys[i])
            total += int(counts[i])
    return sorted(out)


def pool(table: BenchTable, data: Path) -> pl.DataFrame:
    """The prepared table restricted to the protocol's entity sample."""
    if table.name == "tx-beverage":
        sizes = (_tx_scan(data).select("entity", "obligation_end_date")
                 .unique().group_by("entity").len().collect())
        return _tx(data, choose_entities(sizes))
    df = table.load(data)
    keep = choose_entities(df.group_by("entity").len())
    return df.filter(pl.col("entity").is_in(keep))


def split(df: pl.DataFrame, seed: int, train_share: float = TRAIN_SHARE
          ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Whole entities: a seeded permutation of the sorted entity keys, the first
    ``round(train_share * n)`` to training, the rest to the holdout."""
    keys = sorted(df["entity"].unique().to_list())
    order = np.random.default_rng(seed).permutation(len(keys))
    n_train = int(round(train_share * len(keys)))
    train_keys = {keys[i] for i in order[:n_train]}
    is_train = pl.col("entity").is_in(sorted(train_keys))
    return df.filter(is_train), df.filter(~is_train)
