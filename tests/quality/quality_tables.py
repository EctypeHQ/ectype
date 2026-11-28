"""Fabricated tables for the data quality analysis (ADR-0027). Seeded; every name and number is
invented.

* :func:`defects`: one table with a known number of each defect kind, in independent columns,
  and the counts as planted (``expected``, computed on the final frame).
* :func:`store_week`: the reported store-by-week case (111 stores x 147 weeks, outage weeks in
  runs, three very short histories, 18 partial weeks), from ``tests/panels/panel_tables.py``.
* Clean tables of several shapes, for the false-finding rate (:data:`CLEAN`): a table of
  orders, a count table whose zeros are real, a table whose negatives are real, a panel with
  late openers that are not defects, and a wide numeric table.
* :func:`ladder`: tables for choosing the score formula (ADR-0027, section 2), each with the
  rank a careful analyst gives it, written down before any score was computed.

Import by bare module name (``from quality_tables import ...``).
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "panels"))
from panel_tables import retail_panel  # noqa: E402

_CITIES = ["Avonmere", "Brackwell", "Calder Vale", "Dunmoor", "Eastholt", "Fernby",
           "Glenrith", "Harrowgate", "Ivybridge", "Juniper Bay", "Kestrel Point", "Larkhill"]
_REGIONS = ["North", "South", "East", "West", "Central"]


def _base(n: int, rng: np.random.Generator) -> dict[str, Any]:
    zips = np.array([f"{z:05d}" for z in rng.choice(np.arange(10000, 99999), 60,
                                                     replace=False)])
    zip_city = rng.choice(_CITIES, 60)
    zi = rng.integers(0, 60, n)
    start = np.datetime64("2023-01-01") + rng.integers(0, 600, n).astype("timedelta64[D]")
    length = rng.integers(1, 40, n).astype("timedelta64[D]")
    a = rng.poisson(6, n)
    b = rng.poisson(3, n)
    c = rng.poisson(9, n)
    return {
        "order_id": np.arange(1, n + 1),
        "region": rng.choice(_REGIONS, n, p=[.3, .25, .2, .15, .1]),
        "zip": zips[zi], "city": zip_city[zi],
        "start_date": start, "end_date": start + length,
        "units_a": a, "units_b": b, "units_c": c, "units_total": a + b + c,
        "amount": np.round(rng.lognormal(4.0, 0.8, n), 2),
        "weight": np.round(rng.normal(50, 8, n), 1),
        "visits": rng.poisson(12, n).astype(np.float64),
        "code": [f"AB-{x:04d}" for x in rng.integers(0, 10000, n)],
        "rating": rng.choice(["good", "fair", "poor", "excellent"], n),
        "supplier": rng.choice(["Norvale Foods", "Quillan Supply", "Brightwater Co",
                                "Hollin & Sons", "Marbeck Trading"], n),
        "price": np.round(rng.lognormal(2.5, 0.6, n), 2),
        "note_code": rng.choice(["K1", "K2", "K3", "K4", "K5", "K6"], n),
        "qty_text": [str(x) for x in rng.integers(1, 500, n)],
        "day_text": [str(np.datetime64("2024-01-01") + int(d)) for d in rng.integers(0, 300, n)],
        "score": np.round(rng.uniform(0, 100, n), 2),
        "opened": np.datetime64("2015-01-01") + rng.integers(0, 3000, n).astype(
            "timedelta64[D]"),
    }


#: what :func:`defects` plants, by check: (column(s), how many)
PLANTED = {
    "missing_cells": ("score", 250),
    "disguised_missing:token": ("rating", 160),           # 120 "N/A" and 40 "unknown"
    "disguised_missing:sentinel": ("amount", 60),         # -999999
    "disguised_missing:default_date": ("opened", 30),     # 1900-01-01
    "duplicate_rows": (None, 75),
    "numbers_as_text": ("qty_text", 40),
    "dates_as_text": ("day_text", 30),
    "mixed_date_formats": ("day_text", 50),
    "stray_decimals": ("visits", 20),
    "format_outliers": ("code", 30),
    "label_variants": ("note_code", 60),
    "sign_exceptions": ("price", 25),
    "encoding_errors": ("supplier", 15),
    "ordering_breaks": (("start_date", "end_date"), 40),
    "sum_breaks": ("units_total", 35),
    "key_attribute_conflicts": (("zip", "city"), 30),
    "extreme_values": ("weight", 12),
}


def defects(seed: int = 0, n: int = 5000) -> tuple[pl.DataFrame, dict[str, int]]:
    """The planted table and the counts of each defect on it (keys of :data:`PLANTED`, plus
    ``key_duplicates``: the order ids that the duplicate rows repeat)."""
    rng = np.random.default_rng(seed)
    d = _base(n, rng)
    dirty = np.zeros(n, dtype=bool)

    def pick(k: int) -> np.ndarray:
        free = np.flatnonzero(~dirty)
        idx = rng.choice(free, k, replace=False)
        dirty[idx] = True
        return idx

    score = d["score"].astype(object)
    score[pick(250)] = None
    rating = d["rating"].astype(object)
    i = pick(160)
    rating[i[:120]] = "N/A"
    rating[i[120:]] = "unknown"
    amount = d["amount"].copy()
    amount[pick(60)] = -999999.0
    opened = d["opened"].copy()
    opened[pick(30)] = np.datetime64("1900-01-01")
    qty = np.array(d["qty_text"], dtype=object)
    qty[pick(40)] = rng.choice(["twelve", "12 units", "approx 5", "see note"], 40)
    days = np.array(d["day_text"], dtype=object)
    i = pick(30)
    days[i] = rng.choice(["2024-02-30", "2024-13-01", "someday", "2024-02-31"], 30)
    i = pick(50)
    days[i] = [dt.date.fromisoformat(x).strftime("%d/%m/%Y") for x in days[i]]
    visits = d["visits"].copy()
    visits[pick(20)] += 0.5
    code = np.array(d["code"], dtype=object)
    i = pick(30)
    code[i] = [c.replace("-", "") for c in code[i]]
    note = np.array(d["note_code"], dtype=object)
    i = pick(60)
    note[i] = [x.lower() if k % 2 else f" {x} " for k, x in enumerate(note[i])]
    weight = d["weight"].copy()
    weight[pick(12)] *= 100
    price = d["price"].copy()
    price[pick(25)] *= -1
    supplier = np.array(d["supplier"], dtype=object)
    i = pick(15)
    supplier[i] = [c.replace("o", "Ã¶", 1) if "o" in c else c + " Ã©" for c in supplier[i]]
    city = np.array(d["city"], dtype=object)
    start, end = d["start_date"].copy(), d["end_date"].copy()
    i = pick(40)
    start[i], end[i] = end[i] + np.timedelta64(1, "D"), start[i]
    total = d["units_total"].copy()
    total[pick(35)] += rng.integers(1, 5, 35)
    # zip -> city conflicts: another city on 30 rows of zips that keep their main city
    i = pick(30)
    city[i] = [_CITIES[(_CITIES.index(c) + 1) % len(_CITIES)] if c in _CITIES else c
               for c in city[i]]
    df = pl.DataFrame({
        **{k: d[k] for k in ("order_id", "region", "zip", "units_a", "units_b", "units_c",
                             "note_code")},
        "note_code": note.astype(str), "city": city.astype(str),
        "start_date": start, "end_date": end, "units_total": total,
        "amount": amount, "weight": weight, "price": price,
        "supplier": supplier.astype(str), "visits": visits, "code": code.astype(str),
        "rating": rating.astype(str), "qty_text": qty.astype(str), "day_text": days.astype(str),
        "score": pl.Series(score.tolist(), dtype=pl.Float64), "opened": opened,
    })
    clean = np.flatnonzero(~dirty)
    dup = rng.choice(clean, 75, replace=False)
    df = pl.concat([df, df[dup.tolist()]])
    expected = {k: v[1] for k, v in PLANTED.items()}
    expected["key_duplicates"] = 75
    return df, expected


def store_week(seed: int = 0) -> tuple[pl.DataFrame, dict[str, int]]:
    """The reported store-by-week table, and what it holds: zero weeks on stores of ordinary
    history (``outage_runs``), very short histories (``short_histories``), partial weeks
    (``partial_periods``)."""
    df = retail_panel(seed)
    sizes = df.group_by("store").len()
    short = sizes.filter(pl.col("len") < 20)["store"].to_list()
    zeros = int(df.filter((pl.col("traffic") == 0) & ~pl.col("store").is_in(short)).height)
    partial = int(df.filter(pl.col("traffic_days") < 7).height)
    return df, {"outage_runs": zeros, "short_histories": len(short),
                "partial_periods": partial}


# -- clean tables ------------------------------------------------------------------------------


def clean_orders(seed: int = 0, n: int = 4000) -> pl.DataFrame:
    rng = np.random.default_rng(1000 + seed)
    d = _base(n, rng)
    return pl.DataFrame({k: d[k] for k in ("order_id", "region", "zip", "city", "start_date",
                                           "end_date", "units_a", "units_b", "units_c",
                                           "units_total", "amount", "weight", "code",
                                           "rating", "opened")})


def clean_counts(seed: int = 0, n_days: int = 900) -> pl.DataFrame:
    """Small counts whose zeros are real values: tickets, defects, returns per team and day
    (one row per team per day)."""
    rng = np.random.default_rng(2000 + seed)
    teams = ["alpha", "beta", "gamma", "delta"]
    day = np.repeat(np.datetime64("2023-01-01") + np.arange(n_days).astype("timedelta64[D]"),
                    len(teams))
    team = np.tile(teams, n_days)
    n = day.size
    lam = rng.gamma(2.0, 0.8, n)
    return pl.DataFrame({
        "day": day, "team": team,
        "tickets": rng.poisson(lam), "defects": rng.poisson(0.3, n),
        "returns": rng.negative_binomial(1, 0.6, n), "minutes": rng.poisson(lam * 30),
    })


def clean_signed(seed: int = 0, n: int = 4000) -> pl.DataFrame:
    """Negatives that are real: temperatures around freezing, profits and balances."""
    rng = np.random.default_rng(3000 + seed)
    revenue = np.round(rng.lognormal(7, 0.6, n), 2)
    return pl.DataFrame({
        "station": rng.choice([f"ST{i:02d}" for i in range(25)], n),
        "temperature": np.round(rng.normal(3, 6, n), 1),
        "revenue": revenue,
        "profit": np.round(revenue * rng.normal(0.04, 0.06, n), 2),
        "balance": np.round(rng.normal(200, 900, n), 2),
        "change": np.round(rng.standard_t(5, n) * 3, 2),
    })


def clean_panel(seed: int = 0, n_stores: int = 80, n_weeks: int = 120) -> pl.DataFrame:
    """A weekly panel with late openers (stores that start later and run to the end), no
    outages, no gaps: none of it is a defect."""
    rng = np.random.default_rng(4000 + seed)
    rows = []
    start = dt.date(2022, 1, 1)
    for s in range(n_stores):
        first = 0 if rng.random() > 0.15 else int(rng.integers(10, 80))
        level = rng.lognormal(np.log(5000), 0.4)
        noise = 0.0
        for w in range(first, n_weeks):
            noise = 0.8 * noise + rng.normal(0, 0.08)
            rows.append((f"B{s:03d}", start + dt.timedelta(weeks=w),
                         int(round(level * np.exp(noise))), int(rng.poisson(level / 50))))
    return pl.DataFrame(rows, schema=["branch", "week", "sales", "orders"], orient="row")


def clean_wide(seed: int = 0, n: int = 3000, k: int = 40) -> pl.DataFrame:
    rng = np.random.default_rng(5000 + seed)
    cols: dict[str, Any] = {}
    base = rng.normal(0, 1, n)
    for j in range(k):
        kind = j % 4
        if kind == 0:
            cols[f"m{j:02d}"] = np.round(50 + 10 * (0.5 * base + rng.normal(0, 1, n)), 2)
        elif kind == 1:
            cols[f"m{j:02d}"] = np.round(rng.lognormal(3, 0.5, n), 2)
        elif kind == 2:
            cols[f"m{j:02d}"] = rng.poisson(20, n)
        else:
            cols[f"m{j:02d}"] = rng.choice(["p", "q", "r", "s", "t"], n)
    return pl.DataFrame(cols)


CLEAN = {"orders": clean_orders, "counts": clean_counts, "signed": clean_signed,
         "panel": clean_panel, "wide": clean_wide}


# -- the score ladder --------------------------------------------------------------------------


def ladder(seed: int = 0) -> list[tuple[str, str, int, pl.DataFrame]]:
    """``(name, pillar, analyst_rank, frame)``: per pillar, tables a careful analyst ranks
    from best (1) to worst. Written down before any score was computed (ADR-0027, section 8)."""
    rng = np.random.default_rng(6000 + seed)
    out: list[tuple[str, str, int, pl.DataFrame]] = []
    n, k = 4000, 40

    def wide() -> dict[str, np.ndarray]:
        return {f"c{j:02d}": np.round(rng.lognormal(3, 0.5, n), 2) for j in range(k)}

    # completeness: 1 clean; 2 two columns 5% empty; 3 one column of forty entirely empty;
    # 4 every column 10% empty; 5 a quarter of the rows mostly empty
    t = wide()
    out.append(("clean", "completeness", 1, pl.DataFrame(t)))
    t = wide()
    for c in ("c00", "c01"):
        t[c] = np.where(rng.random(n) < 0.05, np.nan, t[c])
    out.append(("two columns 5% empty", "completeness", 2, pl.DataFrame(t)))
    t = wide()
    t["c00"] = np.full(n, np.nan)
    out.append(("one column of forty empty", "completeness", 3, pl.DataFrame(t)))
    t = wide()
    for c in t:
        t[c] = np.where(rng.random(n) < 0.10, np.nan, t[c])
    out.append(("every column 10% empty", "completeness", 4, pl.DataFrame(t)))
    t = wide()
    bad = rng.random(n) < 0.25
    for j, c in enumerate(t):
        if j % 4:
            t[c] = np.where(bad, np.nan, t[c])
    out.append(("a quarter of rows mostly empty", "completeness", 5, pl.DataFrame(t)))
    # validity: 1 clean; 2 one label column with case variants on 2%; 3 one number column
    # with 2% stray text; 4 one column of forty all text in a number column (1 bad of 40);
    # 5 ten columns with 10% stray text
    def textual(share: float, cols: int, variant: bool = False) -> pl.DataFrame:
        t = {c: v.astype(str) for c, v in wide().items()}
        for j in range(cols):
            c = f"c{j:02d}"
            bad = rng.random(n) < share
            x = np.array(t[c], dtype=object)
            x[bad] = "n.r." if not variant else "x"
            t[c] = x.astype(str)
        return pl.DataFrame(t)

    out.append(("clean", "validity", 1, textual(0.0, 0)))
    t = wide()
    lab = rng.choice(["alpha", "beta", "gamma"], n).astype(object)
    flip = rng.random(n) < 0.02
    lab[flip] = [x.upper() for x in lab[flip]]
    t["c00"] = lab.astype(str)  # type: ignore[assignment]
    out.append(("case variants on 2% of one column", "validity", 2, pl.DataFrame(t)))
    out.append(("2% text in one number column", "validity", 3, textual(0.02, 1)))
    out.append(("8% text in ten number columns", "validity", 4, textual(0.08, 10)))
    out.append(("30% text in twenty number columns", "validity", 5, textual(0.30, 20)))
    # uniqueness: 1 clean; 2 0.5% duplicate rows; 3 5% duplicate rows; 4 25% duplicate rows
    for rank, share in ((1, 0.0), (2, 0.005), (3, 0.05), (4, 0.25)):
        t = pl.DataFrame(wide())
        k_dup = int(share * n)
        if k_dup:
            t = pl.concat([t.head(n - k_dup), t.head(k_dup)])
        out.append((f"{share:.1%} duplicate rows", "uniqueness", rank, t))
    return out


# -- the score alternatives (ADR-0027, section 2) ----------------------------------------------


def alternative_scores(record: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    """For each pillar of a stored record, the score under the three candidate formulas:
    ``mean`` (mean of check scores, each ``100 (1 - w s)`` in its own unit, worst finding of
    the check), ``worst`` (the lowest check score) and ``share`` (the chosen formula, as
    stored)."""
    out: dict[str, dict[str, float | None]] = {}
    from ectype.quality.record import scored_share

    for p in record["pillars"]:
        name = p["pillar"]
        if p.get("score") is None:
            out[name] = {"mean": None, "worst": None, "share": None}
            continue
        ran = [c["check"] for c in record["checks"]
               if c["pillar"] == name and c["status"] == "ran" and c["weight"] > 0]
        per: dict[str, float] = {c: 100.0 for c in ran}
        for f in record["findings"]:
            if f["pillar"] != name or f["weight"] <= 0:
                continue
            s = scored_share(f)
            per[f["check"]] = min(per.get(f["check"], 100.0), 100.0 * (1 - f["weight"] * s))
        vals = list(per.values()) or [100.0]
        out[name] = {"mean": sum(vals) / len(vals), "worst": min(vals),
                     "share": float(p["score"])}
    return out
