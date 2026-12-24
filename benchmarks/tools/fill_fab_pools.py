"""Fabricated pools in the shape of the panel benchmark's seven development tables, for a
rehearsal of the fill's judgment command that reads no table (``fill_judgment.sh fabricated``).

Each pool has the columns ``bench_run.py run --pool`` expects for the named ``BenchTable``
(``entity``, ``period``, the table's attributes and measures, with the loaders' types), and the
table's size taken from public records only: the entity count and calendar of the committed
0.2 baseline lines (``results-panelbench-0.2-v2.jsonl``: train plus holdout entities,
calendar periods) and the pooled row counts of ``PROTOCOL-v2.md`` section 2. Everything else
is chosen here from first principles and has nothing of any table: a log level per entity, an
AR(1) course with a season, late entries and early exits, about 2% of the cells inside a
lifetime missing, zero runs, whole-number measures where the loaders cast to whole numbers,
and the benchmark's rules holding by construction. The numbers a rehearsal gives on these
pools are timings and a proof that the command runs end to end; they are not scores of
anything.

    python benchmarks/tools/fill_fab_pools.py --table ny-nursing --out work/cache/ny-nursing-pool.parquet
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import zlib
from pathlib import Path

import numpy as np
import polars as pl

#: (entities, calendar periods, rows, cadence, first period)
SHAPES = {
    "co-retail": (522, 128, 49_400, "monthly", dt.date(2015, 1, 1)),
    "ct-prison": (23, 2888, 43_564, "daily", dt.date(2019, 1, 1)),
    "ebrp-library": (15, 166, 2_345, "monthly", dt.date(2011, 1, 1)),
    "eurostat-nights": (548, 72, 38_038, "monthly", dt.date(2019, 1, 1)),
    "fdic-banks": (1621, 47, 60_000, "quarterly", dt.date(2014, 3, 31)),
    "ny-nursing": (359, 198, 60_000, "weekly", dt.date(2023, 1, 7)),
    "tx-beverage": (1340, 71, 60_000, "month_end", dt.date(2021, 1, 31)),
}
SEED = 20261130


def _calendar(cadence: str, start: dt.date, n: int) -> list[dt.date]:
    if cadence == "daily":
        return [start + dt.timedelta(days=i) for i in range(n)]
    if cadence == "weekly":
        return [start + dt.timedelta(weeks=i) for i in range(n)]
    months = {"monthly": 1, "month_end": 1, "quarterly": 3}[cadence]
    out = []
    for i in range(n):
        k = start.year * 12 + start.month - 1 + i * months
        y, m = divmod(k, 12)
        d = dt.date(y, m + 1, 1)
        if cadence in ("month_end", "quarterly"):
            y2, m2 = divmod(k + 1, 12)
            d = dt.date(y2, m2 + 1, 1) - dt.timedelta(days=1)
        out.append(d)
    return out


def _cells(rng: np.random.Generator, n_ent: int, n_per: int, rows: int) -> np.ndarray:
    """A boolean matrix (entity by period) of observed cells: one lifetime per entity (a third
    of the entities whole-window), 2% of the cells inside it missing, about ``rows`` cells."""
    target = rows / 0.98 / n_ent
    full = rng.random(n_ent) < 0.33
    length = np.clip(np.round(target * rng.lognormal(0.0, 0.5, n_ent)), 3, n_per).astype(int)
    if (~full).any():
        need = rows / 0.98 - full.sum() * n_per
        length[~full] = np.clip(np.round(length[~full] * max(need, 3 * (~full).sum())
                                         / max(length[~full].sum(), 1)), 3, n_per)
    length[full] = n_per
    start = np.array([rng.integers(0, n_per - L + 1) for L in length])
    t = np.arange(n_per)
    alive = (t[None, :] >= start[:, None]) & (t[None, :] < (start + length)[:, None])
    return alive & (rng.random((n_ent, n_per)) >= 0.02)


def _course(rng: np.random.Generator, n_ent: int, n_per: int, season: int,
            rho: float = 0.85, sd: float = 0.08) -> np.ndarray:
    """exp of an AR(1) course with a season and a shared shock, one row per entity."""
    x = np.zeros((n_ent, n_per))
    shock = np.cumsum(rng.normal(0, sd / 3, n_per))
    for k in range(1, n_per):
        x[:, k] = rho * x[:, k - 1] + rng.normal(0, sd, n_ent)
    amp = rng.uniform(0.0, 0.15, n_ent)[:, None]
    s = amp * np.sin(2 * np.pi * (np.arange(n_per) % season) / season)[None, :]
    return np.exp(x + s + shock[None, :])


def _labels(rng: np.random.Generator, n: int, k: int, prefix: str) -> np.ndarray:
    p = 1.0 / (np.arange(k) + 1.0)
    return np.array([f"{prefix}{i:03d}" for i in rng.choice(k, n, p=p / p.sum())])


def _steps(rng: np.random.Generator, n_ent: int, n_per: int, start: np.ndarray, p: float,
           size: int) -> np.ndarray:
    jumps = (rng.random((n_ent, n_per)) < p) * rng.integers(-size, size + 1, (n_ent, n_per))
    jumps[:, 0] = 0
    return np.maximum(start[:, None] + np.cumsum(jumps, axis=1), 0)


def build(name: str, seed: int = SEED) -> pl.DataFrame:
    n_ent, n_per, rows, cadence, first = SHAPES[name]
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    season = {"daily": 7, "weekly": 52, "monthly": 12, "month_end": 12, "quarterly": 4}[cadence]
    obs = _cells(rng, n_ent, n_per, rows)
    lvl = rng.lognormal(0.0, 1.0, n_ent)[:, None]
    c = _course(rng, n_ent, n_per, season)
    cols: dict[str, np.ndarray] = {}
    attrs: dict[str, np.ndarray] = {}
    ent = np.array([f"E{i:05d}" for i in range(n_ent)])
    if name == "co-retail":
        city, naics = _labels(rng, n_ent, 60, "city"), _labels(rng, n_ent, 12, "4")
        ent = np.array([f"{a}|{b}|{i}" for i, (a, b) in enumerate(zip(city, naics))])
        attrs = {"city": city, "naicsCode": naics}
        ret = np.maximum(np.round(5 * lvl * c), 0)
        cols = {"numberOfRetailers": ret - rng.binomial(ret.astype(int), 0.1),
                "numberOfReturns": ret, "retailSales": np.round(2e5 * lvl * c * c)}
    elif name == "ct-prison":
        acc = np.round(300 * lvl * c)
        sen = np.round(700 * lvl * _course(rng, n_ent, n_per, season, 0.99, 0.01))
        cols = {"accused": acc, "sentenced": sen, "total": acc + sen}
    elif name == "ebrp-library":
        circ = np.round(8000 * lvl * c)
        gate = np.round(5000 * lvl * c * _course(rng, n_ent, n_per, season, 0.6, 0.1))
        closed = rng.random((n_ent, n_per)) < 0.01
        cols = {"circulation": np.where(closed, 0, circ), "gate_count": np.where(closed, 0, gate)}
    elif name == "eurostat-nights":
        resid, geo = _labels(rng, n_ent, 2, "R"), _labels(rng, n_ent, 270, "G")
        ent = np.array([f"{a}|{b}|{i}" for i, (a, b) in enumerate(zip(resid, geo))])
        attrs = {"c_resid": resid, "country": np.array([g[:2] + g[-1] for g in geo])}
        cols = {"nights": np.round(1e5 * lvl * lvl * c)}
    elif name == "fdic-banks":
        attrs = {"STALP": _labels(rng, n_ent, 55, "S")}
        asset = np.round(3e5 * lvl * lvl * c)
        dep = np.round(asset * rng.uniform(0.6, 0.92, (n_ent, 1)))
        loans = np.round(asset * rng.uniform(0.3, 0.8, (n_ent, 1)))
        eq = np.round(asset * rng.uniform(0.07, 0.14, (n_ent, 1)))
        inc = np.round(asset * 0.012 * _course(rng, n_ent, n_per, 4, 0.7, 0.05))
        exp_ = np.round(inc * rng.uniform(0.1, 0.5, (n_ent, 1)))
        nonii = np.round(asset * 0.002 * _course(rng, n_ent, n_per, 4, 0.5, 0.2))
        nonix = np.round(asset * 0.006 * _course(rng, n_ent, n_per, 4, 0.7, 0.05))
        net = inc - exp_ + nonii - nonix
        cols = {"ASSET": asset, "DEP": dep, "EQ": eq, "LNLSNET": loans, "NETINC": net,
                "INTINC": inc, "EINTEXP": exp_, "NONII": nonii, "NONIX": nonix,
                "NUMEMP": np.round(asset / 4e4 + 3), "ROA": np.round(400 * net / asset, 4)}
    elif name == "ny-nursing":
        county = _labels(rng, n_ent, 62, "C")
        attrs = {"county": county,
                 "area_office": np.array([f"O{int(x[1:]) % 6}" for x in county])}
        beds = _steps(rng, n_ent, n_per, np.round(150 * lvl[:, 0]) + 10, 0.03, 3)
        occ = np.clip(0.9 + np.cumsum(rng.normal(0, 0.01, (n_ent, n_per)), axis=1) * 0.3,
                      0.6, 1.0)
        vent = _steps(rng, n_ent, n_per, rng.integers(5, 30, n_ent).astype(float), 0.02, 2)
        vent[rng.random(n_ent) >= 0.2] = 0
        slots = _steps(rng, n_ent, n_per, rng.integers(20, 80, n_ent).astype(float), 0.02, 4)
        slots[rng.random(n_ent) >= 0.35] = 0
        shut = rng.random((n_ent, n_per)) < 0.01
        for _ in range(5):
            shut |= np.roll(shut, 1, axis=1)
        slots = np.where(shut, 0, slots)
        cols = {"nh_beds": beds, "nh_beds_available": np.clip(np.round(beds * (1 - occ)), 0, beds),
                "vent_beds": vent, "vent_beds_available": rng.binomial(vent.astype(int), 0.3),
                "adhc_slots": slots, "adhc_slots_available": rng.binomial(slots.astype(int), 0.25)}
    elif name == "tx-beverage":
        attrs = {"location_county": _labels(rng, n_ent, 150, "K"),
                 "inside_city_limits": np.where(rng.random(n_ent) < 0.8, "Y", "N")}
        tot = np.round(4e4 * lvl * c * _course(rng, n_ent, n_per, 12, 0.3, 0.2), 2)
        cols = {"total_sales_receipts": tot,
                "total_taxable_sales_receipts": np.round(tot * rng.uniform(0.0, 0.3, (n_ent, 1)), 2)}
    else:
        raise SystemExit(f"no fabricated shape for {name}")
    e_idx, t_idx = np.nonzero(obs)
    cal = _calendar(cadence, first, n_per)
    data: dict[str, pl.Series] = {
        "entity": pl.Series(ent[e_idx], dtype=pl.String),
        "period": pl.Series([cal[k] for k in t_idx], dtype=pl.Date)}
    for a, v in attrs.items():
        data[a] = pl.Series(v[e_idx], dtype=pl.String)
    floats = {"ROA", "total_sales_receipts", "total_taxable_sales_receipts"}
    for m, v in cols.items():
        x = np.broadcast_to(v, (n_ent, n_per))[e_idx, t_idx]
        data[m] = (pl.Series(x, dtype=pl.Float64) if m in floats
                   else pl.Series(np.round(x).astype(np.int64), dtype=pl.Int64))
    return pl.DataFrame(data).sort("entity", "period")


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--table", required=True, choices=sorted(SHAPES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    df = build(a.table, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(a.out)
    print({"table": a.table, "rows": df.height, "entities": df["entity"].n_unique(),
           "periods": df["period"].n_unique(), "columns": df.columns,
           "sha256_16": hashlib.sha256(df.write_csv().encode()).hexdigest()[:16]})


if __name__ == "__main__":
    main()
