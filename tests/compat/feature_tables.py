"""Fabricated tables whose fingerprints use what format 0.5.0 added (see ``README.md``).

Every value is made up: random numbers, invented codes and syllables, no real data. Each
function returns a fitted fingerprint; ``make_fingerprints.py`` saves them. The tables follow
the ones the feature tests use (``tests/unit``, ``tests/integration``, ``tests/panels``), at
sizes that keep the files small.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
for _sub in ("unit", "integration", "panels"):
    if str(HERE.parent / _sub) not in sys.path:
        sys.path.insert(0, str(HERE.parent / _sub))

T0 = np.datetime64("2024-03-04T00:00:00", "us")          # a Monday


def _profiler(**kw: Any) -> Any:
    from ectype.profiler import Profiler

    return Profiler(**kw)


# ---------------------------------------------------------------- coordinates (ADR-0017)


def coordinates() -> Any:
    """Two made-up towns and the country around them; a category and a number depend on
    where a row is."""
    n, rng = 4000, np.random.default_rng(17)
    k = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
    lat = np.where(k == 0, rng.normal(40.0, 0.05, n),
                   np.where(k == 1, rng.normal(40.4, 0.1, n), rng.uniform(39.5, 41.0, n)))
    lon = np.where(k == 0, rng.normal(-3.7, 0.06, n),
                   np.where(k == 1, rng.normal(-3.2, 0.1, n), rng.uniform(-4.5, -2.5, n)))
    df = pl.DataFrame({"latitude": np.round(lat, 5), "longitude": np.round(lon, 5),
                       "kind": np.array(["a", "b", "c"])[k],
                       "x": np.round(rng.normal(size=n) + k, 2)})
    return _profiler(seed=0, name="made-up-places").fit(df)


# ---------------------------------------------------------------- time of day (ADR-0018)


def time_of_day() -> Any:
    """Bookings: a start on a working-day clock (two peaks, some rounded to 15 minutes), an
    end a little later, a booking date at midnight, and a clock time written as ``HHMM``."""
    n, r = 5000, np.random.default_rng(18)
    days = r.integers(0, 120, n)
    h = np.where(r.random(n) < 0.5, r.normal(8.5, 1.0, n), r.normal(17.5, 1.2, n))
    sec = np.clip(h * 3600, 0, 86_399).astype(np.int64)
    sec = np.where(r.random(n) < 0.3, (np.rint(sec / 900) * 900).astype(np.int64) % 86_400, sec)
    start = T0 + days.astype("timedelta64[D]") + sec.astype("timedelta64[s]")
    gap = r.gamma(2.0, 300.0, n).astype(np.int64) + 20
    minute = np.clip(np.where(r.random(n) < 0.6, r.normal(10.0, 1.5, n), r.normal(15.0, 2.0, n))
                     * 60, 0, 24 * 60 - 1).astype(np.int64)
    df = pl.DataFrame({
        "start": start.astype("datetime64[us]"),
        "end": (start + gap.astype("timedelta64[s]")).astype("datetime64[us]"),
        "booked": (T0 + r.integers(0, 365, n).astype("timedelta64[D]")).astype(
            "datetime64[us]"),
        "clock": (minute // 60) * 100 + minute % 60,
        "amount": np.round(r.lognormal(3.0, 1.0, n), 2),
    })
    return _profiler(seed=0, name="made-up-bookings").fit(df)


# -------------------------------------------------- identifiers and stand-ins (ADR-0019)


def identifiers() -> Any:
    """Made-up customers: a key with a constant prefix, one e-mail address per row, and
    personal columns (a company, its phone, a sales rep) with many rare values."""
    from identifier_shapes_table import make_table

    return _profiler(seed=0, name="made-up-customers").fit(make_table(12_000, seed=19))


# ------------------------------------------------------- single columns (ADR-0022)


def _date_numbers(r: np.random.Generator, n: int) -> np.ndarray:
    days = np.datetime64("2023-01-01") + r.integers(0, 500, n).astype("timedelta64[D]")
    d = pl.Series(days).cast(pl.Date)
    return (d.dt.year().cast(pl.Int64) * 10_000 + d.dt.month().cast(pl.Int64) * 100
            + d.dt.day().cast(pl.Int64)).to_numpy()


def single_columns() -> Any:
    """A date written as ``YYYYMMDD``, a fixed-width text column of numbers with ``-`` for a
    missing value, an export timestamp that takes four values, and an end date (stored as a
    timestamp at midnight) with two spikes."""
    n, r = 6000, np.random.default_rng(22)
    rate = np.round(r.gamma(4.0, 1.5, n // 2), 1).clip(1.0, 99.9)
    count = np.rint(r.lognormal(11, 1.2, n - n // 2)).clip(1_000, None)
    text = [f"{x:.1f}" for x in rate] + [f"{int(x)}" for x in count]
    text = [s.rjust(12) for s in text]
    text[:40] = ["-".rjust(12)] * 40
    batch = T0 + np.array([0, 3, 7, 30])[r.choice(4, n, p=[0.4, 0.3, 0.2, 0.1])].astype(
        "timedelta64[D]") + np.timedelta64(9 * 3600 + 17 * 60 + 5, "s")
    ended = np.datetime64("2000-01-01") + r.integers(0, 7_300, n).astype("timedelta64[D]")
    u = r.random(n)
    ended = np.where(u < 0.10, np.datetime64("2017-06-30"),
                     np.where(u < 0.15, np.datetime64("2021-12-31"), ended))
    df = pl.DataFrame({
        "opened": _date_numbers(r, n),
        "value": pl.Series(r.permutation(np.array(text, dtype=object)).tolist(),
                           dtype=pl.String),
        "exported": batch.astype("datetime64[us]"),
        "ended": ended.astype("datetime64[us]"),
        "amount": np.round(r.lognormal(3, 1, n), 2),
        "kind": r.choice(["a", "b", "c"], n),
    })
    return _profiler(seed=0, name="made-up-records").fit(df)


# ------------------------------------------------------------- near-copies (ADR-0021)


def near_copy() -> Any:
    """An amount and a current amount that differ on 4% of the rows, a weight in kilograms
    and in grams, a timestamp exported twice, a state and a mailing state."""
    n, r, differ = 6000, np.random.default_rng(21), 0.04
    seg = r.choice(["a", "b", "c", "d"], size=n, p=[0.4, 0.3, 0.2, 0.1])
    amount = np.round(np.exp(r.normal(5, 0.8, size=n)), 2)
    p = np.where(seg == "d", 3 * differ, differ * 0.7 / 0.9)
    current = np.where(r.random(n) < p, np.round(amount * r.uniform(0.6, 1.4, size=n), 2),
                       amount)
    kg = np.round(np.exp(r.normal(1.0, 0.6, size=n)), 3)
    grams = np.where(r.random(n) < differ, np.round(kg * 1000 * r.uniform(0.8, 1.2, size=n)),
                     np.round(kg * 1000))
    t0 = dt.datetime(2023, 1, 1)
    secs = r.integers(0, 365 * 86400, size=n)
    shift = np.where(r.random(n) < 2 * differ, r.integers(60, 7200, size=n), 0)
    shift = shift * r.choice([-1, 1], size=n)
    states = np.array([f"S{i:02d}" for i in range(50)])
    ps = r.dirichlet(np.ones(50) * 3)
    st = r.choice(states, size=n, p=ps)
    mail = np.where(r.random(n) < differ, r.choice(states, size=n, p=ps), st)
    df = pl.DataFrame({
        "segment": seg, "amount": amount, "current": current, "kg": kg, "grams": grams,
        "ts1": pl.Series([t0 + dt.timedelta(seconds=int(s)) for s in secs],
                         dtype=pl.Datetime("us")),
        "ts2": pl.Series([t0 + dt.timedelta(seconds=int(s + h)) for s, h in zip(secs, shift)],
                         dtype=pl.Datetime("us")),
        "state": st, "mail_state": mail,
    })
    return _profiler(seed=0, name="made-up-ledger").fit(df)


# ------------------------------------------------------- replicate weights (ADR-0023)


def replicate_weights() -> Any:
    """A base survey weight and 16 replicate weights that rescale it per row."""
    n, k, rng = 4000, 16, np.random.default_rng(23)
    base = np.round(np.exp(rng.normal(6.0, 0.8, n)))
    a = rng.integers(0, 2, (n, k)) * 2 - 1
    b = np.roll(a, 1, axis=1)
    f = 1.0 + (a - b) * 2 ** -1.5
    rake = rng.normal(1.0, 0.01, (n, k))
    cols: dict[str, Any] = {"wt": base, "age": rng.integers(18, 90, n)}
    for j in range(k):
        cols[f"wt{j + 1}"] = np.round(base * f[:, j] * rake[:, j])
    return _profiler(seed=0, name="made-up-survey").fit(pl.DataFrame(cols))


# ---------------------------------------------------------- entity groups (ADR-0023)


def entities_measured() -> Any:
    """Loans in made-up tracts: each tract has one population count and one population share
    (a measured number) on all its rows."""
    n, rng, k = 12_000, np.random.default_rng(230), 500
    share = np.round(rng.uniform(1, 95, k), 2)
    pop = rng.integers(800, 9000, k)
    tract = rng.permutation(np.arange(n) % k)
    df = pl.DataFrame({
        "tract": [f"T{t:04d}" for t in tract],
        "tract_population": pop[tract],
        "tract_share": share[tract],
        "income": np.round(np.exp(rng.normal(4 + share[tract] / 100, 0.5)), 1),
    })
    return _profiler(seed=0, name="made-up-tracts").fit(df)


def entities_wide_anchor() -> Any:
    """Made-up addresses, each in one of 90 ZIP codes (a wide anchor), and a city that
    depends on the ZIP code."""
    rng = np.random.default_rng(231)
    n_addr, n = 1500, 20_000
    zip_of = rng.integers(0, 90, n_addr)
    city_of_zip = rng.integers(0, 30, 90)
    alt_of_zip = rng.integers(0, 30, 90)
    addr = rng.integers(0, n_addr, n)
    z = zip_of[addr]
    city = np.where(rng.random(n) < 0.65, city_of_zip[z], alt_of_zip[z])
    df = pl.DataFrame({"address": [f"A{a:05d}" for a in addr],
                       "zip": [f"Z{v:03d}" for v in z],
                       "city": [f"C{c:02d}" for c in city],
                       "score": rng.normal(0, 1, n)})
    return _profiler(seed=0, name="made-up-addresses").fit(df)


def entity_labels() -> Any:
    """Two entity groups whose values are whole numbers stored as floats: an anchor
    (``flag``) and a key (``key``). Their stored labels are the canonical ones of ADR-0022
    (``"2"``, ``"1003"``)."""
    from entity_label_tables import anchor_table, key_table

    keyed, overrides = key_table("float_code")
    df = pl.concat([anchor_table("float_int"), keyed], how="horizontal")
    return _profiler(seed=0, name="made-up-codes", overrides=overrides).fit(df)


# ----------------------------------------------------------------- fit time (ADR-0024)


def row_limit() -> Any:
    """A table fitted on a sample of its rows: the fit records the budget it applied."""
    n, rng = 6000, np.random.default_rng(24)
    g = rng.choice(["a", "b", "c", "d"], n, p=[0.4, 0.3, 0.2, 0.1])
    df = pl.DataFrame({"g": g, "x": np.round(rng.normal(size=n) + (g == "a"), 3),
                       "y": rng.poisson(4, n)})
    return _profiler(seed=0, name="made-up-sample", row_limit=2000).fit(df)


# ----------------------------------------------------- a confirmed panel (ADR-0026)


def panel() -> Any:
    """Weekly traffic of made-up stores, fitted as a panel (section format 2)."""
    from panel_tables import retail_panel

    return _profiler(seed=1, effort="fast", suggest_temporal=False, name="made-up-stores",
                     temporal={"time_col": "week", "entity_col": "store",
                               "value_cols": ["traffic", "traffic_days"]}
                     ).fit(retail_panel(0, n_stores=40))


# ------------------------------------------------------------- scenarios (ADR-0025)


def merged_structured() -> Any:
    """Two made-up shops merged: a sum, an entity group and an ordering every input holds are
    kept (joint kind ``mixture_of_structured_fingerprints``)."""
    from scenario_tables import shop

    from ectype.scenarios import merge

    a = _profiler(seed=0, name="made-up-shop").fit(shop(1))
    b = _profiler(seed=1, name="made-up-shop").fit(shop(2, price_mu=3.4, north=0.2))
    return merge([a, b], [0.6, 0.4], n_sample=4000)


def merged_entities() -> Any:
    """Two made-up shops without a sum merged: the entity group, the ordering and the weekly
    pattern each input holds go into its component section (joint kind
    ``mixture_of_fingerprints``)."""
    from scenario_tables import shop

    from ectype.scenarios import merge

    keep = ["bank", "bank_city", "region", "price", "order_date", "ship_date"]
    a = _profiler(seed=0, name="made-up-shop").fit(shop(1).select(keep))
    b = _profiler(seed=1, name="made-up-shop").fit(
        shop(2, price_mu=3.4, north=0.2).select(keep))
    return merge([a, b], [0.6, 0.4], n_sample=4000)


#: file name -> builder, for ``make_fingerprints.py``
BUILDERS = {
    "coordinates.dfp": coordinates,
    "time-of-day.dfp": time_of_day,
    "identifiers.dfp": identifiers,
    "single-columns.dfp": single_columns,
    "near-copy.dfp": near_copy,
    "replicate-weights.dfp": replicate_weights,
    "entities-measured.dfp": entities_measured,
    "entities-wide-anchor.dfp": entities_wide_anchor,
    "entity-labels.dfp": entity_labels,
    "row-limit.dfp": row_limit,
    "panel.dfp": panel,
    "merged-structured.dfp": merged_structured,
    "merged-entities.dfp": merged_entities,
}
