"""A fabricated table that makes the profiler use every feature the profile report describes.

One table of made-up parcel shipments (every name and number is invented; no real data) whose
fingerprint holds, at once: an identifier, a constant, a pseudonymised personal column (a phone
number), a reference key, an ordering modeled as a gap (a ``difference`` transform) and one
enforced by redraw (``model.orderings``), computed columns (a weekday name of a date and a step
function of a number), a weekly calendar, an entity group with attributes and an anchor, a sum,
a mixed marginal (a point mass at zero and heaping on round numbers), parametric marginals, a
categorical with pooled rare levels, a date and a timestamp, a boolean, missing values in
several columns, an excluded free-text column and a discrete column with few values.

Used by ``test_report_adapter.py`` and ``test_report_fuzz.py`` (import it by bare module name).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.core import Fingerprint

#: what each column is there for (the tests check the fingerprint really has it)
FEATURES: dict[str, str] = {
    "shipment_ref": "identifier (unique code)",
    "site": "constant",
    "customer_phone": "pseudonym (looks like a phone number)",
    "batch_id": "reference key (a few rows per key)",
    "depot": "entity group key",
    "depot_yard": "entity attribute",
    "depot_docks": "entity attribute",
    "depot_zone": "entity anchor",
    "ordered_on": "date with a weekly calendar (working days)",
    "order_weekday": "computed: weekday name of ordered_on",
    "received_at": "timestamp",
    "shipped_at": "timestamp: received_at plus a modeled gap (difference)",
    "pallets": "total of a sum",
    "pallets_frozen": "part of the sum",
    "pallets_chilled": "part of the sum",
    "pallets_dry": "part of the sum",
    "weight_kg": "parametric marginal (gamma), missing values",
    "weight_whole": "whole-number weight: the base of the step function",
    "weight_band": "computed: step function of weight_whole",
    "temperature": "parametric marginal (normal), missing values",
    "discount": "mixed marginal: point mass at zero, heaping on multiples of 5",
    "quote": "lower bound of an ordering enforced by redraw",
    "final_amount": "target of the redraw ordering (quote <= final_amount)",
    "product": "categorical with pooled rare levels, missing values",
    "express": "boolean, missing values",
    "priority": "discrete column with four values",
    "comment": "free text: excluded",
}

#: the Profiler keyword arguments of the feature table
FEATURE_FIT: dict[str, Any] = {
    "seed": 1,
    "name": "parcel-shipments",
    "overrides": {"depot_yard": {"logical_type": "categorical"}},
    "constraints": ["quote <= final_amount", "received_at <= shipped_at"],
}

_PRODUCTS = ["crates", "boxes", "drums", "rolls", "sacks", "bales", "cases", "tubs", "trays",
             "bins", "kegs", "jars", "cartons", "bundles", "packs"]
_RARE = ["anvils", "harps", "kites", "lutes", "masks", "oars", "quills", "sails"]
_WORDS = ["left", "at", "the", "back", "door", "call", "first", "fragile", "handle", "with",
          "care", "ring", "bell", "twice", "no", "signature", "needed", "leave", "parcel",
          "porch", "neighbour", "gate", "code", "please", "upstairs", "office", "reception"]
_DAYS = np.array(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
                  "Sunday"])


def feature_table(n: int = 4000, seed: int = 0) -> pl.DataFrame:
    """``n`` fabricated shipments (see the module docstring)."""
    rng = np.random.default_rng(seed)
    pop = np.random.default_rng(4242)               # the same depots and phones in any sample
    k = 80
    yard = np.array([f"Yard {i} / {pop.integers(100, 999)}" for i in range(k)])
    zone = np.array(["north", "south", "east", "west", "centre"])[pop.integers(0, 5, k)]
    docks = 100 + 3 * np.arange(k)
    w = 1.0 / np.arange(1, k + 1) ** 0.7
    depot = rng.choice(k, n, p=w / w.sum())

    # dates on working days only (a weekly pattern); 2024-01-01 is a Monday
    day = rng.integers(0, 700, n)
    weekday = day % 7
    day = np.where(weekday >= 5, day - (weekday - 4), day)
    ordered = np.datetime64("2024-01-01") + day.astype("timedelta64[D]")
    received = (ordered.astype("datetime64[us]")
                + (rng.integers(6 * 3600, 20 * 3600, n) * 1_000_000).astype("timedelta64[us]"))
    hours = rng.gamma(2.0, 9.0, n)
    shipped = received + np.round(hours * 3_600_000_000).astype("timedelta64[us]")

    frozen = rng.poisson(4 + 2 * (depot % 3), n)
    chilled = rng.poisson(6, n)
    dry = rng.poisson(20 + depot % 10, n)

    sizes = rng.choice([1, 2, 3, 5], n, p=[0.45, 0.3, 0.15, 0.1])
    sizes = sizes[: int(np.searchsorted(np.cumsum(sizes), n)) + 1]
    batch = np.repeat(rng.permutation(np.arange(40_000, 40_000 + sizes.size)), sizes)[:n]

    phones_k = 120
    phones = np.array([f"({pop.integers(200, 990)}) {pop.integers(200, 999)}-{i:04d}"
                       for i in range(phones_k)])
    pw = 1.0 / np.arange(1, phones_k + 1) ** 0.9
    phone = phones[rng.choice(phones_k, n, p=pw / pw.sum())].astype(object)
    phone[rng.random(n) < 0.15] = None

    weight = rng.gamma(2.5, 30.0, n)
    weight_int = np.round(weight).astype(np.int64)
    band = np.where(weight_int < 40, "light", np.where(weight_int < 120, "medium", "heavy"))
    weight_obj = weight.astype(object)
    weight_obj[rng.random(n) < 0.06] = None

    temperature = rng.normal(4.0, 1.5, n).astype(object)
    temperature[rng.random(n) < 0.1] = None

    discount = np.round(rng.gamma(2.0, 6.0, n), 2)
    discount = np.where(rng.random(n) < 0.3, np.round(discount / 5.0) * 5.0, discount)
    discount = np.where(rng.random(n) < 0.4, 0.0, discount)

    quote = np.round(rng.uniform(0, 100, n), 2)
    final = np.round(np.maximum(quote, 50) + rng.exponential(3, n), 2)

    pp = 1.0 / np.arange(1, len(_PRODUCTS) + 1) ** 1.2
    product = np.array(_PRODUCTS, dtype=object)[rng.choice(len(_PRODUCTS), n,
                                                           p=pp / pp.sum())]
    rare_rows = rng.choice(n, 3 * len(_RARE), replace=False)
    product[rare_rows] = np.array(_RARE * 3, dtype=object)
    product[rng.random(n) < 0.05] = None

    express = (rng.random(n) < 0.3).astype(object)
    express[rng.random(n) < 0.04] = None

    priority = rng.choice([1, 2, 3, 4], n, p=[0.5, 0.3, 0.15, 0.05])

    comment = [" ".join(_WORDS[j] for j in rng.integers(0, len(_WORDS), rng.integers(4, 9)))
               + f" ({i})" for i in range(n)]

    return pl.DataFrame({
        "shipment_ref": [f"SHP-{seed:02d}-{i:06d}" for i in rng.permutation(n)],
        "site": ["Harbourview"] * n,
        "customer_phone": pl.Series(phone.tolist(), dtype=pl.String),
        "batch_id": rng.permutation(batch),
        "depot": [f"{11 * d:05d}" for d in depot],
        "depot_yard": yard[depot],
        "depot_docks": docks[depot],
        "depot_zone": zone[depot],
        "ordered_on": pl.Series(ordered).cast(pl.Date),
        "order_weekday": _DAYS[(day % 7)],
        "received_at": pl.Series(received),
        "shipped_at": pl.Series(shipped),
        "pallets": frozen + chilled + dry,
        "pallets_frozen": frozen,
        "pallets_chilled": chilled,
        "pallets_dry": dry,
        "weight_kg": pl.Series(weight_obj.tolist(), dtype=pl.Float64),
        "weight_whole": weight_int,
        "weight_band": band,
        "temperature": pl.Series(temperature.tolist(), dtype=pl.Float64),
        "discount": discount,
        "quote": quote,
        "final_amount": final,
        "product": pl.Series(product.tolist(), dtype=pl.String),
        "express": pl.Series(express.tolist(), dtype=pl.Boolean),
        "priority": priority,
        "comment": comment,
    })


def fit_feature_table(joint: str = "gaussian_copula", **kw: Any) -> Fingerprint:
    """The fingerprint of :func:`feature_table` with :data:`FEATURE_FIT` and ``joint``.

    Without other keyword arguments the fit is made once per joint model and process (the
    test modules share it); each call returns a copy."""
    if not kw:
        return _cached_fit(joint).copy()
    from ectype.profiler import Profiler

    n = int(kw.pop("n", 4000))
    seed = int(kw.pop("table_seed", 0))
    return Profiler(**{**FEATURE_FIT, "joint": joint, **kw}).fit(feature_table(n, seed))


@lru_cache(maxsize=8)
def _cached_fit(joint: str) -> Fingerprint:
    from ectype.profiler import Profiler

    return Profiler(**{**FEATURE_FIT, "joint": joint}).fit(feature_table())


def source_labels() -> dict[str, set[str]]:
    """The source values of the columns whose values must never reach a report: the
    pseudonymised phone numbers, the identifier and the free text."""
    df = feature_table()
    return {c: {str(x) for x in df[c].drop_nulls().to_list()}
            for c in ("customer_phone", "shipment_ref", "comment")}
