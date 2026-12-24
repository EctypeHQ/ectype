"""Fabricated panels of the engine findings A to D (``BASELINE-0.2.md``), as the prototype of
ADR-0030 builds them (``benchmarks/panels/gridfill_proto/findings.py``): 60 entities by 120
months (D: 10 entities).

* A: ``vent`` constant within every entity (0 on 54 entities, a whole number on the other 6,
  one entity each), ``beds`` varying.
* B: ``total = acc + sen`` on every row, ``acc = round(0.3 * total)``.
* C: ``retailers`` empty on every row before 2019, filled from 2019.
* D: 10 entities by 120 months.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl


def months(n: int) -> list[dt.date]:
    return [dt.date(2010 + i // 12, i % 12 + 1, 1) for i in range(n)]


def base(n_ent: int = 60, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_ent):
        cap = 0 if e % 10 else int(rng.integers(10, 40))
        lvl = rng.normal(200, 40)
        noise = 0.0
        for p in months(120):
            noise = 0.7 * noise + rng.normal(0, 5)
            rows.append((f"E{e:02d}", p, cap, float(round(lvl + noise))))
    return pl.DataFrame(rows, schema=["entity", "period", "vent", "beds"], orient="row")


def finding(name: str) -> tuple[pl.DataFrame, list[str]]:
    a = base()
    if name == "A":
        return a, ["vent", "beds"]
    if name == "B":
        b = (a.drop("vent").with_columns(acc=(pl.col("beds") * 0.3).round(0))
             .with_columns(sen=pl.col("beds") - pl.col("acc")).rename({"beds": "total"}))
        return b, ["acc", "sen", "total"]
    if name == "C":
        c = a.drop("vent").with_columns(
            retailers=pl.when(pl.col("period") >= dt.date(2019, 1, 1))
            .then(pl.col("beds") * 0.5).otherwise(None))
        return c, ["beds", "retailers"]
    if name == "D":
        return base(10).drop("vent"), ["beds"]
    raise KeyError(name)


FINDINGS = ("A", "B", "C", "D")

__all__ = ["FINDINGS", "base", "finding", "months"]
