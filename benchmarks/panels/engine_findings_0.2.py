"""Minimal fabricated reproductions of the engine findings in ``BASELINE-0.2.md`` (A to D).
No real data: every value is drawn here. Run from the repository root with the package's
environment: ``python benchmarks/panels/engine_findings_0.2.py``. Prints shares only."""

import datetime as dt
import warnings

import numpy as np
import polars as pl

import ectype

warnings.filterwarnings("ignore")
from ectype.temporal.pipeline import generate_temporal  # noqa: E402


def share(flags: pl.Series) -> float:
    return float(np.mean(flags.cast(pl.Float64).to_numpy()))


rng = np.random.default_rng(0)
def months(n): return [dt.date(2010 + i // 12, i % 12 + 1, 1) for i in range(n)]
# A: a capacity column constant within each entity, zero on 90% of entities
rows = []
for e in range(60):
    cap = 0 if e % 10 else int(rng.integers(10, 40))
    lvl = rng.normal(200, 40)
    for p in months(120):
        rows.append((f"E{e:02d}", p, cap, float(round(lvl + rng.normal(0, 5)))))
a = pl.DataFrame(rows, schema=["entity", "period", "vent", "beds"], orient="row")
fp = ectype.Profiler(seed=1, temporal={"time_col": "period", "entity_col": "entity", "value_cols": ["vent", "beds"]}).fit(a)
s = generate_temporal(fp, mode="resample", count_policy="natural", seed=1)
g = s.group_by("entity").agg(pl.col("vent").n_unique().alias("k"), (pl.col("vent") > 0).mean().alias("nz"))
print("A source: every entity has 1 distinct vent value; output entities with >1 value:", (g["k"] > 1).mean(), "mean nonzero share per entity among entities with any:", g.filter(pl.col("nz") > 0)["nz"].mean())
# B: exact identity total = a + b
b = a.with_columns(acc=pl.col("beds") * 0.3).with_columns(acc=pl.col("acc").round(0), sen=(pl.col("beds") - (pl.col("beds") * 0.3).round(0))).rename({"beds": "total"})
fp = ectype.Profiler(seed=1, temporal={"time_col": "period", "entity_col": "entity", "value_cols": ["acc", "sen", "total"]}).fit(b.drop("vent"))
s = generate_temporal(fp, mode="resample", count_policy="natural", seed=1)
print("B identity total == acc + sen broken on", round(share(s["total"] != s["acc"] + s["sen"]), 3), "of rows (source 0.0)")
# C: a measure empty for every entity before a fixed period (block missing by period)
c = a.with_columns(retailers=pl.when(pl.col("period") >= dt.date(2019, 1, 1)).then(pl.col("beds")).otherwise(None)).drop("vent")
fp = ectype.Profiler(seed=1, temporal={"time_col": "period", "entity_col": "entity", "value_cols": ["beds", "retailers"]}).fit(c)
s = generate_temporal(fp, mode="resample", count_policy="natural", seed=1)
early = s.filter(pl.col("period") < dt.date(2019, 1, 1))
print("C empty share before 2019: source 1.0, output", round(early["retailers"].null_count() / max(early.height, 1), 3), "; after: source 0.0, output", round(s.filter(pl.col("period") >= dt.date(2019,1,1))["retailers"].null_count() / max(1, s.filter(pl.col("period") >= dt.date(2019,1,1)).height), 3))
# D: small monthly table, table model: are generated periods first-of-month?
d = a.filter(pl.col("entity").is_in([f"E{e:02d}" for e in range(10)])).drop("vent")
fp = ectype.Profiler(seed=1).fit(d)
s = ectype.Generator(fp).generate(d.height, seed=1)
print("D table model on 10 entities x 120 months: share of periods not on the 1st:", round(share(s["period"].dt.day() != 1), 3))
d2 = a.filter(pl.col("entity").is_in([f"E{e:02d}" for e in range(40)])).drop("vent")
s2 = ectype.Generator(ectype.Profiler(seed=1).fit(d2)).generate(d2.height, seed=1)
print("D' same with 40 entities:", round(share(s2["period"].dt.day() != 1), 3))
