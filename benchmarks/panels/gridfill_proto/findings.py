"""The engine findings A to D of ``BASELINE-0.2.md`` on the grid-then-fill prototype
(ADR-0030). Fabricated panels built here after the report's descriptions (not the
benchmark's data): 60 entities by 120 months.

* A: ``vent`` constant within every entity (0 on 54 entities, a fixed whole number on 6),
  ``beds`` varying. Measure: share of generated entities with more than one ``vent`` value.
* B: ``total = acc + sen`` exactly on every row. Measure: share of rows that break it.
* C: ``retailers`` empty on every row before 2019, filled after. Measures: empty share before
  and after.
* D: 10 entities by 120 months. Measure: share of generated periods that are not a period of
  the source's calendar (the 1st of a month in the window), and repeated (entity, period).

Methods: ``02`` (the 0.2 panel model), the prototype variants given by ``--methods``.

    python benchmarks/panels/gridfill_proto/findings.py --methods 02,F2,F2s,F2rb --seeds 3
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import gridfill  # noqa: E402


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


def fixtures() -> dict[str, tuple[pl.DataFrame, list[str]]]:
    a = base()
    b = (a.drop("vent").with_columns(acc=(pl.col("beds") * 0.3).round(0))
         .with_columns(sen=pl.col("beds") - pl.col("acc")).rename({"beds": "total"}))
    c = a.drop("vent").with_columns(
        retailers=pl.when(pl.col("period") >= dt.date(2019, 1, 1)).then(pl.col("beds") * 0.5)
        .otherwise(None))
    d = base(10).drop("vent")
    return {"A": (a, ["vent", "beds"]), "B": (b, ["acc", "sen", "total"]),
            "C": (c, ["beds", "retailers"]), "D": (d, ["beds"])}


def measure(name: str, src: pl.DataFrame, out: pl.DataFrame) -> dict[str, Any]:
    r: dict[str, Any] = {"rows": out.height,
                         "dup_pairs": out.height - out.select("entity", "period").unique().height}
    cal = src["period"].unique()
    r["impossible_share"] = float((~out["period"].is_in(cal.implode())).mean())
    if name == "A":
        g = out.group_by("entity").agg(pl.col("vent").n_unique().alias("k"),
                                       (pl.col("vent") > 0).any().alias("nz"))
        r["entities_more_than_one_vent"] = float((g["k"] > 1).mean())
        r["entities_with_vent"] = float(g["nz"].mean())
    if name == "B":
        r["identity_broken"] = float((out["total"] != out["acc"] + out["sen"]).mean())
    if name == "C":
        early = out.filter(pl.col("period") < dt.date(2019, 1, 1))
        late = out.filter(pl.col("period") >= dt.date(2019, 1, 1))
        r["empty_before"] = float(early["retailers"].is_null().mean()) if early.height else None
        r["empty_after"] = float(late["retailers"].is_null().mean()) if late.height else None
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="02,F2,F2s,F2rb")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", default=str(ROOT / ".work" / "gridfill" / "findings.jsonl"))
    a = ap.parse_args()
    for name, (df, values) in fixtures().items():
        for method in a.methods.split(","):
            try:
                if method == "02":
                    model = gridfill.fit_02(df, "period", "entity", values)
                else:
                    model = gridfill.GridFill(method).fit(df, "period", "entity", values)
            except Exception as ex:  # noqa: BLE001 - a failed fit is a result
                print(name, method, "FAILED", type(ex).__name__, str(ex)[:300], flush=True)
                continue
            for s in range(a.seeds):
                out = (gridfill.generate_02(model, s) if method == "02" else model.generate(s))
                rec = {"finding": name, "method": method, "seed": s,
                       **measure(name, df, out)}
                if method != "02" and s == 0:
                    rec["structure"] = model.structure_summary()
                print(json.dumps(rec, default=str)[:600], flush=True)
                with open(a.json, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
