"""The forecasting mode on the prototype (ADR-0030; the benchmark measures only the source's
shape). Fit on a fabricated panel, generate the window and ``--extra`` periods after it, and
compare the added periods with the window's last ``--extra`` periods of the same output and
with the source's last ``--extra`` periods: entity spread, within-entity CV, step, lag-1, the
largest value over the entity's median, and how far each entity's level moves from the last
window periods to the added ones (``level_shift_sd``: standard deviation over entities of the
log ratio of the two means). The 0.2 panel model is generated with ``periods=extra``
(new entities after the history: only the distributions compare).

    python benchmarks/panels/gridfill_proto/forecast.py --fixture retail --methods 02,F2s,F2rb --extra 52 --seeds 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "benchmarks" / "panels"))

import run_proto  # noqa: E402
from panel_checks import column_stats  # noqa: E402

KEYS = ("spread", "cv", "step", "lag1", "maxmed")


def stats(df: pl.DataFrame, e: str, t: str, c: str) -> dict[str, float]:
    s = column_stats(df, e, t, c)
    return {k: s[k] for k in KEYS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default="retail")
    ap.add_argument("--methods", default="02,F2s,F2rb")
    ap.add_argument("--extra", type=int, default=52)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", default=str(ROOT / ".work" / "gridfill" / "forecast.jsonl"))
    a = ap.parse_args()
    build, t, e, values, attrs = run_proto.FIXTURES[a.fixture]
    df = build(0)
    col = [c for c in values if df.schema[c].is_numeric()][0]
    last = df[t].unique().sort()[-a.extra:]
    src_tail = stats(df.filter(pl.col(t).is_in(last.implode())), e, t, col)
    prev = df[t].unique().sort()[-2 * a.extra:-a.extra]
    s1 = (df.filter(pl.col(t).is_in(prev.implode())).group_by(e)
          .agg(pl.col(col).cast(pl.Float64).mean().alias("a")))
    s2 = (df.filter(pl.col(t).is_in(last.implode())).group_by(e)
          .agg(pl.col(col).cast(pl.Float64).mean().alias("b")))
    sj = s1.join(s2, on=e).filter((pl.col("a") > 0) & (pl.col("b") > 0))
    src_tail["level_shift_sd"] = float(np.std(np.log(sj["b"] / sj["a"]).to_numpy()))
    print("source, last", a.extra, "periods:", json.dumps(src_tail))
    for method in a.methods.split(","):
        model, _, _ = run_proto.fit_method(method, a.fixture, df)
        for s in range(a.seeds):
            rec: dict[str, Any] = {"fixture": a.fixture, "column": col, "method": method,
                                   "seed": s, "extra": a.extra, "source_tail": src_tail}
            if method == "02":
                import ectype
                out = ectype.generate_temporal(model, periods=a.extra, seed=s)
                rec["added"] = stats(out, e, t, col)
            else:
                out = model.generate(s, extra=a.extra)
                times = out[t].unique().sort()
                added = times[-a.extra:]
                tail = times[-2 * a.extra:-a.extra]
                o_add = out.filter(pl.col(t).is_in(added.implode()))
                o_tail = out.filter(pl.col(t).is_in(tail.implode()))
                rec["added"] = stats(o_add, e, t, col)
                rec["window_tail"] = stats(o_tail, e, t, col)
                m1 = o_tail.group_by(e).agg(pl.col(col).cast(pl.Float64).mean().alias("a"))
                m2 = o_add.group_by(e).agg(pl.col(col).cast(pl.Float64).mean().alias("b"))
                j = m1.join(m2, on=e).filter((pl.col("a") > 0) & (pl.col("b") > 0))
                rec["level_shift_sd"] = float(np.std(np.log(j["b"] / j["a"]).to_numpy()))
                rec["rows_added"] = o_add.height
                rec["dup_pairs"] = out.height - out.select(e, t).unique().height
            print(json.dumps(rec), flush=True)
            with open(a.json, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
