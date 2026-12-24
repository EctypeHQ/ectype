"""Trajectory closeness: does a generated entity follow one training entity's course?
(ADR-0030, privacy; fabricated panels only.)

The fixture builder gives a training panel (fixture seed 0) and a second draw of the same
process with other entities (fixture seed 1), which stands in for a holdout of fresh real
entities. For every generated entity: ``d_train``, the root mean square difference of
``log1p`` values (signed columns: values over the pooled standard deviation) to the nearest
training entity over the periods both have (at least ``MIN_COMMON``), and ``d_hold``, the same
to the nearest holdout entity. With no copying of courses the two are alike: the share of
generated entities closer to a training entity than to any holdout entity is near 0.5, and
``d_train / d_hold`` near 1. The same is computed for the holdout entities themselves (closer
to training than to the other holdout entities is not defined; instead the reference is the
holdout's own nearest-training distance, ``ref_d_train``).

    python benchmarks/panels/gridfill_proto/trajectory.py --fixture retail --methods 02,F1,F2 --seeds 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import run_proto  # noqa: E402

MIN_COMMON = 20


def matrix(df: pl.DataFrame, entity: str, time_col: str, col: str, t0: object,
           step_days: int, T: int, scale: float | None) -> np.ndarray:
    d = df.select(entity, time_col, pl.col(col).cast(pl.Float64).alias("y")).drop_nulls()
    idx = ((d[time_col].cast(pl.Date).cast(pl.Int64) - pl.Series([t0]).cast(pl.Date)
            .cast(pl.Int64)[0]) // step_days).to_numpy()
    codes = d[entity].rank("dense").cast(pl.Int64).to_numpy() - 1
    out = np.full((int(codes.max()) + 1, T), np.nan)
    ok = (idx >= 0) & (idx < T)
    y = d["y"].to_numpy()
    out[codes[ok], idx[ok]] = np.log1p(np.maximum(y[ok], 0)) if scale is None else y[ok] / scale
    return out


def nearest(a: np.ndarray, b: np.ndarray, exclude_self: bool = False) -> np.ndarray:
    """For every row of ``a`` the smallest RMS difference to a row of ``b`` over at least
    ``MIN_COMMON`` common periods (inf when none qualifies)."""
    out = np.full(a.shape[0], np.inf)
    fa = np.isfinite(a)
    for j in range(b.shape[0]):
        both = fa & np.isfinite(b[j])[None, :]
        n = both.sum(axis=1)
        diff = np.where(both, a - b[j][None, :], 0.0)
        rms = np.sqrt((diff ** 2).sum(axis=1) / np.maximum(n, 1))
        rms[n < MIN_COMMON] = np.inf
        if exclude_self:
            rms[j] = np.inf
        out = np.minimum(out, rms)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default="retail")
    ap.add_argument("--methods", default="02,F1,F2")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", default=str(ROOT / ".work" / "gridfill" / "trajectory.jsonl"))
    a = ap.parse_args()
    build, t, e, values, attrs = run_proto.FIXTURES[a.fixture]
    train, hold = build(0), build(1)
    col = [c for c in values if train.schema[c].is_numeric()][0]
    pos = bool(train[col].min() >= 0)
    scale = None if pos else float(train[col].std())
    times = train[t].unique().sort()
    step = int(np.median(np.diff(times.cast(pl.Date).cast(pl.Int64).to_numpy())))
    T = times.len()
    t0 = times.min()
    mt = matrix(train, e, t, col, t0, step, T, scale)
    mh = matrix(hold, e, t, col, t0, step, T, scale)
    ref = nearest(mh, mt)
    print(f"{a.fixture}/{col}: holdout entities' nearest training entity, median "
          f"{np.median(ref[np.isfinite(ref)]):.3f}")
    for method in a.methods.split(","):
        model, _, _ = run_proto.fit_method(method, a.fixture, train)
        for s in range(a.seeds):
            sim = run_proto.generate(method, model, s)
            mg = matrix(sim, e, t, col, t0, step, T, scale)
            dt_, dh = nearest(mg, mt), nearest(mg, mh)
            ok = np.isfinite(dt_) & np.isfinite(dh)
            rec = {"fixture": a.fixture, "column": col, "method": method, "seed": s,
                   "n": int(ok.sum()),
                   "closer_to_train": float(np.mean(dt_[ok] < dh[ok])),
                   "median_ratio": float(np.median(dt_[ok] / dh[ok])),
                   "median_d_train": float(np.median(dt_[ok])),
                   "median_d_hold": float(np.median(dh[ok])),
                   "q05_ratio": float(np.quantile(dt_[ok] / dh[ok], 0.05)),
                   "ref_d_train": float(np.median(ref[np.isfinite(ref)]))}
            print(json.dumps(rec), flush=True)
            Path(a.json).parent.mkdir(parents=True, exist_ok=True)
            with open(a.json, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
