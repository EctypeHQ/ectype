"""Time-of-day measurement (ADR-0018): real holdout rows against synthetic rows.

Per table: fit ``ectype.Profiler(seed=0)`` on 80% of a seeded sample, generate as many rows as
the training part with each generation seed, and record

* the classifier AUC of ``harness.metrics.detection`` on all columns, twice: with each
  timestamp as its epoch only, and with each timestamp expanded into its parts (seconds since
  midnight, second of the minute, minute of the hour, weekday, microseconds), which is what
  a classifier
  given calendar features sees; numeric times (``--hhmm``) are expanded into hour and minute;
* the same without the columns the engine regenerates as identifiers or reference keys (``noid``), which a
  classifier otherwise separates on their own;
* the same classifier on each timestamp column alone, both ways;
* share of values at midnight, on the hour, with zero seconds; total variation distance of
  the hour-of-day histogram (24 bins) and of the weekday-by-hour histogram (168 bins);
* for ordered pairs (``--pairs a:b``), the share of rows with ``b < a`` and with ``b == a``;
* membership: ``harness.metrics.privacy_suite``;
* fit and generation seconds.

Run with the compete environment and the engine under test on ``PYTHONPATH``::

    python benchmarks/compete/intraday.py <csv> --name <name> --rows 30000 --seeds 1 2 3 \
        --hhmm issue_time --pairs Start_Time:End_Time --out results.jsonl

The CSV is read as data only. One JSON line per generation seed is appended to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

THREADS = 2


def load(path: Path, rows: int, seed: int) -> pl.DataFrame:
    lf = pl.scan_csv(path, infer_schema_length=20_000, try_parse_dates=True, ignore_errors=True,
                     truncate_ragged_lines=True, encoding="utf8-lossy")
    df = lf.head(400_000).collect()
    if df.height > rows:
        return df.sample(n=rows, seed=seed, shuffle=True)
    return df.sample(fraction=1.0, seed=seed, shuffle=True)


def _is_ts(dt: pl.DataType) -> bool:
    return isinstance(dt, pl.Datetime)


def _parts(s: pl.Series) -> dict[str, np.ndarray]:
    """Epoch seconds and calendar parts of a timestamp series (NaN for nulls)."""
    def f(e: pl.Series) -> np.ndarray:
        return e.cast(pl.Float64).fill_null(np.nan).to_numpy()
    return {
        "epoch": f(s.dt.epoch("us")) / 1e6,
        "tod": f(s.dt.hour().cast(pl.Int64) * 3600 + s.dt.minute().cast(pl.Int64) * 60
                 + s.dt.second().cast(pl.Int64)),
        "sec": f(s.dt.second()),
        "min": f(s.dt.minute()),
        "wd": f(s.dt.weekday()),
        "subsec": f(s.dt.microsecond()),
    }


def eval_frame(df: pl.DataFrame, expand: bool, hhmm: list[str]) -> tuple[pd.DataFrame,
                                                                          dict[str, str]]:
    cols: dict[str, Any] = {}
    kinds: dict[str, str] = {}
    for c, dt in df.schema.items():
        s = df[c]
        if _is_ts(dt) or dt == pl.Date:
            p = _parts(s.cast(pl.Datetime("us")) if dt == pl.Date else s)
            cols[c] = p["epoch"]
            kinds[c] = "numerical"
            if expand:
                for k in ("tod", "sec", "min", "wd", "subsec"):
                    cols[f"{c}__{k}"] = p[k]
                    kinds[f"{c}__{k}"] = "numerical"
            continue
        if dt.is_numeric():
            v = s.cast(pl.Float64).fill_null(np.nan).to_numpy()
            cols[c] = v
            kinds[c] = "numerical"
            if expand and c in hhmm:
                cols[f"{c}__hour"] = np.floor(v / 100)
                cols[f"{c}__minute"] = np.mod(v, 100)
                kinds[f"{c}__hour"] = kinds[f"{c}__minute"] = "numerical"
            continue
        cols[c] = s.cast(pl.String).fill_null("__NA__").to_list()
        kinds[c] = "categorical"
    out = pd.DataFrame({k: (pd.Series(v, dtype=object) if kinds[k] == "categorical"
                            else pd.Series(v, dtype="float64")) for k, v in cols.items()})
    return out, kinds


def tv(a: np.ndarray, b: np.ndarray, bins: int) -> float:
    a = a[np.isfinite(a)].astype(int)
    b = b[np.isfinite(b)].astype(int)
    if a.size == 0 or b.size == 0:
        return float("nan")
    pa = np.bincount(a, minlength=bins) / a.size
    pb = np.bincount(b, minlength=bins) / b.size
    return float(0.5 * np.abs(pa - pb).sum())


def ts_diagnostics(s: pl.Series) -> dict[str, float]:
    s = s.drop_nulls()
    if s.len() == 0:
        return {}
    h, m, sec = s.dt.hour(), s.dt.minute(), s.dt.second()
    us = s.dt.microsecond() if hasattr(s.dt, "microsecond") else None
    out = {
        "midnight": float(((h == 0) & (m == 0) & (sec == 0)).mean() or 0.0),
        "on_hour": float(((m == 0) & (sec == 0)).mean() or 0.0),
        "quarter": float(((m % 15 == 0) & (sec == 0)).mean() or 0.0),
        "zero_sec": float((sec == 0).mean() or 0.0),
    }
    if us is not None:
        out["zero_subsec"] = float((us == 0).mean() or 0.0)
    return out


def num_time_diagnostics(v: np.ndarray) -> dict[str, float]:
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {}
    mins = np.mod(v, 100)
    return {"minute_ge_60": float(np.mean(mins >= 60)), "on_hour": float(np.mean(mins == 0)),
            "quarter": float(np.mean(np.mod(mins, 15) == 0)),
            "integral": float(np.mean(v == np.round(v)))}


def single_auc(real: pd.DataFrame, syn: pd.DataFrame, cols: list[str], kinds: dict[str, str],
               seed: int) -> float:
    from harness.metrics import detection
    sub = {c: kinds[c] for c in cols}
    r = detection(real[cols], syn[cols], sub, seed, THREADS)
    return round(float(r["detection_auc"]), 4)


def measure(args: argparse.Namespace) -> None:
    from harness.metrics import conform, detection, privacy_suite

    import ectype

    engine = Path(ectype.__file__).resolve()
    print("ectype from", engine, flush=True)
    want = Path(args.expect_engine).resolve() if args.expect_engine else None
    if want is not None and want not in engine.parents:
        sys.exit(f"ectype imported from {engine}, expected under {args.expect_engine}")
    df = load(Path(args.csv), args.rows, args.split_seed)
    if args.drop:
        df = df.drop([c for c in args.drop if c in df.columns])
    n_hold = int(df.height * 0.2)
    hold, train = df.head(n_hold), df.tail(df.height - n_hold)
    t = time.perf_counter()
    fp = ectype.Profiler(seed=args.split_seed).fit(train)
    fit_s = time.perf_counter() - t
    m = fp.manifest
    facts = {"calendars": [c.column for c in m.model.calendars],
             "transforms": [f"{x.kind}:{x.target}" for x in m.model.transforms],
             "orderings": [o.target for o in m.model.orderings],
             "derived": [d.column for d in m.model.derived],
             "intraday": [c.column for c in getattr(m.model, "intraday", []) or []]}
    ts_cols = [c for c, dt in df.schema.items() if _is_ts(dt)]
    ids = [c.name for c in m.columns
           if getattr(c.role, "value", c.role) in ("identifier", "reference")]
    facts["identifiers"] = ids
    for seed in args.seeds:
        t = time.perf_counter()
        syn = ectype.Generator(fp).generate(train.height, seed=seed)
        gen_s = time.perf_counter() - t
        kept = [c for c in df.columns if c in syn.columns]   # excluded columns are not generated
        syn, notes = conform(syn, df.select(kept))
        hold_k = hold.select(kept)
        ts_k = [c for c in ts_cols if c in kept]
        row: dict[str, Any] = {"name": args.name, "label": args.label, "seed": seed,
                               "rows": df.height, "train": train.height,
                               "fit_s": round(fit_s, 1), "generate_s": round(gen_s, 1),
                               "engine": str(engine), **facts}
        for expand in (False, True):
            real_e, kinds = eval_frame(hold_k, expand, args.hhmm)
            syn_e, _ = eval_frame(syn, expand, args.hhmm)
            r = detection(real_e, syn_e, kinds, seed, THREADS)
            tag = "expanded" if expand else "epoch"
            row[f"auc_all_{tag}"] = round(float(r["detection_auc"]), 4)
            row[f"top_{tag}"] = r["detectable_columns"]
            per: dict[str, float] = {}
            for c in [*ts_k, *args.hhmm]:
                cs = [k for k in kinds if k == c or k.startswith(c + "__")]
                per[c] = single_auc(real_e, syn_e, cs, kinds, seed)
            row[f"auc_col_{tag}"] = per
            keep = [k for k in kinds if k.split("__")[0] not in ids]
            r = detection(real_e[keep], syn_e[keep], {k: kinds[k] for k in keep}, seed,
                          THREADS)
            row[f"auc_noid_{tag}"] = round(float(r["detection_auc"]), 4)
            row[f"top_noid_{tag}"] = r["detectable_columns"]
        diag: dict[str, Any] = {}
        for c in ts_k:
            pr, ps = _parts(hold[c]), _parts(syn[c])
            hr = np.floor(pr["tod"] / 3600)
            hs = np.floor(ps["tod"] / 3600)
            diag[c] = {"real": ts_diagnostics(hold[c]), "syn": ts_diagnostics(syn[c]),
                       "hour_tv": round(tv(hr, hs, 24), 4),
                       "weekday_hour_tv": round(tv(pr["wd"] * 24 - 24 + hr,
                                                   ps["wd"] * 24 - 24 + hs, 168), 4)}
        for c in args.hhmm:
            vr = hold[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
            vs = syn[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
            diag[c] = {"real": num_time_diagnostics(vr), "syn": num_time_diagnostics(vs),
                       "hour_tv": round(tv(np.floor(vr / 100) % 24, np.floor(vs / 100) % 24,
                                           24), 4)}
        row["diagnostics"] = diag
        pairs: dict[str, Any] = {}
        for p in args.pairs:
            a, b = p.split(":")
            for lab, fr in (("real", hold), ("syn", syn)):
                ok = fr[a].is_not_null() & fr[b].is_not_null()
                x, y = fr[a].filter(ok), fr[b].filter(ok)
                pairs.setdefault(p, {})[lab] = {
                    "out_of_order": round(float((y < x).mean() or 0.0), 5),
                    "tie": round(float((y == x).mean() or 0.0), 5)}
        row["pairs"] = pairs
        t = time.perf_counter()
        row["privacy"] = privacy_suite(syn, train.select(kept), hold_k, seed)
        row["privacy_s"] = round(time.perf_counter() - t, 1)
        row["conform_notes"] = notes[:5]
        with open(args.out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        print(json.dumps({k: row[k] for k in ("name", "label", "seed", "auc_noid_epoch",
                                               "auc_noid_expanded", "fit_s")}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv")
    ap.add_argument("--name", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--rows", type=int, default=30_000)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--hhmm", nargs="*", default=[])
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--expect-engine", default="")
    ap.add_argument("--out", required=True)
    measure(ap.parse_args())


if __name__ == "__main__":
    main()
