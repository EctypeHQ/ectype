"""The panel benchmark: prepare a table, then fit, generate and measure every method on every
seed, as ``PROTOCOL.md`` states. Run with the benchmark environment (``benchmarks/compete``,
which has LightGBM and scikit-learn; it installs this repository's engine), from the
repository root, one table per process::

    benchmarks/compete/.venv/Scripts/python.exe benchmarks/panels/bench_run.py prepare \\
        --data <public-data>/business-panels --table fdic-banks --work .work/panelbench
    benchmarks/compete/.venv/Scripts/python.exe benchmarks/panels/bench_run.py run \\
        --table fdic-banks --work .work/panelbench \\
        --out benchmarks/panels/results-panelbench-0.2.jsonl

``prepare`` writes the table's entity sample to ``<work>/cache/<table>-pool.parquet``; ``run``
reads only that file. One JSON line per (table, method, seed) goes to ``--out``; a method
that fails is recorded with its error. Only numbers, counts and column names are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "3")

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "benchmarks" / "compete"))

import bench_measures as M  # noqa: E402
import bench_measures_v2 as V2  # noqa: E402
from bench_tables import TABLES, BenchTable, pool, split  # noqa: E402

SEEDS = (0, 1, 2)
METHODS = ("table", "panel", "suggestion")
#: the grid-then-fill model (ADR-0030) as two methods, run only when named with ``--methods``
#: (``PROTOCOL-v2-ADDENDUM-FILL.md``): ``fill`` (F2rb, the default fill) and ``fill_nolag``
#: (F1rb, the same without the lag: the public temporal option ``"lag": False``)
FILL_METHODS = {"fill": {}, "fill_nolag": {"lag": False}}
PROTOCOL = HERE / "PROTOCOL.md"
#: the files whose hashes every result line records
HASHED = ("PROTOCOL.md", "PROTOCOL-v2.md", "bench_tables.py", "bench_measures.py",
          "bench_run.py", "bench_measures_v2.py", "PROTOCOL-v2-ADDENDUM-FILL.md")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def engine_identity(source: str) -> dict[str, str]:
    """The imported engine: the content hash of its source files (``harness.common.
    ectype_src_hash``, as the head-to-head harness records it), the folder it was imported
    from (relative to the repository when inside it) and the source the run was told
    (``--engine-source``, for example a tag), so that a line names its engine beyond the
    version string."""
    from harness.common import ectype_src_hash

    import ectype

    path = Path(ectype.__file__).resolve().parent
    rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()
    return {"engine_src_hash": ectype_src_hash(), "engine_path": rel, "engine_source": source}


def _clean(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not math.isfinite(v) else round(v, 6)
    if isinstance(x, np.integer):
        return int(x)
    return x


# --------------------------------------------------------------------------------- methods


def fit_generate(method: str, train: pl.DataFrame, tb: BenchTable, seed: int,
                 work: Path, table_fp: Any = None) -> dict[str, Any]:
    """Fit and generate one method. Returns the output (with ``entity`` and ``period``
    columns), the fingerprint and the timings."""
    import ectype
    from ectype.temporal.pipeline import generate_temporal

    info: dict[str, Any] = {}
    t0 = time.perf_counter()
    if method == "table":
        fp = ectype.Profiler(seed=seed).fit(train)
        fit_s = time.perf_counter() - t0
        g0 = time.perf_counter()
        syn = ectype.Generator(fp).generate(train.height, seed=seed)
        gen_s = time.perf_counter() - g0
        info["suggestions"] = [s.summary() for s in fp.temporal_suggestions]
    elif method == "panel":
        fp = ectype.Profiler(seed=seed, temporal={
            "time_col": "period", "entity_col": "entity",
            "value_cols": list(tb.measures)}).fit(train)
        fit_s = time.perf_counter() - t0
        g0 = time.perf_counter()
        syn = generate_temporal(fp, mode="resample", count_policy="natural", seed=seed)
        gen_s = time.perf_counter() - g0
    elif method in FILL_METHODS:
        # the panel method's call with the model and the table's attributes named (the
        # addendum, section 1.1), every other option the default
        fp = ectype.Profiler(seed=seed, temporal={
            "time_col": "period", "entity_col": "entity",
            "value_cols": list(tb.measures), "attributes": list(tb.attributes),
            "model": "fill",
            **FILL_METHODS[method]}).fit(train)
        fit_s = time.perf_counter() - t0
        g0 = time.perf_counter()
        syn = generate_temporal(fp, mode="resample", count_policy="natural", seed=seed)
        gen_s = time.perf_counter() - g0
    else:
        sugg = list(getattr(table_fp, "temporal_suggestions", []) or [])
        if not sugg:
            return {"status": "no_suggestion"}
        info["suggestion"] = sugg[0].summary()
        info["suggestion_option"] = {k: str(v) for k, v in sugg[0].option().items()}
        fp = ectype.Profiler(seed=seed, temporal=sugg[0]).fit(train)
        fit_s = time.perf_counter() - t0
        g0 = time.perf_counter()
        syn = generate_temporal(fp, mode="resample", count_policy="natural", seed=seed)
        gen_s = time.perf_counter() - g0
        sec: Any = fp.manifest.temporal
        e_col, t_col = str(sec.entity_col), str(sec.time_col)
        info["entity_col"], info["time_col"] = e_col, t_col
        info["value_cols"] = [str(c) for c in sec.value_cols]
        if (e_col, t_col) != ("entity", "period"):
            syn = syn.rename({e_col: "__e", t_col: "__t"})
            syn = syn.drop([c for c in ("entity", "period") if c in syn.columns])
            syn = syn.rename({"__e": "entity", "__t": "period"})
    path = work / "fp" / f"{tb.name}-{method}-s{seed}.dfp"
    path.parent.mkdir(parents=True, exist_ok=True)
    fp.save(path)
    size = path.stat().st_size
    path.unlink()
    if "entity" in syn.columns:
        syn = syn.with_columns(pl.col("entity").cast(pl.String))
    if "period" in syn.columns and syn["period"].dtype != pl.Date:
        syn = syn.with_columns(pl.col("period").cast(pl.Date, strict=False))
    return {"status": "ok", "syn": syn, "fp": fp, "fit_s": fit_s, "generate_s": gen_s,
            "fingerprint_bytes": size, **info}


# -------------------------------------------------------------------------------- measures


def add_v2(out: dict[str, Any], compute: Any) -> dict[str, Any]:
    """The measures protocol version 2 adds (``bench_measures_v2``), computed after every
    version-1 measure of the line and stored under ``v2``. An error is recorded under
    ``v2_error`` and changes nothing else in the line."""
    try:
        out["v2"] = compute()
    except Exception as exc:  # noqa: BLE001 - a version-2 error must not fail the method
        out["v2_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return out


def _panel_cols(tb: BenchTable) -> list[str]:
    return ["period", *tb.measures]


def reference(train: pl.DataFrame, hold: pl.DataFrame, tb: BenchTable, cal: pl.Series,
              seed: int) -> dict[str, Any]:
    """The scores of the real holdout entities against the real training entities, and the
    training statistics every method is compared with."""
    sc = M.scales(train, tb.measures)
    cad = M.CADENCES[tb.cadence]
    dt_ = M.prepare(train, cal, tb.cadence, tb.measures, sc)
    dh = M.prepare(hold, cal, tb.cadence, tb.measures, sc)
    st, sh = (M.real_stats(d, tb.measures, tb.cadence, cal.len()) for d in (dt_, dh))
    n_rows = hold.height
    all_cols = [c for c in train.columns if c != "entity"]
    out = {
        "grid": M.grid(hold, cal),
        "row_lgbm": M.row_detector(train, hold, _panel_cols(tb), [], n_rows, seed, "lgbm"),
        "row_hgb": M.row_detector(train, hold, _panel_cols(tb), [], n_rows, seed, "hgb"),
        "row_lgbm_all": M.row_detector(train, hold, all_cols, list(tb.attributes), n_rows,
                                       seed, "lgbm"),
        "window": M.window_detector(dt_, dh, tb.measures, cad.window, 10**9, seed),
        "entity": M.entity_detector(dt_, dh, tb.measures, seed),
        "dist": M.distances(st, sh),
        "summary_train": M.summary(st), "summary": M.summary(sh),
        "rules_train": M.rule_violations(train, tb.rules),
        "rules": M.rule_violations(hold, tb.rules),
        "domain": M.domain(train, hold, tb.measures),
    }
    v2: dict[str, Any] = {}

    def _v2() -> dict[str, Any]:
        v2.update(V2.reference_v2(dt_, dh, tb.measures, cal.len()))
        return v2["out"]

    add_v2(out, _v2)
    return {"out": out, "scales": sc, "train_prep": dt_, "train_stats": st,
            "n_windows": out["window"]["n"], "v2": v2 or None}


def measure(train: pl.DataFrame, hold: pl.DataFrame, syn: pl.DataFrame, tb: BenchTable,
            cal: pl.Series, seed: int, ref: dict[str, Any]) -> dict[str, Any]:
    from harness import metrics as HM
    from measure import entity_features

    cad = M.CADENCES[tb.cadence]
    present = [c for c in tb.measures if c in syn.columns]
    out: dict[str, Any] = {
        "columns": syn.columns,
        "measure_coverage": len(present) / len(tb.measures),
        "attribute_coverage": (sum(c in syn.columns for c in tb.attributes)
                               / len(tb.attributes)) if tb.attributes else None,
        "grid": M.grid(syn, cal) if {"entity", "period"} <= set(syn.columns) else None,
    }
    if out["grid"] is None:
        out["error"] = "output has no entity or period column"
        return out
    n_rows = hold.height
    # the row detectors on the period and the measures (missing measures are left out);
    # the third on every column the output shares with the source except the entity key
    pc = [c for c in _panel_cols(tb) if c in syn.columns]
    out["row_lgbm"] = M.row_detector(train, syn, pc, [], n_rows, seed, "lgbm")
    out["row_hgb"] = M.row_detector(train, syn, pc, [], n_rows, seed, "hgb")
    all_cols = [c for c in train.columns if c != "entity" and c in syn.columns]
    out["row_lgbm_all"] = M.row_detector(train, syn, all_cols,
                                         [c for c in tb.attributes if c in all_cols], n_rows,
                                         seed, "lgbm")
    ds = M.prepare(syn, cal, tb.cadence, present, ref["scales"])
    out["window"] = M.window_detector(ref["train_prep"], ds, present, cad.window,
                                      ref["n_windows"], seed)
    out["entity"] = M.entity_detector(ref["train_prep"], ds, present, seed)
    ss = M.real_stats(ds, present, tb.cadence, cal.len())
    out["dist"] = M.distances(ref["train_stats"], ss)
    out["summary"] = M.summary(ss)
    out["rules"] = M.rule_violations(syn, tb.rules)
    out["domain"] = M.domain(train, syn, present)
    # privacy: row membership on the panel columns, and entity membership
    def ev(df: pl.DataFrame) -> pl.DataFrame:
        return df.select(pc).with_columns(pl.col("period").cast(pl.Int32).cast(pl.Float64))

    pr = HM.privacy_suite(ev(syn), ev(train), ev(hold), seed)
    out["row_mia"] = {k: pr[k] for k in ("mia_auc", "mia_auc_lo", "mia_auc_hi",
                                         "exact_match_excess")}
    feat = [c for c in present if syn[c].dtype.is_numeric()]
    if feat:
        def ef(df: pl.DataFrame) -> pl.DataFrame:
            return entity_features(df.drop_nulls("period"), "entity", "period", feat)
        out["entity_mia"] = M.entity_membership(ef(train), ef(hold), ef(syn), seed)
    if ref.get("v2"):
        add_v2(out, lambda: V2.measure_v2(ref["v2"], ds, present))
    return out


# ------------------------------------------------------------------------------------- run


def run(args: argparse.Namespace) -> None:
    import ectype

    if not Path(ectype.__file__).resolve().is_relative_to(ROOT):
        raise SystemExit(f"ectype is imported from {ectype.__file__}, not this repository")
    tb = TABLES[args.table]
    work = Path(args.work)
    full = pl.read_parquet(args.pool or work / "cache" / f"{tb.name}-pool.parquet")
    cal = M.calendar(full["period"], tb.cadence)
    hashes = {f: sha256(HERE / f) for f in HASHED if (HERE / f).exists()}
    seeds = [int(s) for s in args.seeds.split(",")]
    methods = args.methods.split(",")
    for seed in seeds:
        train, hold = split(full, seed)
        base = {"table": tb.name, "seed": seed, "engine": ectype.__version__,
                **engine_identity(args.engine_source),
                "label": args.label, "hashes": hashes,
                "train": [train.height, train["entity"].n_unique()],
                "holdout": [hold.height, hold["entity"].n_unique()],
                "calendar_periods": cal.len()}
        t0 = time.perf_counter()
        ref = reference(train, hold, tb, cal, seed)
        _write(args.out, {**base, "method": "reference", "status": "ok", **ref["out"],
                          "measure_s": round(time.perf_counter() - t0, 1)})
        print(f"{tb.name} seed {seed} reference done", flush=True)
        table_fp = None
        table_line: dict[str, Any] | None = None
        for method in methods:
            line: dict[str, Any] = {**base, "method": method}
            try:
                res = fit_generate(method, train, tb, seed, work, table_fp)
                if method == "table":
                    table_fp = res.get("fp")
                if res["status"] == "no_suggestion":
                    line["status"] = "no_suggestion"
                    if table_line is not None:
                        line["falls_back_to"] = "table"
                        line.update({k: v for k, v in table_line.items()
                                     if k not in base and k not in ("method", "status")})
                else:
                    syn = res.pop("syn")
                    res.pop("fp")
                    m0 = time.perf_counter()
                    line.update({"status": "ok", **res, "synthetic": list(syn.shape),
                                 **measure(train, hold, syn, tb, cal, seed, ref),
                                 "measure_s": round(time.perf_counter() - m0, 1)})
                    del syn
            except Exception as exc:  # noqa: BLE001 - a failure is a result
                line.update({"status": "failed", "error_type": type(exc).__name__,
                             "error": str(exc)[:800],
                             "where": traceback.format_exc().strip().splitlines()[-3:]})
            if method == "table":
                table_line = line
            _write(args.out, line)
            print(f"{tb.name} seed {seed} {method}: {line['status']}"
                  + (f" ({line.get('error_type')}: {str(line.get('error'))[:200]})"
                     if line["status"] == "failed" else
                     f" fit {line.get('fit_s', 0):.1f}s gen {line.get('generate_s', 0):.1f}s"),
                  flush=True)
        del table_fp


def _write(path: str, line: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(_clean(line)) + "\n")


def prepare(args: argparse.Namespace) -> None:
    tb = TABLES[args.table]
    work = Path(args.work) / "cache"
    work.mkdir(parents=True, exist_ok=True)
    df = pool(tb, Path(args.data))
    df.write_parquet(work / f"{tb.name}-pool.parquet")
    print(json.dumps({"table": tb.name, "rows": df.height,
                      "entities": df["entity"].n_unique(),
                      "periods": df["period"].n_unique()}))


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data", required=True)
    p.add_argument("--table", required=True, choices=sorted(TABLES))
    p.add_argument("--work", required=True)
    r = sub.add_parser("run")
    r.add_argument("--table", required=True, choices=sorted(TABLES))
    r.add_argument("--work", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    r.add_argument("--methods", default=",".join(METHODS))
    r.add_argument("--label", default="0.2.0")
    r.add_argument("--engine-source", default="",
                   help="where the imported engine's source comes from (a tag or commit)")
    r.add_argument("--pool", default=None,
                   help="a pool file in place of the prepared one (development checks only)")
    args = ap.parse_args()
    prepare(args) if args.cmd == "prepare" else run(args)


if __name__ == "__main__":
    main()
