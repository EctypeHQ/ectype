"""Minimal benchmark runner (skeleton; the full harness lands at M15).

``run(datasets, fn)`` loads each named dataset (a key of ``synthetic_suite.SUITE`` or of
``datasets.toml``), calls ``fn`` on it for every seed, and writes one long-format Parquet file
``benchmarks/results/<run_id>.parquet`` with columns::

    run_id, dataset, source, seed, n_rows, n_columns, metric, value, elapsed_s, status, error

``fn(df, *, dataset, seed, ground_truth)`` returns ``{metric_name: float}``. ``ground_truth``
is the synthetic suite's dict, or ``None`` for real datasets. Exceptions are recorded as
``status="error"`` rows instead of aborting the run.

Example::

    python -m benchmarks.run independent xor --n-rows 5000 --seeds 0 1
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import time
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import polars as pl
from benchmarks import fetch
from benchmarks.synthetic_suite import SUITE

from ectype.io import write_table

BenchFn = Callable[..., dict[str, float]]
RESULTS_DIR = Path(__file__).resolve().parent / "results"

_SCHEMA = {
    "run_id": pl.String, "dataset": pl.String, "source": pl.String, "seed": pl.Int64,
    "n_rows": pl.Int64, "n_columns": pl.Int64, "metric": pl.String, "value": pl.Float64,
    "elapsed_s": pl.Float64, "status": pl.String, "error": pl.String,
}


def make_run_id(label: str = "run") -> str:
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    salt = hashlib.sha256(f"{stamp}{time.perf_counter_ns()}".encode()).hexdigest()[:6]
    return f"{stamp}-{label}-{salt}"


def load(name: str, *, n_rows: int, seed: int) -> tuple[pl.DataFrame, dict | None, str]:
    """(df, ground_truth, source) for a synthetic-suite or real dataset name."""
    if name in SUITE:
        df, gt = SUITE[name](n_rows, seed)
        return df, gt, "synthetic"
    if name in fetch.load_config():
        return fetch.load_dataset(name), None, "real"
    raise KeyError(f"unknown dataset {name!r}; synthetic: {sorted(SUITE)}, "
                   f"real: {fetch.dataset_names()}")


def run(datasets: Sequence[str], fn: BenchFn, *, seeds: Sequence[int] = (0,),
        n_rows: int = 10_000, run_id: str | None = None,
        results_dir: Path | str | None = None) -> Path:
    """Run ``fn`` over ``datasets`` x ``seeds`` and write results; returns the Parquet path."""
    run_id = run_id or make_run_id(getattr(fn, "__name__", "fn"))
    rows: list[dict[str, Any]] = []
    for name in datasets:
        for seed in seeds:
            base = {"run_id": run_id, "dataset": name, "source": None, "seed": int(seed),
                    "n_rows": None, "n_columns": None}
            t0 = time.perf_counter()
            try:
                df, gt, source = load(name, n_rows=n_rows, seed=seed)
                base.update(source=source, n_rows=df.height, n_columns=df.width)
                metrics = fn(df, dataset=name, seed=int(seed), ground_truth=gt)
                elapsed = time.perf_counter() - t0
                if not metrics:
                    rows.append({**base, "metric": None, "value": None, "elapsed_s": elapsed,
                                 "status": "ok", "error": None})
                for metric, value in metrics.items():
                    rows.append({**base, "metric": str(metric), "value": float(value),
                                 "elapsed_s": elapsed, "status": "ok", "error": None})
            except Exception as exc:  # recorded, not raised: one bad dataset must not kill a run
                rows.append({**base, "metric": None, "value": None,
                             "elapsed_s": time.perf_counter() - t0, "status": "error",
                             "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"})
    out = Path(results_dir) if results_dir is not None else RESULTS_DIR
    return write_table(pl.DataFrame(rows, schema=_SCHEMA), out / f"{run_id}.parquet")


def shape_only(df: pl.DataFrame, **_: Any) -> dict[str, float]:
    """Trivial benchmark function: row/column counts and overall null fraction."""
    cells = max(df.height * df.width, 1)
    return {"rows": float(df.height), "columns": float(df.width),
            "null_fraction": float(sum(df.null_count().row(0)) / cells)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run a benchmark function over datasets.")
    ap.add_argument("datasets", nargs="*", help="dataset names (default: whole synthetic suite)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n-rows", type=int, default=10_000)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)
    path = run(args.datasets or sorted(SUITE), shape_only, seeds=args.seeds,
               n_rows=args.n_rows, run_id=args.run_id)
    print(f"[run] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
