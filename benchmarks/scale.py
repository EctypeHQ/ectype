"""Scale benchmark (M32): runtime and peak memory of fit and generate by row count.

For each size it builds a mixed-type source table (continuous, skewed, count, categorical,
boolean, date and an id column, with some nulls), then measures

* ``fit``: ``Profiler(seed=0).fit(df)``;
* ``generate``: ``Generator.generate_to(<parquet>, n, seed, chunk_size=...)`` (streaming);
* ``generate_parallel`` (with ``--workers > 1``): ``generation.parallel.generate_parallel``.

Memory: peak Python-heap allocations via ``tracemalloc`` (numpy buffers are included; memory
allocated by polars/arrow in Rust/C++ is NOT) and, when ``psutil`` is installed, the peak
resident set size sampled every 20 ms (which does include native allocations).

Results go to ``benchmarks/results/scale-<UTC stamp>.json`` (plus a printed table).

Usage::

    python -m benchmarks.scale                        # 10k, 100k, 1M
    python -m benchmarks.scale --sizes 10000 100000
    python -m benchmarks.scale --include-10m          # adds 10M rows (slow, needs RAM)
    python -m benchmarks.scale --workers 2            # also time parallel generation

This script is never run by the test suite.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import platform
import tempfile
import threading
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_SIZES = (10_000, 100_000, 1_000_000)
TEN_MILLION = 10_000_000

try:  # optional
    import psutil
except ImportError:  # pragma: no cover - depends on the environment
    psutil = None


def make_source(n: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    income = rng.lognormal(10.5, 0.6, size=n)
    age = np.clip(rng.normal(40, 12, size=n), 18, 90).round()
    spend = income * 0.1 + rng.normal(0, 800, size=n)
    return pl.DataFrame({
        "id": np.arange(n, dtype=np.int64),
        "age": age,
        "income": pl.Series(np.where(rng.random(n) < 0.03, np.nan, income)).fill_nan(None),
        "spend": spend,
        "visits": rng.poisson(3.0, size=n).astype(np.int64),
        "segment": rng.choice(["a", "b", "c", "d", "e"], size=n, p=[.4, .25, .15, .12, .08]),
        "active": rng.random(n) < 0.7,
        "joined": pl.Series(rng.integers(14_000, 19_000, size=n)).cast(pl.Date),
    })


class _RssSampler:
    """Peak RSS of this process, sampled in a background thread (psutil only)."""

    def __init__(self, interval: float = 0.02) -> None:
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _RssSampler:
        if psutil is not None:
            proc = psutil.Process()
            self.peak = proc.memory_info().rss

            def run() -> None:
                while not self._stop.is_set():
                    self.peak = max(self.peak, proc.memory_info().rss)
                    self._stop.wait(self.interval)

            self._thread = threading.Thread(target=run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self.peak = max(self.peak, psutil.Process().memory_info().rss)


def measure(fn: Callable[[], Any]) -> tuple[Any, dict[str, float | None]]:
    gc.collect()
    rss0 = psutil.Process().memory_info().rss if psutil is not None else None
    tracemalloc.start()
    t0 = time.perf_counter()
    with _RssSampler() as rss:
        out = fn()
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return out, {
        "wall_s": round(wall, 4),
        "tracemalloc_peak_mb": round(peak / 2**20, 2),
        "rss_peak_mb": round(rss.peak / 2**20, 2) if psutil is not None else None,
        "rss_delta_mb": (round((rss.peak - rss0) / 2**20, 2)
                         if psutil is not None and rss0 is not None else None),
    }


def run(sizes: list[int], *, chunk_size: int, workers: int, seed: int,
        out_dir: Path) -> dict[str, Any]:
    from ectype.generation.generator import Generator
    from ectype.generation.parallel import generate_parallel
    from ectype.profiler import Profiler

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="scale-", dir=out_dir) as tmp:
        for n in sizes:
            df = make_source(n, seed)
            fp, m = measure(lambda df=df: Profiler(seed=seed).fit(df))
            rows.append({"stage": "fit", "n_rows": n, "workers": 1, **m})
            print(f"fit       n={n:>10,}  {m}", flush=True)
            del df
            fp_path = Path(tmp) / f"fp-{n}.dfp"
            fp.save(fp_path)
            gen = Generator(fp)
            target = Path(tmp) / f"gen-{n}.parquet"
            _, m = measure(lambda gen=gen, n=n, target=target:
                           gen.generate_to(target, n, seed, chunk_size=chunk_size))
            rows.append({"stage": "generate", "n_rows": n, "workers": 1,
                         "rows_per_s": round(n / m["wall_s"]), **m})
            print(f"generate  n={n:>10,}  {m}", flush=True)
            if workers > 1:
                ptarget = Path(tmp) / f"par-{n}.parquet"
                _, m = measure(lambda n=n, ptarget=ptarget, fp_path=fp_path: generate_parallel(
                    fp_path, n, seed, chunk_size=chunk_size, workers=workers, path=ptarget))
                same = ptarget.read_bytes() == target.read_bytes()
                rows.append({"stage": "generate_parallel", "n_rows": n, "workers": workers,
                             "rows_per_s": round(n / m["wall_s"]),
                             "identical_to_sequential": same, **m})
                print(f"parallel  n={n:>10,}  {m} identical={same}", flush=True)
                ptarget.unlink()
            target.unlink()
            del fp, gen
    return {
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "platform": platform.platform(), "python": platform.python_version(),
        "chunk_size": chunk_size, "seed": seed,
        "memory_note": ("tracemalloc counts Python/numpy allocations only; rss_* (psutil) "
                        "includes native polars/arrow memory" if psutil is not None else
                        "psutil not installed: tracemalloc only (Python/numpy allocations; "
                        "polars/arrow native memory is not counted)"),
        "results": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    ap.add_argument("--include-10m", action="store_true", help="also run 10,000,000 rows")
    ap.add_argument("--chunk-size", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=1,
                    help="> 1 also times generate_parallel with this many processes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)
    sizes = list(args.sizes)
    if args.include_10m and TEN_MILLION not in sizes:
        sizes.append(TEN_MILLION)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = run(sorted(sizes), chunk_size=args.chunk_size, workers=args.workers,
                 seed=args.seed, out_dir=args.out_dir)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out_dir / f"scale-{stamp}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
