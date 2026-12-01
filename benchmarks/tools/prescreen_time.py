"""Fit time of the widest development table (the HPS public-use file, 153 columns) and the
share of it spent in the identity prescreen (``constraints._identities_that_may_hold``),
for the before / after comparison of reading 159 (ADR-0031). Run on one machine for both
engines; compare times only within that machine.

    python benchmarks/tools/prescreen_time.py OUT.txt [repeats]

Per policy (``standard``, ``strict``) and repeat: the wall time of ``Profiler(policy,
seed=0).fit`` on the whole file, the time inside the prescreen, the number of identity
candidates it passed, the number of identity suggestions stored, and the fingerprint's
content hash. The data root is ``ECTYPE_DEVSET_ROOT`` (default ``/data/public-data``); the
file is read as data only.
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

import polars as pl

import ectype
from ectype.profiling import constraints

REL = "small-survey-text/hps-dec2024-puf/HPS_DECEMBER2024_PUF.csv"


def main() -> None:
    out = open(sys.argv[1], "w", encoding="utf-8")
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    root = Path(os.environ.get("ECTYPE_DEVSET_ROOT", "/data/public-data"))
    # read as detect_cost.py reads the development tables
    df = pl.scan_csv(root / REL, infer_schema_length=20_000, try_parse_dates=True,
                     ignore_errors=True, truncate_ragged_lines=True,
                     encoding="utf8-lossy").collect()
    warnings.simplefilter("ignore")
    stats = {"time": 0.0, "calls": 0, "passed": 0}
    real = constraints._identities_that_may_hold

    def timed(*args, **kw):
        t0 = time.perf_counter()
        found = real(*args, **kw)
        stats["time"] += time.perf_counter() - t0
        stats["calls"] += 1
        stats["passed"] += len(found)
        return found

    constraints._identities_that_may_hold = timed
    print(f"# engine {ectype.__file__} polars {pl.__version__} threads "
          f"{os.environ.get('POLARS_MAX_THREADS')} rows {df.height} columns {df.width}",
          file=out, flush=True)
    for r in range(repeats):
        for policy in ("standard", "strict"):
            stats.update(time=0.0, calls=0, passed=0)
            t0 = time.perf_counter()
            fp = ectype.Profiler(policy, seed=0).fit(df)
            wall = time.perf_counter() - t0
            n_id = sum(1 for s in fp.manifest.constraints.suggested if s.family == "identity")
            print(f"{policy} repeat {r} fit_s {wall:.2f} prescreen_s {stats['time']:.2f} "
                  f"prescreen_calls {stats['calls']} passed {stats['passed']} "
                  f"identities {n_id} hash {fp.content_hash()[:16]}", file=out, flush=True)
    print("done", file=out, flush=True)


if __name__ == "__main__":
    main()
