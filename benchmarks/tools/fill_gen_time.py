"""Seconds of the fill's fit and generation on a prepared panel-benchmark pool, with the
addendum's call (``PROTOCOL-v2-ADDENDUM-FILL.md`` section 1, method 4) on the training side of
the protocol's split. Timings and sizes only: no score is measured, nothing of the table is
written.

    python benchmarks/tools/fill_gen_time.py --table ny-nursing --work work --seeds 0,1,2 --out out/x.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "3")

import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "panels"))
sys.path.insert(1, str(ROOT / "benchmarks" / "compete"))

from bench_tables import TABLES, split  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True, choices=sorted(TABLES))
    ap.add_argument("--work", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine-source", default="")
    a = ap.parse_args()
    from harness.common import ectype_src_hash

    import ectype
    from ectype.temporal.pipeline import generate_temporal

    tb = TABLES[a.table]
    full = pl.read_parquet(Path(a.work) / "cache" / f"{tb.name}-pool.parquet")
    for s in (int(x) for x in a.seeds.split(",")):
        train, _ = split(full, s)
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fp = ectype.Profiler(seed=s, temporal={
                "time_col": "period", "entity_col": "entity",
                "value_cols": list(tb.measures), "attributes": list(tb.attributes),
                "model": "fill"}).fit(train)
            fit_s = time.perf_counter() - t0
            g0 = time.perf_counter()
            syn = generate_temporal(fp, mode="resample", count_policy="natural", seed=s)
            gen_s = time.perf_counter() - g0
        line = {"table": tb.name, "seed": s, "method": "fill", "fit_s": round(fit_s, 2),
                "generate_s": round(gen_s, 2), "train_rows": train.height,
                "synthetic_rows": syn.height, "engine_src_hash": ectype_src_hash(),
                "engine_path": ectype.__file__, "engine_source": a.engine_source}
        with open(a.out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
        print(line, flush=True)


if __name__ == "__main__":
    main()
