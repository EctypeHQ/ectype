"""Fit each development table with the engine's defaults and record its column decisions.

One JSON line per table: the table id, rows and columns used, the engine version, fit
seconds, the status, and the decisions of :func:`decisions.decisions` (no cell values).
Resumable: tables already in the output file with status ``ok`` are skipped.

    python benchmarks/colmeaning/fit_tables.py [--tables PART ...] [--out FILE]

Thread pools follow ``POLARS_MAX_THREADS`` / ``OMP_NUM_THREADS``; set them before running.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from decisions import decisions  # noqa: E402
from tables import data_root, load_registry, load_table, select, training_rows  # noqa: E402

DEFAULT_OUT = HERE / "results" / "engine-0.1.0.jsonl"


def done_tables(out: Path) -> set[str]:
    if not out.exists():
        return set()
    done = set()
    for line in out.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("status") == "ok":
                done.add(rec["table"])
    return done


def fit_one(path: Path, comment_prefix: str | None) -> dict:
    import ectype

    train = training_rows(load_table(path, comment_prefix))
    t0 = time.perf_counter()
    fp = ectype.Profiler().fit(train)
    return {"rows": train.height, "columns": train.width, "engine": ectype.__version__,
            "fit_seconds": round(time.perf_counter() - t0, 1), **decisions(fp)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", nargs="*")
    ap.add_argument("--root")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    root = data_root(a.root)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = done_tables(a.out)
    for t in select(load_registry(), a.tables):
        if t.id in done:
            continue
        print(f"fitting {t.id}", flush=True)
        try:
            rec = {"table": t.id, "status": "ok", **fit_one(root / t.path, t.comment_prefix)}
        except Exception as exc:          # recorded, then the next table
            where = traceback.extract_tb(exc.__traceback__)[-1]
            rec = {"table": t.id, "status": "error",
                   "error": f"{type(exc).__name__} in {Path(where.filename).name}:"
                            f"{where.lineno}"}
        with a.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  {rec['status']} {rec.get('fit_seconds', '')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
