"""Development check (not part of protocol 0.4-R1): the panel benchmark's ``table`` method with
the panel's entity declared as the privacy unit, beside the same method counting rows.

It calls the functions of ``benchmarks/panels/bench_run.py`` of ``integ-0.4`` unchanged, from a
copy given with ``--bench`` (``git show integ-0.4:benchmarks/panels/<file>`` for
``bench_run.py``, ``bench_tables.py``, ``bench_measures.py`` and ``PROTOCOL.md``), and replaces
only the fit of the ``table`` method: ``Profiler(seed=seed, privacy_unit=UNIT)`` with ``UNIT``
``"rows"`` or ``"entity"`` (the benchmark's entity column). Everything else (the pool, the
split, the seeds, the measures) is the benchmark's. Development panels only (``ebrp-library``,
``ct-prison``); the numbers are not for publication.

    python benchmarks/protocols/r1_panel_check.py --bench .work/pb/panels --table ct-prison \\
        --data <public-data>/business-panels --work .work/pb --out .work/pb/check.jsonl
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
ALLOWED_TABLES = ("ebrp-library", "ct-prison")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench", required=True, help="directory with the exported benchmark")
    ap.add_argument("--table", required=True, choices=ALLOWED_TABLES)
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args(argv)

    bench = Path(args.bench).resolve()
    sys.path.insert(0, str(bench))
    sys.path.insert(0, str(REPO / "benchmarks" / "compete"))
    import bench_run as B  # the exported benchmark, unchanged

    import ectype

    B.ROOT = REPO                       # the engine of this repository is the one measured
    work = Path(args.work)
    if not (work / "cache" / f"{args.table}-pool.parquet").exists():
        B.prepare(argparse.Namespace(data=args.data, table=args.table, work=str(work)))
    original = B.fit_generate

    for unit in ("rows", "entity"):
        def fit_generate(method: str, train: Any, tb: Any, seed: int, work: Path,
                         table_fp: Any = None, _unit: str = unit) -> dict[str, Any]:
            if method != "table":
                return original(method, train, tb, seed, work, table_fp)
            t0 = time.perf_counter()
            # (ADR-0029, the dial: rows at standard; the entity counted at the entity level)
            fp = (ectype.Profiler(seed=seed).fit(train) if _unit == "rows" else
                  ectype.Profiler(seed=seed, policy="entity", privacy_unit=_unit).fit(train))
            fit_s = time.perf_counter() - t0
            g0 = time.perf_counter()
            syn = ectype.Generator(fp).generate(train.height, seed=seed)
            gen_s = time.perf_counter() - g0
            path = work / "fp" / f"{tb.name}-table-{_unit}-s{seed}.dfp"
            path.parent.mkdir(parents=True, exist_ok=True)
            fp.save(path)
            size = path.stat().st_size
            path.unlink()
            rec = fp.manifest.diagnostics.get("privacy_unit") or {}
            return {"status": "ok", "syn": syn, "fp": fp, "fit_s": fit_s, "generate_s": gen_s,
                    "fingerprint_bytes": size, "privacy_unit": _unit,
                    "unit_record": {k: rec.get(k) for k in ("columns", "units",
                                                            "rows_per_unit", "coarsened")},
                    "suggestions": [s.summary() for s in fp.temporal_suggestions]}

        B.fit_generate = fit_generate
        B.run(argparse.Namespace(table=args.table, work=str(work), out=args.out,
                                 seeds=args.seeds, methods="table",
                                 label=f"r1-dev-check privacy_unit={unit}", pool=None))
    B.fit_generate = original
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
