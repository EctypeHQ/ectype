"""The panel checks of ``panel_checks.py`` on the public panel tables of ADR-0020 (``tables.py``).

Each table is sampled as in ADR-0020 (whole entities, seed 0, at most 30,000 training rows;
the sample is cached), fitted as the suggestion confirmed (``Profiler(seed=1)`` to find it,
then ``Profiler(seed=1, temporal=suggestion)``) and generated in the source's shape
(``generate_temporal(mode="resample", count_policy="natural")``) for seeds 0 to ``--seeds - 1``.
It uses only the public API, so the same script measures an older engine: run it with that
engine's Python. Rows go to ``--json`` in the format of ``panel_checks.py`` (``fixture`` is the
table), with the fit and generation seconds; the fingerprint and the generated tables are
written under ``--out`` for ``validate``::

    python -I benchmarks/panels/public_checks.py run --data <public-data> --table bls-laus \\
        --label 0.2 --out .work/public --json .work/public/rows.jsonl
    python -I benchmarks/panels/public_checks.py validate --fp .work/public/bls-laus-0.2.dfp \\
        .work/public/bls-laus-0.1.1-seed0.parquet ...
    python benchmarks/panels/panel_checks.py report A.jsonl B.jsonl

Nothing here prints a cell value: only metrics, counts and target names.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from panel_checks import _clean, column_stats, shape_stats  # noqa: E402
from tables import TABLES, split_entities  # noqa: E402

SEED_SPLIT, SEED_FIT, MAX_ROWS = 0, 1, 30_000


def _train(data: Path, table: str, cache: Path) -> pl.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    tp = cache / f"{table}-train.parquet"
    if not tp.exists():
        spec = TABLES[table]
        tr, _ = split_entities(spec.load(data), spec.entity, SEED_SPLIT, MAX_ROWS)
        tr.write_parquet(tp)
    return pl.read_parquet(tp)


def run(args: argparse.Namespace) -> None:
    import ectype
    from ectype.temporal.pipeline import generate_temporal

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train = _train(Path(args.data), args.table, out / "cache")
    probe = ectype.Profiler(seed=SEED_FIT).fit(train)
    if not probe.temporal_suggestions:
        raise SystemExit(f"{args.table}: no temporal suggestion")
    sugg = probe.temporal_suggestions[0]
    t0 = time.perf_counter()
    fp = ectype.Profiler(seed=SEED_FIT, temporal=sugg).fit(train)
    fit_s = time.perf_counter() - t0
    fp.save(out / f"{args.table}-{args.label}.dfp")
    sec = fp.manifest.temporal.model_dump(mode="json")
    e, t, values = sec["entity_col"], sec["time_col"], list(sec["value_cols"])
    src = train.select(e, t, *values)
    step_days = float(np.median(np.diff(src[t].unique().sort().cast(pl.Date)
                                        .cast(pl.Int64).to_numpy())))
    s_stats = {c: column_stats(src, e, t, c) for c in values}
    s_shape = shape_stats(src, e, t, step_days, values)
    rows: list[dict[str, Any]] = []
    for seed in range(args.seeds):
        g0 = time.perf_counter()
        sim = generate_temporal(fp, mode="resample", count_policy="natural", seed=seed)
        gen_s = time.perf_counter() - g0
        sim.write_parquet(out / f"{args.table}-{args.label}-seed{seed}.parquet")
        base = {"fixture": args.table, "engine": ectype.__version__, "commit": args.label,
                "seed": seed, "fit_seconds": round(fit_s, 1),
                "generate_seconds": round(gen_s, 2), "value_cols": values,
                "train_rows": train.height, "train_entities": int(train[e].n_unique())}
        rows.append({**base, "column": "__shape__", "source": _clean(s_shape),
                     "generated": _clean(shape_stats(sim, e, t, step_days, values,
                                                     ref=s_shape))})
        for c in values:
            rows.append({**base, "column": c, "source": _clean(s_stats[c]),
                         "generated": _clean(column_stats(sim, e, t, c, ref=s_stats[c]))})
        print(f"{args.table} {args.label} seed {seed}: {sim.height} rows, "
              f"fit {fit_s:.1f}s, generate {gen_s:.2f}s", flush=True)
    with open(args.json, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def validate(args: argparse.Namespace) -> None:
    import ectype

    fp = ectype.load(args.fp)
    for path in args.outputs:
        rep = ectype.validate(fp, pl.read_parquet(path))
        failed_checks = [c.name for c in rep.structural if not c.passed]
        failed = [r.id for r in rep.sealed_failures]
        outside = [f"{r.id} (d={r.distance:.3g}, tol={r.tolerance:.3g})"
                   for r in rep.sealed.results if not r.passed]
        print(json.dumps({"output": Path(path).name, "panel": rep.header.get("panel"),
                          "passed": rep.passed, "structural_failed": failed_checks,
                          "targets": rep.sealed.n, "failed_beyond_noise": failed,
                          "outside_tolerance": outside}))


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--table", required=True, choices=sorted(TABLES))
    r.add_argument("--label", required=True)
    r.add_argument("--seeds", type=int, default=3)
    r.add_argument("--out", required=True)
    r.add_argument("--json", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--fp", required=True)
    v.add_argument("outputs", nargs="+")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else validate(args)


if __name__ == "__main__":
    main()
