"""Does polars return these results in the order the engine relies on? (polars alone, no
``ectype``; fabricated frames). Part of the audit of unordered results (2026-11-30).

Each case is the operation of one engine line, on a frame shaped like that line's input, and
each call's result order is compared with the order the line assumes:

- ``sort_ties`` (``validation/panel.py:65``): ``sort(entity, time)`` without
  ``maintain_order`` on rows with duplicate (entity, time): assumed stable (ties in input order).
- ``join_kept`` (``validation/panel.py:66-67``): inner join of the rows with the entities of
  three or more rows (a ``group_by`` result): assumed the left frame's order.
- ``join_back`` (``validation/panel.py:75``): inner join of the rows with per-entity
  aggregates (a ``group_by`` result): assumed the left frame's order.
- ``left_grid`` (``temporal/regular.py:383``): left join of a sorted time grid with the
  averaged series (shuffled, some steps missing): assumed the grid's order.
- ``vc_top`` (``profiler.py:297``, ``:1575``): ``value_counts(sort=True)[0, 0]`` where two
  values tie for the most rows: assumed the value seen first; and the whole order of
  ``value_counts(sort=True)`` (ties in first-seen order).

Every case runs with integer keys and with text keys (polars draws a hash seed for text in
each process). Usage: ``python benchmarks/tools/polars_order_probe.py run <out dir>`` starts
one child process per (thread count, process number), one at a time, with
``POLARS_MAX_THREADS`` set before the import, and writes ``<out>/probe.jsonl`` and a summary
``<out>/SUMMARY.txt``. ``child <threads> <proc> <sizes>`` is the child.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

THREADS = (1, 3, 8, 20)
PROCS = 2
SIZES = (10_000, 1_000_000, 5_000_000)
CALLS = 20


def _h(arr) -> str:  # noqa: ANN001
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def child(threads: int, proc: int, sizes: list[int]) -> None:
    import numpy as np
    import polars as pl

    assert pl.thread_pool_size() == threads, (pl.thread_pool_size(), threads)
    for n in sizes:
        rng = np.random.default_rng(n)
        n_ent = max(n // 50, 10)
        ent = rng.integers(0, n_ent, n)
        t = rng.integers(0, 60, n)  # 60 steps per entity on average 50 rows: duplicates
        base = pl.DataFrame({"rid": np.arange(n), "e": ent, "t": t,
                             "y": rng.normal(0, 1, n)})
        for key in ("int", "text"):
            d0 = base if key == "int" else base.with_columns(
                pl.format("E{}", pl.col("e")).alias("e"))
            res: dict[str, list] = {}

            # sort_ties: sort(entity, time) without maintain_order
            want = d0.sort("e", "t", maintain_order=True)["rid"].to_numpy()
            for _ in range(CALLS):
                got = d0.sort("e", "t")["rid"].to_numpy()
                res.setdefault("sort_ties", []).append((_h(got), bool(np.array_equal(got, want))))

            d = d0.sort("e", "t", maintain_order=True)
            # join_kept: inner join with the entities of >= 3 rows
            nn = d.group_by("e").agg(n=pl.len())
            keep = nn.filter(pl.col("n") >= 3).select("e")
            want = d.filter(pl.col("e").is_in(keep["e"].implode()))["rid"].to_numpy()
            for _ in range(CALLS):
                nn = d.group_by("e").agg(n=pl.len())
                got = d.join(nn.filter(pl.col("n") >= 3).select("e"), on="e")["rid"].to_numpy()
                res.setdefault("join_kept", []).append((_h(got), bool(np.array_equal(got, want))))

            # join_back: inner join with per-entity aggregates
            want = d["rid"].to_numpy()
            for _ in range(CALLS):
                g = d.group_by("e").agg(m=pl.col("y").sum() / pl.col("y").count())
                got = d.join(g, on="e")["rid"].to_numpy()
                res.setdefault("join_back", []).append((_h(got), bool(np.array_equal(got, want))))

            # left_grid: a sorted grid left-joined with a shuffled series missing 1% of steps
            steps = np.arange(n)
            ser = pl.DataFrame({"s": steps, "v": rng.normal(0, 1, n)})
            ser = ser.filter(pl.col("s") % 100 != 7).sample(fraction=1.0, shuffle=True, seed=3)
            if key == "text":
                ser = ser.with_columns(pl.format("T{}", pl.col("s")).alias("s"))
                grid = pl.DataFrame({"s": [f"T{i}" for i in steps]})
            else:
                grid = pl.DataFrame({"s": steps})
            want = grid["s"].to_numpy()
            for _ in range(CALLS):
                got = grid.join(ser, on="s", how="left")["s"].to_numpy()
                res.setdefault("left_grid", []).append((_h(got.astype(str)),
                                                        bool(np.array_equal(got, want))))

            # vc_top: two values tie for the most rows; others fewer
            vals = rng.integers(0, 1000, n)
            vals[: n // 10] = 5000
            vals[n // 10: n // 5] = 4000
            rng.shuffle(vals)
            s = pl.Series("v", vals)
            if key == "text":
                s = s.cast(pl.String)
            tied = {5000, 4000} if key == "int" else {"5000", "4000"}
            first = next(v for v in s.to_list() if v in tied)
            order = (s.to_frame().with_row_index("i").group_by("v", maintain_order=True)
                     .agg(c=pl.len(), i=pl.col("i").first())
                     .sort(["c", "i"], descending=[True, False])["v"].to_list())
            for _ in range(CALLS):
                vc = s.value_counts(sort=True)
                top = vc[0, 0]
                res.setdefault("vc_top", []).append((str(top), bool(top == first)))
                full = vc[vc.columns[0]].to_list()
                res.setdefault("vc_order", []).append((_h(np.array([str(x) for x in full])),
                                                       bool(full == order)))
            for case, calls in res.items():
                print(json.dumps({"threads": threads, "proc": proc, "rows": n, "key": key,
                                  "case": case, "results": [c[0] for c in calls],
                                  "as_assumed": [c[1] for c in calls],
                                  "polars": pl.__version__}), flush=True)


def run(out: Path, sizes: list[int]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out / "probe.jsonl", "w", encoding="utf-8") as fh:
        for threads in THREADS:
            for proc in range(PROCS):
                env = dict(os.environ, POLARS_MAX_THREADS=str(threads))
                env.pop("PYTHONHASHSEED", None)
                t0 = time.time()
                done = subprocess.run([sys.executable, __file__, "child", str(threads), str(proc),
                                       ",".join(map(str, sizes))], env=env, capture_output=True,
                                      text=True, timeout=3600, check=False)
                print(f"threads {threads} proc {proc} exit {done.returncode} "
                      f"{time.time() - t0:.0f}s", flush=True)
                if done.returncode != 0:
                    print(done.stderr[-3000:], flush=True)
                for line in done.stdout.splitlines():
                    if line.startswith("{"):
                        fh.write(line + "\n")
                        rows.append(json.loads(line))
    lines = []
    for case in sorted({r["case"] for r in rows}):
        for n in sizes:
            for key in ("int", "text"):
                sel = [r for r in rows if r["case"] == case and r["rows"] == n and r["key"] == key]
                if not sel:
                    continue
                every = {x for r in sel for x in r["results"]}
                within = max(len(set(r["results"])) for r in sel)
                not_assumed = sum(not a for r in sel for a in r["as_assumed"])
                per_t = {t: len({x for r in sel if r["threads"] == t for x in r["results"]})
                         for t in THREADS}
                lines.append(f"{case:10s} rows {n:>9,d} key {key:4s}: distinct over all "
                             f"{len(every)}; most within one process {within}; per thread count "
                             f"{per_t}; calls not as assumed {not_assumed} of "
                             f"{sum(len(r['as_assumed']) for r in sel)}")
    (out / "SUMMARY.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(int(sys.argv[2]), int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")])
    else:
        sz = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(SIZES)
        run(Path(sys.argv[2]), sz)
