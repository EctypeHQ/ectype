"""Measurements of the data quality analysis (ADR-0027, section 8).

    python benchmarks/quality/quality_checks.py planted        # planted defects, 3 seeds
    python benchmarks/quality/quality_checks.py clean          # false findings, 20 seeds x 5
    python benchmarks/quality/quality_checks.py ladder         # the three score formulas
    python benchmarks/quality/quality_checks.py timing         # added fit time, wide and long
    python benchmarks/quality/quality_checks.py public LIST    # tables named in a list file

``public`` reads a text file of ``name<TAB>path[<TAB>options]`` lines (options: ``sep=;`` and
``noheader``), fits each table with the default options and prints the scores and the top
findings as JSON lines. The tables are read as data only. Results go to standard output.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "quality"))

import ectype  # noqa: E402


def planted(seeds: int = 3, policy: str = "research") -> None:
    from quality_tables import PLANTED, defects, store_week

    for seed in range(seeds):
        df, expected = defects(seed)
        q = ectype.Profiler(policy=policy, seed=seed).fit(df).quality
        for key, want in sorted(expected.items()):
            check, _, kind = key.partition(":")
            col = PLANTED.get(key, ("order_id", 0))[0]
            column = col[0] if isinstance(col, tuple) else col
            got = sum(f.count or 0 for f in q.findings if f.check == check
                      and (column is None or column in f.columns)
                      and (not kind or f.detail.get("kind") == kind))
            print(json.dumps({"seed": seed, "defect": key, "planted": want, "found": got}))
        extra = [(f.check, f.columns) for f in q.findings if f.scored and not any(
            f.check == k.partition(":")[0] for k in expected)]
        print(json.dumps({"seed": seed, "unplanted_scored_findings": extra}))
        df, truth = store_week(seed)
        q = ectype.Profiler(policy=policy, seed=seed).fit(df).quality
        found = {k: sum(f.count or 0 for f in q.findings if f.check == k) for k in truth}
        print(json.dumps({"seed": seed, "store_week_truth": truth, "found": found,
                          "scores": q.scores}))


def clean(seeds: int = 20) -> None:
    from quality_tables import CLEAN

    flagged = total = 0
    for name, make in CLEAN.items():
        for seed in range(seeds):
            q = ectype.Profiler(seed=seed).fit(make(seed)).quality
            scored = [(f.check, f.columns) for f in q.findings if f.scored]
            total += 1
            flagged += bool(scored)
            print(json.dumps({"shape": name, "seed": seed, "scored": scored,
                              "stated": [f.check for f in q.findings if not f.scored]}))
    print(json.dumps({"clean_fits": total, "with_a_scored_finding": flagged}))


def ladder() -> None:
    from quality_tables import alternative_scores
    from quality_tables import ladder as tables

    for name, pillar, rank, df in tables(0):
        rec = ectype.Profiler(seed=0, suggest_temporal=False).fit(df).quality.to_dict()
        print(json.dumps({"pillar": pillar, "rank": rank, "table": name,
                          **alternative_scores(rec)[pillar]}))


def _fabricated(n: int, k: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    cols: dict[str, Any] = {}
    base = rng.normal(0, 1, n)
    for j in range(k):
        kind = j % 6
        name = f"c{j:02d}"
        if kind == 0:
            cols[name] = np.round(50 + 10 * (0.6 * base + rng.normal(0, 1, n)), 2)
        elif kind == 1:
            cols[name] = np.round(rng.lognormal(3, 0.7, n), 2)
        elif kind == 2:
            cols[name] = rng.poisson(8, n)
        elif kind == 3:
            cols[name] = rng.choice(["north", "south", "east", "west", "centre"], n)
        elif kind == 4:
            cols[name] = (np.datetime64("2020-01-01")
                          + rng.integers(0, 1500, n).astype("timedelta64[D]"))
        else:
            cols[name] = np.array([f"K{x:05d}" for x in rng.integers(0, 20000, n)])
    return pl.DataFrame(cols)


def timing() -> None:
    """The analysis timed inside a default fit (the difference of two whole fits varies by
    more than the analysis takes, so it is not used)."""
    import ectype.profiler as prof

    for n, k in ((60_000, 80), (1_000_000, 30)):
        df = _fabricated(n, k)
        spent: list[float] = []
        orig = prof._quality

        def timed(*a: Any, _orig: Any = orig, _spent: list[float] = spent, **kw: Any) -> Any:
            t0 = time.perf_counter()
            r = _orig(*a, **kw)
            _spent.append(time.perf_counter() - t0)
            return r
        prof._quality = timed  # type: ignore[assignment]
        try:
            t = time.perf_counter()
            ectype.Profiler().fit(df)
            fit = time.perf_counter() - t
        finally:
            prof._quality = orig  # type: ignore[assignment]
        print(json.dumps({"rows": n, "columns": k, "fit_seconds": round(fit, 1),
                          "analysis_seconds": round(spent[0], 1),
                          "share_of_fit": round(spent[0] / fit, 3)}), flush=True)


def public(listing: str) -> None:
    for line in Path(listing).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        name, path = parts[0], parts[1]
        opts = dict(o.split("=", 1) if "=" in o else (o, "1") for o in parts[2:])
        t = time.perf_counter()
        try:
            source: Any = path
            joined = 0
            if "splitjoined" in opts:
                # lines that join two records ("...,"AR"346749,10002,...": a state code
                # directly followed by the next record) are split, and their number reported
                import io
                import re
                text = Path(path).read_text(encoding="utf-8")
                pattern = re.compile(r'("[A-Z]{2}")(?=\d)')
                joined = len(pattern.findall(text))
                source = io.BytesIO(pattern.sub(r"\1\n", text).encode("utf-8"))
            if path.endswith((".csv", ".txt", ".tsv")):
                df = pl.read_csv(source, separator=opts.get("sep", "," if path.endswith(".csv")
                                                          else "\t"),
                                 has_header="noheader" not in opts, infer_schema_length=20000,
                                 skip_rows=int(opts.get("skip", 0)),
                                 ignore_errors=True, truncate_ragged_lines=True,
                                 quote_char='"' if "noquote" not in opts else None)
            else:
                df = ectype.read_table(path)
            fp = ectype.Profiler(name=name).fit(df)
            q = fp.quality
            rec = {"dataset": name, "rows": df.height, "columns": df.width,
                   **({"joined_lines_split": joined} if joined else {}),
                   "seconds": round(time.perf_counter() - t, 1), "scores": q.scores,
                   "top": [f.text for f in q.top(5)],
                   "findings": [[f.pillar, f.check, f.columns[:3], f.count,
                                 round(f.points, 3)] for f in q.findings if f.scored][:40],
                   "stated": [[f.pillar, f.check, f.columns[:3], f.count, f.text[:160]]
                              for f in q.findings if not f.scored
                              and f.check in ("relation_tendencies", "natural_repeats")],
                   "not_run": [[c.check, c.reason] for p in q.pillars for c in p.checks
                               if c.status == "not_run"]}
        except Exception as e:  # noqa: BLE001
            rec = {"dataset": name, "error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(rec, default=str), flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "planted"
    if what == "planted":
        planted(policy=sys.argv[2] if len(sys.argv) > 2 else "research")
    elif what == "clean":
        clean(int(sys.argv[2]) if len(sys.argv) > 2 else 20)
    elif what == "ladder":
        ladder()
    elif what == "timing":
        timing()
    elif what == "public":
        public(sys.argv[2])
