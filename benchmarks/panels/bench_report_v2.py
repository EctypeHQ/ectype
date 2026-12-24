"""Tables of the measures protocol version 2 adds (``PROTOCOL-v2.md``, section 5.6),
from result lines that carry them, aggregated and compared as sections 6 and 7 state::

    python benchmarks/panels/bench_report_v2.py \\
        internal/measurements/0.4-panel-protocol-v2/results-panelbench-0.2-v2.jsonl

Prints Markdown: per table and method the mean over seeds of each added score (the
real-holdout reference in its own row), the scored counts per seed, the sensitivity forms
(not scored), the paired comparisons between methods and the median excess over tables.
Version 1's tables come from ``bench_report.py`` on the same lines, unchanged.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import bench_report as B
import numpy as np
from bench_report import METHODS, Results, fmt, load

#: the scored measures of version 2 and their floors (section 7)
SCORED = ("trajectory", "ngram", "total_change_logratio", "total_acf1")
FLOORS_V2 = {"trajectory": 0.02, "ngram": 0.02, "total_change_logratio": 0.05,
             "total_acf1": 0.02}
#: recorded as sensitivity only
ALT = ("trajectory_all_holdout", "ngram_per_measure", "total_change_logratio_full",
       "total_acf1_full", "total_change_absdiff")
FEW = 20


def _get(d: Any, *keys: str) -> float:
    x = d
    for k in keys:
        if not isinstance(x, dict) or k not in x:
            return math.nan
        x = x[k]
    return float(x) if isinstance(x, (int, float)) else math.nan


class ResultsV2(Results):
    def value(self, table: str, method: str, seed: int, measure: str) -> float:
        if measure not in SCORED + ALT + ("trajectory_n", "ngram_n"):
            return super().value(table, method, seed, measure)
        r = self.line(table, method, seed)
        if r is None or (method != "reference" and not self.ok(table, method, seed)):
            return math.nan
        v2 = r.get("v2")
        ref = method == "reference"
        paths = {
            "trajectory": ("trajectory", "share"),
            "trajectory_all_holdout": ("trajectory", "share" if ref else "share_all_holdout"),
            "trajectory_n": ("trajectory", "n"),
            "ngram": ("ngram", "share"),
            "ngram_per_measure": ("ngram", "per_measure"),
            "ngram_n": ("ngram", "n"),
            "total_change_logratio": ("dist", "total_change_logratio"),
            "total_acf1": ("dist", "total_acf1"),
            "total_change_logratio_full": ("dist" if ref else "dist_full",
                                           "total_change_logratio"),
            "total_acf1_full": ("dist" if ref else "dist_full", "total_acf1"),
            "total_change_absdiff": ("dist", "total_change_absdiff"),
        }
        return _get(v2, *paths[measure])

    def excess(self, table: str, method: str, seed: int, measure: str) -> float:
        if measure not in SCORED + ALT:
            return super().excess(table, method, seed, measure)
        v = self.value(table, method, seed, measure)
        r = self.value(table, "reference", seed, measure)
        if math.isnan(v) or math.isnan(r):
            return math.nan
        return max(v - r, 0.0)

    def compare(self, table: str, a: str, b: str, measure: str) -> str:
        if measure in FLOORS_V2:
            B.FLOORS.setdefault(measure, FLOORS_V2[measure])
        return super().compare(table, a, b, measure)


def per_seed(R: ResultsV2, t: str, meth: str, m: str) -> str:
    return "/".join("n/a" if math.isnan(v := R.value(t, meth, s, m)) else str(int(v))
                    for s in R.seeds)


def report(R: ResultsV2) -> str:
    parts = []
    lines = list(R.by.values())
    eng = sorted({(r.get("engine"), r.get("engine_src_hash"), r.get("engine_source"))
                  for r in lines})
    errs = [r for r in lines if "v2_error" in r]
    parts.append(f"Result lines: {len(lines)}; seeds {R.seeds}; engines {eng}; lines with "
                 f"v2 {sum('v2' in r for r in lines)}; v2 errors {len(errs)}\n")
    for r in errs:
        parts.append(f"- v2 error: {r['table']} {r['method']} seed {r['seed']}: "
                     f"{r['v2_error']}\n")

    def rows(cells_fn: Any, head: list[str], title: str, note: str) -> str:
        out = [f"### {title}", "", note, "", "| Table | Method | " + " | ".join(head) + " |",
               "|" + "---|" * (len(head) + 2)]
        for t in R.tables:
            for meth in ("reference", *METHODS):
                if meth != "reference" and not any(R.ok(t, meth, s) for s in R.seeds):
                    continue
                name = "*real holdout*" if meth == "reference" else meth
                out.append(f"| {t} | {name} | " + " | ".join(cells_fn(t, meth)) + " |")
        return "\n".join(out) + "\n"

    def traj(t: str, meth: str) -> list[str]:
        ns = [R.value(t, meth, s, "trajectory_n") for s in R.seeds]
        few = " (few entities)" if any(not math.isnan(n) and n < FEW for n in ns) else ""
        return [fmt(R.mean(t, meth, "trajectory")) + few, per_seed(R, t, meth, "trajectory_n"),
                fmt(R.mean(t, meth, "trajectory_all_holdout"))]

    parts.append(rows(traj, ["share closer to training", "scored n (s0/s1/s2)",
                             "share, all holdout (alt)"], "Trajectory exposure",
                      "Mean over seeds. The null is not 0.5 (training has twice the "
                      "holdout's entities): compare with the real-holdout row. "
                      f"*Few entities*: fewer than {FEW} scored on a seed."))

    def ngr(t: str, meth: str) -> list[str]:
        return [fmt(R.mean(t, meth, "ngram")), fmt(R.mean(t, "reference", "ngram")),
                per_seed(R, t, meth, "ngram_n"), fmt(R.mean(t, meth, "ngram_per_measure"))]

    parts.append(rows(ngr, ["share of k-grams found in T", "holdout's share",
                            "k-grams (s0/s1/s2)", "per measure (alt)"], "n-gram exposure",
                      "Joint decile symbols over the measures, k = 3; mean over seeds."))

    def tot(t: str, meth: str) -> list[str]:
        return [fmt(R.mean(t, meth, m)) for m in ("total_change_logratio", "total_acf1",
                                                  "total_change_logratio_full",
                                                  "total_acf1_full", "total_change_absdiff")]

    parts.append(rows(tot, ["change log ratio", "lag-1 distance", "change log ratio, full S "
                            "(alt)", "lag-1 distance, full S (alt)", "change abs. diff. (alt)"],
                      "Total per period (distance to training)",
                      "Primary: S on as many entities as the holdout (5 draws); mean over "
                      "seeds."))
    pairs = (("table", "panel"), ("table", "suggestion"), ("panel", "suggestion"))
    out = ["| Measure | " + " | ".join(f"{b} vs {a}" for a, b in pairs) + " |",
           "|---|---|---|---|"]
    for m in SCORED:
        cells = []
        for a, b in pairs:
            res = [R.compare(t, a, b, m) for t in R.tables]
            cells.append(f"{res.count('better')} / {res.count('worse')} / {res.count('same')}"
                         + (f" ({res.count('n/a')} n/a)" if res.count("n/a") else ""))
        out.append(f"| {m} | " + " | ".join(cells) + " |")
    parts.append("### Paired comparisons (tables better / worse / unchanged)\n\n"
                 + "\n".join(out) + "\n")
    out = ["| Table | " + " | ".join(f"{m}: panel vs table" for m in SCORED) + " |",
           "|" + "---|" * (len(SCORED) + 1)]
    for t in R.tables:
        out.append(f"| {t} | " + " | ".join(R.compare(t, "table", "panel", m)
                                            for m in SCORED) + " |")
    parts.append("\n".join(out) + "\n")
    out = ["| Measure | " + " | ".join(METHODS) + " |", "|---|---|---|---|"]
    for m in SCORED:
        out.append(f"| {m} | " + " | ".join(
            fmt(float(np.nanmedian([R.mean(t, meth, m, "excess") for t in R.tables])))
            for meth in METHODS) + " |")
    parts.append("### Median over tables of the mean excess over the reference\n\n"
                 + "\n".join(out) + "\n")
    return "\n".join(parts)


def main() -> None:
    R = ResultsV2(load(sys.argv[1:]))
    print(report(R))


if __name__ == "__main__":
    main()
