"""Tables of the panel benchmark from its result lines, aggregated and compared as
``PROTOCOL.md`` sections 6 and 7 state::

    python benchmarks/panels/bench_report.py benchmarks/panels/results-panelbench-0.2.jsonl

Prints Markdown: one table per measure family (mean over seeds, the real-holdout reference in
parentheses), failures, the paired comparisons between methods and the overall ranking.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

METHODS = ("table", "panel", "suggestion")
TABLES = ("co-retail", "ct-prison", "ebrp-library", "eurostat-nights", "fdic-banks",
          "ny-nursing", "tx-beverage")
DISTANCES = ("acf_lag1", "acf_lags", "change_ks", "change_size_logratio", "icc", "level_ks",
             "season_rms", "outage_entities", "outage_rows", "lifetime_ks", "entry", "exit",
             "gap_share")
FLOORS = {"auc": 0.02, "change_size_logratio": 0.05, "outage_entities": 0.01,
          "outage_rows": 0.01, "gap_share": 0.01, "mia": 0.01, "share": 0.001}
HEADLINE = ("row_hgb", "window", "entity", "grid", "acf_lags", "season_rms", "level_ks",
            "lifetime_ks", "rules")
RULE_MIN_HOLD = 0.99


def load(paths: list[str]) -> list[dict[str, Any]]:
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def _get(d: dict[str, Any] | None, *keys: str) -> float:
    x: Any = d
    for k in keys:
        if not isinstance(x, dict) or k not in x:
            return math.nan
        x = x[k]
    return float(x) if isinstance(x, (int, float)) and x is not None else math.nan


class Results:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.by: dict[tuple[str, str, int], dict[str, Any]] = {}
        for r in rows:
            self.by[(r["table"], r["method"], int(r["seed"]))] = r
        self.tables = [t for t in TABLES if any(k[0] == t for k in self.by)]
        self.seeds = sorted({k[2] for k in self.by})

    def line(self, table: str, method: str, seed: int) -> dict[str, Any] | None:
        return self.by.get((table, method, seed))

    def ok(self, table: str, method: str, seed: int) -> bool:
        r = self.line(table, method, seed)
        return r is not None and r.get("status") in ("ok", "no_suggestion") and "grid" in r

    def rules_scored(self, table: str) -> list[str]:
        """Rules that hold on at least 99% of the training rows in every seed."""
        names: set[str] | None = None
        for s in self.seeds:
            ref = self.line(table, "reference", s)
            if ref is None:
                continue
            good = {k for k, v in (ref.get("rules_train") or {}).items()
                    if v is not None and v <= 1 - RULE_MIN_HOLD}
            names = good if names is None else names & good
        return sorted(names or [])

    # values per seed ------------------------------------------------------------------
    def value(self, table: str, method: str, seed: int, measure: str) -> float:
        """The raw score of a method (or of the reference, ``method="reference"``)."""
        r = self.line(table, method, seed)
        if r is None or (method != "reference" and not self.ok(table, method, seed)):
            return math.nan
        if measure in ("row_lgbm", "row_hgb", "row_lgbm_all", "window", "entity"):
            return _get(r, measure, "auc")
        if measure in DISTANCES:
            return _get(r, "dist", measure)
        if measure in ("dup_share", "impossible_share"):
            return _get(r, "grid", measure)
        if measure == "grid":
            return _get(r, "grid", "dup_share") + _get(r, "grid", "impossible_share")
        if measure in ("negative", "nonwhole", "outside"):
            return _get(r, "domain", measure)
        if measure == "rules":
            names = self.rules_scored(table)
            if not names:
                return math.nan
            ref = self.line(table, "reference", seed) or {}
            key = "rules" if method != "reference" else "rules"
            vals = [_get(r, key, n) - _get(ref, "rules_train", n) for n in names]
            return float(np.nanmean(vals)) if not all(math.isnan(v) for v in vals) else math.nan
        if measure == "entity_mia":
            return _get(r, "entity_mia", "auc")
        if measure == "row_mia":
            return _get(r, "row_mia", "mia_auc")
        if measure in ("fit_s", "generate_s", "fingerprint_bytes", "measure_coverage",
                       "attribute_coverage"):
            return _get(r, measure)
        raise KeyError(measure)

    def excess(self, table: str, method: str, seed: int, measure: str) -> float:
        """Protocol section 6: max(score - reference, 0) for detectors and distances; the
        score itself for grid, domain and rules; max(AUC - 0.5, 0) for membership."""
        v = self.value(table, method, seed, measure)
        if measure in ("row_lgbm", "row_hgb", "row_lgbm_all", "window", "entity",
                       *DISTANCES, "outside"):
            ref = self.value(table, "reference", seed, measure)
            if measure in ("row_lgbm", "row_hgb", "row_lgbm_all", "entity") and \
                    math.isnan(ref):
                return math.nan
            return max(v - (0.0 if math.isnan(ref) else ref), 0.0)
        if measure in ("entity_mia", "row_mia"):
            return max(v - 0.5, 0.0)
        return v

    def mean(self, table: str, method: str, measure: str, fn: str = "value") -> float:
        f: Callable[[str, str, int, str], float] = getattr(self, fn)
        vals = [f(table, method, s, measure) for s in self.seeds]
        vals = [v for v in vals if not math.isnan(v)]
        return float(np.mean(vals)) if vals else math.nan

    def sd(self, table: str, method: str, measure: str) -> float:
        vals = [self.value(table, method, s, measure) for s in self.seeds]
        vals = [v for v in vals if not math.isnan(v)]
        return float(np.std(vals, ddof=1)) if len(vals) > 1 else math.nan

    # comparisons ----------------------------------------------------------------------
    def compare(self, table: str, a: str, b: str, measure: str) -> str:
        """Protocol section 7: 'better', 'worse' or 'same' for b against a."""
        fa = [not self.ok(table, a, s) for s in self.seeds]
        fb = [not self.ok(table, b, s) for s in self.seeds]
        if all(fa) and all(fb):
            return "same"
        if any(fb) and not any(fa):
            return "worse"
        if any(fa) and not any(fb):
            return "better"
        if measure in ("fit_s", "generate_s", "fingerprint_bytes"):
            ratios = [self.value(table, b, s, measure) / self.value(table, a, s, measure)
                      for s in self.seeds]
            if all(r < 0.8 for r in ratios):
                return "better"
            if all(r > 1.25 for r in ratios):
                return "worse"
            return "same"
        d = np.array([self.excess(table, b, s, measure) - self.excess(table, a, s, measure)
                      for s in self.seeds], dtype=float)
        d = d[np.isfinite(d)]
        if d.size < 2:
            return "n/a"
        m = float(d.mean())
        se = float(d.std(ddof=1) / math.sqrt(d.size))
        floor = FLOORS.get(measure)
        if floor is None:
            floor = (FLOORS["share"] if measure in ("grid", "dup_share", "impossible_share",
                                                    "rules", "negative", "nonwhole",
                                                    "outside")
                     else FLOORS["mia"] if measure.endswith("_mia") else FLOORS["auc"])
        if abs(m) >= floor and abs(m) > 2 * se:
            return "better" if m < 0 else "worse"
        return "same"

    def ranks(self) -> dict[str, float]:
        """Mean rank over tables and headline measures (section 7); failures last."""
        acc: dict[str, list[float]] = defaultdict(list)
        for t in self.tables:
            for m in HEADLINE:
                vals = {}
                for meth in METHODS:
                    if not any(self.ok(t, meth, s) for s in self.seeds):
                        vals[meth] = math.inf
                    else:
                        vals[meth] = self.mean(t, meth, m, "excess")
                if all(math.isnan(v) for v in vals.values()):
                    continue
                vals = {k: (math.inf if math.isnan(v) else v) for k, v in vals.items()}
                order = sorted(set(vals.values()))
                for meth, v in vals.items():
                    tied = [k for k, x in vals.items() if x == v]
                    before = sum(1 for x in vals.values() if x < v)
                    acc[meth].append(before + (len(tied) + 1) / 2)
                del order
        return {k: float(np.mean(v)) for k, v in acc.items()}


def fmt(x: float, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{digits}f}"


def family_table(R: Results, measures: list[str], title: str, ref: bool = True,
                 digits: int = 3) -> str:
    head = "| Table | Method | " + " | ".join(measures) + " |"
    out = [f"### {title}", "", head, "|" + "---|" * (len(measures) + 2)]
    for t in R.tables:
        if ref:
            out.append(f"| {t} | *real holdout* | "
                       + " | ".join(fmt(R.mean(t, "reference", m), digits) for m in measures)
                       + " |")
        for meth in METHODS:
            if not any(R.ok(t, meth, s) for s in R.seeds):
                state = ("failed" if any(R.line(t, meth, s) for s in R.seeds) else "not run")
                out.append(f"| {t} | {meth} | " + " | ".join(state for _ in measures)
                           + " |")
                continue
            cells = []
            for m in measures:
                cells.append(fmt(R.mean(t, meth, m), digits))
            out.append(f"| {t} | {meth} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def report(R: Results) -> str:
    parts = []
    hashes = {json.dumps(r.get("hashes"), sort_keys=True) for r in R.by.values()}
    parts.append(f"Result lines: {len(R.by)}; seeds {R.seeds}; distinct hash sets: "
                 f"{len(hashes)}\n")
    parts.append(family_table(R, ["row_lgbm", "row_hgb", "row_lgbm_all"], "Row realism (AUC)"))
    parts.append(family_table(R, ["window", "entity"], "Sequence-aware detectors (AUC)"))
    parts.append(family_table(R, ["acf_lag1", "acf_lags", "change_ks", "change_size_logratio",
                                  "icc", "level_ks", "season_rms"],
                              "Dynamics, spread, seasonality (distance to training)"))
    parts.append(family_table(R, ["outage_entities", "outage_rows", "lifetime_ks", "entry",
                                  "exit", "gap_share"],
                              "Outages and lifetimes (distance to training)"))
    parts.append(family_table(R, ["dup_share", "impossible_share"], "Grid (share of rows)",
                              digits=4))
    parts.append(family_table(R, ["rules", "negative", "nonwhole", "outside"],
                              "Rules (excess over training) and broken values (share)",
                              digits=4))
    parts.append(family_table(R, ["entity_mia", "row_mia"], "Membership (AUC)", ref=False))
    # privacy reference
    out = ["| Table | entity null half-width | row MIA CI (panel) |", "|---|---|---|"]
    for t in R.tables:
        hw = R.mean(t, "panel", "entity_mia")
        lines = [R.line(t, "panel", s) for s in R.seeds]
        hwv = [_get(x, "entity_mia", "null_halfwidth") for x in lines if x]
        lo = [_get(x, "row_mia", "mia_auc_lo") for x in lines if x]
        hi = [_get(x, "row_mia", "mia_auc_hi") for x in lines if x]
        del hw
        out.append(f"| {t} | {fmt(float(np.nanmean(hwv)) if hwv else math.nan)} | "
                   f"{fmt(float(np.nanmean(lo)) if lo else math.nan)} to "
                   f"{fmt(float(np.nanmean(hi)) if hi else math.nan)} |")
    parts.append("### Membership references\n\n" + "\n".join(out) + "\n")
    parts.append(family_table(R, ["fit_s", "generate_s", "fingerprint_bytes",
                                  "measure_coverage", "attribute_coverage"],
                              "Cost and coverage", ref=False, digits=1))
    # rules scored
    parts.append("### Rules scored (hold on 99% of training rows in every seed)\n\n"
                 + "\n".join(f"- {t}: {', '.join(R.rules_scored(t)) or 'none'}"
                             for t in R.tables) + "\n")
    # failures
    fails = [r for r in R.by.values() if r.get("status") == "failed"]
    nos = [r for r in R.by.values() if r.get("status") == "no_suggestion"]
    msgs = [f"- {r['table']} {r['method']} seed {r['seed']}: {r.get('error_type')}: "
            f"{str(r.get('error'))[:300]}" for r in fails]
    msgs += [f"- {r['table']} suggestion seed {r['seed']}: no suggestion (table model's "
              "scores used)" for r in nos]
    parts.append("### Failures\n\n" + ("\n".join(msgs) or "none") + "\n")
    sug = sorted({(r["table"], str(r.get("suggestion_option")))
                  for r in R.by.values() if r.get("method") == "suggestion"
                  and r.get("status") == "ok"})
    parts.append("### What the suggestion picked\n\n"
                 + "\n".join(f"- {t}: {o}" for t, o in sug) + "\n")
    # comparisons
    meas = ["row_lgbm", "row_hgb", "window", "entity", "acf_lags", "change_ks", "icc",
            "level_ks", "season_rms", "outage_entities", "lifetime_ks", "gap_share", "grid",
            "rules", "outside", "entity_mia", "row_mia", "fit_s"]
    out = ["| Measure | " + " | ".join(f"{b} vs {a}" for a, b in
                                         (("table", "panel"), ("table", "suggestion"),
                                          ("panel", "suggestion"))) + " |", "|---|---|---|---|"]
    for m in meas:
        cells = []
        for a, b in (("table", "panel"), ("table", "suggestion"), ("panel", "suggestion")):
            res = [R.compare(t, a, b, m) for t in R.tables]
            cells.append(f"{res.count('better')} / {res.count('worse')} / "
                         f"{res.count('same')}" + (f" ({res.count('n/a')} n/a)"
                                                   if res.count("n/a") else ""))
        out.append(f"| {m} | " + " | ".join(cells) + " |")
    parts.append("### Paired comparisons (tables better / worse / unchanged)\n\n"
                 + "\n".join(out) + "\n")
    # per-table comparison detail for the two detectors
    out = ["| Table | " + " | ".join(f"{m}: panel vs table" for m in ("row_hgb", "window"))
           + " |", "|---|---|---|"]
    for t in R.tables:
        out.append(f"| {t} | {R.compare(t, 'table', 'panel', 'row_hgb')} | "
                   f"{R.compare(t, 'table', 'panel', 'window')} |")
    parts.append("\n".join(out) + "\n")
    rk = R.ranks()
    parts.append("### Overall mean rank (1 best)\n\n"
                 + "\n".join(f"- {k}: {v:.2f}" for k, v in sorted(rk.items(),
                                                                 key=lambda x: x[1])) + "\n")
    # medians across tables of the excess
    out = ["| Measure | " + " | ".join(METHODS) + " |", "|---|---|---|---|"]
    for m in ("row_lgbm", "row_hgb", "window", "entity", "acf_lags", "season_rms", "level_ks",
              "lifetime_ks", "grid"):
        out.append(f"| {m} | " + " | ".join(
            fmt(float(np.nanmedian([R.mean(t, meth, m, "excess") for t in R.tables])))
            for meth in METHODS) + " |")
    parts.append("### Median over tables of the mean excess over the reference\n\n"
                 + "\n".join(out) + "\n")
    return "\n".join(parts)


def summaries(R: Results) -> str:
    """Plain values: lag-1 autocorrelation, share of variance between entities, seasonal
    strength, median absolute change (first seed), per table and measure."""
    out = ["| Table | Measure | acf1 real/table/panel/sugg | icc real/table/panel/sugg | "
           "season strength real/table/panel/sugg |", "|---|---|---|---|---|"]
    for t in R.tables:
        ref = R.line(t, "reference", R.seeds[0]) or {}
        st = ref.get("summary_train") or {}
        for c in (st.get("acf1") or {}):
            cells = []
            for key in ("acf1", "icc", "season_strength"):
                vals = [_get(st, key, c)]
                for meth in METHODS:
                    r = R.line(t, meth, R.seeds[0])
                    vals.append(_get(r.get("summary") if r else None, key, c))
                cells.append(" / ".join(fmt(v, 2) for v in vals))
            out.append(f"| {t} | {c} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def main() -> None:
    R = Results(load(sys.argv[1:]))
    print(report(R))
    print("### Plain values (seed 0)\n")
    print(summaries(R))
    _ = Path


if __name__ == "__main__":
    main()
