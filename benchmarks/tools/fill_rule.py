"""ADR-0030's rule 10.3 (rows 1 to 14, and row 15 of ``PROTOCOL-v2.md`` section 11), read from
the lines of a tuning and a judgment run with the protocol's own section-7 code
(``bench_report_v2.ResultsV2``, unchanged)::

    python benchmarks/tools/fill_rule.py <lines.jsonl> [...]

Every majority must also hold on the five judgment tables alone. Prints one Markdown row per row
of the rule with the reading of every table, and on its last line the rows that fail."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "panels"))

from bench_report_v2 import ResultsV2  # noqa: E402

TUNING = ("ebrp-library", "ny-nursing")
JUDGMENT = ("co-retail", "ct-prison", "eurostat-nights", "fdic-banks", "tx-beverage")
ALL = TUNING + JUDGMENT
SEEDS = (0, 1, 2)
SHORT = {"better": "+", "worse": "-", "same": "=", "n/a": "n/a"}


def main(paths: list[str]) -> int:
    rows = [json.loads(x) for p in paths for x in Path(p).read_text(encoding="utf-8").splitlines()
            if x.strip()]
    engines = {(r.get("engine_src_hash"), r.get("engine_source")) for r in rows}
    need = {(t, m, s) for t in ALL for m in ("reference", "table", "panel", "fill")
            for s in SEEDS}
    have = {(r["table"], r["method"], int(r["seed"])) for r in rows}
    if need - have or len(engines) != 1:
        print(f"not a whole run: missing {sorted(need - have)}, engines {engines}")
        return 2
    R = ResultsV2(rows)

    def against(other: str, measure: str) -> dict[str, str]:
        return {t: R.compare(t, other, "fill", measure) for t in ALL}

    def told(name: str, v: dict[str, str]) -> str:
        return f"{name}: " + ", ".join(f"{t} {SHORT[v[t]]}" for t in ALL)

    def count(v: dict[str, str], *want: str) -> tuple[int, int]:
        return (sum(v[t] in want for t in ALL), sum(v[t] in want for t in JUDGMENT))

    def at_most_one(row: str, measures: tuple[str, ...]) -> None:
        bad, notes = [], []
        for m in measures:
            v = against("panel", m)
            n = count(v, "worse")[0]
            if n:
                notes.append(f"{m} worse on {', '.join(t for t in ALL if v[t] == 'worse')}")
            if n > 1:
                bad.append(m)
        out.append((row, ", ".join(measures), not bad, "; ".join(notes) or "worse nowhere"))

    out: list[tuple[str, str, bool, str]] = []
    grid = {t: max(R.value(t, "fill", s, "grid") for s in SEEDS) for t in ALL}
    out.append(("1", "grid", all(v == 0 for v in grid.values()), f"largest {max(grid.values())}"))
    cov = {t: min(R.value(t, "fill", s, "attribute_coverage") for s in SEEDS) for t in ALL}
    known = {t: v for t, v in cov.items() if not math.isnan(v)}
    out.append(("2", "attribute coverage", all(v >= 1 for v in known.values()), str(known)))
    v = against("table", "rules")
    out.append(("3", "rules", count(v, "worse")[0] == 0, told("against table", v)))
    parts = {m: against("table", m) for m in ("negative", "nonwhole", "outside")}
    out.append(("4", "domain", all(count(v, "worse")[0] == 0 for v in parts.values()),
                "; ".join(f"{m} worse on {[t for t in ALL if v[t] == 'worse']}"
                          for m, v in parts.items())))
    a, b = against("table", "row_hgb"), against("panel", "row_hgb")
    na, nb = count(a, "better", "same"), count(b, "better")
    out.append(("5", "row_hgb", na[0] >= 4 and na[1] >= 3 and nb[0] >= 4 and nb[1] >= 3,
                told("against table", a) + "; " + told("against panel", b)))
    a = against("table", "row_lgbm_all")
    na = count(a, "better", "same")
    out.append(("6", "row_lgbm_all", na[0] >= 4 and na[1] >= 3, told("against table", a)))
    a, b = against("table", "window"), against("panel", "window")
    both = {t: "better" if a[t] == b[t] == "better" else "no" for t in ALL}
    nb = count(both, "better")
    out.append(("7", "window", nb[0] >= 4 and nb[1] >= 3
                and count(a, "worse")[0] == 0 == count(b, "worse")[0],
                told("against table", a) + "; " + told("against panel", b)))
    a, b = against("table", "entity"), against("panel", "entity")
    out.append(("8", "entity", count(a, "worse")[0] == 0 == count(b, "worse")[0],
                told("against table", a) + "; " + told("against panel", b)))
    at_most_one("9", ("acf_lags", "change_ks", "icc", "level_ks", "season_rms", "lifetime_ks",
                      "gap_share"))
    ok, notes = True, []
    for m in ("outage_entities", "outage_rows"):
        v = against("panel", m)
        ok &= v["ny-nursing"] == v["tx-beverage"] == "better" and count(v, "worse")[0] == 0
        notes.append(told(m, v))
    out.append(("10", "outages", ok, "; ".join(notes)))
    ok, notes = True, []
    for t in ALL:
        for s in SEEDS:
            e = (R.line(t, "fill", s) or {}).get("entity_mia") or {}
            if e.get("auc") is None:
                continue
            inside = abs(float(e["auc"]) - 0.5) <= float(e["null_halfwidth"])
            ok &= inside
            if not inside:
                notes.append(f"{t} seed {s}: {e['auc']:.3f}, band 0.5 +- {e['null_halfwidth']:.3f}")
    out.append(("11", "entity_mia", ok, "; ".join(notes) or "inside its band on every seed"))
    v = against("panel", "row_mia")
    top = max(R.value(t, "fill", s, "row_mia") for t in ALL for s in SEEDS)
    out.append(("12", "row_mia", count(v, "worse")[0] == 0,
                told("against panel", v) + f"; largest {top:.3f}"))
    at_most_one("13", ("trajectory", "ngram"))
    cost = {t: max(R.value(t, "fill", s, "fit_s") / R.value(t, "panel", s, "fit_s")
                   for s in SEEDS) for t in ALL}
    out.append(("14", "fit_s", max(cost.values()) <= 3,
                "largest ratio to panel " + ", ".join(f"{t} {c:.2f}" for t, c in cost.items())))
    at_most_one("15", ("total_change_logratio", "total_acf1"))
    print(f"engine {sorted(engines)}; + better, = unchanged, - worse\n")
    print("| row | measure | holds | reading |\n| --- | --- | --- | --- |")
    for row, name, ok, note in out:
        print(f"| {row} | {name} | {'yes' if ok else 'NO'} | {note} |")
    failed = [r[0] for r in out if not r[2]]
    print("\nrows that fail: " + (", ".join(failed) or "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
