"""Ectype's three-seed reference rows on two engine builds, side by side (standard library).

Anonymeter: for each dataset and risk, Ectype's runs on the earlier build and on the newer
one share the split, the control set and the evaluation seed, so they are paired by seed. The
difference ``new - old`` of anonymeter's unclipped residual risk is tested as in
``seeds_tables.py`` (mean over seeds, standard error the larger of the within-seed and the
between-seed estimate): "worse" when ``z > 1.96``, "better" when ``z < -1.96``, otherwise
"within noise". SDNist: the scores per target, mean over the seeds both builds have.

Usage::

    python benchmarks/compete/reference/compare_engines.py \\
        --old benchmarks/compete/reference/results/anonymeter_seeds.jsonl \\
        --new benchmarks/compete/reference/results/anonymeter_seeds_020.jsonl \\
        --sdnist-old benchmarks/compete/reference/results/sdnist_seeds.jsonl \\
        --sdnist-new benchmarks/compete/reference/results/sdnist_seeds_020.jsonl
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from seeds_tables import RISK_LABEL, RISKS, classify, load, residual


def ectype_runs(rows: list[dict]) -> dict[tuple[str, int], dict]:
    """(dataset, seed) -> run, for Ectype's independent-seed runs."""
    return {(r["dataset"], r["split_seed"]): r for r in rows
            if r["method"] == "ectype" and r["split_seed"] == r["eval_seed"]}


def anonymeter_table(old: list[dict], new: list[dict]) -> tuple[str, list[dict]]:
    o, n = ectype_runs(old), ectype_runs(new)
    datasets = sorted({d for d, _ in n})
    out = ["| Dataset | Risk | Earlier build: mean (min–max) | 0.2.0: mean (min–max) | "
           "new − old | z | Change |", "| --- | --- | --- | --- | --- | --- | --- |"]
    calls = []
    for ds in datasets:
        seeds = sorted(s for d, s in n if d == ds and (ds, s) in o)
        if len(seeds) < 2:
            continue
        for k in RISKS:
            a = [o[(ds, s)][k] for s in seeds]
            b = [n[(ds, s)][k] for s in seeds]
            diffs = []
            for ra, rb in zip(a, b, strict=True):
                (va, sa), (vb, sb) = residual(ra), residual(rb)
                diffs.append((vb - va, math.hypot(sa, sb)))
            mean, _se, z, cls = classify(diffs)
            change = {"above": "worse", "below": "better"}.get(cls, "within noise")
            calls.append({"dataset": ds, "risk": k, "D": mean, "z": z, "change": change})

            def summ(rs: list[dict]) -> str:
                v = [r["risk"] for r in rs]
                return f"{sum(v) / len(v):.3f} ({min(v):.3f}–{max(v):.3f})"

            out.append(f"| {ds} | {RISK_LABEL[k]} | {summ(a)} | {summ(b)} | {mean:+.3f} | "
                       f"{z:+.2f} | {change} |")
    return "\n".join(out), calls


SDNIST_KEYS = (("k_marginal_score", "k-marginal"), ("pmse", "propensity MSE"),
               ("uem_matched", "unique exact matches"),
               ("apparent_matches", "matched on quasi-identifiers"))


def sdnist_table(old: list[dict], new: list[dict]) -> str:
    def by(rows: list[dict]) -> dict[tuple[str, str], dict]:
        return {(r["target"], r["label"]): r for r in rows}

    o, n = by(old), by(new)
    out = ["| Target | Seeds | " + " | ".join(f"{lab}: earlier → 0.2.0" for _, lab in SDNIST_KEYS)
           + " |", "| --- | --- |" + " --- |" * len(SDNIST_KEYS)]
    for t in ("national2019", "ma2019", "tx2019"):
        labels = sorted(lbl for (tt, lbl) in n if tt == t and (t, lbl) in o)
        if not labels:
            continue
        cells = []
        for key, _ in SDNIST_KEYS:
            a = [o[(t, lbl)][key] for lbl in labels]
            b = [n[(t, lbl)][key] for lbl in labels]
            fmt = "{:.4f}" if key == "pmse" else "{:.1f}"
            cells.append(f"{fmt.format(sum(a) / len(a))} → {fmt.format(sum(b) / len(b))}")
        seeds = ", ".join(lbl.removeprefix("ectype-s") for lbl in labels)
        out.append(f"| {t} | {seeds} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--sdnist-old", type=Path)
    ap.add_argument("--sdnist-new", type=Path)
    args = ap.parse_args()
    table, calls = anonymeter_table(load(args.old), load(args.new))
    print(table)
    print()
    for c in ("better", "within noise", "worse"):
        print(f"- {c}: {sum(x['change'] == c for x in calls)} of {len(calls)}")
    if args.sdnist_old and args.sdnist_new:
        print()
        print(sdnist_table(load(args.sdnist_old), load(args.sdnist_new)))


if __name__ == "__main__":
    main()
