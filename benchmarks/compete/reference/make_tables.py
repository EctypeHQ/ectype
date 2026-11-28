"""Markdown tables for RESULTS.md from the result files (standard library only).

Usage::

    python benchmarks/compete/reference/make_tables.py --results benchmarks/compete/reference/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RISKS = ("singling_out", "linkability", "inference")
METHOD_LABELS = {"train": "training rows (worst case)", "ectype": "Ectype, full size",
                 "cart": "CART, full size", "ectype_matched": "Ectype, size-matched",
                 "cart_matched": "CART, size-matched", "holdout_ref": "holdout rows (ideal)"}
ORDER = ("train", "cart", "ectype", "cart_matched", "ectype_matched", "holdout_ref")


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _cell(r: dict) -> str:
    return f"{r['risk']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]"


def compare(ect: dict, ref: dict) -> str:
    """How Ectype's risk relates to the holdout reference's: interval overlap test."""
    if ect["ci"][0] > ref["ci"][1]:
        return "above holdout"
    if ect["ci"][1] < ref["ci"][0]:
        return "below holdout"
    return "not distinguishable"


def anonymeter_tables(rows: list[dict]) -> str:
    by = {(r["dataset"], r["method"]): r for r in rows}
    datasets = sorted({r["dataset"] for r in rows})
    out = ["| Dataset | Method | Singling out | Linkability | Inference (secret) |",
           "| --- | --- | --- | --- | --- |"]
    for d in datasets:
        for m in ORDER:
            r = by.get((d, m))
            if r is None:
                continue
            secret = r["inference"]["secret"]
            out.append(f"| {d} | {METHOD_LABELS[m]} | {_cell(r['singling_out'])} | "
                       f"{_cell(r['linkability'])} | {_cell(r['inference'])} ({secret}) |")
    out += ["", "| Dataset | Method | Singling out | Linkability | Inference |",
            "| --- | --- | --- | --- | --- |"]
    for d in datasets:
        for m in ("ectype_matched", "cart_matched"):
            e, h = by.get((d, m)), by.get((d, "holdout_ref"))
            if e is None or h is None:
                continue
            out.append(f"| {d} | {METHOD_LABELS[m]} | "
                       + " | ".join(compare(e[k], h[k]) for k in RISKS) + " |")
    return "\n".join(out)


def exact_table(rows: list[dict]) -> str:
    out = ["| Table | Synthetic rows | Source | Copied rows | Size-matched check flagged | "
           "Full-frame check flagged | Mean estimate | Mean z | Detectable rate |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        out.append(f"| {r['table']} | {r['n_synthetic']:,} | {r['source']} | {r['rate']:.2%} | "
                   f"{r['size_matched_flagged']}/{r['reps']} | {r['full_flagged']}/{r['reps']} | "
                   f"{r['full_estimate_mean']:.4%} | {r['full_z_mean']:.1f} | "
                   f"{r['detectable_rate']:.3%} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args()
    print(exact_table(_load(args.results / "exact_match_summary.jsonl")))
    print()
    print(anonymeter_tables(_load(args.results / "anonymeter.jsonl")))


if __name__ == "__main__":
    main()
