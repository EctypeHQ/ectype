"""HISTORICAL RECORD: no longer runs against the applied labels.

This script scored the proposals of review_proposals.tsv against the labels as they stood
before the 2026-11 review. The approved rulings are now applied to labels_src.tsv, so its
"current value" checks fail; it exits with a message instead. Run it against the pre-review
labels (git show d079177:benchmarks/colmeaning/labels.jsonl > old.jsonl; --labels old.jsonl)
to reproduce the figures in REVIEW-PROPOSALS.md. Current scores come from score.py.

Score the engine as it would score if the proposals of review_proposals.tsv were accepted.

Reads ``labels.jsonl`` and ``review_proposals.tsv``, writes the changed labels to a temporary
file (the committed labels are not touched), scores them with ``score.compare`` exactly as
``score.py`` does, and prints the scores for three label sets: as committed, with every
proposal accepted, and with only the high-confidence proposals accepted. Accepted rows also
get the confidence ``sure`` (it does not change any score).

    python -I benchmarks/colmeaning/review_apply.py [--engine results/engine-0.1.0.jsonl]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from scheme import check_consistent  # noqa: E402
from score import EMPTY, ENGINE, LABELS, compare, read_empty, read_jsonl  # noqa: E402

PROPOSALS = HERE / "review_proposals.tsv"
ROWS = [("identifier", "Row identifier"), ("reference", "Reference"),
        ("reference_gt20", "Reference, more than 20 levels"),
        ("personal", "Personal: yes only"), ("personal_incl_depends", "Personal: yes or depends"),
        ("any_key", "Any key")]


def apply(labels: list[dict[str, Any]], props: list[dict[str, str]],
          confidences: set[str]) -> list[dict[str, Any]]:
    out = [dict(x) for x in labels]
    for p in props:
        if p["confidence"] not in confidences or p["decision"] == "undecidable":
            continue
        hits = [x for x in out if x["table"] == p["table"]
                and (x["column"] is None if p["field"] == "subject"
                     else x["column"] == p["column"])]
        if len(hits) != 1:
            raise SystemExit(f"{p['item']}: {len(hits)} labels match")
        lab = hits[0]
        if p["field"] == "subject":
            cur = "+".join(lab["subject"]) or "-"
            if cur != p["current"]:
                raise SystemExit(f"{p['item']}: subject is {cur!r}, not {p['current']!r}. "
                                 "This script is a historical record; see the docstring.")
            lab["subject"] = [] if p["proposed"] == "-" else p["proposed"].split("+")
            lab["subject_conf"] = "sure"
        else:
            if lab[p["field"]] == p["proposed"] and p["proposed"] != p["current"]:
                continue                    # the same change listed under two review items
            if lab[p["field"]] != p["current"]:
                raise SystemExit(f"{p['item']}: {p['field']} is {lab[p['field']]!r}, "
                                 f"not {p['current']!r}. This script is a historical record: "
                                 "the review is applied; use score.py, or pass the pre-review "
                                 "labels with --labels (see the docstring).")
            lab[p["field"]] = p["proposed"]
            lab[f"{p['field']}_conf"] = "sure"
    for lab in out:
        if lab["column"] is not None:
            problem = check_consistent(lab["kind"], lab["key"])
            if problem:
                raise SystemExit(f"{lab['table']} {lab['column']!r}: {problem}")
    return out


def score(labels: list[dict[str, Any]], engine: list[dict[str, Any]]) -> Any:
    with tempfile.TemporaryDirectory() as d:          # a temporary copy, scored as score.py does
        path = Path(d) / "labels.jsonl"
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in labels),
                        encoding="utf-8")
        return compare(read_jsonl(path), engine, read_empty(EMPTY))


def fmt(c: Any) -> str:
    p = "n/a" if c.precision is None else f"{c.precision:.2f}"
    r = "n/a" if c.recall is None else f"{c.recall:.2f}"
    return f"{p} / {r} ({c.tp + c.fn} labelled)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--engine", type=Path, default=ENGINE)
    ap.add_argument("--proposals", type=Path, default=PROPOSALS)
    a = ap.parse_args()
    labels = read_jsonl(a.labels)
    engine = read_jsonl(a.engine)
    with a.proposals.open(encoding="utf-8", newline="") as f:
        props = list(csv.DictReader(f, delimiter="\t"))
    sets = {"current labels": labels,
            "all proposals accepted": apply(labels, props, {"high", "medium", "low"}),
            "high-confidence proposals only": apply(labels, props, {"high"})}
    res = {k: score(v, engine) for k, v in sets.items()}
    print("| Question (precision / recall) | " + " | ".join(sets) + " |")
    print("|---" * (len(sets) + 1) + "|")
    for q, text in ROWS:
        print(f"| {text} | " + " | ".join(fmt(r.questions[q]) for r in res.values()) + " |")
    print("| Columns labelled depends (flagged by the engine) | " + " | ".join(
        f"{sum(r.depends.values())} ({r.depends['flagged']})" for r in res.values()) + " |")
    from collections import Counter
    print("| Subject outcomes | " + " | ".join(
        ", ".join(f"{k} {v}" for k, v in sorted(Counter(s["outcome"] for s in r.subjects).items()))
        for r in res.values()) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
