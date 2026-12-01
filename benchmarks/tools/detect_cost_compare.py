"""Compare two ``detect_cost.py`` outputs of one machine: per table, policy and column, the
decisions that differ (logical type, role, integer_valued, written form, is_date, identifier,
reference, and whether ``whole_values`` rewrites the column), then counts of every field that
differs (notes, confidences and n_unique included).

    python benchmarks/tools/detect_cost_compare.py BASE.jsonl NOW.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import Counter

KEYS = ("logical_type", "role", "integer_valued", "pattern", "is_date", "decimals",
        "identifier", "reference", "whole_values", "notes", "confidence", "n_unique", "error")
DECISIONS = ("logical_type", "role", "integer_valued", "pattern", "is_date", "identifier",
             "reference", "error")


def load(path: str) -> dict:
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        out[(r["table"], r.get("policy"), r.get("column"))] = r
    return out


def main() -> None:
    a, b = load(sys.argv[1]), load(sys.argv[2])
    kinds: Counter = Counter()
    cols: Counter = Counter()
    for key in sorted(set(a) | set(b), key=str):
        ra, rb = a.get(key, {}), b.get(key, {})
        diff = [k for k in KEYS if ra.get(k) != rb.get(k) and k != "whole_values"]
        if rb.get("whole_values") or ra.get("whole_values"):
            if ra.get("whole_values") != rb.get("whole_values") or rb.get("whole_values"):
                diff.append("whole_values")
        if not ra or not rb:
            diff.append("present")
        if not diff:
            continue
        cols[key[1]] += 1
        for k in diff:
            kinds[(key[1], k)] += 1
        if any(k in DECISIONS or k in ("whole_values", "present") for k in diff):
            print(f"{key[1]!s:8s} {key[0][:55]:55s} {key[2]!s:28s}",
                  "; ".join(f"{k}: {str(ra.get(k))[:60]} -> {str(rb.get(k))[:60]}"
                            for k in diff if k in DECISIONS or k in ("whole_values", "present")))
    print("columns with any difference per policy:", dict(cols))
    print("differences by field:", dict(sorted(kinds.items(), key=str)))
    print("columns per policy (now):", dict(Counter(k[1] for k in b if k[2] is not None)))
    print("tables (now):", len({k[0] for k in b}))


if __name__ == "__main__":
    main()
