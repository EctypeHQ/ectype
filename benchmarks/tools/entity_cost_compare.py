"""Compare two runs of ``entity_cost.py`` (two engines, one machine): every entity group
whose acceptance, tolerance tier or stored ``consistent_keys`` changes, by table and policy.

    python benchmarks/tools/entity_cost_compare.py BEFORE.jsonl AFTER.jsonl

Prints one line per (table, policy, key, attribute) that differs: LOST (accepted before, not
after), GAINED (the reverse), or CHANGED with the fields that moved; near misses whose reason
or rate moved; tables with an error or a missing record on either side; then the counts.
"""

from __future__ import annotations

import json
import sys
from collections import Counter


def read(path: str):
    acc, near, done, bad = {}, {}, {}, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if "skip" in r or "read_error" in r or "error" in r:
                bad.append(r)
                continue
            t = (r["table"], r["policy"])
            kind = r.get("kind")
            if kind == "done":
                done[t] = r["groups"]
            elif kind in ("attribute", "anchor"):
                acc[(*t, kind, r["key"], r["attribute"])] = r
            elif kind == "near_miss":
                near[(*t, r["key"], r["attribute"])] = r
    return acc, near, done, bad


def main() -> None:
    a_acc, a_near, a_done, a_bad = read(sys.argv[1])
    b_acc, b_near, b_done, b_bad = read(sys.argv[2])
    counts: Counter = Counter()
    for r in a_bad + b_bad:
        print("PROBLEM", json.dumps(r))
    for t in sorted(set(a_done) ^ set(b_done)):
        print("MISSING on one side", t)
    for k in sorted(set(a_acc) | set(b_acc)):
        x, y = a_acc.get(k), b_acc.get(k)
        table, policy, kind, key, attr = k
        where = f"{table} | {policy} | {kind} {key} -> {attr}"
        if y is None:
            counts["LOST", policy] += 1
            print("LOST   ", where, {f: x.get(f) for f in ("tolerance", "consistent_keys")})
        elif x is None:
            counts["GAINED", policy] += 1
            print("GAINED ", where, {f: y.get(f) for f in ("tolerance", "consistent_keys")})
        else:
            moved = {f: (x.get(f), y.get(f)) for f in ("source", "tolerance", "consistent_keys",
                                                       "exception_rate")
                     if x.get(f) != y.get(f)}
            if moved:
                counts["CHANGED", policy] += 1
                print("CHANGED", where, moved)
    for k in sorted(set(a_near) | set(b_near)):
        x, y = a_near.get(k), b_near.get(k)
        if x is None or y is None or x.get("reason") != y.get("reason") \
                or x.get("exception_rate") != y.get("exception_rate"):
            counts["NEAR", k[1]] += 1
            print("NEAR   ", " | ".join(map(str, k)),
                  "before:", None if x is None else (x.get("exception_rate"), x.get("reason")),
                  "after:", None if y is None else (y.get("exception_rate"), y.get("reason")))
    print("tables x policies:", len(a_done), "before,", len(b_done), "after;",
          "accepted records:", len(a_acc), "before,", len(b_acc), "after")
    for (what, policy), n in sorted(counts.items()):
        print(f"count {what} {policy}: {n}")
    if not counts:
        print("no difference")


if __name__ == "__main__":
    main()
