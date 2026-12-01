"""Compare two runs of ``detectors_b_place_cost.py`` (place 10, ADR-0031): how far each stored
row of each conditional table moves, per table and policy, largest first.

    python benchmarks/tools/detectors_b_cpt_rows_diff.py BEFORE.jsonl AFTER.jsonl

Prints one line per table and policy (rows compared, rows moved, largest and mean absolute
move of a share, conditional parents or backed-off counts that changed), largest first, then
the twenty rows that moved most.
"""

from __future__ import annotations

import json
import sys


def _load(path: str) -> dict:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[(r["table"], r["policy"])] = r
    return out


def main(before: str, after: str) -> int:
    b, a = _load(before), _load(after)
    per_table, per_row = [], []
    for key in sorted(set(b) | set(a)):
        rb, ra = b.get(key, {}), a.get(key, {})
        if rb.get("status") != "ok" or ra.get("status") != "ok":
            per_table.append((float("inf"), f"{key[0]} {key[1]}: status {rb.get('status')} / "
                                             f"{ra.get('status')}"))
            continue
        moved, compared, largest, total = 0, 0, 0.0, 0.0
        for col, rows_b in (rb.get("cpt_rows") or {}).items():
            rows_a = (ra.get("cpt_rows") or {}).get(col, {})
            for lab, pb in rows_b.items():
                pa = rows_a.get(lab)
                if pa is None or len(pa) != len(pb):
                    continue
                if pb and isinstance(pb[0], list):           # [child label, share] pairs
                    db, da = dict((str(c), v) for c, v in pb), dict((str(c), v) for c, v in pa)
                    if set(db) != set(da):
                        continue
                    pb, pa = [db[c] for c in sorted(db)], [da[c] for c in sorted(db)]
                compared += 1
                d = max(abs(x - y) for x, y in zip(pb, pa))
                total += d
                if d > 0:
                    moved += 1
                    per_row.append((d, f"{key[0]} {key[1]} {col} | {lab}: {d:.6f}"))
                largest = max(largest, d)
        changed = [c for c in set(rb.get("conditional", {})) | set(ra.get("conditional", {}))
                   if rb.get("conditional", {}).get(c) != ra.get("conditional", {}).get(c)]
        mean = total / compared if compared else 0.0
        per_table.append((largest, f"{key[0]} {key[1]}: rows {compared}, moved {moved}, "
                                   f"largest {largest:.6f}, mean {mean:.6f}, "
                                   f"conditional changed {sorted(changed)}"))
    for _, line in sorted(per_table, key=lambda r: -r[0]):
        print(line)
    print("-- the twenty rows that moved most")
    for _, line in sorted(per_row, key=lambda r: -r[0])[:20]:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
