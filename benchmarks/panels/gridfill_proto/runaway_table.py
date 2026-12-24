"""The 20-seed runaway table of ADR-0030 (ADR-0026 section 5's test) from ``run_proto.py
runaway`` lines: per fixture and column, the source's largest value over its entity's median
and, per method, the largest over the seeds divided by it (at most 2 passes).

    python benchmarks/panels/gridfill_proto/runaway_table.py benchmarks/panels/gridfill_proto/runaway-proto.jsonl
"""

from __future__ import annotations

import json
import sys

ORDER = ("02", "F2", "F3", "F2s", "F2sl", "F2r", "F2rb")


def main(paths: list[str]) -> int:
    rows = [json.loads(x) for p in paths for x in open(p, encoding="utf-8") if x.strip()]
    rows = [r for r in rows if r["column"] != "traffic_days"]
    methods = [m for m in ORDER if any(r["method"] == m for r in rows)]
    keys = []
    for r in rows:
        if (r["fixture"], r["column"]) not in keys:
            keys.append((r["fixture"], r["column"]))
    print("| fixture / column | source | " + " | ".join(methods) + " |")
    print("| --- | --- | " + " | ".join("---" for _ in methods) + " |")
    for fx, col in keys:
        src = next(r["source"] for r in rows if r["fixture"] == fx and r["column"] == col)
        cells = []
        for m in methods:
            v = [r["ratio"] for r in rows if r["fixture"] == fx and r["column"] == col
                 and r["method"] == m]
            cells.append(("**" if v[-1] > 2 else "") + f"{v[-1]:.2f}" +
                         ("**" if v[-1] > 2 else "") if v else "-")
        print(f"| {fx} `{col}` | {src:.2f} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
