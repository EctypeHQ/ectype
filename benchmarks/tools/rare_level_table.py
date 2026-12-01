"""The table of rare_level.sh: a row per (kind, rows held, table size, policy), a column per
engine. A cell is the generated share of the rare side, the mean of three seeds, and the
three counts of rare cells of 20,000 in brackets; ``-`` where a case gave no result.
Reads JSON only (no engine).

    python benchmarks/tools/rare_level_table.py <out folder> NAME:PATH [NAME:PATH ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

GENERATED = 20_000


def main() -> None:
    out = Path(sys.argv[1])
    names = [s.split(":", 1)[0] for s in sys.argv[2:]]
    recs: dict[tuple, dict[str, dict]] = {}
    for name in names:
        for f in sorted((out / name).glob("*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            key = (r["kind"], r["policy"], r["n"], r["held"])
            recs.setdefault(key, {})[name] = r
    print("| kind | policy | table rows | rows held | table share | " + " | ".join(names) + " |")
    print("|---|---|---|---|---|" + "---|" * len(names))
    notes = []
    for key in sorted(recs, key=lambda k: (k[0], k[1], k[2], k[3])):
        kind, policy, n, held = key
        cells = []
        for name in names:
            r = recs[key].get(name)
            if r is None or any(s is None for s in r["generated"]):
                cells.append("-")
                continue
            g = r["generated"]
            counts = ", ".join(str(round(s * GENERATED)) for s in g)
            cells.append(f"{sum(g) / len(g):.4f} ({counts})")
            if any(x for x in r.get("neither_side", []) if x):
                notes.append(f"{name} {key}: cells of neither side {r['neither_side']}")
            notes.append(f"{name} {key}: role {r['role']}, fit {r['fit_s']} s")
        print(f"| {kind} | {policy} | {n} | {held} | {held / n:.4f} | " + " | ".join(cells) + " |")
    print()
    for name in names:
        p = out / name / "platform.txt"
        print(f"- {name}: {p.read_text(encoding='utf-8').strip() if p.exists() else 'no platform file'}")
    print()
    for line in notes:
        print("- " + line)


if __name__ == "__main__":
    main()
