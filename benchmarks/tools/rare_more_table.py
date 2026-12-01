"""The tables of rare_more.sh (reads JSON only, no engine).

    python benchmarks/tools/rare_more_table.py <out/t<threads> folder>

A: a row per (arrangement, policy, table rows, k, engine), a column per one of the six
columns: the rare cells (filled, or true) of 20,000 for seeds 1, 2, 3; the asked count is
20,000 k / rows. B: a row per (kind, k), a column per engine: filled cells of 20,000 for
seeds 1 to 5, then the test's own draw (2,000 rows, seed 1) after a bar.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

COLUMNS = ("x_f", "x_i", "x_t", "x_d", "x_dt", "x_b")
ENGINES_A = ("rel030", "rel031", "t9")
ENGINES_B = ("rel030", "rel031", "c2", "c3", "tip", "t9")


def load(folder: Path) -> list[dict]:
    out = []
    for f in sorted(folder.glob("*/*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        r["_engine"] = f.parent.name
        out.append(r)
    return out


def main() -> None:
    folder = Path(sys.argv[1])
    recs = load(folder)
    a = [r for r in recs if r["mode"] in ("lone", "bools")]
    b = [r for r in recs if r["mode"] == "research1"]
    notes = []

    print("## A: rare cells of 20,000 per column (seeds 1, 2, 3)\n")
    print("| arrangement | policy | rows | k | asked | engine | " + " | ".join(COLUMNS) + " |")
    print("|---|---|---|---|---|---|" + "---|" * len(COLUMNS))
    order = {"lone": 0, "bools": 1}
    a.sort(key=lambda r: (order[r["mode"]], r["policy"], r["n"], r["k"],
                          ENGINES_A.index(r["_engine"]) if r["_engine"] in ENGINES_A else 9))
    for r in a:
        asked = round(20_000 * r["k"] / r["n"])
        cells = ["/".join(str(x) for x in r["rare"][c]) for c in COLUMNS]
        print(f"| {r['mode']} | {r['policy']} | {r['n']} | {r['k']} | {asked} | {r['_engine']} | "
              + " | ".join(cells) + " |")
        if any(x for c in COLUMNS for x in r["neither_side"][c]):
            notes.append(f"A {r['_engine']} {r['mode']} {r['policy']} {r['n']} {r['k']}: "
                         f"cells of neither side {r['neither_side']}")
        if r["mode"] == "lone":
            notes.append(f"A {r['_engine']} lone {r['policy']} {r['n']} {r['k']}: roles "
                         f"{r['roles']}, indicator {r['indicator']}")

    print("\n## B: research, one column x with k filled rows of 1,000: filled cells of 20,000 "
          "(seeds 1-5) | the test's draw (2,000 rows, seed 1)\n")
    print("| kind | k | asked | " + " | ".join(ENGINES_B) + " |")
    print("|---|---|---|" + "---|" * len(ENGINES_B))
    by = {(r["kind"], r["k"], r["_engine"]): r for r in b}
    for kind in sorted({r["kind"] for r in b}):
        for k in sorted({r["k"] for r in b}):
            cells = []
            for e in ENGINES_B:
                r = by.get((kind, k, e))
                if r is None:
                    cells.append("-")
                    continue
                cells.append("/".join(str(x) for x in r["filled_20000"])
                             + f" \\| {r['filled_test_draw_2000_seed1']}")
                notes.append(f"B {e} {kind} k={k}: role {r['role']}, constant {r['constant']}, "
                             f"indicator {r['indicator']}, marginal {r['indicator_marginal']}, "
                             f"requires {r['requires']}")
            print(f"| {kind} | {k} | {20 * k} | " + " | ".join(cells) + " |")

    rb = [r for r in recs if r["mode"] == "researchbool"]
    if rb:
        engines = sorted({r["_engine"] for r in rb})
        print("\n## B2: research, an ordinary boolean feature true on k rows of 1,000: true "
              "cells of 20,000 (seeds 1-5)\n")
        print("| k | asked | " + " | ".join(engines) + " |")
        print("|---|---|" + "---|" * len(engines))
        byb = {(r["k"], r["_engine"]): r for r in rb}
        for k in sorted({r["k"] for r in rb}):
            cells = ["/".join(str(x) for x in byb[(k, e)]["true_20000"]) if (k, e) in byb
                     else "-" for e in engines]
            print(f"| {k} | {20 * k} | " + " | ".join(cells) + " |")

    print("\n## Engines\n")
    for p in sorted(folder.glob("*/platform.txt")):
        print(f"- {p.parent.name}: {p.read_text(encoding='utf-8').strip()}")
    print("\n## Cases that did not end with exit 0\n")
    for p in sorted(folder.glob("*/*.log")):
        lines = p.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        if not lines or lines[-1] != "exit 0":
            print(f"- {p.parent.name}/{p.name}: {lines[-1] if lines else 'empty'}")
    print("\n## Notes\n")
    for line in notes:
        print("- " + line)


if __name__ == "__main__":
    main()
