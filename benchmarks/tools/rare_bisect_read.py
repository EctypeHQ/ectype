"""Read rare_bisect.sh's results (JSON only, no engine).

    python benchmarks/tools/rare_bisect_read.py <ORDER.txt> <t3 folder>
        prints "<before> <first lost>": the first engine (in ORDER's order, oldest first)
        that generates no true cell of x_i or x_dt in three seeds, and the engine before it;
        nothing if there is none
    python benchmarks/tools/rare_bisect_read.py <ORDER.txt> <t3 folder> <t8 folder>
        prints the table: a row per engine, the true cells of x_i and x_dt (seeds 1/2/3),
        the other four columns' totals, and the 8-thread rows of the pair
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

WATCHED = ("x_i", "x_dt")
OTHERS = ("x_f", "x_t", "x_d", "x_b")


def read(folder: Path, name: str) -> dict | None:
    f = folder / f"{name}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def lost(r: dict | None) -> bool | None:
    if r is None:
        return None
    return any(sum(r["rare"][c]) == 0 for c in WATCHED)


def main() -> None:
    order = [line.split(" ", 2) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
             if line.strip()]
    t3 = Path(sys.argv[2])
    flags = [(o[0], lost(read(t3, o[0]))) for o in order]
    pair = None
    last_kept = None
    for name, fl in flags:
        if fl is False:
            last_kept = name
        elif fl is True and last_kept is not None:
            pair = (last_kept, name)
            break
    if len(sys.argv) == 3:
        if pair:
            print(*pair)
        return
    t8 = Path(sys.argv[3])
    print("| # | engine | commit | subject | x_i | x_dt | others (sum of 3 seeds) | lost |")
    print("|---|---|---|---|---|---|---|---|")
    for i, o in enumerate(order):
        name, commit = o[0], o[1]
        subject = o[2] if len(o) > 2 else ""
        r = read(t3, name)
        if r is None:
            print(f"| {i} | {name} | {commit} | {subject} | - | - | - | no result |")
            continue
        cells = ["/".join(str(x) for x in r["rare"][c]) for c in WATCHED]
        others = ", ".join(f"{c} {sum(r['rare'][c])}" for c in OTHERS)
        print(f"| {i} | {name} | {commit} | {subject} | " + " | ".join(cells)
              + f" | {others} | {lost(r)} |")
    print()
    print(f"First lost after a kept one (3 threads): {pair}")
    for name in pair or ():
        r = read(t8, name)
        if r is None:
            print(f"- {name} at 8 threads: no result")
            continue
        print(f"- {name} at 8 threads: " + ", ".join(
            f"{c} {'/'.join(str(x) for x in r['rare'][c])}" for c in WATCHED + OTHERS))
    bad = [o[0] for o in order if read(t3, o[0]) is None]
    if bad:
        print(f"\nNo result at 3 threads (see out/t3/<name>.log): {bad}")


if __name__ == "__main__":
    main()
