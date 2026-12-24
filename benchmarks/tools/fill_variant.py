"""The variant of the fill, read from a tuning run as ``PROTOCOL-v2-ADDENDUM-FILL.md`` section 3
says (ADR-0030 section 10.2), with the protocol's own section-7 code
(``benchmarks/panels/bench_report_v2.ResultsV2``, unchanged): ``fill_nolag`` against ``fill``,
paired over the seeds, on the excess of ``window``. **The variant without the lag is chosen only
if its ``window`` excess is not worse than the variant with the lag on either table. Otherwise
the variant with the lag is chosen.**

    python benchmarks/tools/fill_variant.py <tuning lines.jsonl> [...]

Prints the window excess per table, method and seed, the verdict per table, and on its last
line the chosen method's name (``fill`` or ``fill_nolag``). Exits 2 (and prints no name) when
the lines are not a whole tuning run: both tuning tables, seeds 0, 1 and 2, the reference and
both fill methods on every seed, one engine and one set of code hashes, and no fill line
failed (a failed fill is a tuning run whose implementation does not work yet: section 7 would
call two failures unchanged and choose the variant without the lag by default).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "panels"))

from bench_report_v2 import ResultsV2  # noqa: E402

TABLES = ("ebrp-library", "ny-nursing")
SEEDS = (0, 1, 2)


def main(paths: list[str]) -> int:
    rows = []
    for p in paths:
        rows += [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()
                 if x.strip()]
    rows = [r for r in rows if r.get("table") in TABLES]
    engines = {(r.get("engine_src_hash"), r.get("engine_source")) for r in rows}
    hashes = {json.dumps(r.get("hashes"), sort_keys=True) for r in rows}
    have = {(r["table"], r["method"], int(r["seed"])) for r in rows}
    failed = sorted((r["table"], r["method"], int(r["seed"])) for r in rows
                    if r["method"] in ("fill", "fill_nolag") and r.get("status") != "ok")
    need = {(t, m, s) for t in TABLES for m in ("reference", "fill", "fill_nolag") for s in SEEDS}
    print(f"lines {len(rows)}; engines {sorted(engines)}; code-hash sets {len(hashes)}")
    if need - have or failed or len(engines) != 1 or len(hashes) != 1:
        print(f"not a whole tuning run: missing {sorted(need - have)}, failed {failed}")
        return 2
    R = ResultsV2(rows)
    verdicts = {}
    for t in TABLES:
        for m in ("fill", "fill_nolag"):
            ex = [R.excess(t, m, s, "window") for s in SEEDS]
            print(f"{t} {m} window excess " + " / ".join(f"{v:.3f}" for v in ex)
                  + f", mean {sum(ex) / len(ex):.3f}")
        verdicts[t] = R.compare(t, "fill", "fill_nolag", "window")
        print(f"{t}: fill_nolag against fill: {verdicts[t]}")
    print("fill_nolag" if all(v != "worse" for v in verdicts.values()) else "fill")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
