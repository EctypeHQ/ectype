"""Check that a rerun under protocol version 2 reproduces every version-1 score of a recorded
baseline (ADR-0030, section 16, point 1)::

    python benchmarks/panels/compare_v1.py benchmarks/panels/results-panelbench-0.2.jsonl \\
        internal/measurements/0.4-panel-protocol-v2/results-panelbench-0.2-v2.jsonl

For every (table, method, seed) line of the rerun, every entry of the recorded line is
compared with the rerun's, as stored (six decimals, the runner's rounding), key by key
through nested entries. Left out: what version 2 adds (``v2``, ``v2_error``, the engine's
source hash, path and source), the code hashes and the label (they name the run, not a
score), wall times (``fit_s``, ``generate_s``, ``measure_s``: not reproducible) and
``fingerprint_bytes``: the 0.2 baseline ran on commit 69d6c43, whose engine also wrote a
data-quality record of about 4 kB into the file, and the manifest holds a creation time, so
the size is not reproducible to the byte. ``fingerprint_bytes`` is listed line by line
(recorded, rerun, difference). Prints one line per difference (path, recorded, rerun) and a
summary; exits 1 on any difference or on a recorded line missing from the rerun's tables.
"""

from __future__ import annotations

import json
import sys
from typing import Any

SKIP = {"v2", "v2_error", "engine_src_hash", "engine_path", "engine_source", "hashes",
        "label", "fit_s", "generate_s", "measure_s", "fingerprint_bytes"}
#: entries that name the run like the engine's source hash, path and source (not scores):
#: compared and counted apart, never a difference (ruling of 2026-11-28 on the fill's run)
RUN_NAMING = ("engine",)


def load(path: str) -> dict[tuple[str, str, int], dict[str, Any]]:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[(r["table"], r["method"], int(r["seed"]))] = r
    return out


def diff(a: Any, b: Any, path: str, out: list[tuple[str, Any, Any]]) -> int:
    """Compares ``a`` (recorded) with ``b`` (rerun); returns the number of leaves compared."""
    if isinstance(a, dict) and isinstance(b, dict):
        n = 0
        for k in sorted(set(a) | set(b)):
            if not path and (k in SKIP or k in RUN_NAMING):
                continue
            if k not in a or k not in b:
                out.append((f"{path}{k}", a.get(k, "<absent>"), b.get(k, "<absent>")))
                continue
            n += diff(a[k], b[k], f"{path}{k}.", out)
        return n
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return sum(diff(x, y, f"{path}{i}.", out) for i, (x, y) in enumerate(zip(a, b)))
    if a != b:
        out.append((path.rstrip("."), a, b))
    return 1


def main() -> int:
    rec, new = load(sys.argv[1]), load(sys.argv[2])
    tables = sorted({k[0] for k in new})
    missing = [k for k in rec if k[0] in tables and k not in new]
    out: list[tuple[str, Any, Any]] = []
    leaves = 0
    naming = naming_diff = 0
    for key in sorted(new):
        if key not in rec:
            out.append((f"{key}", "<no recorded line>", "present"))
            continue
        for k in RUN_NAMING:
            if k in rec[key] or k in new[key]:
                naming += 1
                if rec[key].get(k) != new[key].get(k):
                    naming_diff += 1
                    print(f"RUN-NAMING {key[0]} {key[1]} s{key[2]}: {k}: recorded "
                          f"{rec[key].get(k)!r} rerun {new[key].get(k)!r}")
        before = len(out)
        leaves += diff(rec[key], new[key], "", out)
        for i in range(before, len(out)):
            out[i] = (f"{key[0]} {key[1]} s{key[2]}: {out[i][0]}", out[i][1], out[i][2])
    for key in sorted(new):
        a, b = (rec.get(key) or {}).get("fingerprint_bytes"), new[key].get("fingerprint_bytes")
        if a is not None or b is not None:
            d = b - a if isinstance(a, int) and isinstance(b, int) else "n/a"
            print(f"BYTES {key[0]} {key[1]} s{key[2]}: recorded {a} rerun {b} difference {d}")
    for p, a, b in out:
        print(f"DIFF {p}: recorded {a!r} rerun {b!r}")
    for k in missing:
        print(f"MISSING {k}")
    v2 = sum("v2" in r for r in new.values())
    err = sum("v2_error" in r for r in new.values())
    print(f"tables {tables}; lines compared {len(new)}; values compared {leaves}; "
          f"differences {len(out)}; recorded lines missing {len(missing)}; "
          f"lines with v2 {v2}, with v2_error {err}; "
          f"run-naming entries compared {naming}, differing {naming_diff}")
    return 1 if out or missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
