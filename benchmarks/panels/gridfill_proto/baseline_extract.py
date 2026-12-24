"""The 0.2 baseline that ADR-0030 must beat, copied from ``benchmarks/panels/BASELINE-0.2.md``
(the report, not its result lines): the measures the record names, per table and method (the
real-holdout reference, the table model, the panel model; the suggestion is the panel model on
all seven tables), and the median over the seven tables of the per-table values (``n/a``
left out; the count is given when fewer than seven).

    python benchmarks/panels/gridfill_proto/baseline_extract.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "benchmarks" / "panels" / "BASELINE-0.2.md"
METHODS = ("*real holdout*", "table", "panel")
GROUPS = (
    ("Row realism and sequences (AUC)", ("row_hgb", "row_lgbm_all", "window", "entity")),
    ("Grid, rules and broken values (share of rows; rules: excess over training)",
     ("dup_share", "impossible_share", "rules", "negative", "nonwhole", "outside")),
    ("Dynamics, spread, seasonality (distance to training)",
     ("acf_lags", "change_ks", "icc", "level_ks", "season_rms")),
    ("Outages and lifetimes (distance to training)",
     ("outage_entities", "outage_rows", "lifetime_ks", "gap_share")),
    ("Membership (AUC), cost (seconds), attribute coverage",
     ("entity_mia", "row_mia", "fit_s", "generate_s", "attribute_coverage")),
)


SHARES = ("dup_share", "impossible_share", "rules", "negative", "nonwhole", "outside")


def _fmt(col: str, v: float) -> str:
    """Four decimals for a share (as the report prints them), three for an AUC or a
    distance, one for seconds above ten."""
    if col in SHARES:
        return f"{v:.4f}"
    return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"


def tables(text: str) -> dict[tuple[str, str], dict[str, str]]:
    """Every markdown table of the report with columns Table and Method: (table, method) ->
    {measure: cell}."""
    out: dict[tuple[str, str], dict[str, str]] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("| Table | Method |"):
            head = [h.strip() for h in lines[i].strip("|").split("|")]
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip("|").split("|")]
                key = (cells[0], cells[1])
                out.setdefault(key, {}).update(dict(zip(head[2:], cells[2:])))
                i += 1
        i += 1
    return out


def main() -> int:
    text = REPORT.read_text(encoding="utf-8")
    sha = re.search(r"SHA-256\s*`?([0-9a-f]{64})", text)
    t = tables(text)
    names = sorted({k[0] for k in t})
    print(f"Copied from `benchmarks/panels/BASELINE-0.2.md` (protocol sha256 "
          f"{sha.group(1)[:12] if sha else '?'}...); means over seeds 0 to 2; membership has no "
          f"real-holdout row (its reference is the permutation band of the report).\n")
    for title, cols in GROUPS:
        print(f"**{title}**\n")
        print("| Table | Method | " + " | ".join(cols) + " |")
        print("| --- | --- | " + " | ".join("---" for _ in cols) + " |")
        for name in names:
            for m in METHODS:
                row = t.get((name, m))
                if row is None:
                    continue
                if all(row.get(c) is None for c in cols):
                    continue
                print(f"| {name} | {m} | " + " | ".join(row.get(c, "-") for c in cols) + " |")
        for m in METHODS:
            cells = []
            any_value = False
            for c in cols:
                vals = []
                for name in names:
                    v = t.get((name, m), {}).get(c)
                    try:
                        vals.append(float(v))  # type: ignore[arg-type]
                    except (TypeError, ValueError):
                        continue
                if vals:
                    any_value = True
                    med = float(np.median(vals))
                    cells.append(_fmt(c, med) + ("" if len(vals) == len(names)
                                                 else f" ({len(vals)})"))
                else:
                    cells.append("-")
            if any_value:
                print(f"| **median** | {m} | " + " | ".join(cells) + " |")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
