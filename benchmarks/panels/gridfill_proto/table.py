"""The lag-ablation table of ADR-0030 (question 3) as Markdown, from ``run_proto.py`` result
lines: per fixture and column, the source's value and the mean over generation seeds of each
method, for fit seed 1 (the committed file also holds the fit-seed check, fit seeds 2 and 3;
``FIT_SEED=2`` in the environment shows those).

    python benchmarks/panels/gridfill_proto/table.py benchmarks/panels/gridfill_proto/results-proto.jsonl
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_proto import _f, load  # noqa: E402

METHODS = ("02", "F0", "F1", "F2", "F3", "F2s", "F2sl", "F2r", "F2rb")
SHAPE = (("rows", "rows"), ("dup_pairs", "duplicate pairs"), ("tot_step", "total: step"),
         ("tot_lag1", "total: lag-1"), ("ratio_out", "ratio outside range"))
COLUMN = (("neg", "share negative"), ("spread", "spread"), ("cv", "within CV"),
          ("step", "step"), ("lag1", "lag-1"), ("maxmed", "max / entity median"),
          ("level_ks", "level KS"), ("persist", "persistence"))
MAIN = {"retail": ["traffic"], "retail_tx": ["traffic", "transactions"], "temperature": ["temp"],
        "tickets": ["tickets"], "branch": ["revenue", "profit"], "promo": ["traffic"],
        "two_kind": ["sales", "staff"]}


def main(paths: list[str]) -> int:
    fit_seed = int(os.environ.get("FIT_SEED", "1"))
    rows = [r for p in paths for r in load(p)
            if "failed" not in r and int(r.get("fit_seed", 1)) == fit_seed]
    methods = [m for m in METHODS if any(r["method"] == m for r in rows)]
    print("| fixture / column | measure | source | " + " | ".join(methods) + " |")
    print("| --- | --- | --- | " + " | ".join("---" for _ in methods) + " |")
    for fx, cols in MAIN.items():
        for col, spec in [("__shape__", SHAPE), *[(c, COLUMN) for c in cols]]:
            sel = [r for r in rows if r["fixture"] == fx and r["column"] == col]
            if not sel:
                continue
            src = sel[0]["source"]
            label = f"{fx}" if col == "__shape__" else f"{fx} `{col}`"
            for key, name in spec:
                sv = src.get(key)
                if key == "ratio_out" and fx != "retail_tx":
                    continue
                if key == "neg" and not (isinstance(sv, (int, float)) and sv > 0) and fx not in (
                        "retail", "branch"):
                    continue
                cells = []
                for m in methods:
                    v = [float(r["generated"][key]) for r in sel if r["method"] == m
                         and isinstance(r["generated"].get(key), (int, float))
                         and np.isfinite(r["generated"][key])]
                    cells.append(_f(float(np.mean(v))) if v else "-")
                svs = _f(float(sv)) if isinstance(sv, (int, float)) else "-"
                print(f"| {label} | {name} | {svs} | " + " | ".join(cells) + " |")
                label = ""
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
