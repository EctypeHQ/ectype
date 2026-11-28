"""List the columns with no values in the rows the engine is fitted on.

Reads each development table as the protocol does (``tables.load_table``, then
``tables.training_rows``) and writes ``empty_columns.tsv``: one line per column whose every
value is missing or blank. ``score.py`` lists these columns and leaves them out of precision
and recall (README, rule R-EMPTY); their labels stay. The file holds table ids and column
names only, never a cell value.

    python benchmarks/colmeaning/empty_columns.py [--tables PART ...] [--out FILE]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tables import data_root, load_registry, load_table, select, training_rows  # noqa: E402

OUT = HERE / "empty_columns.tsv"


def empty_columns(df: Any) -> list[str]:
    """Columns of ``df`` whose values are all missing, or all blank text."""
    import polars as pl

    out = []
    for name in df.columns:
        s = df[name].drop_nulls()
        if s.dtype == pl.String:
            s = s.filter(s.str.strip_chars() != "")
        if s.len() == 0:
            out.append(name)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", nargs="*")
    ap.add_argument("--root")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    root = data_root(a.root)
    lines = ["table\tcolumn\ttraining_rows"]
    for t in select(load_registry(), a.tables):
        df = training_rows(load_table(root / t.path, t.comment_prefix))
        cols = empty_columns(df)
        lines += [f"{t.id}\t{c}\t{df.height}" for c in cols]
        print(f"{t.id}: {len(cols)} empty of {df.width}", file=sys.stderr, flush=True)
    a.out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
