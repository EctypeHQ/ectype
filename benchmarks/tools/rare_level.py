"""From how many rows is a rare level generated? One fit, three generations.

    python benchmarks/tools/rare_level.py <kind> <rows held> <table rows> <policy> <out.json>

A fabricated table of ``<table rows>`` rows: four ordinary columns (a normal number, a count,
a category of three labels, a date) and one target column, ``<kind>``:

- ``bool``: an ordinary boolean feature, true on ``<rows held>`` rows and false on the others;
- ``one``: a column of one whole number (8675309) on ``<rows held>`` rows, empty on the others.

The rows held are spread over the table (row ``(37 j + 5) mod n`` for ``j < held``). The
table is fitted once (``seed=0``) by whatever ``ectype`` is first on the path, and 20,000 rows
are generated with seeds 1, 2 and 3. Written: the share of the rare side in the table and in
each generated table (true cells, or filled cells holding the value), the role of the target
column, and the engine's version and file.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import date, timedelta

import numpy as np
import polars as pl

GENERATED = 20_000
SEEDS = (1, 2, 3)
VALUE = 8675309


def table(kind: str, held: int, n: int) -> pl.DataFrame:
    r = np.random.default_rng(3)
    cols = {
        "noise": r.normal(0, 1, n),
        "count": r.integers(0, 50, n),
        "grp": r.choice(["a", "b", "c"], n),
        "day": [date(2020, 1, 1) + timedelta(days=int(x)) for x in r.integers(0, 365, n)],
    }
    rows = {(37 * j + 5) % n for j in range(held)}
    assert len(rows) == held, "rows held collide"
    if kind == "bool":
        cols["target"] = pl.Series([i in rows for i in range(n)], dtype=pl.Boolean)
    elif kind == "one":
        cols["target"] = pl.Series([VALUE if i in rows else None for i in range(n)], dtype=pl.Int64)
    else:
        raise SystemExit(f"unknown kind {kind!r}")
    return pl.DataFrame(cols)


def rare_share(s: pl.Series, kind: str) -> tuple[float, int]:
    """The share of the rare side, and the number of generated cells that are neither side
    (an empty boolean cell; a filled cell of another value): expected 0."""
    if kind == "bool":
        return int(s.fill_null(False).sum()) / s.len(), s.null_count()
    filled = s.drop_nulls()
    return filled.len() / s.len(), int((filled != VALUE).sum())


def main() -> None:
    kind, held, n, policy, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    import ectype

    df = table(kind, held, n)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(policy, seed=0).fit(df)
    fit_s = time.time() - t0
    role = None
    try:
        col = next(c for c in fp.manifest.columns if c.name == "target")
        role = str(getattr(col.role, "value", col.role))
    except Exception as e:  # noqa: BLE001 (older engines: written down, not fatal)
        role = f"? {type(e).__name__}"
    shares, other = [], []
    for seed in SEEDS:
        g = ectype.Generator(fp).generate(GENERATED, seed=seed)
        if "target" not in g.columns:
            shares.append(None)
            other.append(None)
            continue
        share, odd = rare_share(g["target"], kind)
        shares.append(share)
        other.append(odd)
    rec = {"kind": kind, "held": held, "n": n, "policy": policy, "table_share": held / n,
           "generated": shares, "neither_side": other, "role": role, "fit_s": round(fit_s, 1),
           "engine": ectype.__version__, "file": ectype.__file__}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rec, f)
        f.write("\n")


if __name__ == "__main__":
    main()
