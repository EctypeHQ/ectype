"""Write the compatibility fingerprints of the engine's current format version.

    POLARS_MAX_THREADS=4 python tests/compat/make_fingerprints.py [--force]

Writes into ``tests/compat/fingerprints/<FORMAT_VERSION>/``:

* ``features-<joint>.dfp``: the feature table of ``tests/report/report_table.py`` (every
  feature the profile report describes), fitted with each joint model the report's adapter
  tests use;
* ``plain.dfp``: a small plain table (six columns, 500 made-up rows: numbers, a category, a
  date and some empty cells) fitted with the defaults.
* one file per addition of format 0.5.0 (coordinates, time of day, identifier formats and
  stand-ins, single-column forms, near-copies, replicate weights, entity groups, a row-limited
  fit, a confirmed panel, merged fingerprints): ``feature_tables.py``.

Run it once per format version, when ``FORMAT_VERSION`` changes or a release is cut, and commit
the files. **Files of a released format version are never regenerated or edited:** they are
the proof that a later engine still loads, reports and generates from them
(``test_compat_fingerprints.py``). If a later engine cannot read one, that is a breaking change
that needs a new major format version, not a reason to write the file again. The script
therefore refuses to overwrite an existing file (it lists them and exits with code 1) unless
it is run with ``--force``, which is only for a format version that has not been released.

This is a script, not a test module (no ``test_`` prefix): pytest does not collect it.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "report"))
sys.path.insert(0, str(HERE))

#: joint models of the adapter's fitted-table test (tests/report/test_report_adapter.py)
JOINTS = ("gaussian_copula", "independent", "chain_copula", "gaussian_mixture_copula",
          "vine_copula", "forest_copula")
#: rows of the feature table: enough for every feature to be found, small enough for small files
FEATURE_ROWS = 1500
PLAIN_ROWS = 500


def plain_table(n: int = PLAIN_ROWS, seed: int = 7) -> object:
    """Made-up orders of a small shop: six columns, every value invented."""
    import datetime as dt

    import numpy as np
    import polars as pl

    rng = np.random.default_rng(seed)
    start = dt.date(2023, 1, 1)
    amount = np.round(rng.gamma(2.0, 25.0, n), 2).astype(object)
    amount[rng.random(n) < 0.08] = None
    region = np.array(["north", "south", "east", "west"], dtype=object)[
        rng.choice(4, n, p=[0.4, 0.3, 0.2, 0.1])]
    region[rng.random(n) < 0.05] = None
    return pl.DataFrame({
        "order_day": [start + dt.timedelta(days=int(d)) for d in rng.integers(0, 365, n)],
        "region": pl.Series(region.tolist(), dtype=pl.String),
        "items": rng.poisson(3, n) + 1,
        "amount": pl.Series(amount.tolist(), dtype=pl.Float64),
        "rating": rng.choice([1, 2, 3, 4, 5], n, p=[0.05, 0.1, 0.2, 0.35, 0.3]),
        "returned": rng.random(n) < 0.07,
    })


def builders() -> dict[str, Callable[[], object]]:
    from report_table import fit_feature_table

    from ectype.profiler import Profiler

    out: dict[str, Callable[[], object]] = {
        f"features-{j}.dfp": (lambda j=j: fit_feature_table(j, n=FEATURE_ROWS))  # type: ignore[misc]
        for j in JOINTS
    }
    out["plain.dfp"] = lambda: Profiler(name="plain-orders").fit(plain_table())
    # what format 0.5.0 added, one file per addition (feature_tables.py)
    from feature_tables import BUILDERS

    out.update(BUILDERS)
    return out


def _save(fp: object, target: Path) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        fp.save(tmp)  # type: ignore[attr-defined]
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def main(argv: list[str] | None = None) -> int:
    from ectype._version import FORMAT_VERSION

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing files (only for an unreleased format version)")
    args = ap.parse_args(argv)

    folder = HERE / "fingerprints" / FORMAT_VERSION
    todo = builders()
    existing = sorted(name for name in todo if (folder / name).exists())
    if existing and not args.force:
        print(f"refusing to overwrite {len(existing)} existing file(s) in {folder}:",
              file=sys.stderr)
        for name in existing:
            print(f"  {name}", file=sys.stderr)
        print("files of a released format version are never regenerated; pass --force only "
              "for a version that has not been released", file=sys.stderr)
        return 1
    folder.mkdir(parents=True, exist_ok=True)
    for name, build in todo.items():
        target = folder / name
        _save(build(), target)
        print(f"wrote {target.relative_to(HERE)} ({target.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
