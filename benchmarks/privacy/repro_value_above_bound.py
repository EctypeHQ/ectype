"""Reproduction: rows above a discrete column's maximum leave a trace below the minimum.

Found on 2026-11-28 by the planted-record audit (protocol 0.4-R5, plant kind "value") while
its guide example was written, before the protocol's measurement was run. Fabricated data:
800 rows of ``age``, a whole number from 18 to 89, each age held by about 11 rows. ``k`` rows
get the age 90, one above the maximum, so 90 is held by ``k`` rows. The policy promises that
nothing held by fewer than ``min_category_support`` rows (10 under ``standard``) is stored.

Two stored objects carry it:

1. **The marginal's bound and tail** (``model.marginals.age``, kind ``empirical``;
   ``models/marginals.py``, ``EmpiricalMarginal`` fit). The fit stores the column's clipped
   maximum (``columns[].max_value``, which keeps ``m`` rows beyond it) as a hard
   ``upper_bound`` only when no value lies above it; otherwise the bound is left out and an
   exponential tail with ``upper_scale`` from the last grid segment is stored. Without the
   plant: ``upper_bound = 89``, ``upper_scale = 0``, nothing above 89 is generated. With one
   row at 90: ``upper_bound`` absent, ``upper_scale > 0``, and generated rows hold ages
   above 89. One row tells its presence, in the file and in the output.
2. **The tail target** (``targets/sealed.json`` or ``targets/calibration.json``, metric
   ``univariate.tail``; ``validation/metrics/univariate.py``, ``Tail.measure``): ``q_hi`` is
   ``np.quantile(x, 0.99)`` with no support rule, so on a table of fewer than ``100 m`` rows
   fewer than ``m`` rows lie beyond it. Here, from 9 rows at 90, ``q_hi = 90``: the value
   itself is stored.

Run from the repository root::

    python benchmarks/privacy/repro_value_above_bound.py

The numbers are a measurement on this fabricated table, not a general rate.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

import ectype


def table(k: int) -> pl.DataFrame:
    age = np.random.default_rng(0).integers(18, 90, 800)
    age[:k] = 90
    return pl.DataFrame({"age": age})


def tail_q_hi(fp: ectype.Fingerprint) -> float | None:
    for blob in (fp._sealed_bytes, json.dumps(fp.calibration.model_dump(mode="json"))):
        for t in json.loads(blob)["targets"]:
            if t["metric"] == "univariate.tail" and t["columns"] == ["age"]:
                return float(t["value"]["q_hi"])
    return None


def main() -> None:
    print(f"{'k':>3}  {'stored max_value':>16}  {'upper_bound':>11}  {'upper_scale':>11}  "
          f"{'tail q_hi':>9}  {'generated ages > 89 (of 20,000)':>32}")
    for k in (0, 1, 2, 5, 9, 10):
        fp = ectype.Profiler(seed=0).fit(table(k))
        params = fp.manifest.model.marginals["age"].params
        col = next(c for c in fp.manifest.columns if c.name == "age")
        g = ectype.Generator(fp).generate(20_000, seed=0)
        ub = params.get("upper_bound")
        print(f"{k:>3}  {col.max_value:>16}  {'absent' if ub is None else ub:>11}  "
              f"{params.get('upper_scale', 0.0):>11}  {tail_q_hi(fp)!s:>9}  "
              f"{int((g['age'] > 89).sum()):>32,}")


if __name__ == "__main__":
    main()
