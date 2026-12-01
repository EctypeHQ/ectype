"""Detectors part B (ADR-0031, 0.3.2): the cost of the coordinates' trim scale by rank only.

For fabricated coordinate tables (those of tests/unit/test_coordinates.py and of
tests/unit/test_below_minimum_coordinates.py), fit the cells twice: with the trim scale's
standard deviation by rank only (this tree) and with the raw standard deviation (the code
before 43962f6, ``_core`` without a policy). Writes one line per table and policy to
out/trim.txt: cells, rows trimmed before / after, cells whose trimmed count differs, and
whether the stored cell arrays differ. Usage: python benchmarks/tools/detectors_b_trim.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tests", "unit"))

import ectype  # noqa: E402
from ectype.fingerprint.disclosure import resolve_policy  # noqa: E402
from ectype.profiling import coordinates as C  # noqa: E402

OUT = os.path.join(os.getcwd(), "out")
os.makedirs(OUT, exist_ok=True)


def tables():
    import test_below_minimum_coordinates as b
    import test_coordinates as t

    for n, seed in ((3000, 0), (6000, 0), (1000, 1), (400, 2)):
        df = t.points(n, seed)
        yield f"points({n},{seed})", df.select(["latitude", "longitude"]).to_numpy()
        df = t.with_isolated(t.points(n, seed))
        yield f"with_isolated(points({n},{seed}))", df.select(["latitude",
                                                               "longitude"]).to_numpy()
    yield "below_minimum _table(0)", np.column_stack([b.LAT, b.LON])
    yield "below_minimum _axis_points", b._axis_points(0, False)


def per_cell(p: np.ndarray, pol, rank: bool) -> tuple[list[int], object]:
    original = C._core
    sizes: list[int] = []

    def core(x, cell_min, policy=None):
        keep = original(x, cell_min, pol if rank else None)
        sizes.append(int((~keep).sum()))
        return keep

    C._core = core
    try:
        cells, _ = C.fit_cells(p.astype(float), "geographic", pol, (6, 6))
    finally:
        C._core = original
    return sizes, cells


lines = [f"engine {ectype.__file__}"]
for name, p in tables():
    for policy in ("standard", "strict"):
        pol = resolve_policy(policy)
        before, cb = per_cell(p, pol, rank=False)
        after, ca = per_cell(p, pol, rank=True)
        same = all(np.array_equal(getattr(cb, a), getattr(ca, a))
                   for a in ("share", "mean", "sd", "corr", "atom_share", "atom"))
        changed = sum(1 for x, y in zip(before, after) if x != y)
        lines.append(f"{name} {policy}: cells {len(after)}, trimmed before {sum(before)} "
                     f"after {sum(after)}, cells changed {changed}, stored cells equal {same}")
        print(lines[-1], flush=True)
with open(os.path.join(OUT, "trim.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
