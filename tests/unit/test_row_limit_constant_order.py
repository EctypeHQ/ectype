"""A column the rule makes a constant does not order the row sample (item 8a of the release review).

Under a minimum above 1 a column whose other values are held by fewer than ``m`` rows is a
constant (ADR-0031, ``90d3398``): its model is learned from every row. With a row limit the
fit reads a sample whose rows are ordered by a hash of all their cells (``budget.sample_rows``),
so before this repair the cells of the values the rule had made none still ordered the
sample, and every number computed from it by position moved with them: the differential
sweep's ``row_limit_few`` cases (boolean, a 0/1 float, counts with zeros; the noise column's
noise floors at 150 rows, the joint arrays at 1,000). A table and the same table with the
constant column's values exchanged among its filled rows (the same values over every row,
the same filled rows) now give the same file.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype


def _pair(n: int, kind: str, seed: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
    r = np.random.default_rng(seed)
    noise = np.round(r.normal(0, 1, n), 3)
    filled = np.sort(r.choice(n, 39, replace=False))
    if kind == "boolean":
        vals = np.array([True] * 17 + [False] * 22)
        dtype = pl.Boolean
    elif kind == "flag_float":
        vals = np.array([1.0] * 17 + [0.0] * 22)
        dtype = pl.Float64
    else:                                               # counts with zeros
        vals = np.array([0] * 22 + list(range(1, 18)))
        dtype = pl.Int64
    a = r.permutation(vals)
    b = r.permutation(vals)
    def frame(v):
        col = [None] * n
        for i, x in zip(filled, v):
            col[int(i)] = x.item() if hasattr(x, "item") else x
        return pl.DataFrame({"v": pl.Series(col, dtype=dtype), "noise": noise})
    return frame(a), frame(b)


@pytest.mark.parametrize("kind", ["boolean", "flag_float", "zero_counts"])
@pytest.mark.parametrize("n", [150, 1000])
def test_a_constant_by_the_rule_does_not_order_the_row_sample(kind, n):
    plant, control = _pair(n, kind)
    assert not plant.equals(control)
    fps = [ectype.Profiler("strict", seed=0, row_limit=min(100, n // 2)).fit(f)
           for f in (plant, control)]
    assert [c.role.value for c in fps[0].manifest.columns if c.name == "v"] == ["constant"]
    assert fps[0].content_hash() == fps[1].content_hash()
