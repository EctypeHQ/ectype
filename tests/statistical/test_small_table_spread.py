"""The spread of a small table's normal column, over many tables (ADR-0031, "Small tables").

From ``2 m`` rows on, a numeric column of a small table is fitted on ``rank_only`` values:
at 25 rows under ``standard`` only 7 values are not brought in by rank. One table per size
cannot tell the estimator's bias from its noise, so the band of the single-table test
(generated over source standard deviation within 0.75 to 1.25) is replaced by its mean over
200 fabricated tables of different seeds, within 0.90 to 1.10 (restated as ruled: the
single-table band was the wrong test for an unbiased estimator). How uncertain the spread of
one table that small is, the record's percentile table says.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

import ectype

pytestmark = pytest.mark.slow

TABLES = 200


@pytest.mark.parametrize(("policy", "n"), [("standard", 25), ("standard", 39),
                                           ("standard", 45), ("standard", 80),
                                           ("strict", 45), ("strict", 80)])
def test_a_small_tables_normal_column_keeps_its_spread_on_average(policy, n):
    ratios = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in range(TABLES):
            r = np.random.default_rng([n, seed, 11])
            df = pl.DataFrame({"x": r.normal(100, 15, n)})
            fp = ectype.Profiler(policy, seed=0).fit(df)
            g = ectype.Generator(fp).generate(2000, seed=1)["x"].to_numpy()
            ratios.append(float(g.std()) / float(df["x"].std()))
    mean = float(np.mean(ratios))
    assert 0.90 <= mean <= 1.10, (policy, n, mean, np.quantile(ratios, [0.05, 0.95]))
