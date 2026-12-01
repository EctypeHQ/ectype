"""Small tables from 2m rows on: the fit says plainly that spread may be understated (ruled for
0.3.1; ADR-0031, "Small tables"). Between 2m and 6m rows only a few values lie between the
most extreme ones, which count by rank only: a skewed column's spread is then measured 0.77 to
0.86 of the source's on average, a count column's lower still."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

import ectype


def _fit(policy: str, n: int) -> list[str]:
    r = np.random.default_rng(n)
    df = pl.DataFrame({"x": r.lognormal(3, 0.6, n), "k": r.poisson(5, n)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = ectype.Profiler(policy, seed=0).fit(df)
    return list(fp.manifest.disclosure_diagnostics.warnings)


@pytest.mark.parametrize(("policy", "n", "fires"),
                         [("standard", 20, True), ("standard", 59, True),
                          ("standard", 60, False), ("strict", 40, True), ("strict", 119, True),
                          ("strict", 120, False), ("research", 30, False)])
def test_the_fit_says_spread_may_be_understated_below_6m_rows(policy, n, fires):
    said = [w for w in _fit(policy, n) if "spread" in w and "understated" in w]
    assert bool(said) == fires, said
    if fires:
        m = {"standard": 10, "strict": 20}[policy]
        assert f"fewer than {6 * m} rows" in said[0]
        assert 'Profiler(policy="research")' in said[0]
