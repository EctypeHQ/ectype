"""Orderings between number columns (ADR-0027, section 1): a bound is a rule, an ordering of
two members of a family of similar measures (the branches of a wide table) is not."""

from __future__ import annotations

import numpy as np
import polars as pl

import ectype


def _orderings(df: pl.DataFrame) -> dict[frozenset[str], int]:
    q = ectype.Profiler(policy="research", seed=0).fit(df).quality
    found = [*q.findings, *q.exact_findings]
    return {frozenset(f.columns): int(f.count or 0) for f in found
            if f.check == "ordering_breaks"}


def _bank(seed: int = 3, n: int = 4000) -> pl.DataFrame:
    """A bank-like table: assets, deposits and loans of one size (a group of three); income
    and expense lines of another size (a family of five, ordered by their sizes); deposits
    above assets on 40 rows by a few percent; one income line above its neighbour on 30 rows."""
    rng = np.random.default_rng(seed)
    asset = np.round(rng.lognormal(12, 1.0, n))
    dep = np.round(asset * rng.uniform(0.75, 0.92, n))
    loans = np.round(asset * rng.uniform(0.4, 0.8, n))
    dep[:40] = np.round(asset[:40] * 1.03)
    lines = {f"line{k}": np.round(asset * 10 ** -(1.8 + 0.25 * k) * rng.lognormal(0, 0.2, n))
             for k in range(5)}
    lines["line3"][40:70] = lines["line2"][40:70] * 1.5
    return pl.DataFrame({"ASSET": asset, "DEP": dep, "LOANS": loans, **lines})


def test_bounds_are_kept_and_siblings_are_not():
    found = _orderings(_bank())
    assert found.get(frozenset({"DEP", "ASSET"})) == 40
    # the income lines are a family of similar measures: none of their orderings is a rule,
    # also where one is above its neighbour on 30 rows
    lines = {f"line{k}" for k in range(5)}
    assert not [k for k in found if k <= lines], found
