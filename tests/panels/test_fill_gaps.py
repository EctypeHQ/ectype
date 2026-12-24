"""The fill's gap rate counts entities (ADR-0030, section 5; the threshold review of the
fill): the share of missing periods inside lifetimes is stored only when at least ``m``
distinct entities have a missing period inside their lifetime, not merely ``m`` missing
periods (which one entity can hold). Under ``research`` (minimum 1) rows count, as before.
The 0.2 panel model's gap rate (format 2) is unchanged: ``test_panel_output_hashes.py``."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import resolve_policy
from ectype.temporal.fill import FillModel

WEEKS = 40


def gappy(holders: int, per_holder: int, n: int = 30, seed: int = 0) -> pl.DataFrame:
    """``n`` entities by ``WEEKS`` weeks; ``holders`` of them miss ``per_holder`` periods
    inside their lifetime (never the first or the last)."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n):
        level = rng.normal(100.0, 20.0)
        miss = set(range(5, 5 + per_holder)) if e < holders else set()
        for w in range(WEEKS):
            if w in miss:
                continue
            rows.append((f"E{e:02d}", dt.date(2022, 1, 3) + dt.timedelta(weeks=w),
                         float(round(level + rng.normal(0, 5)))))
    return pl.DataFrame(rows, schema=["entity", "week", "y"], orient="row")


def gap_rate(df: pl.DataFrame, level: str) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = FillModel().fit(df, "week", "entity", ["y"], resolve_policy(level), seed=0,
                            effort="fast")
    return m.gap_rate


def test_gaps_of_one_entity_are_not_stored() -> None:
    # 12 missing periods (more than m = 10) all held by one entity
    assert gap_rate(gappy(holders=1, per_holder=12), "standard") == 0.0


def test_gaps_of_fewer_than_m_entities_are_not_stored() -> None:
    assert gap_rate(gappy(holders=9, per_holder=3), "standard") == 0.0


def test_gaps_of_m_entities_are_stored() -> None:
    assert gap_rate(gappy(holders=10, per_holder=2), "standard") > 0.0


@pytest.mark.parametrize("holders, per_holder", [(1, 12), (9, 3)])
def test_research_counts_rows(holders: int, per_holder: int) -> None:
    assert gap_rate(gappy(holders=holders, per_holder=per_holder), "research") > 0.0
