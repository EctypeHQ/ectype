"""The analysis finds what was planted, and nothing on clean tables (ADR-0027, section 8).

Planted counts are recovered within ``TOLERANCE`` (measured under the research policy, which
stores every count exactly). The clean tables here are two seeds of each shape; the false-
finding rate over 20 seeds is measured by ``benchmarks/quality/quality_checks.py``.
"""

from __future__ import annotations

import pytest
from quality_tables import CLEAN, PLANTED, defects, store_week

import ectype

#: a recovered count may differ from the planted one by this share (or by 2, if larger)
TOLERANCE = 0.10


def _found(q, check: str, column: str | None, kind: str | None = None) -> int:
    total = 0
    for f in q.findings:
        if f.check != check:
            continue
        if column is not None and column not in f.columns:
            continue
        if kind is not None and f.detail.get("kind") != kind:
            continue
        total += f.count or 0
    return total


@pytest.fixture(scope="module")
def planted():
    df, expected = defects(0)
    fp = ectype.Profiler(policy="research", seed=0).fit(df)
    return fp.quality, expected


@pytest.mark.parametrize("key", [*PLANTED, "key_duplicates"])
def test_planted_defect_is_recovered(planted, key):
    q, expected = planted
    check, _, kind = key.partition(":")
    col = PLANTED.get(key, ("order_id", 0))[0]
    column = col[0] if isinstance(col, tuple) else col
    got = _found(q, check, column, kind or None)
    want = expected[key]
    assert abs(got - want) <= max(2, TOLERANCE * want), (key, got, want)


def test_planted_table_names_only_vocabulary_values(planted):
    q, _ = planted
    named = {f.value for f in q.findings if f.value is not None}
    assert named <= {"N/A", "-999999", "1900-01-01"}


def test_store_week_case():
    df, truth = store_week(0)
    q = ectype.Profiler(policy="research").fit(df).quality
    assert _found(q, "short_histories", "store") == truth["short_histories"] == 3
    assert _found(q, "partial_periods", "traffic") == truth["partial_periods"] == 18
    got = _found(q, "outage_runs", "traffic")
    assert abs(got - truth["outage_runs"]) <= max(2, TOLERANCE * truth["outage_runs"])
    assert _found(q, "grid_duplicates", None) == 0
    assert _found(q, "panel_gaps", None) == 0


@pytest.mark.parametrize("shape", sorted(CLEAN))
@pytest.mark.parametrize("seed", [0, 1])
def test_clean_table_has_no_scored_finding(shape, seed):
    q = ectype.Profiler(seed=seed).fit(CLEAN[shape](seed)).quality
    scored = [(f.check, f.columns) for f in q.findings if f.scored]
    assert scored == []
    assert all(p.score in (100, None) for p in q.pillars)
