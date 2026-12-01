"""A column whose rare values the minimum-support rule merged says so (ADR-0026, item 9b)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype


def _table(seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = 3000
    days = np.full(n, 7, dtype=np.int64)
    days[:18] = np.repeat(np.arange(1, 7), 3)          # six rare values, 3 rows each
    plan = rng.choice(["basic", "plus", "pro"], n, p=[0.5, 0.3, 0.2]).astype(object)
    plan[:4] = ["gold", "gold", "silver", "iron"]         # three rare labels, 4 rows
    return pl.DataFrame({"days": days, "plan": plan.astype(str),
                         "amount": rng.gamma(2.0, 30.0, n)})


@pytest.fixture(scope="module")
def fp() -> ectype.Fingerprint:
    return ectype.Profiler(seed=1, effort="fast", suggest_temporal=False).fit(_table())


@pytest.fixture(scope="module")
def pooled() -> ectype.Fingerprint:
    """The table with three rare labels of 4 rows each: 12 rows, a pool from the minimum on."""
    df = _table()
    plan = df["plan"].to_list()
    plan[:12] = ["gold"] * 4 + ["silver"] * 4 + ["iron"] * 4
    return ectype.Profiler(seed=1, effort="fast", suggest_temporal=False).fit(
        df.with_columns(pl.Series("plan", plan)))


def _notes(fp: ectype.Fingerprint, col: str) -> str:
    return " ".join(next(c for c in fp.manifest.columns if c.name == col).notes)


def test_whole_number_column_says_values_were_merged(fp):
    text = _notes(fp, "days")
    # every merged value is held by fewer than the minimum: no number of values and no count
    # of rows (the release review's decision (a), 2026-11-30, 16th; was "fewer than 10 distinct values
    # held by fewer than 10 rows each (20 rows in all) are merged ...")
    assert ("values held by fewer than 10 rows each are "
            "merged into the nearest kept value and are not generated") in text
    assert "distinct" not in text and "rows in all" not in text
    assert 'Profiler(policy="research")' in text
    assert "1, 2" not in text                             # the values are not named


def test_categorical_says_labels_were_pooled(fp, pooled):
    # 4 rows of rare labels are fewer than the minimum: no pool and no note (ADR-0031)
    assert "pooled" not in _notes(fp, "plan")
    # 12 rows: a pool, its counts as stored counts (3 labels: fewer than 10; 12 rows: 10)
    text = _notes(pooled, "plan")
    assert ("fewer than 10 categories held by fewer than 10 rows each (10 rows in all) are "
            "pooled into one '__other__' category") in text
    assert "gold" not in text and "silver" not in text


def test_the_report_shows_the_note(fp, pooled):
    assert "are merged into the nearest kept value" in ectype.report(fp).to_html_string()
    html = ectype.report(pooled).to_html_string()
    assert "pooled into one &#x27;__other__&#x27; category" in html or \
        "pooled into one '__other__' category" in html


def test_research_policy_merges_nothing():
    fp = ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                         policy="research").fit(_table())
    assert "merged" not in _notes(fp, "days") and "pooled" not in _notes(fp, "plan")
