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


def _notes(fp: ectype.Fingerprint, col: str) -> str:
    return " ".join(next(c for c in fp.manifest.columns if c.name == col).notes)


def test_whole_number_column_says_values_were_merged(fp):
    text = _notes(fp, "days")
    assert ("6 distinct value(s) held by fewer than 10 rows each (18 rows in all) are merged "
            "into the nearest kept value and are not generated") in text
    assert 'Profiler(policy="research")' in text
    assert "1, 2" not in text                             # the values are not named


def test_categorical_says_labels_were_pooled(fp):
    text = _notes(fp, "plan")
    assert ("3 categories held by fewer than 10 rows each (fewer than 10 rows in all) are "
            "pooled into one '__other__' category") in text
    assert "gold" not in text and "silver" not in text


def test_the_report_shows_the_note(fp):
    html = ectype.report(fp).to_html_string()
    assert "are merged into the nearest kept value" in html
    assert "pooled into one &#x27;__other__&#x27; category" in html or \
        "pooled into one '__other__' category" in html


def test_research_policy_merges_nothing():
    fp = ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                         policy="research").fit(_table())
    assert "merged" not in _notes(fp, "days") and "pooled" not in _notes(fp, "plan")
