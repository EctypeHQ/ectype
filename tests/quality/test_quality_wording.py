"""Counts in words say only what the stored count says (ADR-0027, section 4)."""

from __future__ import annotations

from ectype.quality import from_record
from ectype.quality.record import Raw, build_record


def _record(count: int, m: int, rows: int = 3000) -> dict:
    raw = Raw("missing_cells", ["v"], count, rows)
    return build_record([raw], [], rows=rows, columns=1, fit_rows=rows, m=m, policy="p",
                        examined={}, applicable={}, unnameable=[])


def _text(count: int, m: int) -> str:
    return _record(count, m)["findings"][0]["text"]


def test_a_count_stored_as_the_total_reads_more_than_total_minus_m():
    # 2,995 empty of 3,000 under m = 20: stored as 3,000, which 2,981 to 3,000 all give
    assert _text(2995, 20) == "`v` is empty on more than 2,980 of 3,000 rows."
    assert _text(3000, 20) == "`v` is empty on more than 2,980 of 3,000 rows."
    assert _text(2995, 10) == "`v` is empty on more than 2,990 of 3,000 rows."


def test_research_says_all_and_exact_counts():
    assert _text(3000, 1) == "`v` is empty on all 3,000 rows."
    assert _text(2995, 1) == "`v` is empty on 2,995 of 3,000 rows (99.8%)."


def test_rounded_counts_and_their_shares_read_about():
    assert _text(500, 20) == "`v` is empty on about 500 of 3,000 rows (about 17%)."
    f = from_record(_record(500, 20)).findings[0]
    assert f.amount() == "about 500 (about 17%)"
    assert from_record(_record(2995, 20)).findings[0].amount() == "more than 2,980"


def test_newest_values_older_than_the_span_read_as_a_multiple_of_it():
    from ectype.quality.record import finding_text
    f = {"check": "recency", "columns": ["day"], "basis": "columns",
         "detail": {"lag_days": 975, "lag_share": 32.5}}
    assert "32.5 times the column's span" in finding_text(f)


def test_empty_text_is_named_without_double_parentheses():
    raw = Raw("disguised_missing", ["v"], 400, 3000, value="(empty text)", value_rows=400,
              detail={"kind": "token"})
    rec = build_record([raw], [], rows=3000, columns=1, fit_rows=3000, m=20, policy="p",
                       examined={}, applicable={}, unnameable=[])
    assert "word (empty text) on" in rec["findings"][0]["text"]
