"""No small count comes back from the quality record (ADR-0027, section 4).

Every count of the data in the record goes through ``stored_count``: 0 below m (and then the
finding is not stored at all), the total when its complement is below m, else the nearest
multiple of m; exact under ``research``. These tests walk the whole record of many fabricated
tables with planted groups of 1 to m - 1 rows and check that every number is 0, the row count,
a multiple of m, or a field on the allow-list below; that the planted findings are absent from
the record and from the text of ``inspect``, ``quality`` and ``report``; and they turn each
attack of the second review into a test.
"""

from __future__ import annotations

import contextlib
import io
from typing import Any

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from quality_tables import store_week

import ectype
from ectype.cli import main
from ectype.quality.record import stored_count
from ectype.reporting import report

POLICIES = {"strict": 20, "standard": 10}

#: numbers that are not counts of the data, with the reason each may be any value
ALLOWED: dict[str, str] = {
    "version": "the record's layout version",
    "min_count": "the policy's m",
    "columns": "the table's column count (a schema size)",
    "min_rows": "the policy's m: a period with fewer rows is a gap",
    "weight": "a check's fixed weight",
    "points": "computed from stored counts and weights",
    "share": "a stored count divided by its stored denominator",
    "score": "computed from stored counts (section 2)",
    "R": "computed from stored counts",
    "C": "computed from stored counts",
    "E": "computed from stored counts",
    "K": "the number of columns a pillar examined: decided after the reduction to stored "
         "counts (a column with fewer than m values is an empty column)",
    "findings": "a number of findings of a pillar",
    "stated": "a number of stated findings of a pillar",
    "findings_not_listed": "a number of findings",
    "date_columns": "a column count, after the reduction to stored counts",
    "number_columns": "a column count, after the reduction to stored counts",
    "relations_checked": "distinct relations, each evaluable on at least m rows, after the "
                         "reduction",
    "expected": "1 / the multiple: a constant of the heaping check",
    "lag_days": "days from the upper clip bound (at least m rows beyond it) to the profile date",
    "lag_share": "the same as a share of the span between the two clip bounds",
    "dominant": "a value of a state column held by at least 95% of rows",
}


def _walk(obj: Any, path: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v, path)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield path, obj


def _check_numbers(rec: dict, m: int) -> None:
    rows = rec["rows"]
    fit = rec["rows_checked"]["fit"]
    for f in rec["findings"]:
        if f["basis"] == "columns":
            assert f["count"] == f["of"] == 1, f          # one column
    for path, v in _walk({k: v for k, v in rec.items() if k != "findings"}):
        if path in ALLOWED or path in ("rows", "all", "fit"):
            continue
        assert v == 0 or v in (rows, fit) or v % m == 0, (path, v)
    for f in rec["findings"]:
        if f["basis"] == "columns":
            continue
        if f["basis"] == "periods":
            # numbers of periods, each a period with at least m rows or a gap (fewer than m
            # rows): exact by the rule of section 4; nothing else of the finding is a count
            assert {k for k, x in (f.get("detail") or {}).items()
                    if isinstance(x, int) and not isinstance(x, bool)} <= {
                        "gaps", "longest_gap", "min_rows", "shifts", "periods"}, f
            continue
        for path, v in _walk(f):
            if path in ALLOWED:
                continue
            assert v == 0 or v in (rows, fit) or v % m == 0, (path, v, f["check"])


def _record(df: pl.DataFrame, policy: str) -> tuple[Any, dict]:
    fp = ectype.Profiler(policy=policy, seed=0).fit(df)
    return fp, fp.quality.to_dict()


# -- the rule itself ---------------------------------------------------------------------------


def test_stored_count_rule():
    assert stored_count(3, 10_000, 10) == 0
    assert stored_count(9_997, 10_000, 10) == 10_000
    assert stored_count(9_197, 10_000, 10) == 9_200
    assert stored_count(15, 10_000, 10) == 20                 # halves up
    assert stored_count(14, 10_000, 10) == 10
    assert stored_count(9_985, 10_000, 10) == 9_990            # at most total - m
    assert stored_count(12, 2_000, 10) == 10
    assert stored_count(12, 2_000, 1) == 12                    # research: exact


# -- the attacks of the second review ----------------------------------------------------------


@pytest.mark.parametrize("policy", sorted(POLICIES))
def test_three_counts_on_one_column(policy):
    """500 empty, 300 N/A, 9,197 'x' and 3 others on 10,000 rows: no combination gives 3."""
    m, n = POLICIES[policy], 10_000
    rng = np.random.default_rng(1)
    v = np.array(["x"] * n, dtype=object)
    v[:500] = None
    v[500:800] = "N/A"
    v[800:803] = ["p", "q", "r"]
    df = pl.DataFrame({"g": rng.choice(["a", "b", "c"], n), "y": rng.normal(size=n),
                       "v": pl.Series(v.tolist(), dtype=pl.String)})
    _, rec = _record(df, policy)
    _check_numbers(rec, m)
    counts = [f["count"] for f in rec["findings"] if f["columns"] == ["v"]
              and f["basis"] == "cells"]
    assert all(c % m == 0 for c in counts)
    for a in counts:
        for b in counts:
            for c in counts:
                assert n - a - b - c != 3


@pytest.mark.parametrize("policy", sorted(POLICIES))
def test_sparse_rows_against_empty_cells(policy):
    """a empty on 400 rows, b on 397 of them: missing(a) - sparse rows is not 3."""
    m, n = POLICIES[policy], 5_000
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=n), rng.normal(size=n)
    a[:400] = np.nan
    b[:397] = np.nan
    df = pl.DataFrame({"a": a, "b": b}).with_columns(pl.all().fill_nan(None))
    _, rec = _record(df, policy)
    _check_numbers(rec, m)
    c = {(f["check"], tuple(f["columns"])): f["count"] for f in rec["findings"]}
    ma, sp = c.get(("missing_cells", ("a",))), c.get(("sparse_rows", ()))
    assert ma is None or sp is None or ma - sp != 3


@pytest.mark.parametrize("policy", sorted(POLICIES))
def test_heaping_leaves_no_off_multiple_count(policy):
    """Every value a multiple of 1,000 but 3: count and expected share give no exact 3."""
    m, n = POLICIES[policy], 2_000
    rng = np.random.default_rng(3)
    x = rng.integers(1, 60, n).astype(float) * 1000
    x[:3] = [1234.0, 5678.0, 9012.0]
    df = pl.DataFrame({"g": rng.choice(["a", "b"], n), "price": x})
    _, rec = _record(df, policy)
    _check_numbers(rec, m)
    for f in rec["findings"]:
        if f["check"] == "round_heaping":
            assert "observed" not in (f.get("detail") or {})
            on = f["count"] + f["detail"]["expected"] * n
            assert round(n - on) != 3


@pytest.mark.parametrize("policy", sorted(POLICIES))
def test_a_thin_day_is_not_read_back(policy):
    """One day of 182 keeps exactly 1 row: it reads as a gap like an empty day, and no two
    period counts give the 1 back."""
    m = POLICIES[policy]
    rng = np.random.default_rng(4)
    days = pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 6, 30), eager=True)
    rows = []
    for i, d in enumerate(days):
        rows += [d] * (1 if i == 90 else int(rng.integers(13, 18)))
    df = pl.DataFrame({"day": rows, "x": rng.normal(size=len(rows))})
    _, rec = _record(df, policy)
    _check_numbers(rec, m)
    for f in rec["findings"]:
        if f["check"] == "coverage_gaps":
            d = f.get("detail") or {}
            assert "empty" not in d and d.get("min_rows") == m
            assert d.get("gaps", 0) >= 1          # the day with 1 row is one of the gaps


@pytest.mark.parametrize("policy", sorted(POLICIES))
def test_zero_and_one_read_the_same(policy):
    """A table with one N/A and the same table without: the records are equal."""
    n = 3_000
    rng = np.random.default_rng(5)
    clean = pl.DataFrame({"g": rng.choice(list("abcd"), n), "x": rng.normal(size=n)})
    one = clean.with_columns(pl.when(pl.int_range(n) == 7).then(pl.lit("N/A"))
                             .otherwise(pl.col("g")).alias("g"))
    _, a = _record(clean, policy)
    _, b = _record(one, policy)
    assert a["findings"] == b["findings"]
    assert [p["score"] for p in a["pillars"]] == [p["score"] for p in b["pillars"]]


@pytest.mark.parametrize("policy", sorted(POLICIES))
def test_store_week_numbers_are_rounded(policy):
    df, _ = store_week(0)
    _, rec = _record(df, policy)
    _check_numbers(rec, POLICIES[policy])
    texts = " ".join(f["text"] for f in rec["findings"])
    assert "15,366" not in texts and "15,367" not in texts


# -- the property test over many tables --------------------------------------------------------


def _planted(sizes: list[int], seed: int, n: int) -> pl.DataFrame:
    """A table with planted groups of the given small sizes: repeated keys, case variants,
    missing-value words, a sentinel, negatives, empty cells, text in a number column, stray
    decimals and duplicate rows."""
    rng = np.random.default_rng(seed)
    k = (sizes + [1] * 9)[:9]
    ids = np.arange(n).astype(object)
    ids[: k[0]] = ids[n - k[0]:]
    label = rng.choice(["north", "south", "east"], n).astype(object)
    label[: k[1]] = "NORTH"
    token = rng.choice(["red", "blue", "green", "grey"], n).astype(object)
    token[: k[2]] = "N/A"
    amount = np.round(rng.lognormal(4, 0.5, n), 2)
    amount[: k[3]] = -999999.0
    price = np.round(rng.lognormal(2, 0.5, n), 2)
    price[n - k[4]:] *= -1
    score = rng.normal(50, 5, n)
    score[: k[5]] = np.nan
    qty = rng.integers(1, 500, n).astype(str).astype(object)
    qty[n - k[6]:] = "lots"
    visits = rng.poisson(12, n).astype(float)
    visits[n // 3: n // 3 + k[7]] += 0.5
    df = pl.DataFrame({"ref": [f"R{i}" for i in ids], "label": label.astype(str),
                       "token": token.astype(str), "amount": amount, "price": price,
                       "score": pl.Series(score).fill_nan(None), "qty": qty.astype(str),
                       "visits": visits})
    return pl.concat([df, df[n // 2: n // 2 + k[8]]])


PLANTED_CHECKS = {("disguised_missing", "token"), ("disguised_missing", "amount"),
                  ("sign_exceptions", "price"), ("label_variants", "label"),
                  ("missing_cells", "score"), ("numbers_as_text", "qty"),
                  ("stray_decimals", "visits"), ("key_duplicates", "ref")}


def _absent(rec: dict, sizes: list[int], m: int) -> None:
    k = (sizes + [1] * 9)[:9]
    for f in rec["findings"]:
        for col in f["columns"]:
            if (f["check"], col) == ("key_duplicates", "ref") and k[0] + k[8] >= m:
                continue          # the repeated keys and the duplicate rows together reach m
            assert (f["check"], col) not in PLANTED_CHECKS, f
        assert f["check"] != "duplicate_rows", f


def _run(argv: list[str]) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main(argv)
    return buf.getvalue()


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.integers(1, 9), min_size=9, max_size=9), st.integers(0, 10_000),
       st.integers(400, 3_000))
def test_every_number_is_rounded_and_planted_groups_absent_standard(sizes, seed, n):
    _, rec = _record(_planted(sizes, seed, n), "standard")
    _check_numbers(rec, 10)
    _absent(rec, sizes, 10)


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.integers(1, 19), min_size=9, max_size=9), st.integers(0, 10_000),
       st.integers(400, 3_000))
def test_every_number_is_rounded_and_planted_groups_absent_strict(sizes, seed, n):
    _, rec = _record(_planted(sizes, seed, n), "strict")
    _check_numbers(rec, 20)
    _absent(rec, sizes, 20)


@pytest.mark.parametrize("policy", sorted(POLICIES))
def test_planted_groups_absent_from_every_text(policy, tmp_path):
    fp, rec = _record(_planted([3, 4, 5, 6, 7, 8, 2, 9, 1], 11, 1_500), policy)
    path = tmp_path / "t.dfp"
    fp.save(path)
    texts = [_run(["inspect", str(path)]), _run(["quality", str(path)]),
             report(fp).to_html_string()]
    for t in texts:
        # (the planted values; "N/A" is also a word of the checks' own descriptions)
        for word in ("NORTH", "lots", "-999999", "never negative except", "whole number on all but"):
            assert word not in t, word
