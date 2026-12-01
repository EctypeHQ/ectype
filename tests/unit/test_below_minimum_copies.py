"""Copies and near-copies (``profiling/copies.py``) and the shared tolerance
(``profiling/tolerance.py``) under ADR-0031's detectors' readings (place 6).

R3: the distinct values a copy needs (of a candidate column, and among the agreeing rows) and
the differing rows a near-copy needs hold with ``m - 1`` rows taken away. R1: fewer than ``m``
rows whose target is empty where its base is filled are none for the copy (read as copies),
and the tolerance's stray and dirty limits are never below ``m - 1`` rows in a fit. R6: the
refusals' texts and ``Verdict.reason`` quote no count that fewer than ``m`` rows decide.
Under ``research`` every number and text is as released.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum_b import POLICIES, fit, generated, ks, minimum, rand_rows

from ectype.fingerprint.disclosure import resolve_policy
from ectype.profiling import tolerance

N = 2000


def _distinct(k: int, planted: bool) -> pl.DataFrame:
    """``a``: 29 labels; ``b`` = ``a``. Plant: ``k`` rows of both take a 30th label (control:
    an existing one), which lifts the distinct count to ``MIN_DISTINCT``."""
    r = np.random.default_rng(5)
    a = r.integers(0, 29, N).astype(float) * 10
    a[rand_rows(N, k)] = 135.0 if planted else 140.0
    lab = np.array([f"L{int(v):03d}" for v in a])
    return pl.DataFrame({"a": lab, "b": lab.copy(), "x": r.normal(0, 1, N)})


def _floor(k: int, planted: bool, policy: str) -> pl.DataFrame:
    """``b`` = ``a`` but on ``10 m - 1`` rows (plant: ``k`` more) where it is redrawn: one
    row short of a near-copy's floor of differing rows."""
    r = np.random.default_rng(6)
    a = np.round(r.normal(50, 10, N), 2)
    b = a.copy()
    d = r.permutation(N)[:10 * minimum(policy) - 1 + (k if planted else 0)]
    b[d] = np.round(r.normal(50, 10, d.size), 2)
    return pl.DataFrame({"a": a, "b": b, "x": r.normal(0, 1, N)})


def _empty(k: int, planted: bool, n: int = 1000) -> pl.DataFrame:
    """A near-copy: ``b`` = ``a`` redrawn on 300 rows. Plant: ``k`` cells of ``b`` empty
    where it is a copy (the target empty where its base is filled)."""
    r = np.random.default_rng(8)
    a = np.round(r.normal(50, 10, n), 2)
    b = a.copy()
    order = r.permutation(n)
    b[order[:300]] = np.round(r.normal(50, 10, 300), 2)
    if planted:
        b[order[300:300 + k]] = np.nan
    return pl.DataFrame({"a": a, "b": b, "x": r.normal(0, 1, n)})


def _copies(fp) -> tuple:
    m = fp.manifest.model_dump(mode="json")
    d = (m.get("diagnostics") or {}).get("copies") or {}
    notes = {c["name"]: c.get("notes", []) for c in m["columns"]}
    return (d.get("applied", []), d.get("not_selected", []), m["model"].get("derived", []),
            notes.get("a"), notes.get("b"))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_few_rows_of_a_new_value_make_no_copy(policy, which):
    k = ks(policy)[0 if which == "one" else 1]
    fp, fc = fit(policy, _distinct(k, True)), fit(policy, _distinct(k, False))
    assert _copies(fp) == _copies(fc)
    assert not _copies(fc)[0]


@pytest.mark.parametrize("policy", POLICIES)
def test_enough_rows_of_a_new_value_make_a_copy(policy):
    """Counter-test: ``2 m`` rows of the 30th label do lift the count."""
    k = 2 * minimum(policy)
    applied = _copies(fit(policy, _distinct(k, True)))[0]
    assert [(r["column"], r["base"], r["form"]) for r in applied] == [("b", "a", "computed")]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_few_differing_rows_do_not_reach_the_floor(policy, which):
    k = ks(policy)[0 if which == "one" else 1]
    fp, fc = fit(policy, _floor(k, True, policy)), fit(policy, _floor(k, False, policy))
    assert _copies(fp) == _copies(fc)
    assert not _copies(fp)[0]
    for rec in _copies(fp)[1]:
        assert rec["reason"].startswith("too few rows differ: fewer than the "), rec


@pytest.mark.parametrize("policy", POLICIES)
def test_enough_differing_rows_reach_the_floor(policy):
    """Counter-test: ``2 m`` more differing rows make the near-copy."""
    applied = _copies(fit(policy, _floor(2 * minimum(policy), True, policy)))[0]
    assert [(r["column"], r["base"], r["form"]) for r in applied] == [("b", "a", "near_copy")]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_a_few_empty_targets_decide_nothing(policy, which):
    """One empty ``b`` turned the copy round (``a`` from ``b``): the empty targets are none."""
    k = ks(policy)[0 if which == "one" else 1]
    fp, fc = fit(policy, _empty(k, True)), fit(policy, _empty(k, False))
    assert _copies(fp) == _copies(fc)
    assert [(r["column"], r["base"]) for r in _copies(fc)[0]] == [("b", "a")]
    assert generated(fp).equals(generated(fc))


def _small_copy(n: int, empty: int) -> pl.DataFrame:
    """``b`` = ``a`` on a table of ``n`` rows (distinct values), ``empty`` cells of ``b``
    empty where ``a`` is filled."""
    r = np.random.default_rng(9)
    a = np.round(r.normal(50, 10, n), 2)
    b = a.copy()
    b[:empty] = np.nan
    return pl.DataFrame({"a": a, "b": b, "x": r.normal(0, 1, n)})


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("size", ["m-1", "m+m/4", "2m-1"])
def test_the_empty_target_reading_adds_nothing_where_the_copy_lacks_support(policy, size):
    """R1's support side for the empty-target reading: a table of fewer than ``m`` rows and
    tables of ``m`` to ``2 m - 1`` rows, ``b`` = ``a`` with and without one empty ``b``. No
    copy is made or refused with or without the empty cell, as at ``c64073c``: a copy needs
    ``MIN_DISTINCT`` (30) distinct values, so the empty-target reading is never reached on a
    table this small. The stored content equals ``c64073c``'s at ``m - 1``, ``m + m/4`` and
    (``standard``) ``2m - 1`` rows; under ``strict`` at 39 rows ``c64073c`` stores a
    one-member sum ``a = b`` that place 5's R3 on a sum's support refuses here (a development
    probe, not published; the same on a 30-row table, where the copy is made here and one
    empty ``b``
    decides it through the distinct-value gate's support side)."""
    m = minimum(policy)
    n = {"m-1": m - 1, "m+m/4": m + m // 4, "2m-1": 2 * m - 1}[size]
    for empty in (0, 1):
        applied, not_selected, derived, _, _ = _copies(fit(policy, _small_copy(n, empty)))
        assert applied == [] and not_selected == [] and derived == []


@pytest.mark.parametrize("policy", POLICIES)
def test_enough_empty_targets_turn_the_copy(policy):
    """Counter-test: ``2 m`` empty targets are a fact of the copy (it turns, as released)."""
    applied = _copies(fit(policy, _empty(2 * minimum(policy), True)))[0]
    assert [(r["column"], r["base"]) for r in applied] == [("a", "b")]


def test_the_limits_are_never_below_m_minus_1_in_a_fit():
    token = tolerance.MINIMUM.set(10)
    try:
        assert tolerance.stray_limit(100) == 9 and tolerance.dirty_limit(100) == 9
        assert tolerance.stray_limit(4000) == 20 and tolerance.dirty_limit(4000) == 80
    finally:
        tolerance.MINIMUM.reset(token)
    assert tolerance.stray_limit(100) == 0 and tolerance.dirty_limit(100) == 0
    assert tolerance.stray_limit(4000) == 20 and tolerance.dirty_limit(4000) == 80


@pytest.mark.parametrize("policy", POLICIES)
def test_a_reason_quotes_no_count(policy):
    pol = resolve_policy(policy)
    big = tolerance.Verdict("too_many", 37, 1000).reason("break it", pol)
    small = tolerance.Verdict("too_many", 23, 150).reason("break it", pol)
    assert "37" not in big and "1000" not in big and big.endswith("(more than 2%)")
    assert "23" not in small and "150" not in small
    assert small.endswith(f"(fewer than {minimum(policy)} are tolerated in fewer than 200 "
                          f"rows)")


def test_a_reason_under_research_is_as_released():
    pol = resolve_policy("research")
    assert tolerance.Verdict("too_many", 37, 1000).reason("break it", pol) == \
        "37 of 1000 rows break it (more than 2%)"
    assert tolerance.Verdict("too_many", 3, 150).reason("break it") == \
        "3 of 150 rows break it (none is tolerated in fewer than 200 rows)"
