"""Sums (``profiling/sums.py``) under ADR-0031's detectors' readings.

R2: fewer than ``m`` explicit zeros in a column whose empty cells stand for zero are none
(``p11a``: one explicit zero removed the sum ``total = a + b``). R1: the allowances of the
negative values of a column (``nonneg``, ``p11b``), of the rows with a column missing
(``incomplete``) and of the violations past which a rounding tolerance is tried are never below
``m - 1`` rows. R3: the support and the distinct values hold with ``m - 1`` rows taken away.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum_b import POLICIES, fit, generated, ks, minimum, rand_rows

N = 1000


def _blank(k: int, planted: bool, n: int = N) -> pl.DataFrame:
    """``total = a + b``, ``b`` empty on 30% of rows (an empty cell stands for 0), no explicit
    zero; ``k`` of the empty cells set to an explicit 0 (plant) or left empty (control)."""
    r = np.random.default_rng(111)
    a = r.integers(1, 100, n).astype(float)
    b = r.integers(1, 50, n).astype(float)
    empty = r.random(n) < 0.3
    b[empty] = np.nan
    total = a + np.nan_to_num(b)
    if planted:
        idx = np.flatnonzero(empty)
        b[idx[rand_rows(idx.size, k)]] = 0.0
    return pl.DataFrame({"a": a.astype(np.int64), "b": b, "total": total.astype(np.int64),
                         "noise": np.random.default_rng(3).normal(0, 1, n)}).with_columns(
        pl.col("b").fill_nan(None).cast(pl.Int64))


def _negative(k: int, planted: bool, n: int = N) -> pl.DataFrame:
    """``total = a + b + c``, all positive; ``k`` values of ``a`` negated, the total kept."""
    r = np.random.default_rng(112)
    a, b, c = (r.integers(1, 100, n) for _ in range(3))
    if planted:
        a[rand_rows(n, k)] *= -1
    return pl.DataFrame({"a": a, "b": b, "c": c, "total": a + b + c,
                         "noise": np.random.default_rng(3).normal(0, 1, n)})


def _decimals(k: int, planted: bool, n: int = N) -> pl.DataFrame:
    """``total = a + b`` with two decimals, exact; ``k`` rows with the total 5 off (plant)."""
    r = np.random.default_rng(113)
    a = np.round(r.uniform(1, 100, n), 2)
    b = np.round(r.uniform(1, 50, n), 2)
    total = np.round(a + b, 2)
    if planted:
        total[rand_rows(n, k)] += 5.0
    return pl.DataFrame({"a": a, "b": b, "total": total,
                         "noise": np.random.default_rng(3).normal(0, 1, n)})


def _incomplete(k: int, planted: bool, n: int = N) -> pl.DataFrame:
    """``total = a + b`` with ``b`` never zero; ``k`` cells of ``b`` empty (plant)."""
    r = np.random.default_rng(114)
    a = r.integers(1, 100, n).astype(float)
    b = r.integers(1, 50, n).astype(float)
    total = a + b
    if planted:
        b[rand_rows(n, k)] = np.nan
    return pl.DataFrame({"a": a.astype(np.int64), "b": b, "total": total.astype(np.int64),
                         "noise": np.random.default_rng(3).normal(0, 1, n)}).with_columns(
        pl.col("b").fill_nan(None).cast(pl.Int64))


#: statistics over all the rows of a sum, which move by about k / n when k rows move (the
#: decision's "outside by design"): the fallback weights (mean shares of the parts) and the share
#: of rows on which a shuffled total holds
_STATISTICS = ("fallback", "shuffled_hold_rate")


def _sums(fp) -> tuple:
    """The sums' specs and records but for :data:`_STATISTICS`: every decision."""
    m = fp.manifest.model_dump(mode="json")
    sums = [{k: v for k, v in s.items() if k not in _STATISTICS}
            for s in m["model"].get("sums", []) if s.get("mode") != "ratio"]
    diag = dict((m.get("diagnostics") or {}).get("sums") or {})
    for key in ("applied", "not_selected", "rejected"):
        if key in diag:
            diag[key] = [{k: v for k, v in r.items() if k not in _STATISTICS}
                         for r in diag[key]]
    return sums, diag


def _paths(obj, path: str = "") -> dict:
    if isinstance(obj, dict):
        return {k: v for key, x in obj.items() for k, v in _paths(x, f"{path}.{key}").items()}
    if isinstance(obj, (list, tuple)):
        return {k: v for i, x in enumerate(obj) for k, v in _paths(x, f"{path}[{i}]").items()}
    return {path: obj}


def _changed(a, b) -> list[str]:
    pa, pb = _paths(a), _paths(b)
    return [f"{k}: {pa.get(k)!r} / {pb.get(k)!r}" for k in sorted(set(pa) | set(pb))
            if pa.get(k) != pb.get(k)]


def _broken(g: pl.DataFrame, parts: tuple[str, ...], blank_zero: bool = False) -> int:
    t = g["total"].cast(pl.Float64).to_numpy()
    s = np.zeros(g.height)
    for p in parts:
        v = g[p].cast(pl.Float64).to_numpy()
        s += np.nan_to_num(v) if blank_zero else v
    ok = np.isfinite(t) & np.isfinite(s)
    return int((np.abs(t[ok] - s[ok]) > 1e-6).sum())


TABLES = {"blank": _blank, "negative": _negative, "decimals": _decimals,
          "incomplete": _incomplete}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
@pytest.mark.parametrize("kind", list(TABLES))
def test_fewer_than_m_rows_decide_no_sum(policy, which, kind):
    k = ks(policy)[0 if which == "one" else 1]
    make = TABLES[kind]
    fp, fc = fit(policy, make(k, True)), fit(policy, make(k, False))
    sums, _ = _sums(fc)
    assert sums, _sums(fc)
    assert not _changed(_sums(fp), _sums(fc)), _sums(fp)[1]
    parts = ("a", "b", "c") if kind == "negative" else ("a", "b")
    assert _broken(generated(fp), parts, blank_zero=kind == "blank") == 0


def _fallback(fp) -> list:
    return [s.get("fallback") for s in fp.manifest.model_dump(mode="json")["model"]
            .get("sums", []) if s.get("mode") != "ratio"]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
@pytest.mark.parametrize("kind", ["negative", "decimals", "incomplete"])
def test_the_rows_that_are_none_are_left_out_of_the_fallback(policy, which, kind):
    """R1: the rows that are none for a sum (a member's negative value, a broken row, a row
    with a part missing) are left out of what the sum fits, its ``fallback`` weights (the mean
    shares of the parts) included: the plant's weights are those of the plant without the
    planted rows. (Against the control they still move by about k / n: a mean share over the
    other rows, the decision's "outside by design".)"""
    k = ks(policy)[0 if which == "one" else 1]
    plant = TABLES[kind](k, True)
    keep = np.ones(N, dtype=bool)
    keep[rand_rows(N, k)] = False
    with_rows, without = _fallback(fit(policy, plant)), _fallback(fit(policy, plant.filter(
        pl.Series(keep))))
    assert with_rows and with_rows[0], with_rows
    assert with_rows == without


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_explicit_zeros_beside_blanks_leave_the_fallback_as_the_control_has_it(policy, which):
    """An explicit zero where blanks stand for zero enters the fallback as the blank beside it
    (both read as zero): the field is the control's, with ``fallback`` in the comparison."""
    k = ks(policy)[0 if which == "one" else 1]
    plant, control = fit(policy, _blank(k, True)), fit(policy, _blank(k, False))
    assert _fallback(control) and _fallback(plant) == _fallback(control)


@pytest.mark.parametrize("policy", POLICIES)
def test_two_m_explicit_zeros_end_the_blank_reading(policy):
    sums, _ = _sums(fit(policy, _blank(2 * minimum(policy), True)))
    assert not any("b" in s.get("zero_as_null", []) for s in sums)


@pytest.mark.parametrize("policy", POLICIES)
def test_two_m_negative_values_end_the_split(policy):
    m = minimum(policy)
    plant, control = _sums(fit(policy, _negative(2 * m, True)))[0], \
        _sums(fit(policy, _negative(0, False)))[0]
    assert [s["mode"] for s in plant] != [s["mode"] for s in control]


@pytest.mark.parametrize("policy", POLICIES)
def test_the_support_side_small_tables_decide_as_before(policy):
    """Fewer than m rows: no sum, as at c64073c (a sum needs 30 rows). (Between m and 2m - 1
    rows the support of 30 rows is read with m - 1 rows taken away, R3: an intended change
    under ``strict``, not a support-side case.)"""
    size = minimum(policy) - 1
    for kind, make in TABLES.items():
        for planted in (True, False):
            assert _sums(fit(policy, make(1, planted)[:size]))[0] == [], kind


def _far(k: int, how: str, n: int) -> pl.DataFrame:
    """``total = a + b``; ``k`` rows with ``a`` far above or far below its values, or with the
    total one off (plant), or none (``how`` empty: the control)."""
    r = np.random.default_rng(115)
    a, b = r.integers(1, 100, n), r.integers(1, 50, n)
    total = a + b
    rows = rand_rows(n, k)
    if how == "off by one":
        total[rows] += 1
    elif how:
        a[rows] = {"far high": 10_000, "far low": -10_000}[how]
    return pl.DataFrame({"a": a, "b": b, "total": total,
                         "noise": np.random.default_rng(3).normal(0, 1, n)})


@pytest.mark.parametrize("n", [150, N])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
@pytest.mark.parametrize("how", ["far high", "far low", "off by one"])
def test_far_or_broken_rows_do_not_hide_a_sum(policy, which, how, n):
    """Up to 0.3.3 one row of 1,000 with a far part turned the search's least squares, the sum
    was not found and the table got other columns and other models; and on 150 rows ``m - 1``
    rows off by one were more than the search leaves out."""
    k = ks(policy)[0 if which == "one" else 1]
    fp, fc = fit(policy, _far(k, how, n)), fit(policy, _far(k, "", n))
    want = [(s["total"], s["parts"], s["mode"]) for s in _sums(fc)[0]]
    assert want == [("total", ["a", "b"], "split")]
    assert [(s["total"], s["parts"], s["mode"]) for s in _sums(fp)[0]] == want


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_rows_off_by_one_end_the_sum(policy):
    assert _sums(fit(policy, _far(2 * minimum(policy), "off by one", 150)))[0] == []
