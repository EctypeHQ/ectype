"""A column that is empty but for a few rows stores and generates nothing of them (ADR-0031).

On the released 0.3.0 the value of a single such row was stored as the column's constant and
given to every generated row (the release review's probe ``lone_value.py``: a number, a text, a
date). Under a minimum ``m`` above 1, a column with fewer than ``m`` values is emptied before
any reader sees it (``profiler.withhold_rare_empty_cells``), so it stores what the entirely
empty column stores: these tests hold that for a Float, an integer, a text, a date and a boolean
column and for fewer than ``m`` rows holding two different values. The counter-tests: ``m``
rows of one value make the constant of that value; ``research`` keeps the single row's value as
before.

And the edge just above (found with these tests): a column with ``m`` to ``2 m - 2`` values,
whose most frequent value holds fewer than ``m`` rows, was a constant of that value (the rule
"the other values hold fewer than m rows together" without its support side, R1): one row's
value stored and generated for every row. The constant now needs ``m`` rows of its own.
"""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from below_minimum import POLICIES, assert_plant_is_control, fit, generated, ks, minimum

import ectype

N = 1000
#: a constant is generated in every row (whatever its share of empty cells): the column's
#: values sit in every seventh row at most, so fewer generated values than this are no constant
GENERATED_ROWS_OF_A_CONSTANT = 1000
#: the planted value and a second one per kind of column
KINDS = {
    "float": (pl.Float64, 734561.25, -3.5),
    "int": (pl.Int64, 734561, 12),
    "text": (pl.String, "QZX-lone-77", "QZX-other"),
    "date": (pl.Date, date(1961, 3, 17), date(2001, 1, 2)),
    "bool": (pl.Boolean, True, False),
}


def _frame(kind: str, values: list) -> pl.DataFrame:
    """``N`` rows: ``x`` empty but for ``values`` (every seventh row), and a noise column."""
    dt = KINDS[kind][0]
    col: list = [None] * N
    for i, v in enumerate(values):
        col[i * 7] = v
    return pl.DataFrame({"x": pl.Series(col, dtype=dt),
                         "noise": np.random.default_rng(3).normal(0, 1, N)})


def _cases():
    return [(p, k) for p in POLICIES for k in ks(p)]


def _x(fp: ectype.Fingerprint):
    return next(c for c in fp.manifest.columns if c.name == "x")


def _stored_text(fp: ectype.Fingerprint) -> str:
    return json.dumps(fp.manifest.model_dump(mode="json"), default=str)


# ------------------------------------------------- fewer than m values: the empty column

@pytest.mark.parametrize(("policy", "k"), _cases())
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_column_of_fewer_than_m_values_is_the_empty_column(policy, k, kind):
    value = KINDS[kind][1]
    fc = assert_plant_is_control(policy, _frame(kind, [value] * k), _frame(kind, []))
    assert _x(fc).role.value == "constant"
    assert fc.manifest.model.constants.get("x") is None


@pytest.mark.parametrize(("policy", "k"), _cases())
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_fewer_than_m_rows_of_two_values_are_the_empty_column(policy, k, kind):
    _, a, b = KINDS[kind]
    k = max(k, 2)
    plant = _frame(kind, [a if j % 2 == 0 else b for j in range(k)])
    assert_plant_is_control(policy, plant, _frame(kind, []))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_m_rows_of_one_value_make_its_constant(policy, kind):
    value = KINDS[kind][1]
    for k in (minimum(policy), 2 * minimum(policy)):
        fp = fit(policy, _frame(kind, [value] * k))
        assert _x(fp).role.value == "constant"
        stored = fp.manifest.model.constants["x"]
        assert stored == (value.isoformat() if kind == "date" else value)
        assert generated(fp)["x"].drop_nulls().unique().to_list() == [value]


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_research_keeps_a_single_rows_value_as_before(kind):
    value = KINDS[kind][1]
    fp = fit("research", _frame(kind, [value]))
    assert _x(fp).role.value == "constant"
    assert fp.manifest.model.constants["x"] == (value.isoformat() if kind == "date" else value)
    assert generated(fp)["x"].drop_nulls().unique().to_list() == [value]


# ------------------------------------- m to 2m - 2 values, none of them held by m rows

def _spread(kind: str, n: int, how: str) -> list:
    """``n`` values of a column of ``kind``: ``n`` distinct ones, two values half and half, or
    one value on ``n - 1`` rows and another on one."""
    _, a, b = KINDS[kind]
    if how == "halves":
        return [a if j % 2 == 0 else b for j in range(n)]
    if how == "most":
        return [a] * (n - 1) + [b]
    if kind == "float":
        return [a + 1.5 * j for j in range(n)]
    if kind == "int":
        return [a + 13 * j for j in range(n)]
    if kind == "text":
        return [f"{a}-{j}" for j in range(n)]
    return [a + timedelta(days=40 * j) for j in range(n)]


def _spread_cases():
    out = []
    for policy in POLICIES:
        m = minimum(policy)
        for kind in sorted(KINDS):
            for how in ("distinct", "halves", "most"):
                if kind == "bool" and how == "distinct":
                    continue
                for n in sorted({m, 2 * m - 2}):
                    if how == "most" and n - 1 >= m:
                        continue                # n - 1 rows of one value: its constant
                    out.append((policy, kind, how, n))
    return out


def _days(values: list) -> np.ndarray:
    if isinstance(values[0], date):
        return np.array([(v - date(1970, 1, 1)).days for v in values], dtype=float)
    return np.asarray(values, dtype=float)


@pytest.mark.parametrize(("policy", "kind", "how", "n"), _spread_cases())
def test_no_constant_of_a_value_held_by_fewer_than_m_rows(policy, kind, how, n):
    """No constant; a number or a date is generated at a middle value of the column's values
    (every one of them enters by rank only), a text as the pool of rare labels."""
    values = _spread(kind, n, how)
    held = pl.Series(values).value_counts(name="__n__")
    assert int(held["__n__"].max()) < minimum(policy)
    fp = fit(policy, _frame(kind, values))
    assert fp.manifest.model.constants.get("x") is None, fp.manifest.model.constants
    assert _x(fp).role.value != "constant"
    g = generated(fp)["x"].drop_nulls()
    assert g.len() < GENERATED_ROWS_OF_A_CONSTANT
    if kind == "text":
        assert not set(g.to_list()) & set(values)
    elif kind != "bool":
        srt = np.sort(_days(values))
        lo, hi = srt[(n - 1) // 2], srt[n // 2]
        tol = 1e-4 * max(abs(lo), abs(hi))          # the coarsened middle value
        got = _days(g.to_list())
        assert np.all((got >= lo - tol) & (got <= hi + tol)), (lo, hi, np.unique(got))


@pytest.mark.parametrize("policy", POLICIES)
def test_no_value_of_fewer_than_m_rows_is_stored_as_text(policy):
    """The distinct text values (one row each) are written nowhere in the manifest."""
    m = minimum(policy)
    for n in (m, 2 * m - 2):
        fp = fit(policy, _frame("text", _spread("text", n, "distinct")))
        assert "QZX-lone-77" not in _stored_text(fp)
        assert not set(generated(fp)["x"].drop_nulls().to_list()) & set(
            _spread("text", n, "distinct"))


def _bool_cases():
    out = []
    for policy in POLICIES:
        m = minimum(policy)
        h = m // 2
        out += [(policy, h, m - h), (policy, h - 1, m - h + 1), (policy, m - h + 1, h - 1)]
    return out


@pytest.mark.parametrize(("policy", "t", "f"), _bool_cases())
def test_a_boolean_of_two_levels_below_m_stores_equal_shares(policy, t, f):
    fp = fit(policy, _frame("bool", [True] * t + [False] * f))
    mg = fp.manifest.model.marginals["x"]
    probs = fp.arrays.get(mg.arrays["probs"]).tolist()
    assert probs[0] == probs[1], probs


# ---------------------- a table of fewer than m rows: no constant of fewer than m rows

def _tiny_tables(policy: str) -> dict[str, pl.DataFrame]:
    """Tables of fewer than ``m`` rows with no empty cell: the 8-row prices of
    ``test_below_minimum_whole`` first, then a number, a text and a date column of distinct
    values, of one value on all rows but one, and of one value on every row."""
    m = minimum(policy)
    r = np.random.default_rng(8)
    out = {"prices 8": pl.DataFrame({"price": np.round(r.lognormal(3, 0.5, 8), 2),
                                     "qty": r.poisson(4, 8).astype(np.int64)})}
    for n in sorted({5, m - 1}):
        for how in ("distinct", "most", "same"):
            if how == "distinct":
                j = list(range(n))
            elif how == "most":
                j = [0] * (n - 1) + [1]
            else:
                j = [0] * n
            out[f"{how} {n}"] = pl.DataFrame({
                "num": [734561.25 + 1.5 * i for i in j],
                "txt": [f"QZX-{i}" for i in j],
                "day": [date(1961, 3, 17) + timedelta(days=40 * i) for i in j]})
    return out


@pytest.mark.parametrize("policy", POLICIES)
def test_a_table_of_fewer_than_m_rows_stores_no_constant_of_its_rows(policy):
    """Found with the lone-value tests: such a table stored every column as the constant of
    its most frequent value (the first row on a tie) and generated it in every row."""
    for name, df in _tiny_tables(policy).items():
        assert df.height < minimum(policy)
        fp = fit(policy, df)
        # restated (the release review of 2026-11-30, commit 9987daf0): a constant of None (a lone
        # column emptied) stores no value of the rows; only a constant of a value is refused
        consts = fp.manifest.model.constants
        assert all(v is None for v in consts.values()), (name, consts)
        assert not [c.name for c in fp.manifest.columns
                    if c.role.value == "constant" and consts.get(c.name) is not None], name
        g = generated(fp, 500)
        for c in ("txt",):
            if c in df.columns:
                assert not set(g[c].drop_nulls().to_list()) & set(df[c].to_list()), name
