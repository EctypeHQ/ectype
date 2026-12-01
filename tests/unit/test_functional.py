"""Columns that are a pure function of one other column (ADR-0011): the grammar functions that
write such a function down, and the detector (``profiling.functional``)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from ectype.errors import ExpressionError
from ectype.fingerprint.expressions import MAX_LENGTH, check, evaluate, parse, unparse
from ectype.fingerprint.schema import ColumnSchema
from ectype.profiling.functional import (
    MAX_EXCEPTIONS,
    MIN_DISTINCT_BASE,
    PERIODS,
    _round_cut,
    detect_functions,
)
from ectype.profiling.structural import profile_structure
from ectype.types import LogicalType

N = 4000
START = np.datetime64("2019-03-01")


# ---------------------------------------------------------------------------------------------
# the grammar
# ---------------------------------------------------------------------------------------------

FRAME = pl.DataFrame({
    "d": [dt.date(2023, 9, 30), dt.date(2023, 10, 1), dt.date(2024, 12, 30), None],
    "x": [1, 8, -3, None],
    "v": [0.5, 999.99, 1000.0, float("nan")],
    "c": ["a", "b", None, "z"],
})


@pytest.mark.parametrize("text, expected", [
    ("quarter(d)", [3, 4, 4, None]),
    ("weekday(d)", [6, 7, 1, None]),                       # ISO: Monday is 1
    ("week(d)", [39, 39, 1, None]),                        # ISO week: 2024-12-30 is in week 1
    ("fiscal_year(d, 10)", [2023, 2024, 2025, None]),      # named by the year it ends in
    ("fiscal_year(d, 10) - 1", [2022, 2023, 2024, None]),  # ... or starts in
    ("fiscal_year(d, 1)", [2023, 2023, 2024, None]),
    ("lookup(weekday(d), 6, 'SAT', 7, 'SUN')", ["SAT", "SUN", None, None]),
    ("lookup(weekday(d), 6, 'SAT', 7, 'SUN', 'weekday')", ["SAT", "SUN", "weekday", None]),
    ("lookup(x % 7, 1, 'one', 4, 'four')", ["one", "one", "four", None]),   # -3 % 7 == 4
    ("lookup(c, 'a', 1, 'b', 2.5)", [1.0, 2.5, None, None]),
    ("lookup(c, 'a', true, 'b', false)", [True, False, None, None]),
    ("step(v, 'low', 1000, 'high')", ["low", "low", "high", None]),         # cut included above
    ("step(x, -1, 0, 0, 5, 1)", [0, 1, -1, None]),
    ("step(v, 1, 0.75, null)", [1, None, None, None]),
])
def test_table_and_calendar_functions(text, expected):
    assert evaluate(text, FRAME).to_list() == expected
    assert unparse(parse(text)) == text


@pytest.mark.parametrize("text, message", [
    ("step(x, 1, 2)", "at least 4"),
    ("step(x, 1, 2, 3, 4)", "even number"),
    ("step(x, 1, 5, 2, 5, 3)", "strictly increasing"),
    ("step(x, 1, 'a', 2)", "cut points must be numeric"),
    ("step(x, 'a', 1, 2)", "one kind"),
    ("step(c, 1, 2, 3)", "string column"),
    ("lookup(x, 1, 'a', 1, 'b')", "distinct"),
    ("lookup(x, 'a', 1, 2, 3)", "all numbers or all strings"),
    ("lookup(x, d, 1)", "must be a literal"),
    ("lookup(c, 1, 'a')", "keys are numeric"),
    ("lookup(x, 'a', 1)", "keys are string"),
    ("fiscal_year(d, 13)", "between 1 and 12"),
    ("fiscal_year(d, x)", "between 1 and 12"),
    ("weekday(x)", "expects date or datetime"),
])
def test_table_and_calendar_functions_are_checked(text, message):
    with pytest.raises(ExpressionError, match=message):
        evaluate(text, FRAME)


def test_calendar_parts_use_the_columns_own_time_zone():
    late = dt.datetime(2024, 3, 3, 23, 30, tzinfo=dt.UTC)        # Monday morning in Tokyo
    df = pl.DataFrame({"t": [late]}).with_columns(
        pl.col("t").dt.convert_time_zone("Asia/Tokyo").alias("tokyo"))
    assert evaluate("weekday(t)", df).to_list() == [7]
    assert evaluate("weekday(tokyo)", df).to_list() == [1]


def test_kinds_of_the_new_functions():
    cols = {"d": ColumnSchema(name="d", logical_type=LogicalType.DATETIME, physical_dtype="Date",
                              is_date=True),
            "x": ColumnSchema(name="x", logical_type=LogicalType.DISCRETE,
                              physical_dtype="Int64"),
            "s": ColumnSchema(name="s", logical_type=LogicalType.CATEGORICAL,
                              physical_dtype="String")}
    check("lookup(weekday(d), 1, 'MON') == s", cols)             # a string value
    check("step(x, 1, 10, 2) + fiscal_year(d, 7) > 0", cols)     # numbers
    check("lookup(s, 'a', 1) + 1 > x", cols)
    with pytest.raises(ExpressionError):
        check("step(x, 'a', 10, 'b') + 1 > 0", cols)


# ---------------------------------------------------------------------------------------------
# the detector
# ---------------------------------------------------------------------------------------------


def _dates(r: np.random.Generator, n: int = N, span: int = 1500) -> np.ndarray:
    return START + r.integers(0, span, n).astype("timedelta64[D]")


def _detect(df: pl.DataFrame, **kw):
    found, diag = detect_functions(df, profile_structure(df, policy="standard"), "standard",
                                   **kw)
    return {f.column: f for f in found}, diag


def _check(df: pl.DataFrame, spec) -> int:
    """Rows on which the detected expression differs from the column."""
    got = evaluate(spec.expression, df)
    want = df[spec.column]
    if want.dtype.is_numeric():
        got, want = got.cast(pl.Float64), want.cast(pl.Float64)
    return int(got.ne_missing(want.cast(got.dtype)).sum())


def test_calendar_parts_of_a_date():
    r = np.random.default_rng(0)
    d = _dates(r)
    s = pl.Series(d)
    names = np.array(["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])
    months = np.array(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                       "nov", "dec"])
    iso = s.dt.weekday().to_numpy()                       # Monday = 1
    year, month = s.dt.year().to_numpy(), s.dt.month().to_numpy()
    df = pl.DataFrame({
        "when": d,
        "yr": year,
        "qtr": s.dt.quarter().to_numpy(),
        "mon": month,
        "dom": s.dt.day().to_numpy(),
        "wk": s.dt.week().to_numpy(),
        "dow_iso": iso,
        "dow_us": iso % 7 + 1,                            # Sunday = 1 ... Saturday = 7
        "dow_name": names[iso % 7],
        "month_name": months[month - 1],
        "weekend": iso >= 6,
        "fy_july_start_named": year - (month < 7),        # named by the year it starts in
        "fy_april": year + (month >= 4),
        "noise": r.normal(size=N),
    })
    found, _ = _detect(df)
    want = {
        "yr": "year(when)", "qtr": "quarter(when)", "mon": "month(when)",
        "dom": "day(when)", "wk": "week(when)", "dow_iso": "weekday(when)",
        "fy_july_start_named": "fiscal_year(when, 7) - 1",
        "fy_april": "fiscal_year(when, 4)",
    }
    assert {c: found[c].expression for c in want} == want
    # a numbering or naming of a part is a lookup of the part with the fewest keys
    assert found["dow_us"].expression == ("lookup(weekday(when), 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, "
                                          "6, 7, 7, 1)")
    assert found["dow_name"].expression.startswith("lookup(weekday(when), 1, 'Mon', 2, 'Tue'")
    assert found["month_name"].expression.startswith("lookup(month(when), 1, 'jan', 2, 'feb'")
    assert found["weekend"].expression == ("lookup(weekday(when), 1, false, 2, false, 3, "
                                           "false, 4, false, 5, false, 6, true, 7, true)")
    assert set(found) == set(df.columns) - {"when", "noise"}
    assert all(f.base == "when" and f.family == "calendar" and f.exceptions == 0
               for f in found.values())
    assert all(_check(df, f) == 0 for f in found.values())


def test_calendar_parts_of_a_timestamp_with_a_time_zone():
    r = np.random.default_rng(1)
    ts = (pl.Series(np.datetime64("2023-01-01T00:00:00", "us")
                    + (r.integers(0, 500 * 86400, N) * 1_000_000).astype("timedelta64[us]"))
          .dt.replace_time_zone("UTC").dt.convert_time_zone("America/Chicago"))
    df = pl.DataFrame({"at": ts, "day_name": ts.dt.strftime("%A"), "yr": ts.dt.year()})
    found, _ = _detect(df)
    assert found["day_name"].expression.startswith("lookup(weekday(at), 1, 'Monday'")
    assert found["yr"].expression == "year(at)"
    assert _check(df, found["day_name"]) == 0


def test_periodic_functions_of_an_integer():
    r = np.random.default_rng(2)
    x = r.integers(15000, 20000, N)
    df = pl.DataFrame({
        "x": x,
        "weekday": np.array(["Th", "Fr", "Sa", "Su", "Mo", "Tu", "We"])[x % 7],
        "parity": np.array(["even", "odd"])[x % 2],
        "last_digit": x % 10,
        "half": (x % 4) // 2,                         # period 4, two values
        "other": r.integers(0, 7, N),                 # seven values, unrelated
    })
    found, _ = _detect(df)
    assert found["weekday"].expression == ("lookup(x % 7, 0, 'Th', 1, 'Fr', 2, 'Sa', 3, 'Su', 4, "
                                           "'Mo', 5, 'Tu', 6, 'We')")
    assert found["weekday"].detail == {"period": 7}
    assert found["parity"].expression == "lookup(x % 2, 0, 'even', 1, 'odd')"
    assert found["last_digit"].expression == "x % 10"         # the residue itself
    assert found["half"].expression == "lookup(x % 4, 0, 0, 1, 0, 2, 1, 3, 1)"
    assert "other" not in found and "x" not in found
    assert all(f.family == "periodic" for f in found.values())
    # the smallest period that fits is the period: 14 would fit the weekday too
    assert 7 in PERIODS and PERIODS.index(7) < PERIODS.index(12)


def test_a_period_needs_every_residue_at_several_base_values():
    r = np.random.default_rng(3)
    few = r.choice(np.arange(100, 100 + MIN_DISTINCT_BASE - 5), N)    # too few distinct values
    df = pl.DataFrame({"x": few, "parity": few % 2, "z": r.normal(size=N)})
    assert _detect(df)[0] == {}
    gappy = r.choice(np.arange(0, 700, 7), N) + r.choice([0, 1, 2], N)   # residues 3..6 unseen
    df = pl.DataFrame({"x": gappy, "wd": np.array(list("abcdefg"))[gappy % 7],
                       "z": r.normal(size=N)})
    found, _ = _detect(df)
    assert "wd" not in found or found["wd"].detail.get("period") != 7


def test_step_functions_and_their_cut_points():
    r = np.random.default_rng(4)
    value = np.round(np.exp(r.normal(9, 1.5, N)), 2)
    age = r.integers(0, 95, N)
    df = pl.DataFrame({
        "value": value,
        "band": np.select([value < 1000, value < 25000, value < 250000], ["A", "B", "C"], "D"),
        "fee": np.select([value <= 5000, value <= 50000], [35.0, 120.5], 410.0),   # upper limits
        "age": age,
        "age_group": np.select([age < 18, age < 65], ["minor", "adult"], "senior"),
        "noise": r.normal(size=N),
    })
    found, _ = _detect(df)
    assert found["band"].expression == "step(value, 'A', 1000, 'B', 25000, 'C', 250000, 'D')"
    # the roundest number in the gap is the nominal limit whichever side it belongs to
    assert found["age_group"].expression == "step(age, 'minor', 18, 'adult', 65, 'senior')"
    fee = parse(found["fee"].expression)
    assert [a.value for a in fee.args[1::2]] == [35, 120.5, 410]
    cuts = [a.value for a in fee.args[2::2]]
    assert value[value <= 5000].max() < cuts[0] <= value[value > 5000].min()
    assert all(f.family == "step" and _check(df, f) == 0 for f in found.values())
    assert set(found) == {"band", "fee", "age_group"}


@pytest.mark.parametrize("below, above, cut", [
    (364, 365, 365), (999.99, 1000.0, 1000), (997.2, 1004.9, 1000), (17, 18, 18),
    (4999.99, 5000.01, 5000), (0.2, 0.9, 0.3), (-5.5, -4.2, -5), (12.25, 12.5, 12.3),
    (1234, 1299, 1300 if False else 1240), (3, 3, 3),
])
def test_round_cut(below, above, cut):
    got = _round_cut(float(below), float(above))
    assert got == pytest.approx(cut) and (below < got <= above or below == above)


def test_dirty_rows_are_tolerated_by_the_shared_rule():
    """Half a percent of stray rows, up to two percent when they are isolated (scattered rows
    are); ``tests/unit/test_tolerance.py`` has the systematic cases."""
    assert MAX_EXCEPTIONS == 0.005
    r = np.random.default_rng(5)
    d = _dates(r)
    year = pl.Series(d).dt.year().to_numpy().copy()
    value = np.round(np.exp(r.normal(9, 1.5, N)), 2)
    band = np.select([value < 1000, value < 25000], ["A", "B"], "C")
    for share, kept in ((0.004, True), (0.012, True), (0.03, False)):
        rows = r.choice(N, size=round(share * N), replace=False)
        y, b = year.copy(), band.copy()
        y[rows] += 1
        b[rows] = np.where(b[rows] == "A", "B", "A")
        df = pl.DataFrame({"when": d, "yr": y, "value": value, "band": b})
        found, diag = _detect(df)
        assert (set(found) == {"yr", "band"}) is kept, share
        if kept:
            assert found["yr"].exceptions == rows.size == _check(df, found["yr"])
            assert found["band"].expression == "step(value, 'A', 1000, 'B', 25000, 'C')"
            assert "are not reproduced" in found["yr"].note()
            assert {a["column"]: a["exception_rate"] for a in diag["applied"]} == {
                "yr": share, "band": share}
            assert {a["tolerance"] for a in diag["applied"]} == {
                "stray" if share <= MAX_EXCEPTIONS else "isolated"}
        else:
            assert {m["column"] for m in diag["not_selected"]} == {"yr", "band"}
            assert "do not follow the function" in diag["not_selected"][0]["reason"]
    # below 200 rows not a single exception is allowed
    small = pl.DataFrame({"when": d[:150], "yr": year[:150]})
    assert set(_detect(small)[0]) == {"yr"}
    y = year[:150].copy()
    y[0] += 1
    assert _detect(pl.DataFrame({"when": d[:150], "yr": y}))[0] == {}


def test_nulls_follow_the_base_or_the_column_is_not_a_function():
    r = np.random.default_rng(6)
    d = pl.Series(_dates(r))
    base_null = pl.Series(r.random(N) < 0.1)
    when = pl.select(pl.when(base_null).then(None).otherwise(d)).to_series()
    df = pl.DataFrame({"when": when, "yr": when.dt.year(), "z": r.normal(size=N)})
    found, _ = _detect(df)
    assert found["yr"].expression == "year(when)" and found["yr"].exceptions == 0
    # a column with missing values of its own is more than its base
    own = pl.select(pl.when(pl.Series(r.random(N) < 0.05)).then(None)
                    .otherwise(d.dt.year())).to_series()
    assert _detect(pl.DataFrame({"when": d, "yr": own, "z": r.normal(size=N)}))[0] == {}


def test_a_statistical_relationship_is_not_a_function():
    r = np.random.default_rng(7)
    d = _dates(r)
    later = d + r.integers(0, 90, N).astype("timedelta64[D]")
    value = np.exp(r.normal(9, 1.5, N))
    noisy = value * np.exp(r.normal(0, 0.05, N))
    day = (d - np.datetime64("1970-01-01")).astype(np.int64)
    df = pl.DataFrame({
        "when": d,
        "year_of_a_later_date": pl.Series(later).dt.year(),
        "value": value,
        "band_of_a_noisy_copy": np.select([noisy < 1000, noisy < 25000], ["A", "B"], "C"),
        "day": day,
        "mostly_weekday": np.where(r.random(N) < 0.97, day % 7, r.integers(0, 7, N)),
    })
    found, diag = _detect(df)
    assert found == {}
    # a near miss is recorded with its exception rate
    near = {m["column"]: m for m in diag["not_selected"]}
    assert 0.005 < near["mostly_weekday"]["exception_rate"] < 0.05


def test_low_cardinality_dependences_are_left_to_the_joint_model():
    r = np.random.default_rng(8)
    code = r.integers(1, 6, N)                          # 5 values
    flag = r.random(N) < 0.3
    df = pl.DataFrame({"code": code, "rate": np.array([0.0, 2.5, 5.0, 7.5, 10.0])[code - 1],
                       "flag": flag, "copy": flag, "z": r.normal(size=N)})
    assert _detect(df)[0] == {}


def test_thin_segments_and_rare_keys_are_not_stored():
    r = np.random.default_rng(9)
    value = np.round(r.uniform(0, 1000, N), 2)
    value[:4] = np.round(r.uniform(1000, 1100, 4), 2)        # four rows in a band of their own
    band = np.select([value < 300, value < 1000], ["low", "mid"], "top")
    df = pl.DataFrame({"value": value, "band": band, "z": r.normal(size=N)})
    found, _ = _detect(df)
    assert found["band"].expression == "step(value, 'low', 300, 'mid')"
    assert found["band"].exceptions == 4
    # under the strict policy (20 rows) a weekday held by 12 rows is left out of the table
    d = _dates(r)
    iso = pl.Series(d).dt.weekday().to_numpy()
    keep = (iso != 7) | (np.cumsum(iso == 7) <= 12)
    df = pl.DataFrame({"when": d[keep], "name": np.array(list("MTWRFSU"))[iso[keep] - 1]})
    cols = profile_structure(df, policy="strict")
    found = {f.column: f for f in detect_functions(df, cols, "strict")[0]}
    assert "'U'" not in found["name"].expression and found["name"].exceptions == 12
    found = {f.column: f for f in detect_functions(df, cols, "standard")[0]}
    assert "7, 'U'" in found["name"].expression and found["name"].exceptions == 0


def test_one_base_per_column_and_no_cycles():
    r = np.random.default_rng(10)
    d = _dates(r)
    s = pl.Series(d)
    day = (d - np.datetime64("1970-01-01")).astype(np.int64)
    df = pl.DataFrame({
        "when": d,
        "month": s.dt.month(),
        "quarter": s.dt.quarter(),                        # of the date, not of the month column
        "day": day,                                       # determines the date, and conversely
        "weekday": day % 7,
        "half_year": (day // 180) * 180,                  # a step of the day number
    })
    found, _ = _detect(df)
    assert found["month"].base == "when" and found["quarter"].base == "when"
    assert found["quarter"].expression == "quarter(when)"
    assert found["weekday"].base in ("when", "day")
    assert found["half_year"].base == "day" and found["half_year"].family == "step"
    assert "day" not in found and "when" not in found
    # a chain: the base may be computed, the order puts it first
    names = list(found)
    for f in found.values():
        if f.base in found:
            assert names.index(f.base) < names.index(f.column)
    # excluded columns are neither computed nor used
    # without the date, a month is no longer found as a step function of the day number:
    # each of its eleven breakpoints is cut in the gap between the segments' m-th most extreme
    # days (ADR-0031), so the rows of the last and first days of a month fall on either side,
    # more than the minimum of them in all (a measured cost of the fourth form)
    found, _ = _detect(df, exclude=["when"])
    assert {f.base for f in found.values()} == {"day"}
    assert "month" not in found and found["weekday"].family == "periodic"


def test_expressions_stay_within_the_grammars_length():
    r = np.random.default_rng(11)
    x = r.integers(0, 3000, 20000)
    df = pl.DataFrame({"x": x, "cell": x // 10})         # 300 segments: not a band
    found, _ = _detect(df)
    assert "cell" not in found
    df = pl.DataFrame({"x": x, "cell": x // 100})        # 30 segments
    found, _ = _detect(df)
    assert found["cell"].family == "step" and len(found["cell"].expression) <= MAX_LENGTH


@pytest.mark.parametrize("distinct", [5, 300, 4000])
def test_sort_free_majority_matches_the_sorted_one(distinct, monkeypatch):
    """``_majority_sorted`` (ADR-0024) gives exactly what ``_majority_along`` gives, ties
    between codes included, with the table and with its fallback."""
    from ectype.profiling import functional as fn

    r = np.random.default_rng(distinct)
    n = 5000
    x = r.integers(0, distinct, n).astype(float) * 0.5
    x[r.random(n) < 0.05] = np.nan
    codes = r.integers(0, 4, n).astype(np.int64)
    codes[r.random(n) < 0.05] = -1
    ok = np.isfinite(x) & (codes >= 0)
    rank = np.full(n, -1, dtype=np.int64)
    rank[np.isfinite(x)] = np.unique(x[np.isfinite(x)], return_inverse=True)[1].ravel()
    order = np.argsort(rank, kind="stable")
    want = fn._majority_along(x[ok], codes[ok])
    for cells in (fn._TABLE_CELLS, 0):
        monkeypatch.setattr(fn, "_TABLE_CELLS", cells)
        got = fn._majority_sorted(x, codes, rank, order, ok)
        for a, b in zip(want, got):
            assert np.array_equal(a, b)
