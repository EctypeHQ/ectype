from __future__ import annotations

import datetime as dt
import math

import polars as pl
import pytest

from ectype.errors import ExpressionError
from ectype.fingerprint.expressions import (
    MAX_DEPTH,
    MAX_LENGTH,
    Binary,
    Call,
    Column,
    InList,
    Literal,
    Unary,
    check,
    evaluate,
    parse,
    referenced_columns,
    to_polars,
    unparse,
)
from ectype.fingerprint.schema import ColumnSchema
from ectype.types import LogicalType


def _col(name: str, lt: LogicalType, dtype: str, **kw) -> ColumnSchema:
    return ColumnSchema(name=name, logical_type=lt, physical_dtype=dtype, **kw)


COLUMNS = {
    "x": _col("x", LogicalType.CONTINUOUS, "Float64"),
    "n": _col("n", LogicalType.DISCRETE, "Int64"),
    "flag": _col("flag", LogicalType.BOOLEAN, "Boolean"),
    "cat": _col("cat", LogicalType.CATEGORICAL, "String"),
    "s": _col("s", LogicalType.STRING, "String"),
    "d": _col("d", LogicalType.DATETIME, "Date", is_date=True, datetime_unit="d"),
    "t": _col("t", LogicalType.DATETIME, "Datetime(time_unit='us', time_zone=None)", datetime_unit="us"),
    "weird name": _col("weird name", LogicalType.CONTINUOUS, "Float64"),
}


@pytest.fixture
def df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "x": [1.5, -2.0, None, 4.0],
            "n": [3, 0, 7, None],
            "flag": [True, False, None, True],
            "cat": ["a", "b", "a", None],
            "s": ["foo", "bar", "baz", "qux"],
            "d": [dt.date(2020, 1, 31), dt.date(2021, 6, 15), None, dt.date(2019, 12, 1)],
            "t": [
                dt.datetime(2020, 2, 1, 12),
                dt.datetime(2021, 6, 15),
                dt.datetime(2020, 1, 1),
                None,
            ],
            "weird name": [1.0, 2.0, 3.0, 4.0],
        }
    )


def ev(text: str, df: pl.DataFrame) -> list:
    return evaluate(text, df).to_list()


# ------------------------------------------------------------------------------------------
# Parsing: atoms
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1", Literal(1, "int")),
        ("1.5", Literal(1.5, "float")),
        (".5", Literal(0.5, "float")),
        ("1e3", Literal(1000.0, "float")),
        ("2.5E-2", Literal(0.025, "float")),
        ("'abc'", Literal("abc", "str")),
        ('"abc"', Literal("abc", "str")),
        (r"'it\'s'", Literal("it's", "str")),
        (r'"a\"b\\c\n"', Literal('a"b\\c\n', "str")),
        ("true", Literal(True, "bool")),
        ("false", Literal(False, "bool")),
        ("null", Literal(None, "null")),
        ("x", Column("x")),
        ("_a1", Column("_a1")),
        ("`weird name`", Column("weird name")),
        ("`a``b`", Column("a`b")),
        ("`and`", Column("and")),
        ("year", Column("year")),
    ],
)
def test_atoms(text, expected):
    assert parse(text) == expected


def test_literal_kinds_are_distinct():
    assert parse("1") != parse("1.0")
    assert parse("1") != parse("true")
    assert parse("0") != parse("false")


def test_whitespace_ignored():
    assert parse("  a\t+\n b ") == parse("a+b")


# ------------------------------------------------------------------------------------------
# Parsing: precedence and associativity
# ------------------------------------------------------------------------------------------


def B(op, left, right):
    return Binary(op, left, right)


a, b, c = Column("a"), Column("b"), Column("c")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a + b * c", B("+", a, B("*", b, c))),
        ("a * b + c", B("+", B("*", a, b), c)),
        ("a - b - c", B("-", B("-", a, b), c)),
        ("a / b % c", B("%", B("/", a, b), c)),
        ("-a * b", B("*", Unary("-", a), b)),
        ("--a", Unary("-", Unary("-", a))),
        ("a - -b", B("-", a, Unary("-", b))),
        ("(a + b) * c", B("*", B("+", a, b), c)),
        ("a + b < c", B("<", B("+", a, b), c)),
        ("not a == b", Unary("not", B("==", a, b))),
        ("not a and b", B("and", Unary("not", a), b)),
        ("a and b or c", B("or", B("and", a, b), c)),
        ("a or b and c", B("or", a, B("and", b, c))),
        ("a or b implies c", B("implies", B("or", a, b), c)),
        ("a implies b implies c", B("implies", a, B("implies", b, c))),
        ("(a implies b) implies c", B("implies", B("implies", a, b), c)),
        ("not not a", Unary("not", Unary("not", a))),
        ("a + 1 in [1, 2]", InList(B("+", a, Literal(1, "int")), (Literal(1, "int"), Literal(2, "int")))),
        ("not a in ['x']", Unary("not", InList(a, (Literal("x", "str"),)))),
        ("a in [-1, -2.5, 'z', true]", InList(a, (Literal(-1, "int"), Literal(-2.5, "float"), Literal("z", "str"), Literal(True, "bool")))),
        ("abs(a - b)", Call("abs", (B("-", a, b),))),
        ("min(a, b, c)", Call("min", (a, b, c))),
        ("round(a, 2)", Call("round", (a, Literal(2, "int")))),
    ],
)
def test_precedence(text, expected):
    assert parse(text) == expected


@pytest.mark.parametrize(
    ("text", "op"),
    [("a == b", "=="), ("a != b", "!="), ("a < b", "<"), ("a <= b", "<="), ("a > b", ">"), ("a >= b", ">=")],
)
def test_comparison_operators(text, op):
    assert parse(text) == Binary(op, a, b)


def test_positions_recorded():
    node = parse("a + foo_bar * 2")
    assert node.pos == 2
    assert node.right.left.pos == 4
    assert node.right.right.pos == 14


def test_nodes_are_immutable():
    node = parse("a + b")
    with pytest.raises(AttributeError):
        node.op = "-"  # type: ignore[misc]
    assert hash(node) == hash(parse("a+b"))


# ------------------------------------------------------------------------------------------
# Parse errors
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "pos", "fragment"),
    [
        ("", 0, "empty"),
        ("   ", 3, "empty"),
        ("a +", 3, "end of expression"),
        ("a b", 2, "unexpected"),
        ("(a + b", 6, "')'"),
        ("a + b)", 5, "unexpected"),
        ("a = 1", 2, "'=='"),
        ("a $ 1", 2, "unexpected character"),
        ("'abc", 0, "unterminated string"),
        ("`abc", 0, "unterminated backquoted"),
        ("``", 0, "empty column"),
        (r"'\q'", 1, "escape"),
        ("1e", 1, "exponent"),
        ("12abc", 2, "after number"),
        ("foo(1)", 0, "unknown function 'foo'"),
        ("abs()", 0, "takes 1"),
        ("abs(1, 2)", 0, "takes 1"),
        ("min(1)", 0, "at least 2"),
        ("round(a, 1, 2)", 0, "1 to 2"),
        ("date_diff_days(a)", 0, "takes 2"),
        ("round(a, b)", 9, "integer literal"),
        ("round(a, 1.5)", 9, "integer literal"),
        ("round(a, 99)", 9, "integer literal"),
        ("a < b < c", 6, "chained"),
        ("a == b in [1]", 7, "chained"),
        ("a in 1", 5, "'['"),
        ("a in []", 6, "empty"),
        ("a in [b]", 6, "literals"),
        ("a in [-b]", 7, "literals"),
        ("a in [1, 2", 10, "']'"),
        ("abs(1", 5, "')'"),
        ("not", 3, "end of expression"),
        ("a and", 5, "end of expression"),
        ("implies a", 0, "unexpected 'implies'"),
    ],
)
def test_parse_errors(text, pos, fragment):
    with pytest.raises(ExpressionError) as info:
        parse(text)
    assert info.value.position == pos
    assert fragment in str(info.value)
    assert f"position {pos}" in str(info.value)


def test_parse_rejects_non_string():
    with pytest.raises(ExpressionError):
        parse(42)  # type: ignore[arg-type]


def test_max_length():
    ok = "a + " * ((MAX_LENGTH - 1) // 4) + "a"
    assert len(ok) <= MAX_LENGTH
    with pytest.raises(ExpressionError, match="nesting"):
        parse(ok)  # long left-deep chain exceeds the depth limit
    with pytest.raises(ExpressionError, match="limit is 2000"):
        parse("a" * (MAX_LENGTH + 1))
    assert parse("a" * MAX_LENGTH) == Column("a" * MAX_LENGTH)


def test_max_depth_parentheses():
    deep_ok = "(" * (MAX_DEPTH - 1) + "a" + ")" * (MAX_DEPTH - 1)
    assert parse(deep_ok) == Column("a")
    with pytest.raises(ExpressionError, match="nesting"):
        parse("(" * (MAX_DEPTH + 1) + "a" + ")" * (MAX_DEPTH + 1))


@pytest.mark.parametrize(
    "text",
    [
        "-" * (MAX_DEPTH + 2) + "a",
        "not " * (MAX_DEPTH + 2) + "a",
        " + ".join(["a"] * (MAX_DEPTH + 2)),
        " implies ".join(["a"] * (MAX_DEPTH + 2)),
        "abs(" * (MAX_DEPTH + 2) + "a" + ")" * (MAX_DEPTH + 2),
    ],
)
def test_max_depth_other_constructs(text):
    with pytest.raises(ExpressionError, match="nesting"):
        parse(text)


def test_depth_at_limit_ok():
    text = " + ".join(["a"] * MAX_DEPTH)  # AST depth MAX_DEPTH
    assert referenced_columns(text) == {"a"}


# ------------------------------------------------------------------------------------------
# referenced_columns and unparse
# ------------------------------------------------------------------------------------------


def test_referenced_columns():
    assert referenced_columns("a + `b c` > abs(d) and e in [1] or coalesce(f, 'g') == 1") == {
        "a",
        "b c",
        "d",
        "e",
        "f",
    }
    assert referenced_columns(parse("1 + 2")) == set()
    assert referenced_columns(parse("year(year)")) == {"year"}


@pytest.mark.parametrize(
    "text",
    [
        "a + b * c",
        "(a + b) * c",
        "a - (b - c)",
        "a / (b * c)",
        "-(a + b)",
        "- -a",
        "not (a and b)",
        "(not a) == b",
        "(a implies b) implies c",
        "a implies b implies c",
        "(a or b) and c",
        "(a < b) == (c < d)",
        "(a in [1]) in [true]",
        "`we ird` + `x``y` + `and`",
        "'it\\'s \\\\ \"q\"\\n'",
        "round(a, 2) + min(a, b, 3) * coalesce(a, null)",
        "a in [-1, 2.5, 'x', false]",
        "1e-05 + 3.0",
    ],
)
def test_unparse_roundtrip(text):
    node = parse(text)
    assert parse(unparse(node)) == node
    assert unparse(parse(unparse(node))) == unparse(node)


def test_unparse_minimal_parens():
    assert unparse("((a + (b * c)))") == "a + b * c"
    assert unparse("(a - b) - c") == "a - b - c"
    assert unparse("a implies (b implies c)") == "a implies b implies c"


# ------------------------------------------------------------------------------------------
# check
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "x + n * 2 > 0",
        "-x < 0 implies flag",
        "cat == 'a' or cat in ['b', 'c']",
        "s != 'foo'",
        "s < 'm'",
        "d >= '2020-01-01' and t < '2021-01-01T00:00:00'",
        "d < t",
        "year(d) == 2020 and month(t) <= 6 and day(d) > 1",
        "date_diff_days(t, d) >= 0",
        "is_null(cat) or is_not_null(s)",
        "coalesce(x, n, 0) >= 0",
        "coalesce(cat, 'missing') == 'a'",
        "min(x, n) <= max(x, 1)",
        "min(d, t) <= t",
        "abs(x) + floor(x) + ceil(x) + log(x) + exp(x) + sqrt(x) + round(x) + round(x, 1) > 0",
        "x % 2 == 1 and n / 3 > 1",
        "`weird name` > 0",
        "flag == true",
        "not flag",
        "x + null > 0",
        "null and flag",
    ],
)
def test_check_valid(text):
    node = check(text, COLUMNS)
    assert node == parse(text)


@pytest.mark.parametrize(
    ("text", "pos", "fragment"),
    [
        ("cat + 1 > 0", 0, "arithmetic on categorical column 'cat'"),
        ("1 + s", 4, "arithmetic on string column 's'"),
        ("-cat", 1, "arithmetic on categorical"),
        ("abs(s)", 4, "arithmetic on string"),
        ("'a' * 2", 0, "arithmetic on string value"),
        ("d + 1", 0, "date column 'd'"),
        ("flag * 2", 0, "boolean column 'flag'"),
        ("missing > 1", 0, "unknown column 'missing'"),
        ("x > 0 and `nope`", 10, "unknown column 'nope'"),
        ("frobnicate(x)", 0, "unknown function"),
        ("sqrt(x, 2)", 0, "takes 1"),
        ("x and flag", 0, "'and' expects bool"),
        ("flag or 1", 8, "'or' expects bool"),
        ("x implies flag", 0, "'implies' expects bool"),
        ("not x", 4, "'not' expects bool"),
        ("x == 'a'", 5, "cannot compare"),
        ("s == 1", 5, "cannot compare"),
        ("flag == 1", 8, "cannot compare"),
        ("flag < true", 0, "ordering comparison"),
        ("x == null", 5, "always null"),
        ("null != x", 0, "always null"),
        ("d > 'not a date'", 4, "not an ISO date"),
        ("t in ['2020-13-45']", 6, "not an ISO date"),
        ("x in [1, 'a']", 9, "cannot compare"),
        ("cat in [null]", 8, "null is not allowed"),
        ("year(x) > 1", 5, "year() expects date or datetime"),
        ("date_diff_days(d, x)", 18, "date_diff_days() expects"),
        ("min(s, 'a') == 'a'", 4, "min() expects numeric"),
        ("coalesce(x, 'a') > 0", 12, "same type"),
        ("coalesce(d, 1) > 0", 12, "same type"),
        # categorical labels vs numbers (review finding 7): a check error, not a runtime one
        ("cat == 1", 7, "cannot compare categorical column 'cat' with numeric"),
        ("cat in [10, 20]", 8, "cannot compare categorical column 'cat'"),
        ("coalesce(cat, 0) == 'a'", 14, "same type"),
    ],
)
def test_check_errors(text, pos, fragment):
    with pytest.raises(ExpressionError) as info:
        check(text, COLUMNS)
    assert fragment in str(info.value)
    assert info.value.position == pos


def test_check_accepts_node():
    node = parse("x > 1")
    assert check(node, COLUMNS) is node  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------


def test_arithmetic(df):
    assert ev("x + 1", df) == [2.5, -1.0, None, 5.0]
    assert ev("n * 2 - 1", df) == [5, -1, 13, None]
    assert ev("n / 2", df) == [1.5, 0.0, 3.5, None]
    assert ev("-x", df) == [-1.5, 2.0, None, -4.0]
    assert ev("n % 2", df) == [1, 0, 1, None]
    assert ev("-7 % 3", df) == [2, 2, 2, 2]  # floored modulo, like Python
    assert ev("2 + 3 * 4", df) == [14] * 4


def test_division_by_zero(df):
    out = ev("x / 0", df)
    assert out[0] == math.inf and out[1] == -math.inf and out[2] is None
    assert ev("n % 0", df) == [None, None, None, None]
    assert math.isnan(ev("0.0 / 0", df)[0])


def test_comparisons_and_null(df):
    assert ev("x > 0", df) == [True, False, None, True]
    assert ev("n == 0", df) == [False, True, False, None]
    assert ev("n != 0", df) == [True, False, True, None]
    assert ev("x <= 1.5", df) == [True, True, None, False]
    assert ev("x >= 4", df) == [False, False, None, True]
    assert ev("x < n", df) == [True, True, None, None]
    assert ev("s > 'bar'", df) == [True, False, True, True]


def test_logic_kleene(df):
    assert ev("flag and x > 0", df) == [True, False, None, True]
    assert ev("flag or x > 0", df) == [True, False, None, True]
    assert ev("not flag", df) == [False, True, None, False]
    assert ev("flag implies x > 2", df) == [False, True, None, True]
    assert ev("false and null", df) == [False] * 4
    assert ev("true or null", df) == [True] * 4
    assert ev("null implies true", df) == [True] * 4


def test_in(df):
    assert ev("cat in ['a']", df) == [True, False, True, None]
    assert ev("n in [0, 7]", df) == [False, True, True, None]
    assert ev("x in [-2, 4.0]", df) == [False, True, None, True]
    assert ev("not cat in ['a']", df) == [False, True, False, None]


def test_categorical_dtype(df):
    df2 = df.with_columns(pl.col("cat").cast(pl.Categorical))
    assert ev("cat == 'a'", df2) == [True, False, True, None]
    assert ev("cat in ['b']", df2) == [False, True, False, None]
    with pytest.raises(ExpressionError, match="arithmetic on categorical"):
        evaluate("cat + 1", df2)


def test_functions(df):
    assert ev("abs(x)", df) == [1.5, 2.0, None, 4.0]
    assert ev("round(x / 4, 2)", df) == [0.38, -0.5, None, 1.0]
    assert ev("round(n)", df) == [3.0, 0.0, 7.0, None]
    assert ev("floor(x)", df) == [1.0, -2.0, None, 4.0]
    assert ev("ceil(x)", df) == [2.0, -2.0, None, 4.0]
    assert ev("min(x, n)", df) == [1.5, -2.0, 7.0, 4.0]  # horizontal min skips nulls
    assert ev("max(x, n, 5)", df) == [5.0, 5.0, 7.0, 5.0]
    assert ev("coalesce(x, n, -1)", df) == [1.5, -2.0, 7.0, 4.0]
    assert ev("coalesce(cat, 'none')", df) == ["a", "b", "a", "none"]
    assert ev("is_null(x)", df) == [False, False, True, False]
    assert ev("is_not_null(n)", df) == [True, True, True, False]
    assert ev("sqrt(4)", df) == [2.0] * 4
    assert ev("exp(0) + log(1)", df) == [1.0] * 4
    assert math.isnan(ev("sqrt(x)", df)[1])


def test_date_functions(df):
    assert ev("year(d)", df) == [2020, 2021, None, 2019]
    assert ev("month(d)", df) == [1, 6, None, 12]
    assert ev("day(t)", df) == [1, 15, 1, None]
    assert ev("year(t) * 100 + month(t)", df) == [202002, 202106, 202001, None]
    assert ev("date_diff_days(t, d)", df) == [1.5, 0.0, None, None]
    assert ev("date_diff_days(d, d)", df) == [0.0, 0.0, None, 0.0]
    assert ev("d >= '2020-01-01'", df) == [True, True, None, False]
    assert ev("t < '2020-06-01 00:00:00'", df) == [True, False, True, None]
    assert ev("d in ['2019-12-01', '2021-06-15']", df) == [False, True, None, True]
    assert ev("d < t", df) == [True, False, None, None]


def test_weird_column_name(df):
    assert ev("`weird name` * 2", df) == [2.0, 4.0, 6.0, 8.0]


def test_evaluate_errors(df):
    with pytest.raises(ExpressionError, match="unknown column 'zzz'"):
        evaluate("zzz + 1", df)
    with pytest.raises(ExpressionError, match="arithmetic on string"):
        evaluate("s * 2", df)


def test_evaluate_scalar_broadcast_and_name(df):
    out = evaluate("1 + 1", df)
    assert out.name == "result"
    assert out.len() == df.height
    assert evaluate("1", df.head(0)).len() == 0


def test_to_polars_without_columns(df):
    expr = to_polars("x * 2 + n")
    assert isinstance(expr, pl.Expr)
    assert df.select(expr).to_series().to_list() == [6.0, -4.0, None, None]
    with pytest.raises(ExpressionError, match="arithmetic on string value"):
        to_polars("'a' + 1")


def test_to_polars_with_columns(df):
    expr = to_polars(parse("d > '2020-01-01' and cat == 'a'"), COLUMNS)
    assert df.select(expr).to_series().to_list() == [True, False, None, False]
    with pytest.raises(ExpressionError, match="unknown column"):
        to_polars("nope > 1", COLUMNS)


def test_to_polars_in_lazy_filter(df):
    lf = df.lazy().filter(to_polars("n > 0 and x > 0", COLUMNS))
    assert lf.collect().height == 1


def test_error_message_has_caret():
    with pytest.raises(ExpressionError) as info:
        parse("a + * b")
    msg = str(info.value)
    assert "position 4" in msg
    assert "\n  a + * b\n      ^" in msg


# ---------------------------------------------------------------------------------------------
# Review regressions (format review, findings 2 and 7)
# ---------------------------------------------------------------------------------------------


def test_unsigned_arithmetic_does_not_wrap():
    u = pl.DataFrame({"a": pl.Series([3, 10], dtype=pl.UInt8),
                      "b": pl.Series([5, 2], dtype=pl.UInt8)})
    assert evaluate("a - b", u).to_list() == [-2, 8]
    assert evaluate("a - b >= 0", u).to_list() == [False, True]
    assert evaluate("-a < 0", u).to_list() == [True, True]
    assert evaluate("a * b", u.with_columns(pl.lit(200, pl.UInt8).alias("a"))).to_list() \
        == [1000, 400]
    assert evaluate("a / b", u).to_list() == [0.6, 5.0]
    assert evaluate("min(a, b) - max(a, b)", u).to_list() == [-2, -8]


def test_unsigned_arithmetic_with_schema():
    cols = {"start": _col("start", LogicalType.DISCRETE, "UInt8"),
            "end": _col("end", LogicalType.DISCRETE, "UInt8")}
    u = pl.DataFrame({"start": pl.Series([5, 1], dtype=pl.UInt8),
                      "end": pl.Series([3, 4], dtype=pl.UInt8)})
    expr = to_polars("end - start >= 0", cols)
    assert u.select(expr).to_series().to_list() == [False, True]


def test_unsigned_constraint_end_to_end():
    import numpy as np

    from ectype.generation.generator import generate
    from ectype.profiler import Profiler

    rng = np.random.default_rng(0)
    start = rng.integers(0, 50, 2000)
    df = pl.DataFrame({"start": pl.Series(start, dtype=pl.UInt8),
                       "end": pl.Series(start + rng.integers(0, 50, 2000), dtype=pl.UInt8)})
    fp = Profiler("standard", seed=0, constraints=["end - start >= 0"]).fit(df)
    out = generate(fp, 3000, seed=1)
    assert out.filter(pl.col("end").cast(pl.Int64) < pl.col("start").cast(pl.Int64)).height == 0


def test_categorical_vs_numeric_is_a_check_error_on_frames():
    c = pl.DataFrame({"k": pl.Series(["10", "20", "30"], dtype=pl.Categorical)})
    for text in ("k in [0, 1]", "k in [10, 20]", "k == 10"):
        with pytest.raises(ExpressionError, match="cannot compare categorical"):
            evaluate(text, c)
    assert evaluate("k in ['10', '20']", c).to_list() == [True, True, False]


def test_numeric_coded_categorical_compares_as_number():
    cols = {"k": _col("k", LogicalType.CATEGORICAL, "Int64")}
    check("k == 3 or k in [1, 2]", cols)
    with pytest.raises(ExpressionError):
        check("k == 'a'", cols)


def test_categorical_numeric_constraint_rejected_at_fit():
    import numpy as np

    from ectype.profiler import Profiler

    rng = np.random.default_rng(0)
    df = pl.DataFrame({"grade": pl.Series(rng.choice(["10", "20", "30"], 300)).cast(pl.Categorical),
                       "x": rng.normal(size=300)})
    with pytest.raises(Exception, match="cannot compare categorical"):
        Profiler(seed=0, constraints=["grade in [10, 20, 30]"]).fit(df)


def test_tz_aware_datetime_vs_naive_iso_literal():
    tz = pl.DataFrame({"ts": pl.Series([dt.datetime(2020, 1, 1, 12), dt.datetime(2019, 12, 31, 23, 30)])
                       .dt.replace_time_zone("Europe/Berlin")})
    assert evaluate("ts > '2020-01-01'", tz).to_list() == [True, False]
    # the literal is read in the column's zone: 00:30 Berlin == 23:30 UTC the day before
    assert evaluate("ts >= '2019-12-31T23:30:00'", tz).to_list() == [True, True]
    assert evaluate("ts in ['2020-01-01T12:00:00']", tz).to_list() == [True, False]
    cols = {"ts": _col("ts", LogicalType.DATETIME,
                       "Datetime(time_unit='us', time_zone='Europe/Berlin')",
                       datetime_unit="us", timezone="Europe/Berlin")}
    assert tz.select(to_polars("ts > '2020-01-01'", cols)).to_series().to_list() == [True, False]


def test_int_literal_outside_int64_is_an_expression_error():
    n = pl.DataFrame({"x": [1, None]})
    with pytest.raises(ExpressionError, match="int64 range"):
        parse("x < 9223372036854775808")
    with pytest.raises(ExpressionError, match="int64 range"):
        evaluate("x < 9223372036854775808", n)
    assert evaluate("x < 9223372036854775807", n).to_list() == [True, None]
    assert evaluate("x < 9.3e18", n).to_list() == [True, None]
    with pytest.raises(ExpressionError, match="int64 range"):
        to_polars(Binary("<", Column("x"), Literal(2**64, "int")))
