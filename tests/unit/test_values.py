"""Tests for ectype.io.values (coordinator-owned converters).

Known bugs are pinned with ``xfail(strict=True)`` so that they turn into failures once fixed.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.schema import ColumnSchema
from ectype.io import OTHER, category_codes, column_to_values, values_to_column
from ectype.types import LogicalType as L


def col(s: pl.Series, lt: L, **kw) -> ColumnSchema:
    return ColumnSchema(name=s.name, logical_type=lt, physical_dtype=str(s.dtype), **kw)


def roundtrip(s: pl.Series, lt: L, categories=None, **kw) -> tuple[np.ndarray, pl.Series]:
    c = col(s, lt, **kw)
    v = column_to_values(s, c, categories)
    assert v.dtype == np.float64
    assert v.shape == (len(s),)
    return v, values_to_column(v, c, categories)


def assert_same(a: pl.Series, b: pl.Series) -> None:
    assert a.name == b.name
    assert a.dtype == b.dtype, (a.dtype, b.dtype)
    assert a.to_list() == b.to_list()


# --- numeric -----------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt32])
def test_integer_roundtrip_with_nulls(dtype):
    s = pl.Series("n", [1, None, 5, 0], dtype=dtype)
    v, out = roundtrip(s, L.DISCRETE, integer_valued=True)
    assert np.isnan(v[1]) and v[2] == 5.0
    assert_same(out, s)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_float_roundtrip_with_nulls(dtype):
    s = pl.Series("x", [1.5, None, -2.25], dtype=dtype)
    _, out = roundtrip(s, L.CONTINUOUS)
    assert_same(out, s)


def test_integer_rounding_on_decode():
    c = ColumnSchema(name="n", logical_type=L.DISCRETE, physical_dtype="Int64",
                     integer_valued=True)
    out = values_to_column(np.array([1.4, 2.6, np.nan, -0.4, -1.6]), c)
    assert out.dtype == pl.Int64
    assert out.to_list() == [1, 3, None, 0, -2]


def test_integer_valued_float_column_rounds_to_whole_numbers():
    c = ColumnSchema(name="n", logical_type=L.DISCRETE, physical_dtype="Float64",
                     integer_valued=True, decimals=2)
    assert values_to_column(np.array([1.44, 2.5001]), c).to_list() == [1.0, 3.0]


def test_decimal_rounding_on_decode():
    c = ColumnSchema(name="x", logical_type=L.CONTINUOUS, physical_dtype="Float64", decimals=1)
    out = values_to_column(np.array([1.44, 2.66, np.nan, -0.04]), c)
    assert out.to_list() == [1.4, 2.7, None, -0.0]
    c2 = c.model_copy(update={"decimals": 0})
    assert values_to_column(np.array([1.6]), c2).to_list() == [2.0]


def test_no_decimals_keeps_full_precision():
    c = ColumnSchema(name="x", logical_type=L.CONTINUOUS, physical_dtype="Float64")
    assert values_to_column(np.array([np.pi]), c).to_list() == [np.pi]


def test_boolean_source_as_numeric():
    s = pl.Series("b", [True, False, None])
    c = ColumnSchema(name="b", logical_type=L.DISCRETE, physical_dtype="Int8")
    np.testing.assert_array_equal(column_to_values(s, c), [1.0, 0.0, np.nan])


def test_empty_and_all_null():
    c = ColumnSchema(name="n", logical_type=L.DISCRETE, physical_dtype="Int64",
                     integer_valued=True)
    assert len(values_to_column(np.array([]), c)) == 0
    out = values_to_column(np.array([np.nan, np.nan]), c)
    assert out.dtype == pl.Int64 and out.null_count() == 2


# --- booleans ----------------------------------------------------------------------------------


def test_boolean_without_categories():
    s = pl.Series("b", [True, None, False, True])
    v, out = roundtrip(s, L.BOOLEAN)
    np.testing.assert_array_equal(v, [1.0, np.nan, 0.0, 1.0])
    assert_same(out, s)


def test_boolean_with_categories():
    s = pl.Series("b", [True, None, False])
    cats = np.array(["False", "True"])
    v, out = roundtrip(s, L.BOOLEAN, categories=cats)
    np.testing.assert_array_equal(v, [1.0, np.nan, 0.0])
    assert_same(out, s)


def test_boolean_categories_as_bools():
    s = pl.Series("b", [True, False])
    np.testing.assert_array_equal(category_codes(s, np.array([False, True])), [1.0, 0.0])


def test_boolean_decode_rounds_codes():
    c = ColumnSchema(name="b", logical_type=L.BOOLEAN, physical_dtype="Boolean")
    assert values_to_column(np.array([0.9, 0.1, np.nan]), c).to_list() == [True, False, None]


def test_boolean_string_source_normalised():
    s = pl.Series("b", ["y", "n", None])
    np.testing.assert_array_equal(column_to_values(s, col(s, L.BOOLEAN)), [1.0, 0.0, np.nan])


# --- categoricals -------------------------------------------------------------------------------


def test_categorical_string_roundtrip():
    s = pl.Series("c", ["b", "a", None, "c", "a"])
    cats = np.array(["a", "b", "c"])
    v, out = roundtrip(s, L.CATEGORICAL, categories=cats)
    np.testing.assert_array_equal(v, [1.0, 0.0, np.nan, 2.0, 0.0])
    assert_same(out, s)


def test_categorical_other_bucket_is_last_code():
    s = pl.Series("c", ["a", "zz", None, "b", "yy"])
    cats = np.array(["a", "b", OTHER])
    v, out = roundtrip(s, L.CATEGORICAL, categories=cats)
    np.testing.assert_array_equal(v, [0.0, 2.0, np.nan, 1.0, 2.0])
    assert out.to_list() == ["a", OTHER, None, "b", OTHER]
    assert out.dtype == pl.String


def test_categorical_unknown_without_other_is_null():
    s = pl.Series("c", ["a", "zz"])
    v = column_to_values(s, col(s, L.CATEGORICAL), np.array(["a", "b"]))
    np.testing.assert_array_equal(v, [0.0, np.nan])


def test_categorical_polars_categorical_dtype():
    s = pl.Series("c", ["a", "zz", None, "b"]).cast(pl.Categorical)
    v, out = roundtrip(s, L.CATEGORICAL, categories=np.array(["a", "b", OTHER]))
    np.testing.assert_array_equal(v, [0.0, 2.0, np.nan, 1.0])
    assert out.dtype == pl.Categorical
    assert out.to_list() == ["a", OTHER, None, "b"]


def test_categorical_integer_source():
    s = pl.Series("c", [3, 1, None, 3], dtype=pl.Int16)
    v, out = roundtrip(s, L.CATEGORICAL, categories=np.array([1, 3]))
    np.testing.assert_array_equal(v, [1.0, 0.0, np.nan, 1.0])
    assert_same(out, s)


def test_categorical_decode_clips_out_of_range_codes():
    c = ColumnSchema(name="c", logical_type=L.CATEGORICAL, physical_dtype="String")
    out = values_to_column(np.array([-3.0, 0.6, 9.0, np.nan]), c, np.array(["a", "b"]))
    assert out.to_list() == ["a", "b", "b", None]


def test_categorical_requires_categories():
    s = pl.Series("c", ["a"])
    with pytest.raises(ValueError, match="categories required"):
        column_to_values(s, col(s, L.CATEGORICAL))
    with pytest.raises(ValueError, match="categories required"):
        values_to_column(np.array([0.0]), col(s, L.CATEGORICAL))


def test_category_codes_null_and_order():
    codes = category_codes(pl.Series(["z", None, "x"]), np.array(["x", "y", "z"]))
    np.testing.assert_array_equal(codes, [2.0, np.nan, 0.0])


# --- dates and datetimes -------------------------------------------------------------------------


def test_date_roundtrip_with_nulls_and_pre_epoch():
    s = pl.Series("d", [dt.date(1960, 1, 2), None, dt.date(2024, 2, 29), dt.date(1970, 1, 1)])
    v, out = roundtrip(s, L.DATETIME, datetime_unit="d", is_date=True)
    np.testing.assert_array_equal(v, [-3652.0, np.nan, 19782.0, 0.0])
    assert_same(out, s)


def test_date_decode_rounds_fractional_days():
    c = ColumnSchema(name="d", logical_type=L.DATETIME, physical_dtype="Date",
                     datetime_unit="d", is_date=True)
    out = values_to_column(np.array([0.4, 0.6, np.nan]), c)
    assert out.to_list() == [dt.date(1970, 1, 1), dt.date(1970, 1, 2), None]


def test_datetime_us_roundtrip():
    s = pl.Series("t", [dt.datetime(2020, 1, 1, 1, 2, 3, 456789), None,
                        dt.datetime(1950, 6, 1)])
    v, out = roundtrip(s, L.DATETIME, datetime_unit="us")
    assert v[0] == 1_577_840_523_456_789.0  # epoch microseconds, exact in float64
    assert_same(out, s)


@pytest.mark.parametrize("tz", ["UTC", "Europe/Berlin", "America/New_York"])
def test_datetime_with_timezone_roundtrip(tz):
    s = pl.Series("t", [dt.datetime(2020, 7, 1, 12), None, dt.datetime(2021, 1, 1)]
                  ).dt.replace_time_zone(tz)
    v, out = roundtrip(s, L.DATETIME, datetime_unit="us", timezone=tz)
    expected = s.dt.convert_time_zone("UTC").dt.replace_time_zone(None).cast(pl.Int64)
    np.testing.assert_array_equal(v[[0, 2]], expected.to_numpy()[[0, 2]].astype(float))
    assert_same(out, s)


def test_datetime_ms_source_values_preserved():
    s = pl.Series("t", [dt.datetime(2020, 1, 1, 0, 0, 0, 123000), None]).cast(pl.Datetime("ms"))
    v, out = roundtrip(s, L.DATETIME, datetime_unit="us")
    assert v[0] == 1_577_836_800_123_000.0  # values are in microseconds regardless of source unit
    assert out.to_list() == s.to_list()


@pytest.mark.parametrize("unit", ["ms", "ns"])
def test_datetime_source_unit_restored(unit):
    s = pl.Series("t", [dt.datetime(2020, 1, 1), None]).cast(pl.Datetime(unit))
    _, out = roundtrip(s, L.DATETIME, datetime_unit="us")
    assert out.dtype == s.dtype


def test_datetime_null_decode():
    c = ColumnSchema(name="t", logical_type=L.DATETIME, datetime_unit="us", timezone="UTC",
                     physical_dtype="Datetime(time_unit='us', time_zone='UTC')")
    out = values_to_column(np.array([np.nan, 0.0]), c)
    assert out.to_list()[0] is None
    assert out.to_list()[1] == dt.datetime(1970, 1, 1, tzinfo=dt.UTC)


# --- known bugs -------------------------------------------------------------------------------


def test_decimal_dtype_roundtrip():
    s = pl.Series("x", [1.25, None, 3.5]).cast(pl.Decimal(10, 2))
    _, out = roundtrip(s, L.CONTINUOUS, decimals=2)
    assert out.cast(pl.Float64).to_list() == [1.25, None, 3.5]


def test_enum_dtype_roundtrip():
    s = pl.Series("c", ["a", "b", None]).cast(pl.Enum(["a", "b"]))
    _, out = roundtrip(s, L.CATEGORICAL, categories=np.array(["a", "b"]))
    assert out.to_list() == ["a", "b", None]


def test_integer_categorical_other_not_null():
    s = pl.Series("c", [1, 7, 2])
    _, out = roundtrip(s, L.CATEGORICAL, categories=np.array(["1", "2", OTHER]))
    assert out.null_count() == 0


def test_float_categorical_codes():
    codes = category_codes(pl.Series([1.0, 2.0]), np.array(["1", "2"]))
    np.testing.assert_array_equal(codes, [0.0, 1.0])


# ---------------------------------------------------------------------------------------------
# Review regressions (format review, finding 11)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("dtype", "lo", "hi"), [
    ("UInt8", 0, 255), ("Int8", -128, 127), ("Int16", -32768, 32767), ("UInt32", 0, 2**32 - 1),
])
def test_out_of_range_integers_saturate_instead_of_null(dtype, lo, hi):
    c = ColumnSchema(name="u", logical_type=L.DISCRETE, physical_dtype=dtype, integer_valued=True)
    out = values_to_column(np.array([-1e12, 1e12, 7.0, np.nan]), c)
    assert out.dtype == getattr(pl, dtype)
    assert out.to_list() == [lo, hi, 7, None]


def test_int64_extremes_saturate():
    c = ColumnSchema(name="i", logical_type=L.DISCRETE, physical_dtype="Int64",
                     integer_valued=True)
    out = values_to_column(np.array([-1e30, 1e30]), c)
    assert out.null_count() == 0
    assert out[0] == -(2**63) and out[1] > 2**62


def test_in_range_integer_decoding_unchanged():
    c = ColumnSchema(name="i", logical_type=L.CONTINUOUS, physical_dtype="Int32")
    # not integer_valued: the cast truncates, as before
    assert values_to_column(np.array([3.6, -3.6]), c).to_list() == [3, -3]


@pytest.mark.parametrize(("labels", "cats"), [
    (("N", "Y"), ["N", "Y"]),
    (("No", "Yes"), ["No", "Yes"]),
    (("false", "true"), ["false", "true"]),
    (("F", "T"), ["F", "T"]),
    (("N", "Y"), ["False", "True"]),        # canonical labels in the marginal
])
def test_string_boolean_decodes_to_source_labels(labels, cats):
    c = ColumnSchema(name="b", logical_type=L.BOOLEAN, physical_dtype="String",
                     bool_labels=labels)
    out = values_to_column(np.array([0.0, 1.0, np.nan, 1.0]), c, np.array(cats))
    assert out.dtype == pl.String
    assert out.to_list() == [labels[0], labels[1], None, labels[1]]
    # and it encodes back to the same codes
    back = column_to_values(out, c, np.array(cats))
    np.testing.assert_array_equal(back, [0.0, 1.0, np.nan, 1.0])


def test_string_boolean_labels_without_categories():
    c = ColumnSchema(name="b", logical_type=L.BOOLEAN, physical_dtype="String",
                     bool_labels=("N", "Y"))
    assert values_to_column(np.array([1.0, 0.0, np.nan]), c).to_list() == ["Y", "N", None]


def test_categorical_physical_boolean_labels():
    c = ColumnSchema(name="b", logical_type=L.BOOLEAN, physical_dtype="Categorical",
                     bool_labels=("no", "yes"))
    out = values_to_column(np.array([0.0, 1.0]), c, np.array(["no", "yes"]))
    assert out.dtype == pl.Categorical and out.to_list() == ["no", "yes"]


@pytest.mark.parametrize("cats", [["N", "Y"], ["No", "Yes"], ["F", "T"], ["false", "true"]])
def test_boolean_without_labels_uses_case_insensitive_truth(cats):
    c = ColumnSchema(name="b", logical_type=L.BOOLEAN, physical_dtype="String")
    out = values_to_column(np.array([0.0, 1.0, np.nan]), c, np.array(cats))
    assert out.dtype == pl.Boolean
    assert out.to_list() == [False, True, None]


def test_integer_coded_boolean_unchanged():
    c = ColumnSchema(name="b", logical_type=L.BOOLEAN, physical_dtype="Int64")
    out = values_to_column(np.array([0.0, 1.0, np.nan]), c, np.array(["0", "1"]))
    assert out.dtype == pl.Int64 and out.to_list() == [0, 1, None]


def test_bool_labels_survive_json_roundtrip():
    c = ColumnSchema(name="b", logical_type=L.BOOLEAN, physical_dtype="String",
                     bool_labels=("N", "Y"))
    assert ColumnSchema.model_validate_json(c.model_dump_json()).bool_labels == ("N", "Y")
    assert ColumnSchema(name="b", logical_type=L.BOOLEAN,
                        physical_dtype="Boolean").bool_labels is None


def test_float_categorical_nan_is_null_whatever_the_values():
    from ectype.io.values import category_labels

    s1 = pl.Series("k", [0.5, float("nan"), None])
    s2 = pl.Series("k", [1.0, float("nan"), None])
    assert category_labels(s1).to_list() == ["0.5", None, None]
    assert category_labels(s2).to_list() == ["1", None, None]
    assert category_labels(pl.Series("k", [float("nan")])).to_list() == [None]
