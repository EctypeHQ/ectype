"""Tests for profiling/structural.py."""

from __future__ import annotations

import datetime as dt
import uuid

import numpy as np
import polars as pl
import pytest

from ectype.errors import PolicyError, ProfilingError
from ectype.fingerprint.disclosure import POLICIES, clip_bounds
from ectype.profiling.structural import (
    CATEGORICAL_MAX_LEVELS,
    profile_structure,
    shape_signature,
)
from ectype.types import LogicalType, Role

N = 400


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _one(series: pl.Series, policy="standard", **kw):
    (col,) = profile_structure(pl.DataFrame([series]), policy=policy, **kw)
    return col


# --------------------------------------------------------------------------- frame-level


def test_column_order_and_names_preserved():
    df = pl.DataFrame({"z": [1.5, 2.5], "a": ["x", "y"], "m": [True, False]})
    out = profile_structure(df, policy="standard")
    assert [c.name for c in out] == ["z", "a", "m"]


def test_empty_frames_raise():
    with pytest.raises(ProfilingError):
        profile_structure(pl.DataFrame(), policy="standard")
    with pytest.raises(ProfilingError):
        profile_structure(pl.DataFrame({"a": pl.Series([], dtype=pl.Int64)}), policy="standard")


def test_duplicate_column_names_raise():
    class DupFrame(pl.DataFrame):
        @property
        def columns(self):
            return ["a", "a"]

    df = DupFrame({"a": [1, 2], "b": [3, 4]})
    with pytest.raises(ProfilingError, match="duplicate"):
        profile_structure(df, policy="standard")


def test_non_frame_raises():
    with pytest.raises(ProfilingError):
        profile_structure({"a": [1, 2]}, policy="standard")


def test_lazyframe_accepted_under_research():
    """A LazyFrame is accepted; under `research` the two decimals type the column as on 0.3.0."""
    out = profile_structure(pl.LazyFrame({"a": [1.5, 2.25]}), policy="research")
    assert [c.name for c in out] == ["a"]
    assert out[0].logical_type == LogicalType.CONTINUOUS


def test_lazyframe_accepted_under_standard():
    """A LazyFrame is accepted under `standard`: the fit returns and the column is there.

    The type is not asserted here: two filled rows are fewer than the minimum, and the family
    types such a column by its own rule for few rows (decimals of fewer than m rows are none).
    """
    out = profile_structure(pl.LazyFrame({"a": [1.5, 2.25]}), policy="standard")
    assert [c.name for c in out] == ["a"]


def test_unknown_policy_raises():
    with pytest.raises(PolicyError):
        profile_structure(pl.DataFrame({"a": [1.0]}), policy="nope")


# --------------------------------------------------------------------------- continuous


def test_continuous_float():
    v = _rng().normal(10, 2, N)
    col = _one(pl.Series("x", v))
    assert col.logical_type == LogicalType.CONTINUOUS
    assert col.role == Role.FEATURE
    assert col.physical_dtype == "Float64"
    assert not col.integer_valued
    assert col.decimals is None
    lo, hi = clip_bounds(v, POLICIES["standard"])
    assert (col.min_value, col.max_value) == (lo, hi)
    assert v.min() < col.min_value < col.max_value < v.max()


@pytest.mark.parametrize("d", [0, 1, 2, 3, 5])
def test_decimals_detected(d):
    v = np.round(_rng(d).uniform(0, 1000, N), d)
    if d == 0:
        v = v + 0.5  # keep the column non-integral; decimals is then 1
    col = _one(pl.Series("x", v))
    assert col.decimals == (1 if d == 0 else d)


def test_decimals_float_noise_tolerated():
    v = np.array([0.1 * i for i in range(N)]) + 0.3   # accumulates representation error
    assert _one(pl.Series("x", v)).decimals == 1


def test_research_policy_bounds_are_exact():
    v = _rng().normal(size=N)
    col = _one(pl.Series("x", v), policy="research")
    assert col.min_value == pytest.approx(v.min())
    assert col.max_value == pytest.approx(v.max())


def test_float32_and_nan_treated_as_null():
    v = _rng().normal(size=N).astype(np.float32)
    v[:40] = np.nan
    col = _one(pl.Series("x", v))
    assert col.logical_type == LogicalType.CONTINUOUS
    assert col.physical_dtype == "Float32"
    assert col.null_fraction == pytest.approx(0.1)
    assert col.nullable


# --------------------------------------------------------------------------- discrete


def test_discrete_integers_many_levels():
    v = _rng().poisson(60, N)
    col = _one(pl.Series("count", v))
    assert col.logical_type == LogicalType.DISCRETE
    assert col.role == Role.FEATURE
    assert col.integer_valued and col.decimals == 0
    assert col.physical_dtype == "Int64"
    assert col.min_value is not None and col.max_value is not None


def test_integral_float_is_discrete():
    v = _rng().integers(0, 500, N).astype(float)
    col = _one(pl.Series("amount", v))
    assert col.logical_type == LogicalType.DISCRETE
    assert col.integer_valued and col.decimals == 0


def test_unique_integers_without_evidence_stay_discrete():
    v = _rng().choice(np.arange(20_000, 9_000_000), N, replace=False)
    col = _one(pl.Series("income", v))
    assert col.logical_type == LogicalType.DISCRETE
    assert col.role == Role.FEATURE
    assert col.confidence <= 0.6
    assert any("identifier" in n for n in col.notes)


# --------------------------------------------------------------------------- categorical


def test_few_level_integer_is_discrete_with_override_hint():
    v = _rng().integers(1, 6, N)
    col = _one(pl.Series("grade", v))
    assert col.logical_type == LogicalType.DISCRETE
    assert any("override" in n for n in col.notes)
    assert col.integer_valued
    assert col.n_unique == 5


def test_integer_categorical_threshold_and_confidence():
    at = _one(pl.Series("x", np.arange(N) % CATEGORICAL_MAX_LEVELS))
    over = _one(pl.Series("x", np.arange(N) % (CATEGORICAL_MAX_LEVELS + 1)))
    few = _one(pl.Series("x", np.arange(N) % 3))
    assert at.logical_type == LogicalType.DISCRETE
    assert over.logical_type == LogicalType.DISCRETE
    assert few.logical_type == LogicalType.DISCRETE
    assert at.confidence <= 0.7 and few.confidence <= 0.7


def test_string_categorical():
    v = _rng().choice(["red", "green", "blue", "light blue"], N)
    col = _one(pl.Series("colour", v))
    assert col.logical_type == LogicalType.CATEGORICAL
    assert col.role == Role.FEATURE
    assert col.n_unique == 4
    assert col.min_value is None and col.decimals is None


def test_polars_categorical_and_enum_dtype():
    v = _rng().choice(["a", "b", "c"], N).tolist()
    cat = _one(pl.Series("c", v, dtype=pl.Categorical))
    enum = _one(pl.Series("e", v, dtype=pl.Enum(["a", "b", "c"])))
    assert cat.logical_type == LogicalType.CATEGORICAL
    assert cat.physical_dtype.startswith("Categorical")
    assert enum.logical_type == LogicalType.CATEGORICAL
    assert enum.physical_dtype.startswith("Enum")


def test_small_frame_unique_strings_are_categorical():
    col = _one(pl.Series("name", [f"n{i}" for i in range(30)]))
    assert col.logical_type == LogicalType.CATEGORICAL   # too few rows for an identifier


def test_empty_strings_are_a_category():
    v = ["", "a", "b", ""] * 50
    col = _one(pl.Series("s", v))
    assert col.logical_type == LogicalType.CATEGORICAL
    assert col.null_fraction == 0.0
    assert col.n_unique == 3


# --------------------------------------------------------------------------- boolean


@pytest.mark.parametrize("values, dtype", [
    ([True, False], pl.Boolean),
    ([0, 1], pl.Int64),
    ([0, 1], pl.UInt8),
    ([0.0, 1.0], pl.Float64),
    (["true", "false"], pl.String),
    (["True", "FALSE"], pl.String),
    (["yes", "no"], pl.String),
    (["Y", "N"], pl.String),
    (["y", "n"], pl.Categorical),
])
def test_boolean_detection(values, dtype):
    s = pl.Series("flag", values * (N // 2)).cast(dtype)
    col = _one(s)
    assert col.logical_type == LogicalType.BOOLEAN
    assert col.role == Role.FEATURE
    assert col.physical_dtype.split("(")[0] == str(dtype).split("(")[0]


@pytest.mark.parametrize("values", [["a", "b"], ["yes", "n"]])
def test_two_valued_non_boolean_is_categorical(values):
    col = _one(pl.Series("x", values * (N // 2)))
    assert col.logical_type == LogicalType.CATEGORICAL


# --------------------------------------------------------------------------- datetime


def test_date_column():
    start = dt.date(2020, 1, 1)
    v = [start + dt.timedelta(days=int(d)) for d in _rng().integers(0, 1000, N)]
    col = _one(pl.Series("d", v))
    assert col.logical_type == LogicalType.DATETIME
    assert col.datetime_unit == "d" and col.is_date and col.timezone is None
    epoch = (start - dt.date(1970, 1, 1)).days
    assert epoch <= col.min_value < col.max_value <= epoch + 1000


@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
def test_datetime_column_units_and_timezone(unit):
    base = dt.datetime(2021, 6, 1)
    v = [base + dt.timedelta(minutes=int(m)) for m in _rng().integers(0, 10**5, N)]
    s = pl.Series("ts", v).cast(pl.Datetime(unit)).dt.replace_time_zone("Europe/Berlin")
    col = _one(s, policy="research")
    assert col.logical_type == LogicalType.DATETIME
    assert col.datetime_unit == "us" and not col.is_date
    assert col.timezone == "Europe/Berlin"
    expected_min = s.min().timestamp() * 1e6
    assert col.min_value == pytest.approx(expected_min, rel=1e-9)


def test_iso_date_strings_parsed():
    v = [str(dt.date(2020, 1, 1) + dt.timedelta(days=int(d)))
         for d in _rng().integers(0, 2000, N)]
    col = _one(pl.Series("when", v))
    assert col.logical_type == LogicalType.DATETIME
    assert col.physical_dtype == "String"
    assert col.is_date and col.datetime_unit == "d"
    assert col.pattern == "%Y-%m-%d"
    assert col.confidence < 1.0
    assert any("ISO" in n for n in col.notes)


def test_iso_datetime_strings_parsed():
    v = [(dt.datetime(2020, 1, 1) + dt.timedelta(seconds=int(s))).isoformat()
         for s in _rng().integers(1, 10**7, N)]
    col = _one(pl.Series("when", v))
    assert col.logical_type == LogicalType.DATETIME
    assert col.datetime_unit == "us" and not col.is_date


def test_mostly_iso_strings_not_datetime():
    # two values that do not parse are fewer than the minimum: empty cells of a date column
    # (ADR-0031); ten or more that do not parse make it text
    v = [str(dt.date(2020, 1, 1) + dt.timedelta(days=i)) for i in range(N)]
    v[0] = "unknown"
    v[1] = "2020-02-30"
    assert _one(pl.Series("when", v)).logical_type == LogicalType.DATETIME
    v[2:10] = ["unknown"] * 8
    col = _one(pl.Series("when", v))
    assert col.logical_type != LogicalType.DATETIME
    assert any("ISO" in n for n in col.notes)


# --------------------------------------------------------------------------- identifiers


def test_monotone_integer_identifier():
    col = _one(pl.Series("row", np.arange(1000, 1000 + N)))
    assert col.role == Role.IDENTIFIER
    assert col.logical_type == LogicalType.DISCRETE
    assert "monotone" in col.notes[0]


def test_shuffled_dense_integer_identifier():
    col = _one(pl.Series("ref", _rng().permutation(N)))
    assert col.role == Role.IDENTIFIER
    assert "dense range" in col.notes[0]


def test_name_hint_lowers_threshold():
    v = np.concatenate([_rng().choice(10**9, N - 20, replace=False), np.full(20, 7)])
    # unique ratio ~0.95: below 0.98, above 0.9
    plain = _one(pl.Series("amount", v))
    hinted = _one(pl.Series("customerId", v))
    assert plain.role == Role.FEATURE
    assert hinted.role == Role.IDENTIFIER
    assert hinted.confidence < 1.0
    for name in ["id", "user_id", "UUID", "order key", "AccountID"]:
        assert _one(pl.Series(name, v)).role == Role.IDENTIFIER, name
    assert _one(pl.Series("valid", v)).role == Role.FEATURE
    assert _one(pl.Series("monkey", v)).role == Role.FEATURE


def test_fixed_width_integer_codes():
    v = _rng().choice(np.arange(10**7, 10**8), N, replace=False)
    assert _one(pl.Series("member", v)).role == Role.IDENTIFIER


def test_uuid_string_identifier():
    r = _rng()
    v = [str(uuid.UUID(bytes=r.bytes(16))) for _ in range(N)]
    col = _one(pl.Series("token", v))
    assert col.role == Role.IDENTIFIER
    assert col.logical_type == LogicalType.STRING
    # every UUID has a letter/digit shape of its own: no shape of fewer than the policy's
    # minimum of rows is stored (tests/statistical/test_shape_layout.py); research as before
    assert col.pattern is None
    old = _one(pl.Series("token", v), policy="research")
    assert old.pattern is not None and len(old.pattern) == 36
    assert old.pattern.count("-") == 4


def test_small_identifier_needs_min_rows():
    col = _one(pl.Series("id", np.arange(40)))
    assert col.role != Role.IDENTIFIER


def test_identifier_n_unique_coarsened():
    col = _one(pl.Series("id", np.arange(12_345)))
    assert col.role == Role.IDENTIFIER
    assert col.n_unique == 12_000
    exact = _one(pl.Series("id", np.arange(12_345)), policy="research")
    assert exact.n_unique == 12_345


# --------------------------------------------------------------------------- constant / null


@pytest.mark.parametrize("values, lt", [
    ([3, 3, None], LogicalType.DISCRETE),
    ([2.5, 2.5, 2.5], LogicalType.CONTINUOUS),
    (["x", None, "x"], LogicalType.CATEGORICAL),
    ([True, True, None], LogicalType.BOOLEAN),
    ([dt.date(2020, 1, 1)] * 3, LogicalType.DATETIME),
])
def test_constant(values, lt):
    # a value held by fewer than m rows is no constant (ADR-0031; restated with the
    # release review's word, 2026-11-28): the 3-row cases under research, and under standard the
    # same value on m - 1 rows and an empty cell (no constant) and on m rows (a constant)
    col = _one(pl.Series("k", values), policy="research")
    assert col.role == Role.CONSTANT
    assert col.logical_type == lt
    assert col.n_unique == 1
    v = next(x for x in values if x is not None)
    few = _one(pl.Series("k", [v] * 9 + [None]))
    assert few.role != Role.CONSTANT
    col = _one(pl.Series("k", [v] * 10))
    assert col.role == Role.CONSTANT
    assert col.logical_type == lt
    assert col.n_unique == 1


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Int32, pl.String, pl.Boolean, pl.Date])
def test_all_null_column(dtype):
    col = _one(pl.Series("n", [None] * 10, dtype=dtype))
    assert col.role == Role.CONSTANT
    assert col.null_fraction == 1.0 and col.nullable
    assert col.n_unique == 0
    assert "all values are null" in col.notes


def test_all_nan_float_is_all_null():
    col = _one(pl.Series("n", [np.nan] * 10))
    assert col.null_fraction == 1.0 and col.role == Role.CONSTANT


def test_null_fraction_and_nullable():
    v = _rng().normal(size=N).tolist()
    for i in range(0, N, 4):
        v[i] = None
    col = _one(pl.Series("x", v))
    assert col.null_fraction == pytest.approx(0.25)
    assert col.nullable
    assert not _one(pl.Series("x", [1.5, 2.5])).nullable


def test_empty_and_null_strings_mixed():
    v = ([None, "", "a"] * 40)
    col = _one(pl.Series("s", v))
    assert col.null_fraction == pytest.approx(1 / 3)
    assert col.logical_type == LogicalType.CATEGORICAL
    assert col.n_unique == 2


def test_unsupported_dtype_excluded():
    col = _one(pl.Series("l", [[1, 2], [3]]))
    assert col.role == Role.EXCLUDED
    assert col.logical_type == LogicalType.STRING


# --------------------------------------------------------------------------- text / string


def test_free_text_excluded():
    r = _rng()
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
    v = [" ".join(r.choice(words, 6)) + f" #{i}" for i in range(N)]
    col = _one(pl.Series("comment", v))
    assert col.logical_type == LogicalType.TEXT
    assert col.role == Role.EXCLUDED
    assert any("free text" in n for n in col.notes)


def test_long_strings_without_spaces_are_text_if_not_unique():
    r = _rng()
    v = [f"https://example.org/path/{x}/resource" for x in r.integers(0, 200, N)]
    col = _one(pl.Series("url", v))
    assert col.logical_type == LogicalType.TEXT


def test_structured_string_excluded_with_pattern():
    r = _rng()
    v = [f"AB-{x:04d}" for x in r.integers(0, 300, N)]
    col = _one(pl.Series("code", v))
    assert col.logical_type == LogicalType.STRING
    assert col.role == Role.EXCLUDED
    assert col.pattern == "AA-9999"
    assert "structured string - pattern model not available until Phase 2" in col.notes


def test_shape_signature():
    assert shape_signature("AB-12x") == "AA-99A"
    assert shape_signature("Zé 9.5") == "AA 9.9"
    assert shape_signature("") == ""


# --------------------------------------------------------------------------- overrides


def _frame():
    r = _rng()
    return pl.DataFrame({
        "grade": r.integers(1, 6, N),
        "id": np.arange(N),
        "code": [f"AB-{x:04d}" for x in r.integers(0, 300, N)],
        "x": r.normal(size=N),
    })


def test_override_applied_and_flagged():
    out = profile_structure(_frame(), policy="standard",
                            overrides={"grade": {"logical_type": "discrete", "role": "feature"},
                                       "code": {"logical_type": "categorical",
                                                "role": "feature"}})
    by = {c.name: c for c in out}
    assert by["grade"].logical_type == LogicalType.DISCRETE
    assert by["grade"].overridden and by["grade"].integer_valued
    assert by["code"].logical_type == LogicalType.CATEGORICAL
    assert by["code"].role == Role.FEATURE
    assert not by["x"].overridden


def test_override_type_change_resets_role_and_fills_bounds():
    out = profile_structure(_frame(), policy="standard",
                            overrides={"id": {"logical_type": "continuous"}})
    col = out[1]
    assert col.role == Role.FEATURE
    assert col.min_value is not None and col.decimals is not None


def test_override_role_only():
    out = profile_structure(_frame(), policy="standard",
                            overrides={"x": {"role": "excluded", "notes": ["pii"]}})
    assert out[3].role == Role.EXCLUDED
    assert out[3].logical_type == LogicalType.CONTINUOUS
    assert out[3].notes == ["pii"]


@pytest.mark.parametrize("overrides, match", [
    ({"nope": {"role": "feature"}}, "unknown column"),
    ({"x": {"logical_type": "fancy"}}, "invalid override"),
    ({"x": {"role": "boss"}}, "invalid override"),
    ({"x": {"colour": "red"}}, "unknown or forbidden"),
    ({"x": {"name": "y"}}, "unknown or forbidden"),
    ({"x": {"null_fraction": 2.0}}, "invalid override"),
    ({"x": "categorical"}, "must be a dict"),
    (["x"], "must be a dict"),
])
def test_invalid_overrides_raise(overrides, match):
    with pytest.raises(ProfilingError, match=match):
        profile_structure(_frame(), policy="standard", overrides=overrides)


# --------------------------------------------------------------------------- policy / determinism


def test_strict_policy_clips_harder():
    v = _rng().normal(size=5000)
    std = _one(pl.Series("x", v), policy="standard")
    strict = _one(pl.Series("x", v), policy="strict")
    assert strict.min_value > std.min_value and strict.max_value < std.max_value


def test_deterministic():
    df = _frame().with_columns(pl.Series("t", [f"w{i} w" for i in range(N)]))
    a = profile_structure(df, policy="standard")
    b = profile_structure(df, policy="standard")
    assert [c.model_dump() for c in a] == [c.model_dump() for c in b]


def test_large_frame_uses_sampling_and_is_deterministic():
    r = _rng()
    n = 250_000
    df = pl.DataFrame({
        "x": r.normal(size=n).round(2),
        "c": r.choice(["a", "b", "c"], n),
        "code": [f"Q{x}" for x in r.integers(0, 10**6, n)],
    })
    a = profile_structure(df, policy="standard")
    b = profile_structure(df, policy="standard")
    assert [c.model_dump() for c in a] == [c.model_dump() for c in b]
    assert a[0].decimals == 2
    assert a[1].logical_type == LogicalType.CATEGORICAL
    assert a[2].role == Role.EXCLUDED and a[2].pattern is not None


def test_sparse_unique_integer_key_is_identifier_when_many_rows_never_repeat():
    # a sample of a larger key space looks sparse, but 20,000 rows without one repeat is a key
    rng = np.random.default_rng(7)
    keys = rng.choice(50_000_000, size=20_000, replace=False)
    col = _one(pl.Series("record_ref", keys))
    assert col.role == Role.IDENTIFIER
    assert "no repeated value" in col.notes[0]


def _dense_keys(far_low: list[int], far_high: list[int]) -> np.ndarray:
    rng = np.random.default_rng(8)
    keys = rng.permutation(np.arange(5_000_000, 5_000_000 + 3_000))
    far = [*far_low, *far_high]
    keys[: len(far)] = far                                   # keys far from the block
    return keys


def test_dense_integer_key_with_stray_outliers_is_identifier():
    """Fewer far keys than the minimum per side are none (ADR-0031, R5: they enter the range
    by rank only; R6: the note does not say that fewer than m rows lie outside the block).
    Under research they decide, as before; at least m far keys per side (inside the 1% trim)
    still give "dense range apart from outliers"."""
    few_keys = _dense_keys([1, 2, 3], [900_000_000, 900_000_001])
    col = _one(pl.Series("ref", few_keys))
    assert col.role == Role.IDENTIFIER
    assert "dense range" in col.notes[0] and "outlier" not in col.notes[0]
    col = _one(pl.Series("ref", few_keys), policy="research")
    assert col.role == Role.IDENTIFIER
    assert "dense range apart from outliers" in col.notes[0]
    many = _dense_keys(list(range(1, 26)), list(range(900_000_000, 900_000_025)))
    col = _one(pl.Series("ref", many))
    assert col.role == Role.IDENTIFIER
    assert "dense range apart from outliers" in col.notes[0]


def test_many_valued_integer_measurement_is_not_an_identifier():
    # whole-dollar amounts: nearly unique at this size, but values do repeat
    rng = np.random.default_rng(9)
    amounts = np.round(np.exp(rng.normal(11.0, 1.0, size=20_000))).astype(np.int64)
    col = _one(pl.Series("income", amounts))
    assert col.role != Role.IDENTIFIER
