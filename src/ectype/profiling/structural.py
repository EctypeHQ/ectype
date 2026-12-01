"""Structural profiler (M5): infer logical types, roles and structural facts per column.

``profile_structure`` looks at each source column once and returns a :class:`ColumnSchema` per
column, in source order. Everything stored is either structural (dtype, nullability, precision)
or passed through the disclosure policy (support bounds via ``clip_bounds``, coarsened distinct
counts).

Detection order for a column (first match wins)
-----------------------------------------------
1. **all null**          -> role CONSTANT (a constant null column), note "all values are null".
2. **unsupported dtype** (List, Struct, Binary, Time, Duration, Object, ...) -> STRING/EXCLUDED.
3. **constant**          -> exactly one non-null distinct value; role CONSTANT.
4. **boolean**           -> ``pl.Boolean``, or exactly two distinct values forming one of
   ``{0,1}``, ``{true,false}``, ``{yes,no}``, ``{y,n}`` (case-insensitive). The physical dtype
   is kept. String-coded booleans record their exact source spellings in ``bool_labels``.
5. **datetime**          -> ``pl.Date`` / ``pl.Datetime``. String columns are probed against ISO
   formats (``_ISO_FORMATS``) on the sample; if at least ``DATETIME_PARSE_MIN_FRACTION`` parse
   with one format the full column is checked. Only if *every* non-null value parses with that
   single format (unambiguous) does the column become DATETIME (``pattern`` holds the strptime
   format, physical dtype stays ``String``). Otherwise a note is added and string detection
   continues.
6. **numeric**:
   * non-integer floats                                -> CONTINUOUS (``decimals`` detected);
   * integer-valued, identifier evidence (see below)   -> IDENTIFIER;
   * integer-valued, <= ``CATEGORICAL_MAX_LEVELS`` levels -> DISCRETE (note suggests a
     categorical override for nominal codes);
   * integer-valued otherwise                          -> DISCRETE (``integer_valued=True``).
7. **strings / categoricals**:
   * distinct <= max(``STRING_CATEGORICAL_MIN_LEVELS``, ``STRING_CATEGORICAL_MAX_FRACTION`` * rows)
     and not identifier-like                           -> CATEGORICAL;
   * zero-padded fixed-width digit codes (zip codes), not identifier-like -> CATEGORICAL
     (above ``CODE_CATEGORICAL_MAX_LEVELS`` levels a note says rare levels are pooled);
   * numeric strings (``"12.5"``, ``"40%"``, with NA tokens ``NUMERIC_NA_TOKENS``) -> profiled
     as numbers; ``pattern`` is ``NUMERIC_PARSE`` or ``NUMERIC_PARSE_PERCENT`` (the parse rule,
     see ``parse_numeric_strings``) and the physical dtype stays ``String``;
   * identifier-like                                   -> IDENTIFIER (``pattern`` filled);
   * text-like (spaces in most values or long values)  -> TEXT / EXCLUDED;
   * otherwise                                         -> STRING / EXCLUDED with a shape pattern.

Personal data (ADR-0010)
------------------------
After the steps above, text columns and integer codes are screened by
``profiling.personal.detect_personal`` (column-name tokens and value patterns; see that module
for the exact rules). Under every policy except ``research`` a column that looks personal never
keeps its real values by default:

* a categorical column gets the role ``pseudonym``: it is modeled as a categorical, and its
  labels are replaced by stand-in tokens before anything is fitted (``profiling.pseudonym``);
* a column the steps above would exclude as text (its distinct values exceed the categorical
  limit) or model as numbers also becomes a ``pseudonym`` categorical when at least
  ``PSEUDONYM_MIN_REPEAT_SHARE`` of its rows hold a value seen ``min_category_support`` times or
  more, so the decision does not flip when the table grows; otherwise nothing repeats, there
  are no levels to keep, and the column is excluded;
* an identifier stays an identifier (it is regenerated anyway).

Under ``research`` the column is left as detected. Every decision is recorded in ``notes``,
and an override of ``role`` decides either way (``"pseudonym"`` opts any text or integer-coded
column in, any other role opts a detected column out).

Reference keys (ADR-0013)
-------------------------
A column that the steps above leave as a whole number, a code or a category, and that the
personal-data screen did not catch, is a *reference key* when all of the following hold:

* its name says it is a key: a token ``id``, ``key``, ``ref``, ``reference``, ``fk``, ``uuid``
  or ``guid``, or ``parent`` / ``master`` together with ``no``, ``number``, ``num``, ``nbr``,
  ``record`` or ``rec``; and no token that names a property or a quantity (``type``,
  ``status``, ``count``, ``amount``, ``value``, ...);
* it is not an identifier (its values repeat), it has at least ``IDENTIFIER_MIN_ROWS`` values
  and more than ``REFERENCE_MIN_LEVELS`` distinct ones, and numbers are not negative;
* most of its rows hold a rare value: fewer than ``REFERENCE_MAX_REPEAT_SHARE`` of them hold
  a value seen ``min_category_support`` times or more (at least ``REFERENCE_MIN_SUPPORT``
  times, whatever the policy), so a categorical model would pool most of the column. A ZIP code, a product code or a store number has levels worth keeping
  and is never caught; a parent record, an order number on its lines or a household number
  has a repeat structure and little else.

Such a column gets the role ``reference`` under every policy except ``research`` (there it
is left as detected, with a note): it is modeled by the number of rows that share a key, and
generated keys are fresh values (``profiling.reference``). An override of ``role`` or
``logical_type`` decides either way (``"reference"`` opts any text or whole-number column in).
``profile_structure(..., references=False)`` switches the default off.

Identifiers
-----------
A column is identifier-like when it has at least ``IDENTIFIER_MIN_ROWS`` non-null values and a
unique ratio (distinct / non-null) of at least ``IDENTIFIER_MIN_UNIQUE_RATIO``, lowered to
``IDENTIFIER_HINT_UNIQUE_RATIO`` when the column name has an id-like token (``id``, ``uuid``,
``guid``, ``key``, ``pk``; camelCase aware). Strings must not contain whitespace in most values.
Integers additionally need *structural evidence*, because many-valued integer measurements
(e.g. income in whole dollars) are also nearly unique: a name hint, a dense range (span <=
``IDENTIFIER_DENSE_SPAN_FACTOR`` x distinct, also tested on the central 98% of the values),
fixed-width codes of at least ``IDENTIFIER_FIXED_WIDTH_DIGITS`` digits, or no repeated value at
all across ``IDENTIFIER_ALL_DISTINCT_ROWS`` rows or more. A strictly monotone sequence is recorded as supporting
evidence but is not enough on its own (a measurement exported sorted by value is monotone too).
Without evidence the column is DISCRETE with a
note and reduced confidence.

Disclosure decisions
--------------------
* ``min_value`` / ``max_value``: ``disclosure.clip_bounds`` over the full column (numeric) or its
  epoch representation in ``datetime_unit`` (datetime).
* ``n_unique``: exact when it is at most ``CATEGORICAL_MAX_LEVELS`` (a structural fact that the
  stored category list reveals anyway) or when the policy has ``min_category_support <= 1``
  (research). Otherwise it is rounded to ``N_UNIQUE_SIGNIFICANT_DIGITS`` significant digits so
  the exact distinct count of e.g. an identifier column is not stored.
* Float ``NaN`` is treated as null.

Performance
-----------
Cheap vectorised statistics (null count, distinct count, integrality, monotonicity, bounds) use
the full column. Expensive checks (string lengths/shapes, date probing, decimals) use a
deterministic systematic sample of at most ``SAMPLE_ROWS`` rows; decimals use at most
``DECIMALS_SAMPLE`` distinct values.
"""

from __future__ import annotations

import math
import re
from typing import Any, cast

import numpy as np
import polars as pl
from pydantic import ValidationError

from ectype.errors import ProfilingError
from ectype.fingerprint.disclosure import (
    clip_bounds,
    count_minimum,
    distinct_kept,
    few,
    holds_on_all_but_few,
    rank_only,
    resolve_policy,
    stored_count,
    stored_rate,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.io.values import (
    DATE_NUMBER_PATTERN,
    STYLE_SEPARATOR,
    ZERO_DECADE,
    category_labels,
    date_number_days,
    decade_of,
    numeric_rule,
)
from ectype.profiling.personal import ATTRIBUTE_TOKENS, PersonalHint, detect_personal, name_tokens
from ectype.profiling.pseudonym import repeat_share, supports_pseudonym
from ectype.profiling.reference import supports_reference
from ectype.types import LogicalType, Role

__all__ = [
    "profile_structure",
    "EMPTY_PREFIX",
    "empty_name",
    "empty_schema",
    "constant_empty_columns",
    "shape_signature",
    "CATEGORICAL_MAX_LEVELS",
    "STRING_CATEGORICAL_MIN_LEVELS",
    "STRING_CATEGORICAL_MAX_FRACTION",
    "IDENTIFIER_MIN_ROWS",
    "IDENTIFIER_MIN_UNIQUE_RATIO",
    "IDENTIFIER_HINT_UNIQUE_RATIO",
    "TEXT_MEAN_LENGTH",
    "TEXT_SPACE_FRACTION",
    "DATETIME_PARSE_MIN_FRACTION",
    "SAMPLE_ROWS",
    "PSEUDONYM_MIN_REPEAT_SHARE",
    "REFERENCE_MAX_REPEAT_SHARE",
    "REFERENCE_MIN_LEVELS",
    "REFERENCE_NAME_TOKENS",
    "NUMERIC_PARSE",
    "NUMERIC_PARSE_PERCENT",
    "NUMERIC_PATTERNS",
    "NUMERIC_NA_TOKENS",
    "parse_numeric_strings",
    "whole_values",
    "DATE_NUMBER_PATTERN",
    "is_date_number",
    "date_number_days",
]

# ---------------------------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------------------------

#: integer-valued numerics with at most this many distinct values are integer-coded categoricals
CATEGORICAL_MAX_LEVELS = 20
#: string columns are categorical if distinct <= max(MIN_LEVELS, MAX_FRACTION * non-null rows)
STRING_CATEGORICAL_MIN_LEVELS = 50
STRING_CATEGORICAL_MAX_FRACTION = 0.05
#: identifier detection
IDENTIFIER_MIN_ROWS = 50
IDENTIFIER_MIN_UNIQUE_RATIO = 0.98
IDENTIFIER_HINT_UNIQUE_RATIO = 0.90
IDENTIFIER_NAME_TOKENS = frozenset({"id", "uuid", "guid", "key", "pk"})
IDENTIFIER_DENSE_SPAN_FACTOR = 2.0
IDENTIFIER_FIXED_WIDTH_DIGITS = 6
#: an integer column with no repeated value across this many rows is a key: independent draws
#: of a measurement would collide (n rows drawn from S values stay distinct with probability
#: about exp(-n^2 / 2S), so 10,000 distinct rows would need tens of millions of values)
IDENTIFIER_ALL_DISTINCT_ROWS = 10_000
#: the dense-range test is repeated on the central part of the values, so that a few stray
#: keys far from the rest cannot hide a dense block
IDENTIFIER_DENSE_TRIM = 0.01
#: free text: mean length above this, or whitespace in at least this fraction of values
TEXT_MEAN_LENGTH = 30.0
TEXT_SPACE_FRACTION = 0.5
#: ISO date/datetime probing of string columns
DATETIME_PARSE_MIN_FRACTION = 0.95
#: rounding-precision detection
DECIMALS_MAX = 10
DECIMALS_SAMPLE = 10_000
DECIMALS_ABS_TOL = 1e-6
DECIMALS_REL_TOL = 1e-12
#: sampling for expensive checks
SAMPLE_ROWS = 100_000
#: coarsening of stored distinct counts
N_UNIQUE_SIGNIFICANT_DIGITS = 2
#: shape signatures are truncated to this many characters
PATTERN_MAX_LENGTH = 64

#: a column that looks personal but exceeds the categorical limit is still modeled (as a
#: pseudonymised categorical) when at least this share of its non-null rows hold a value seen
#: ``min_category_support`` times or more; below it nothing repeats and the column is excluded
PSEUDONYM_MIN_REPEAT_SHARE = 0.1

#: name tokens that mark a key to another record (reference keys, ADR-0013) ...
REFERENCE_NAME_TOKENS = frozenset({"id", "key", "ref", "reference", "fk", "uuid", "guid"})
#: ... or one of these together with a word for a number
REFERENCE_OWNER_TOKENS = frozenset({"parent", "master"})
REFERENCE_NUMBER_TOKENS = frozenset({"no", "number", "num", "nbr", "record", "rec"})
#: a name with one of these describes a quantity, not a key
REFERENCE_MEASURE_TOKENS = frozenset({"value", "qty", "quantity", "size", "weight", "balance",
                                      "sum", "avg", "mean", "min", "max", "days", "hours"})
#: (the attribute words of ``profiling.personal``, apart from the key words themselves)
_REFERENCE_NOT_A_KEY = ATTRIBUTE_TOKENS - REFERENCE_NAME_TOKENS - {"pk"}
#: a reference key has more distinct values than this
REFERENCE_MIN_LEVELS = 20
#: ... and fewer than this share of its non-null rows hold a value seen
#: ``min_category_support`` times or more (above it, the column has levels worth keeping);
#: the count is never taken below ``REFERENCE_MIN_SUPPORT``
REFERENCE_MAX_REPEAT_SHARE = 0.5
REFERENCE_MIN_SUPPORT = 10

#: zero-padded digit codes with at most this many levels are plain categoricals (more: pooled)
CODE_CATEGORICAL_MAX_LEVELS = 1000
#: name tokens marking nominal integer codes (an override hint suggests categorical)
CODE_NAME_TOKENS = frozenset({"zip", "zipcode", "postal", "postcode", "fips", "naics", "sic"})
#: numeric strings: ``pattern`` values telling io how to parse them (see parse_numeric_strings)
NUMERIC_PARSE = "numeric_parse"
NUMERIC_PARSE_PERCENT = "numeric_parse:%"
NUMERIC_PATTERNS = frozenset({NUMERIC_PARSE, NUMERIC_PARSE_PERCENT})
NUMERIC_NA_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none", "-"})

_TRUE_TOKENS = frozenset({"1", "true", "t", "yes", "y", "1.0"})
_FALSE_TOKENS = frozenset({"0", "false", "f", "no", "n", "0.0"})

_BOOLEAN_PAIRS = (
    frozenset({"true", "false"}),
    frozenset({"yes", "no"}),
    frozenset({"y", "n"}),
    frozenset({"t", "f"}),
    frozenset({"0", "1"}),
)

# (strptime format, is_date). "%.f" matches an optional fractional-second part; "%#z" a UTC
# offset ("+02:00", "+0200" or "Z"). Offset strings parse to UTC datetimes (the column's
# ``timezone`` becomes "UTC") and are written back with a "+00:00" offset.
_ISO_FORMATS: tuple[tuple[str, bool], ...] = (
    ("%Y-%m-%d", True),
    ("%Y-%m-%dT%H:%M:%S%.f", False),
    ("%Y-%m-%d %H:%M:%S%.f", False),
    ("%Y-%m-%dT%H:%M", False),
    ("%Y-%m-%d %H:%M", False),
    ("%Y-%m-%dT%H:%M:%S%.f%#z", False),
    ("%Y-%m-%d %H:%M:%S%.f%#z", False),
    ("%Y-%m-%dT%H:%M%#z", False),
)

_STRUCTURED_NOTE = "structured string - pattern model not available until Phase 2"

_OVERRIDE_FORBIDDEN = frozenset({"name", "overridden"})


# ---------------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------------


def profile_structure(df: pl.DataFrame, *, policy: str | DisclosurePolicySpec | None,
                      overrides: dict[str, dict] | None = None,
                      references: bool = True) -> list[ColumnSchema]:
    """Infer a :class:`ColumnSchema` for every column of ``df`` (in source column order).

    ``overrides`` maps column names to dicts of ``ColumnSchema`` fields, applied after
    detection (``overridden=True``). Raises :class:`ProfilingError` for empty frames, duplicate
    column names, unknown override columns/fields or invalid override values.
    ``references=False`` leaves reference keys (ADR-0013) to explicit overrides.
    """
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    columns = list(getattr(df, "columns", []))
    if len(set(columns)) != len(columns):
        dupes = sorted({c for c in columns if columns.count(c) > 1})
        raise ProfilingError(f"duplicate column names: {dupes}")
    if not isinstance(df, pl.DataFrame):
        raise ProfilingError(f"expected a polars DataFrame, got {type(df).__name__}")
    if df.width == 0 or df.height == 0:
        raise ProfilingError(f"cannot profile an empty frame (shape {df.shape})")
    pol = resolve_policy(policy)
    overrides = _check_overrides(overrides, columns)

    n = df.height
    if n > SAMPLE_ROWS:
        idx = np.linspace(0, n - 1, SAMPLE_ROWS).round().astype(np.int64)
        sample_df = df[idx]
    else:
        sample_df = df

    out: list[ColumnSchema] = []
    for name in columns:
        spec = overrides.get(name, {})
        # a float column whose values are whole but for fewer rows than the minimum is
        # profiled as the whole numbers those rows are made (ADR-0031, ``whole_values``)
        s = df.get_column(name)
        whole = _whole_floats(s, pol) if s.dtype.is_float() else s
        sample = sample_df.get_column(name) if whole is s else (
            whole if n <= SAMPLE_ROWS else whole[idx])
        # an override of the role or the type is a statement about the column: the
        # reference-key default does not apply to it
        col = _profile_column(whole, sample, pol,
                              references=references and "role" not in spec
                              and "logical_type" not in spec)
        if name in overrides:
            col = _apply_override(col, overrides[name], df.get_column(name), pol,
                                  sample_df.get_column(name))
        out.append(col)
    return out


def shape_signature(value: str) -> str:
    """Letters -> ``A``, digits -> ``9``, everything else kept (e.g. ``"AB-12"`` -> ``"AA-99"``)."""
    s = pl.Series([value]).str.replace_all(r"\p{L}", "A").str.replace_all(r"[0-9]", "9")
    return str(s[0])[:PATTERN_MAX_LENGTH]


# ---------------------------------------------------------------------------------------------
# Per-column detection
# ---------------------------------------------------------------------------------------------


def _margin(value: float, threshold: float, width: float) -> float:
    """Confidence in [0.5, 1]: 0.5 exactly at a threshold, 1 at ``width`` or more away."""
    if width <= 0:
        return 1.0
    return 0.5 + 0.5 * min(1.0, abs(value - threshold) / width)


def _name_hint(name: str) -> bool:
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    snake = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", snake).lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", snake) if t]
    return any(t in IDENTIFIER_NAME_TOKENS for t in tokens)


def _coarse_n_unique(k: int, policy: DisclosurePolicySpec) -> int:
    if k <= CATEGORICAL_MAX_LEVELS or policy.min_category_support <= 1:
        return int(k)
    digits = N_UNIQUE_SIGNIFICANT_DIGITS - int(math.floor(math.log10(k))) - 1
    return max(1, int(round(k, digits)))


def _bounds(values: np.ndarray, policy: DisclosurePolicySpec) -> tuple[float | None, float | None]:
    lo, hi = clip_bounds(values, policy)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None, None
    return float(lo), float(hi)


def _numeric_values(s: pl.Series) -> np.ndarray:
    if s.dtype == pl.Boolean:
        s = s.cast(pl.Int8)
    return s.drop_nulls().cast(pl.Float64).to_numpy()


def _temporal_values(s: pl.Series) -> tuple[np.ndarray, str]:
    s = s.drop_nulls()
    if s.dtype == pl.Date:
        return s.cast(pl.Int32).cast(pl.Float64).to_numpy(), "d"
    s = s.dt.cast_time_unit("us")
    return s.cast(pl.Int64).cast(pl.Float64).to_numpy(), "us"


def _detect_decimals(values: np.ndarray, policy: DisclosurePolicySpec | None = None
                     ) -> int | None:
    """Fewest decimals that the values are written with. With a policy, fewer rows than its
    count minimum written with more decimals do not decide it (ADR-0031); with a minimum above
    1 every distinct value is read (a systematic pick of them would move with one value more
    or less and could carry the rows off the decimals across the minimum)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    v, c = np.unique(v, return_counts=True)
    if v.size > DECIMALS_SAMPLE and (policy is None or count_minimum(policy) <= 1):
        pick = np.linspace(0, v.size - 1, DECIMALS_SAMPLE).round().astype(np.int64)
        v, c = v[pick], c[pick]
    for d in range(DECIMALS_MAX + 1):
        scaled = v * (10.0 ** d)
        resid = np.abs(scaled - np.round(scaled))
        off = resid > DECIMALS_ABS_TOL + DECIMALS_REL_TOL * np.abs(scaled)
        if few(int(c[off].sum()), policy):
            return d
    return None


def _is_integer_dtype(dt: pl.DataType) -> bool:
    return dt.is_integer()


def _base(s: pl.Series, null_count: int) -> dict[str, Any]:
    n = s.len()
    return {
        "name": s.name,
        "physical_dtype": str(s.dtype),
        "nullable": null_count > 0,
        "null_fraction": float(null_count / n) if n else 0.0,
    }


def _profile_column(s: pl.Series, sample: pl.Series, policy: DisclosurePolicySpec, *,
                    references: bool = True) -> ColumnSchema:
    dtype = s.dtype
    if dtype.is_float():
        s = s.fill_nan(None)
        sample = sample.fill_nan(None)
    null_count = s.null_count()
    base = _base(s, null_count)
    nn = s.len() - null_count

    is_string = dtype in (pl.String, pl.Categorical) or isinstance(dtype, pl.Enum)
    is_temporal = dtype in (pl.Date,) or isinstance(dtype, pl.Datetime)
    is_numeric = dtype.is_numeric()
    is_bool = dtype == pl.Boolean

    if nn == 0:
        return ColumnSchema(**base, logical_type=_fallback_type(dtype), role=Role.CONSTANT,
                            n_unique=0, notes=["all values are null"])

    if not (is_string or is_temporal or is_numeric or is_bool):
        return ColumnSchema(**base, logical_type=LogicalType.STRING, role=Role.EXCLUDED,
                            notes=[f"unsupported dtype {dtype}; column excluded"])

    if is_string and dtype != pl.String:
        s = s.cast(pl.String)
        sample = sample.cast(pl.String)

    k = int(s.drop_nulls().n_unique())
    base["n_unique"] = _coarse_n_unique(k, policy)
    # the distinct values left when m - 1 rows are taken away, the rarest first: what a
    # threshold on the number of distinct values reads (ADR-0031, R3 and R4)
    n_kept = distinct_kept(_counts(s), policy)

    if k == 1 and not (few(nn, policy) and count_minimum(policy) > 1):
        # (a value held by fewer rows than the minimum is no constant: R1, the support side;
        # a table of fewer than m rows with no empty cell, ADR-0031)
        return _constant(s, base, dtype, policy)
    if 1 < k <= CATEGORICAL_MAX_LEVELS and policy.min_category_support > 1:
        # one value and fewer rows than the policy's count minimum on all the others: those
        # are none (ADR-0031), and the column is the constant it is without them, when that
        # value holds at least the minimum itself (R1, the support side: a constant of fewer
        # rows would store and generate their value)
        m = max(int(policy.min_category_support), int(policy.rare_cell_min))
        # the helper names are the engine's own (a column may be named "__n__")
        vc = s.drop_nulls().rename("v").value_counts(sort=True, name="n")
        top, held = vc[0, 0], int(vc[0, 1])
        # the constant's value must itself be held by at least m rows: a value of fewer
        # rows (m values of one row each, a tie, a lead below m) is never stored
        if held >= m and int(vc["n"].sum()) - held < m:
            return _constant(s.filter(s.is_null() | (s == top)), base, dtype, policy)
        # two values and fewer rows than the minimum on all the others: a boolean is decided
        # on the two (ADR-0031: a row coded 2 among 0/1, or one "maybe", decides nothing)
        kept = vc.filter(pl.col("n") >= m)
        if (k > 2 and kept.height == 2 and int(vc["n"].sum()) - int(kept["n"].sum()) < m
                and _boolean_pair(kept[:, 0].to_list())):
            pair = kept[:, 0].to_list()
            if is_numeric or is_bool:
                return ColumnSchema(**base, logical_type=LogicalType.BOOLEAN,
                                    notes=["0/1 coded boolean"])
            if is_string:
                return ColumnSchema(**base, logical_type=LogicalType.BOOLEAN,
                                    bool_labels=_bool_labels(pair, policy, _value_counts(s)),
                                    notes=["string coded boolean"])
    if is_bool:
        return ColumnSchema(**base, logical_type=LogicalType.BOOLEAN)
    if is_temporal:
        return _datetime(s, base, policy)
    if is_numeric:
        col = _numeric(s, sample, base, k, nn, policy, kept=n_kept)
    else:
        col = _string(s, sample, base, k, nn, policy, kept=n_kept)
    col = _personal_default(col, s, sample, k, policy)
    return _reference_default(col, s, k, nn, policy, kept=n_kept) if references else col


# ---------------------------------------------------------------------------------------------
# Reference keys (ADR-0013)
# ---------------------------------------------------------------------------------------------


def _reference_name(name: str) -> str | None:
    """The token of a column name that marks a key to another record, or None."""
    tokens = name_tokens(name)
    words = {t for t in tokens if t.isalpha()}
    if words & (_REFERENCE_NOT_A_KEY | REFERENCE_MEASURE_TOKENS):
        return None                    # the name describes a property or a quantity
    for t in tokens:
        if t in REFERENCE_NAME_TOKENS:
            return t
    if words & REFERENCE_NUMBER_TOKENS:
        return next((t for t in tokens if t in REFERENCE_OWNER_TOKENS), None)
    return None


def _as_reference(col: ColumnSchema, s: pl.Series, note: str) -> ColumnSchema:
    """``col`` as a reference key. ``profiling.reference.rewrite_references`` completes the
    schema (the bounds of the group sizes) when the fingerprint is fitted."""
    nulls = (s.fill_nan(None) if s.dtype.is_float() else s).null_count()
    physical = col.physical_dtype
    if physical.startswith(("Enum", "Categorical")):
        physical = "String"            # an Enum dtype lists the source keys
    return ColumnSchema(name=col.name, physical_dtype=physical, nullable=nulls > 0,
                        null_fraction=float(nulls / s.len()) if s.len() else 0.0,
                        logical_type=LogicalType.DISCRETE, role=Role.REFERENCE,
                        integer_valued=True, decimals=0,
                        confidence=min(col.confidence, 0.9), overridden=col.overridden,
                        notes=[note])


def _reference_default(col: ColumnSchema, s: pl.Series, k: int, nn: int,
                       policy: DisclosurePolicySpec, *, kept: int | None = None
                       ) -> ColumnSchema:
    """Apply the reference-key default to a profiled column (see the module docstring)."""
    numeric = s.dtype.is_numeric()
    if numeric:
        if not (col.role == Role.FEATURE and col.logical_type == LogicalType.DISCRETE
                and col.integer_valued):
            return col
    elif s.dtype == pl.String:
        coded = col.role == Role.FEATURE and (
            col.logical_type == LogicalType.CATEGORICAL
            or (col.logical_type == LogicalType.DISCRETE and col.integer_valued))
        if not (coded or (col.role == Role.EXCLUDED and col.logical_type == LogicalType.STRING)):
            return col
    else:
        return col
    # (more than REFERENCE_MIN_LEVELS keys with m - 1 rows taken away; unique when fewer than
    # m rows are in excess; negative when at least m rows are: ADR-0031, R1 and R3)
    if (nn < IDENTIFIER_MIN_ROWS or (k if kept is None else kept) <= REFERENCE_MIN_LEVELS
            or few(nn - k, policy)):
        return col
    token = _reference_name(col.name)
    if token is None:
        return col
    neg = int((s.drop_nulls() < 0).sum())
    if numeric and not (neg == 0 or (few(neg, policy) and not few(nn - neg, policy))):
        return col
    # (what a categorical would keep under the policy; never less than the standard minimum,
    # or a policy that keeps every value would see levels everywhere)
    support = max(int(policy.min_category_support), REFERENCE_MIN_SUPPORT)
    share = stored_rate(repeat_share(s, policy.model_copy(
        update={"min_category_support": support})), int(s.drop_nulls().len()), policy)
    if share >= REFERENCE_MAX_REPEAT_SHARE:
        return col
    what = (f"looks like a reference key (column name token '{token}'; its values repeat, but "
            f"only {share:.0%} of its rows hold a value seen at least {support} times)")
    if policy.sensitive or policy.profile == "research":
        return col.model_copy(update={"notes": [
            *col.notes, f"{what}; left as detected under the {policy.profile} policy "
                        f"(override role to 'reference' to model its repeat structure and "
                        f"generate fresh keys)"]})
    nonnull = (s.fill_nan(None) if s.dtype.is_float() else s).drop_nulls()
    if numeric and not _reference_room(s.dtype, nonnull, policy, s.len()):
        return col.model_copy(update={"notes": [
            *col.notes, f"{what}; left as detected: its dtype {s.dtype} has no room for fresh "
                        f"keys above the source's (cast it to Int64 and it becomes a "
                        f"reference)"]})
    return _as_reference(col, s, f"{what}; role 'reference' by default under the "
                                 f"{policy.profile} policy (override role to 'feature' to "
                                 f"model the values themselves)")


def _reference_room(dtype: pl.DataType, nonnull: pl.Series,
                    policy: DisclosurePolicySpec | None = None,
                    n_rows: int | None = None) -> bool:
    from ectype.profiling.reference import has_room

    return has_room(dtype, nonnull, policy, n_rows)


# ---------------------------------------------------------------------------------------------
# Personal data (ADR-0010)
# ---------------------------------------------------------------------------------------------

_OPT_IN = "override role to 'pseudonym' to replace its values by stand-in tokens"
_OPT_OUT = "override role to 'feature' to keep the real values"


def _personal_hint(col: ColumnSchema, s: pl.Series, sample: pl.Series,
                   k: int) -> PersonalHint | None:
    """The personal-data hint for a profiled column, or None: only text columns and integer
    codes are screened (booleans, dates and measurements never are)."""
    if col.role in (Role.CONSTANT, Role.DERIVED):
        return None
    if col.logical_type in (LogicalType.BOOLEAN, LogicalType.DATETIME):
        return None
    numeric = s.dtype.is_numeric()
    if numeric and not (col.logical_type == LogicalType.DISCRETE and col.integer_valued):
        return None
    if not (numeric or s.dtype == pl.String):
        return None
    return detect_personal(col.name, category_labels(sample), k, numeric=numeric)


def _as_pseudonym(col: ColumnSchema, s: pl.Series, note: str, *,
                  keep_notes: bool = True) -> ColumnSchema:
    """``col`` as a pseudonymised categorical: the numeric facts of a column first read as a
    number no longer apply, and nulls are the raw nulls again. ``keep_notes=False`` drops the
    notes of the decision this one replaces (for example "free text ... excluded")."""
    nulls = (s.fill_nan(None) if s.dtype.is_float() else s).null_count()
    # an Enum dtype lists the source labels: a pseudonymised column is generated as String
    physical = "String" if col.physical_dtype.startswith("Enum") else col.physical_dtype
    return ColumnSchema(name=col.name, physical_dtype=physical, nullable=nulls > 0,
                        null_fraction=float(nulls / s.len()) if s.len() else 0.0,
                        n_unique=col.n_unique, logical_type=LogicalType.CATEGORICAL,
                        role=Role.PSEUDONYM, confidence=min(col.confidence, 0.9),
                        overridden=col.overridden,
                        notes=[*(col.notes if keep_notes else []), note])


def _personal_default(col: ColumnSchema, s: pl.Series, sample: pl.Series, k: int,
                      policy: DisclosurePolicySpec) -> ColumnSchema:
    """Apply the personal-data default to a profiled column (see the module docstring)."""
    hint = _personal_hint(col, s, sample, k)
    if hint is None:
        return col
    what = f"looks like personal data ({hint.describe()})"

    def noted(note: str, **update: Any) -> ColumnSchema:
        return col.model_copy(update={**update, "notes": [*col.notes, note]})

    if col.role == Role.IDENTIFIER:
        return noted(f"{what}; identifiers are regenerated, never copied")
    if policy.sensitive or policy.profile == "research":
        if col.role == Role.EXCLUDED:
            return noted(f"{what}; {_OPT_IN}")
        return noted(f"{what}; real values are kept under the {policy.profile} policy "
                     f"({_OPT_IN})")
    if col.role == Role.FEATURE and col.logical_type == LogicalType.CATEGORICAL:
        return _as_pseudonym(col, s, f"{what}; role 'pseudonym' by default under the "
                                     f"{policy.profile} policy ({_OPT_OUT})")
    share = stored_rate(repeat_share(s, policy), int(s.drop_nulls().len()), policy)
    support = int(policy.min_category_support)
    if share >= PSEUDONYM_MIN_REPEAT_SHARE:
        otherwise = ("excluded as text" if col.role == Role.EXCLUDED
                     else f"modeled as a {col.logical_type.value} column")
        return _as_pseudonym(
            col, s, f"{what}; modeled as a pseudonymised categorical at any table size "
                    f"({share:.0%} of its rows hold a value seen at least {support} times; "
                    f"rarer values are pooled into '__other__'; a column that does not look "
                    f"personal would be {otherwise} here); {_OPT_OUT}", keep_notes=False)
    return noted(f"{what}; its values hardly repeat ({share:.0%} of its rows hold a value seen "
                 f"at least {support} times), so there are no levels to model: excluded from "
                 f"generation (override role to 'pseudonym' or 'identifier' to generate "
                 f"stand-ins)", role=Role.EXCLUDED)


def _fallback_type(dtype: pl.DataType) -> LogicalType:
    if dtype == pl.Boolean:
        return LogicalType.BOOLEAN
    if dtype == pl.Date or isinstance(dtype, pl.Datetime):
        return LogicalType.DATETIME
    if dtype.is_integer():
        return LogicalType.DISCRETE
    if dtype.is_float():
        return LogicalType.CONTINUOUS
    if dtype in (pl.String, pl.Categorical) or isinstance(dtype, pl.Enum):
        return LogicalType.CATEGORICAL
    return LogicalType.STRING


def _constant(s: pl.Series, base: dict[str, Any], dtype: pl.DataType,
              policy: DisclosurePolicySpec) -> ColumnSchema:
    lt = _fallback_type(dtype)
    extra: dict[str, Any] = {}
    if dtype.is_numeric():
        v = _numeric_values(s)
        integral = bool(np.all(v == np.round(v)))
        if dtype.is_float() and not integral:
            lt = LogicalType.CONTINUOUS
        else:
            lt = LogicalType.DISCRETE
            extra["integer_valued"] = True
        extra["decimals"] = _detect_decimals(v[:1])
        extra["min_value"], extra["max_value"] = _bounds(v, policy)
    elif lt == LogicalType.DATETIME:
        v, unit = _temporal_values(s)
        extra.update(_datetime_meta(s.dtype, unit))
        extra["min_value"], extra["max_value"] = _bounds(v, policy)
    note = "single distinct non-null value"
    m = max(int(policy.min_category_support), int(policy.rare_cell_min))
    if m > 1:
        # the same words whether no row or fewer than the minimum hold another value: a
        # column whose other values hold fewer rows than the minimum is this constant
        # (ADR-0031, third form), and the note must not tell the two apart
        note = (f"single distinct non-null value, or other values held by fewer than {m} "
                f"rows together, which count as none (ADR-0031)")
    return ColumnSchema(**base, **extra, logical_type=lt, role=Role.CONSTANT,
                        notes=[note])


#: the hidden column of the joint model that holds a constant's empty-cell indicator
#: (ADR-0031): ``"__empty__<column>"``, true where the constant's cell is empty
EMPTY_PREFIX = "__empty__"


def empty_name(column: str) -> str:
    """The name of the hidden indicator of the empty cells of the constant ``column``."""
    return f"{EMPTY_PREFIX}{column}"


def empty_schema(column: str) -> ColumnSchema:
    """The schema of the hidden indicator of the constant ``column`` (rebuilt from the name
    alone, as the compiled plan does): a boolean feature of the joint model, never output."""
    return ColumnSchema(name=empty_name(column), physical_dtype="Boolean",
                        logical_type=LogicalType.BOOLEAN, role=Role.FEATURE,
                        notes=[f"hidden indicator of the empty cells of the constant "
                               f"{column!r} (ADR-0031)"])


def constant_empty_columns(df: pl.DataFrame, columns: list[ColumnSchema],
                           policy: DisclosurePolicySpec) -> list[str]:
    """The constant columns whose empty-cell indicator is a feature of the joint model
    (ADR-0031), as for any nullable column: a constant whose empty rows and filled rows in
    ``df`` (every row of the table) both number at least the policy's minimum. Fewer on a
    side: nothing is stored of its empty cells (with fewer empty cells the value is written in
    every row; with fewer filled cells the column is fitted empty and its value is not
    stored). Under a minimum of 1 (``research``) none: as released."""
    m = count_minimum(policy)
    if m <= 1:
        return []
    out: list[str] = []
    for c in columns:
        if c.role != Role.CONSTANT or c.name not in df.columns:
            continue
        s = df.get_column(c.name)
        if s.dtype.is_float():
            s = s.fill_nan(None)
        empty = int(s.null_count())
        if empty >= m and s.len() - empty >= m:
            out.append(c.name)
    return out


def _datetime_meta(dtype: pl.DataType, unit: str) -> dict[str, Any]:
    tz = getattr(dtype, "time_zone", None) if isinstance(dtype, pl.Datetime) else None
    return {"datetime_unit": unit, "is_date": unit == "d", "timezone": tz}


def _datetime(s: pl.Series, base: dict[str, Any], policy: DisclosurePolicySpec) -> ColumnSchema:
    v, unit = _temporal_values(s)
    lo, hi = _bounds(v, policy)
    return ColumnSchema(**base, logical_type=LogicalType.DATETIME, min_value=lo, max_value=hi,
                        **_datetime_meta(s.dtype, unit))


def _boolean_pair(values: list[Any]) -> bool:
    labels = frozenset(str(x).strip().lower() for x in values)
    if len(labels) != 2:
        return False
    if labels in _BOOLEAN_PAIRS:
        return True
    # numeric 0/1 stored as floats ("0.0", "1.0")
    try:
        nums = frozenset(float(x) for x in values)
    except (TypeError, ValueError):
        return False
    return nums == frozenset({0.0, 1.0})


def _numeric(s: pl.Series, sample: pl.Series, base: dict[str, Any], k: int, nn: int,
             policy: DisclosurePolicySpec, *, kept: int | None = None) -> ColumnSchema:
    nonnull = s.drop_nulls()
    if k == 2 and _boolean_pair(nonnull.unique().to_list()):
        return ColumnSchema(**base, logical_type=LogicalType.BOOLEAN,
                            notes=["0/1 coded boolean"])

    v = _numeric_values(s)
    finite = v[np.isfinite(v)]
    # whole numbers but for fewer rows than the minimum: whole, when at least the minimum of
    # rows are whole (ADR-0031, R1 with its support side; where neither side holds the
    # minimum, the raw decision: whole only if every value is)
    off = int(np.count_nonzero(finite != np.round(finite)))
    integral = _is_integer_dtype(s.dtype) or off == 0 or (
        holds_on_all_but_few(finite != np.round(finite), policy)
        and not few(finite.size - off, policy))
    if integral and is_date_number(finite, policy):
        days = date_number_days(finite)
        lo, hi = _bounds(days, policy)
        return ColumnSchema(**base, logical_type=LogicalType.DATETIME, min_value=lo,
                            max_value=hi, datetime_unit="d", is_date=True,
                            pattern=DATE_NUMBER_PATTERN, notes=[DATE_NUMBER_NOTE])
    lo, hi = _bounds(v, policy)

    if not integral:
        # on the whole column under a minimum above 1 (ADR-0031: fewer than m rows written
        # with more decimals decide nothing); under research on the row sample, as released
        decimals = _detect_decimals(
            _numeric_values(s if count_minimum(policy) > 1 else sample), policy)
        return ColumnSchema(**base, logical_type=LogicalType.CONTINUOUS, decimals=decimals,
                            min_value=lo, max_value=hi)

    notes: list[str] = []
    # the rows that repeat a value enter as a stored count (ADR-0031): fewer than the minimum
    # are none, more a multiple of it
    ratio = (nn - stored_count(nn - k, nn, policy)) / nn
    hint = _name_hint(str(s.name))
    threshold = IDENTIFIER_HINT_UNIQUE_RATIO if hint else IDENTIFIER_MIN_UNIQUE_RATIO
    if nn >= IDENTIFIER_MIN_ROWS and ratio >= threshold:
        evidence = _integer_id_evidence(nonnull, finite, k, hint, s.len(), policy,
                                        kept=kept)
        # monotonicity alone is not evidence: a measurement exported sorted by value is
        # monotone too. It only supports a name hint or a dense range.
        if evidence and evidence != ["monotone sequence"]:
            conf = _margin(ratio, threshold, 1.0 - threshold) if ratio < 1.0 else 1.0
            return ColumnSchema(**base, logical_type=LogicalType.DISCRETE,
                                role=Role.IDENTIFIER, integer_valued=True, decimals=0,
                                min_value=lo, max_value=hi, confidence=conf,
                                notes=[f"identifier ({', '.join(evidence)})"])
        notes.append("nearly unique integer without identifier evidence; "
                     "override role to 'identifier' if it is a key")

    # (the distinct values with m - 1 rows taken away, ADR-0031, R4)
    kk = k if kept is None else kept
    # the stored confidence reads that count as a stored count (ADR-0031, R6: one rare value
    # more moved it by 0.05)
    kc = _stored_levels(kk, nn, policy)
    if kk <= CATEGORICAL_MAX_LEVELS:
        # Few-level integers stay numeric (DISCRETE): arithmetic in expressions keeps working,
        # rare values merge into numeric neighbours instead of a string "__other__" bucket,
        # and the randomized-PIT copula still captures their dependence. Nominal integer codes
        # should be overridden to categorical by the user.
        conf = _margin(kc, CATEGORICAL_MAX_LEVELS + 0.5, 5)
        return ColumnSchema(**base, logical_type=LogicalType.DISCRETE, integer_valued=True,
                            decimals=0, min_value=lo, max_value=hi, confidence=min(conf, 0.7),
                            notes=["few-level integer modeled as discrete; override "
                                   "logical_type to 'categorical' if the codes are nominal",
                                   *notes])

    if _zip_like_integers(str(s.name), finite, policy, kept=kk):
        notes.append("integer values look like fixed-width nominal codes (e.g. zip codes); "
                     "override logical_type to 'categorical' if they are not quantities")
    conf = _margin(kc, CATEGORICAL_MAX_LEVELS + 0.5, 10)
    if notes:
        conf = min(conf, 0.6)
    return ColumnSchema(**base, logical_type=LogicalType.DISCRETE, integer_valued=True,
                        decimals=0, min_value=lo, max_value=hi, confidence=conf, notes=notes)


#: a whole-number column in which every value writes a calendar date as ``YYYYMMDD``
#: (ADR-0022, ``io.values.DATE_NUMBER_PATTERN``) is a date: modeled as one and written back as
#: a number of that form
DATE_NUMBER_NOTE = ("a date written as a whole number (YYYYMMDD): modeled as a date and "
                    "written back as a number of that form, so every generated value is a "
                    "valid date (ADR-0022)")
#: ... with at least this many distinct values, over at least DATE_NUMBER_MIN_MONTHS months
#: (a value of a smooth integer column in this range is a valid date about 4 times in 100,
#: so 30 distinct valid ones do not happen by chance). This is a guard against chance with a
#: wide margin, not a quantity of evidence that rows add: under a minimum m the margin absorbs
#: the m - 1 rows taken away (ADR-0031, R3, the release review's decision of 2026-11-28), and the
#: distinct count kept without them needs ``DATE_NUMBER_MIN_DISTINCT - (m - 1)``: 30 under
#: ``research``, 21 under ``standard``, 11 under ``strict`` (11 distinct valid dates stand
#: by chance about 0.04 ** 11). No column read as a date with 30 distinct days is lost. The
#: months take the plain R3 (DATE_NUMBER_MIN_MONTHS on the kept count). This reading is for
#: this guard only.
DATE_NUMBER_MIN_DISTINCT = 30
DATE_NUMBER_MIN_MONTHS = 2
DATE_NUMBER_YEARS = (1800, 2200)


def is_date_number(values: np.ndarray, policy: DisclosurePolicySpec | None = None) -> bool:
    """Whether every finite value is a valid calendar date written as ``YYYYMMDD`` (years
    1800 to 2200), with at least ``DATE_NUMBER_MIN_DISTINCT`` distinct values over at least
    ``DATE_NUMBER_MIN_MONTHS`` months. With a policy, every value but fewer than its minimum
    (ADR-0031): the few are empty cells of the date column (``date_number_days`` gives NaN)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    lo, hi = DATE_NUMBER_YEARS
    if v.size == 0:
        return False
    days = date_number_days(v)
    bad = (~np.isfinite(days)) | (v < lo * 10_000 + 101) | (v > hi * 10_000 + 1231)
    if not holds_on_all_but_few(bad, policy):
        return False
    # distinct days and months with m - 1 rows taken away, the rarest first (ADR-0031, R3)
    u, counts = np.unique(v[~bad].astype(np.int64), return_counts=True)
    _, months = np.unique(u // 100, return_inverse=True)
    per_month = np.bincount(months, weights=counts).astype(np.int64)
    m = 1 if policy is None else count_minimum(policy)
    return not (distinct_kept(counts, policy) < DATE_NUMBER_MIN_DISTINCT - (m - 1)
                or distinct_kept(per_month, policy) < DATE_NUMBER_MIN_MONTHS)


def _zip_like_integers(name: str, finite: np.ndarray,
                       policy: DisclosurePolicySpec | None = None, *,
                       kept: int | None = None) -> bool:
    """Code-like name (zip, postal, ...), or non-negative integers of at most 5 digits whose
    zero-padded width is fixed at 5 (most values have 5 digits, the rest look like lost leading
    zeros) and that are sparse over their range (not a count or measurement). With a policy,
    fewer rows than its minimum below zero decide nothing, the range is read on the values with
    the most extreme entering by rank only, and the distinct count is ``kept`` (with ``m - 1``
    rows taken away; ADR-0031, R1, R4, R5)."""
    neg = int((finite < 0).sum())
    # (fewer negatives than the minimum beside at least the minimum of others: none)
    if finite.size == 0 or not (neg == 0 or (few(neg, policy)
                                             and not few(finite.size - neg, policy))):
        return False
    if _code_name_hint(name):
        return True
    a = finite if policy is None else rank_only(finite, policy)
    if a.max() >= 100_000 or a.max() < 10_000:
        return False
    k = np.unique(finite).size if kept is None else kept
    span = float(a.max() - a.min()) + 1.0
    return bool(np.mean(finite >= 10_000) >= 0.5 and span > 20 * k)


def _integer_id_evidence(nonnull: pl.Series, finite: np.ndarray, k: int, hint: bool,
                         total: int = 0, policy: DisclosurePolicySpec | None = None, *,
                         kept: int | None = None) -> list[str]:
    """The evidence that whole numbers are an identifier. With a policy (ADR-0031): fewer
    rows than its minimum out of order, in excess or off the width decide nothing (R1), the
    range is read on the values with the most extreme entering by rank only (R5), and the
    distinct count is ``kept`` (with ``m - 1`` rows taken away, R3)."""
    evidence: list[str] = []
    if hint:
        evidence.append("name hint")
    if nonnull.len() > 1:
        d = np.diff(finite)
        if d.size and (few(int((d <= 0).sum()), policy) or few(int((d >= 0).sum()), policy)):
            evidence.append("monotone sequence")
    if finite.size:
        a = finite if policy is None else rank_only(finite, policy)
        kk = k if kept is None else kept
        span = float(a.max() - a.min()) + 1.0
        lo, hi = np.quantile(a, [IDENTIFIER_DENSE_TRIM, 1.0 - IDENTIFIER_DENSE_TRIM])
        inner = float(hi - lo) + 1.0
        if span <= IDENTIFIER_DENSE_SPAN_FACTOR * kk:
            evidence.append("dense range")
        elif inner <= IDENTIFIER_DENSE_SPAN_FACTOR * kk * (1.0 - 2.0 * IDENTIFIER_DENSE_TRIM):
            evidence.append("dense range apart from outliers")
        if few(nonnull.len() - k, policy) and k >= IDENTIFIER_ALL_DISTINCT_ROWS:
            # a stored count (ADR-0031): the exact non-null count gives back the empty cells
            shown = k if policy is None else stored_count(k, max(total, k), policy)
            evidence.append(f"no repeated value in {shown:,} rows")
        absv = np.abs(finite)
        widths = np.floor(np.log10(np.where(absv > 0, absv, 1.0))).astype(np.int64)
        width = int(np.bincount(np.clip(widths, 0, None)).argmax())  # type: ignore[call-overload]
        if (width >= IDENTIFIER_FIXED_WIDTH_DIGITS - 1
                and few(int((widths != width).sum()), policy)):
            evidence.append("fixed-width code")
    return evidence


def _most_common_shape(sample: pl.Series, policy: DisclosurePolicySpec | None = None
                       ) -> tuple[str | None, float]:
    """The most common shape of the values (letters as ``A``, digits as ``9``) and its share.
    Under a policy with a count minimum ``m`` above 1 (the larger of ``min_category_support``
    and ``rare_cell_min``), a shape is stored only if at least ``m`` rows have it: the shape
    of fewer rows is the layout of their values (UUID keys: every key has a shape of its
    own). Shapes then rank by the multiple of ``m`` at or below their count, ties by the
    shape, so that fewer than ``m`` rows never order two, and the share is of the stored
    count (ADR-0031, R6). Under ``research`` (``m = 1``) the most common shape, as before."""
    vals = sample.drop_nulls()
    if vals.len() == 0:
        return None, 0.0
    shapes = (vals.str.slice(0, PATTERN_MAX_LENGTH)
              .str.replace_all(r"\p{L}", "A").str.replace_all(r"[0-9]", "9"))
    m = 1 if policy is None else count_minimum(policy)
    if m <= 1:
        vc = shapes.value_counts(name="__n").sort(["__n", shapes.name],
                                                  descending=[True, False])
        top = vc.row(0)
        return str(top[0]), float(top[1] / vals.len())
    # the quotient as a sort expression, no helper column (0.3.1), and the shapes under a
    # fixed name of their own, so that no column of the frame carries the user's name
    vc = shapes.rename("shape").value_counts(name="n").sort(
        [pl.col("n") // m, pl.col("shape")], descending=[True, False])
    top = vc.row(0)
    if int(top[1]) < m:
        return None, 0.0
    assert policy is not None
    return str(top[0]), float(stored_count(int(top[1]), vals.len(), policy) / vals.len())


def _probe_datetime(s: pl.Series, sample: pl.Series) -> tuple[str, bool, float, float] | None:
    """Best ISO format: (format, is_date, sample fraction parsed, full fraction parsed)."""
    smp = sample.drop_nulls().str.strip_chars()
    if smp.len() == 0:
        return None
    best: tuple[str, bool, float] | None = None
    for fmt, is_date in _ISO_FORMATS:
        target = pl.Date if is_date else pl.Datetime("us")
        parsed = smp.str.strptime(target, fmt, strict=False)
        frac = 1.0 - parsed.null_count() / smp.len()
        if best is None or frac > best[2]:
            best = (fmt, is_date, frac)
    if best is None or best[2] < DATETIME_PARSE_MIN_FRACTION:
        return None
    fmt, is_date, frac = best
    full = s.drop_nulls().str.strip_chars()
    target = pl.Date if is_date else pl.Datetime("us")
    parsed_full = full.str.strptime(target, fmt, strict=False)
    full_frac = 1.0 - parsed_full.null_count() / full.len()
    return fmt, is_date, frac, full_frac


#: the labels a boolean is stored with when fewer than the policy's minimum of rows write its
#: label in any form: the engine's own (``profiling.univariate.fit_categorical``'s labels of a
#: boolean without text labels, and how a Boolean is written as text)
BOOL_FIXED_LABELS = ("False", "True")


def _bool_labels(values: list[Any], policy: DisclosurePolicySpec | None = None,
                 counts: dict[str, int] | None = None) -> tuple[str, str] | None:
    """``(false_label, true_label)`` in their exact source spelling, or None if ambiguous.
    Which source value is the true label is decided by its token (``_TRUE_TOKENS``), never by
    order or count. With a policy and the column's ``counts`` per source value, each label is
    decided by its own minimum of rows (ADR-0031, R2): a spelling written by at least ``m``
    rows is stored as written; otherwise the token (stripped, lower case) when at least ``m``
    rows write it in any spelling; otherwise the engine's own label (``BOOL_FIXED_LABELS``)."""
    false_l = [str(v) for v in values if str(v).strip().lower() in _FALSE_TOKENS]
    true_l = [str(v) for v in values if str(v).strip().lower() in _TRUE_TOKENS]
    if not (len(false_l) == 1 and len(true_l) == 1):
        return None
    m = 1 if policy is None else count_minimum(policy)
    if m <= 1 or counts is None:
        return false_l[0], true_l[0]

    def label(spelling: str, fixed: str) -> str:
        if counts.get(spelling, 0) >= m:
            return spelling
        token = spelling.strip().lower()
        if sum(c for v, c in counts.items() if v.strip().lower() == token) >= m:
            return token
        return fixed

    return label(false_l[0], BOOL_FIXED_LABELS[0]), label(true_l[0], BOOL_FIXED_LABELS[1])


def _value_counts(s: pl.Series) -> dict[str, int]:
    vc = s.drop_nulls().cast(pl.String).rename("value").value_counts(name="n")
    return {str(v): int(n) for v, n in vc.iter_rows()}


def _stored_levels(kept: int, nn: int, policy: DisclosurePolicySpec) -> int:
    """The number of distinct values a stored confidence reads: under a minimum above 1 the
    stored count of ``kept`` (the distinct values left with ``m - 1`` rows taken away) among
    the ``nn`` filled rows, so that one rare value more does not move it (ADR-0031, R6);
    under ``research`` ``kept`` as it is."""
    if count_minimum(policy) <= 1:
        return int(kept)
    return int(stored_count(kept, nn, policy))


def _counts(s: pl.Series) -> np.ndarray:
    """The rows of each distinct non-null value of ``s`` (under fixed names: a user's column
    may carry any name, ``__n__`` included)."""
    return s.drop_nulls().rename("value").value_counts(name="n")["n"].to_numpy()


def _bool_spellings(s: pl.Series, labels: tuple[str, str],
                    policy: DisclosurePolicySpec) -> pl.Series:
    """The two source spellings a text boolean was decided on, written as its stored labels
    where those differ (``_bool_labels``, ADR-0031, R2), so that the marginal and every other
    reader see what is stored. Beside a third value the two labels are of at least ``m`` rows
    each, stored as written; a stray value of fewer than ``m`` rows whose token (stripped,
    lower case) has a meaning in the engine's boolean table is written as the label of that
    meaning ("NO" is "No"), and any other stray stays as it is (none for the boolean;
    the release review's decision, 0.3.2). Returns ``s`` itself when nothing changes."""
    m = count_minimum(policy)
    if m <= 1:
        return s
    t = s.cast(pl.String)
    vals = t.drop_nulls().unique().to_list()
    if len(vals) < 2:
        return s
    false_l, true_l = labels
    counts = _value_counts(t) if len(vals) > 2 else {}
    mapping = {}
    for v in vals:
        token = str(v).strip().lower()
        if len(vals) == 2:
            target: str | None = true_l if token in _TRUE_TOKENS else false_l
        elif v in labels or counts.get(v, 0) >= m:
            continue
        else:
            target = (true_l if token in _TRUE_TOKENS else
                      false_l if token in _FALSE_TOKENS else None)
        if target is not None and v != target:
            mapping[v] = target
    if not mapping:
        return s
    out = t.replace(mapping)
    return out if s.dtype == pl.String else out.cast(s.dtype)


def parse_numeric_strings(s: pl.Series, pattern: str | None = NUMERIC_PARSE) -> pl.Series:
    """Parse a numeric-string column (see ``NUMERIC_PARSE``) to Float64.

    Values are stripped of surrounding whitespace; NA tokens (``NUMERIC_NA_TOKENS``, case
    insensitive) become null; with ``pattern == NUMERIC_PARSE_PERCENT`` a trailing ``"%"`` is
    removed (the number is kept as written, e.g. ``"12.5%"`` -> 12.5). Anything else that does
    not parse becomes null.
    """
    t = s.cast(pl.String).str.strip_chars()
    if numeric_rule(pattern) == NUMERIC_PARSE_PERCENT:
        t = t.str.strip_suffix("%").str.strip_chars()
    na = t.str.to_lowercase().is_in(list(NUMERIC_NA_TOKENS))
    t = pl.select(pl.when(na).then(None).otherwise(t).alias(s.name)).to_series()
    return t.cast(pl.Float64, strict=False).fill_nan(None)


def _whole_floats(s: pl.Series, policy: DisclosurePolicySpec | None) -> pl.Series:
    """``s`` (a float column) with its non-whole values rounded half to even when they are
    held by fewer rows than the policy's minimum (and at least one) and at least the minimum
    of rows are whole (the support side of R1: where neither side holds the minimum, nothing
    is changed); ``s`` itself otherwise (under a minimum of 1 always). The dtype stays; nulls
    stay null."""
    v = s.cast(pl.Float64).fill_nan(None).to_numpy().astype(np.float64)
    fin = np.isfinite(v)
    off = fin & (v != np.rint(np.where(fin, v, 0.0)))
    n_off = int(np.count_nonzero(off))
    if n_off == 0 or not few(n_off, policy) or few(int(fin.sum()) - n_off, policy):
        return s
    v[off] = np.rint(v[off])
    return pl.Series(s.name, v).fill_nan(None).cast(s.dtype)


def _whole_text(s: pl.Series, parsed: pl.Series, whole: pl.Series, pattern: str | None
                ) -> pl.Series:
    """The numeric strings ``s`` with each value that ``whole`` rounded (``parsed`` against
    ``whole``) written as the whole number (with its ``%`` for the percent rule)."""
    a, b = parsed.to_numpy(), whole.to_numpy()
    changed = np.isfinite(a) & (a != b)
    if not changed.any():
        return s
    suffix = "%" if numeric_rule(pattern) == NUMERIC_PARSE_PERCENT else ""
    texts = s.to_list()
    for i in np.flatnonzero(changed):
        texts[int(i)] = f"{int(b[int(i)])}{suffix}"
    return pl.Series(s.name, texts, dtype=s.dtype)


def whole_values(df: pl.DataFrame, columns: list[ColumnSchema] | tuple[ColumnSchema, ...],
                 policy: DisclosurePolicySpec) -> pl.DataFrame:
    """``df`` with the few non-whole values of every column the schema reads as whole made
    whole (ADR-0031, reading R1): a float or numeric-string column of which fewer than the
    policy's minimum of rows are not whole is profiled on those values made whole (rounded
    half to even; ``profile_structure``), and this gives the frame the same values, so that
    no model, key, pseudonym or statistic reads the fraction of so few rows. A float column
    stays float; a numeric-string column keeps its text but for those values, written as the
    whole number. Nulls stay null. A column the schema calls ``continuous`` (an override) and
    a column of at least the minimum of non-whole rows are left as they are, and under a
    minimum of 1 (``research``) nothing is rounded. A text boolean whose stored labels are not
    the source spellings (fewer than the minimum of rows write them, ``_bool_labels``) has its
    two spellings written as the stored labels (``_bool_spellings``). Called by the profiler
    after the schema, before any other reader. Returns ``df`` itself when nothing changes."""
    out = []
    for c in columns:
        if c.logical_type == LogicalType.CONTINUOUS or c.name not in df.columns:
            continue
        s = df[c.name]
        if (c.logical_type == LogicalType.BOOLEAN and c.bool_labels is not None
                and (s.dtype == pl.String or isinstance(s.dtype, pl.Categorical))):
            r = _bool_spellings(s, c.bool_labels, policy)
        elif s.dtype.is_float():
            r = _whole_floats(s, policy)
        elif s.dtype == pl.String and numeric_rule(c.pattern) in NUMERIC_PATTERNS:
            parsed = parse_numeric_strings(s, c.pattern)
            r = _whole_text(s, parsed, _whole_floats(parsed, policy), c.pattern)
        else:
            continue
        if r is not s:
            out.append(r)
    return df.with_columns(out) if out else df


def _numeric_string(s: pl.Series, sample: pl.Series, base: dict[str, Any],
                    policy: DisclosurePolicySpec) -> ColumnSchema | None:
    """A string column whose non-NA values all parse as numbers (optionally all with a ``%``
    suffix) is profiled as a number with ``pattern`` set to the parse rule."""
    smp = sample.drop_nulls().str.strip_chars()
    if smp.len() == 0:
        return None
    nonna = smp.filter(~smp.str.to_lowercase().is_in(list(NUMERIC_NA_TOKENS)))
    if nonna.len() == 0:
        return None
    # all but fewer rows than the minimum parse (ADR-0031): the few that do not are empty cells
    pct = holds_on_all_but_few(~nonna.str.ends_with("%").to_numpy(), policy)
    pattern = NUMERIC_PARSE_PERCENT if pct else NUMERIC_PARSE
    if not few(parse_numeric_strings(nonna, pattern).null_count(), policy):
        return None
    full = parse_numeric_strings(s, pattern)
    # whole numbers but for fewer rows than the minimum: profiled as the whole numbers those
    # rows are made (ADR-0031; ``whole_values`` writes them so in the frame)
    whole = _whole_floats(full, policy)
    if whole is not full:
        s, full = _whole_text(s, full, whole, pattern), whole
    raw_nonnull = s.drop_nulls()
    n_bad = int(full.null_count() - s.null_count())
    lowered = raw_nonnull.str.strip_chars().str.to_lowercase()
    n_na = int(lowered.is_in(list(NUMERIC_NA_TOKENS)).sum())
    if not few(n_bad - n_na, policy):  # values outside the sample that do not parse
        return None
    nn = full.len() - full.null_count()
    if nn == 0:
        return None
    k = int(full.drop_nulls().n_unique())
    nb = {**base, "n_unique": _coarse_n_unique(k, policy),
          "nullable": full.null_count() > 0,
          "null_fraction": float(full.null_count() / full.len())}
    col = _numeric(full, parse_numeric_strings(sample, pattern), nb, k, nn, policy,
                   kept=distinct_kept(_counts(full), policy))
    note = (f"numeric strings parsed as numbers (rule {pattern!r}: whitespace stripped, "
            f"NA tokens {sorted(NUMERIC_NA_TOKENS)} are missing"
            + (", '%' suffix removed" if pct else "") + ")")
    notes = [note, *col.notes]
    if n_bad > n_na:
        stray = stored_count(n_bad - n_na, int(raw_nonnull.len()), policy)
        notes.append(f"{stray if stray else 'a few'} values that are not numbers are read as "
                     f"empty cells (ADR-0031)")
    if not pct and col.logical_type in (LogicalType.CONTINUOUS, LogicalType.DISCRETE):
        style, style_note = written_form(s, full, policy)
        if style:
            pattern = pattern + style
            notes.append(style_note)
    return col.model_copy(update={"pattern": pattern, "notes": notes})


#: a decade of magnitude gets a written number of decimals of its own when at least
#: ``max(min_category_support, 5)`` rows lie in it and every one is written with that number
WRITTEN_MIN_ROWS = 5


def written_form(raw: pl.Series, parsed: pl.Series, policy: DisclosurePolicySpec
                 ) -> tuple[str, str]:
    """The written form of numbers kept as text (ADR-0022), as a pattern suffix
    (``io.values.numeric_style``) and a note; ``("", "")`` when there is nothing to keep.

    - **width**: every non-null string has the same length and is padded with spaces on one
      side only (right-aligned or left-aligned numbers of a fixed-width file);
    - **decimals by decade**: in each decade of magnitude held by at least
      ``max(min_category_support, 5)`` rows, the number of decimals every row of that decade
      is written with (counts written as ``123456`` beside rates written as ``4.0``); kept only
      when the decades differ, and never for numbers in scientific notation;
    - **missing values**: the NA token (from ``NUMERIC_NA_TOKENS``, a fixed list) when every
      missing value is written with the same one.

    Nothing here is a value: a length every row shares, a count of decimals per decade of at
    least ``min_category_support`` rows, a token of a fixed list."""
    text = raw.cast(pl.String)
    ok = text.is_not_null().to_numpy()
    if not ok.any():
        return "", ""
    t = text.filter(pl.Series(ok))
    parts: list[str] = []
    said: list[str] = []
    lengths = t.str.len_chars()
    stripped = t.str.strip_chars()
    # one width but for fewer rows than the minimum, each side's padding read on the rows of
    # that width, and a shorter number on at least the minimum of them (ADR-0031, R1 and R2)
    w = int(cast(int, lengths.mode().sort()[-1]))
    on = (lengths == w).to_numpy()
    if few(int((~on).sum()), policy) and not few(int(on.sum()), policy) and w > 1:
        tw = t.filter(pl.Series(on))
        right = bool((tw.str.strip_chars_end() == tw).all())    # padded on the left only
        left = bool((tw.str.strip_chars_start() == tw).all())   # padded on the right only
        if (not few(int((tw.str.strip_chars().str.len_chars() < w).sum()), policy)
                and (right != left)):
            parts.append(f"w={w if right else -w}")
            said.append(f"{'right' if right else 'left'}-aligned to {w} characters")
    num = parsed.filter(pl.Series(ok)).to_numpy().astype(np.float64)
    good = np.isfinite(num)
    plain = stripped.str.contains(r"^[+-]?[0-9]*\.?[0-9]*$").to_numpy()
    use = good & plain
    m = max(int(policy.min_category_support), WRITTEN_MIN_ROWS)
    if use.sum() >= m and holds_on_all_but_few(~plain[good], policy):
        dec = (stripped.filter(pl.Series(use)).str.extract(r"\.([0-9]*)$")
               .str.len_chars().fill_null(0).to_numpy())
        band = decade_of(num[use])
        found: dict[int, int] = {}
        for b in np.unique(band):
            d = dec[band == b]
            # (the decimals of all but fewer rows than the minimum, ADR-0031, R1)
            top = int(np.bincount(d).argmax()) if d.size else 0  # type: ignore[call-overload]
            if d.size >= m and holds_on_all_but_few(d != top, policy):
                found[int(b)] = top
        if len(set(found.values())) > 1:
            parts.append("d=" + ",".join(f"{b}:{d}" for b, d in sorted(found.items())))
            said.append("decimals by magnitude (" + ", ".join(
                f"{'zero' if b == ZERO_DECADE else f'from {_decade_text(b)}'}: {d}"
                for b, d in sorted(found.items())) + ")")
    missing = stripped.filter(pl.Series(~good))
    tokens = missing.unique().to_list()
    # (a token is kept for at least the minimum of empty cells: fewer are none, ADR-0031)
    if (not few(missing.len(), policy) and len(tokens) == 1
            and tokens[0].lower() in NUMERIC_NA_TOKENS
            and STYLE_SEPARATOR not in tokens[0]):
        parts.append(f"na={tokens[0]}")
        said.append(f"missing values written as {tokens[0]!r}" if tokens[0]
                    else "missing values written as empty text")
    if not parts:
        return "", ""
    return (STYLE_SEPARATOR + STYLE_SEPARATOR.join(parts),
            "numbers kept as text are written as in the source: " + "; ".join(said)
            + " (ADR-0022)")


def _decade_text(b: int) -> str:
    return f"{10.0 ** b:g}"


def _fixed_width_code(smp: pl.Series, hint: bool,
                      policy: DisclosurePolicySpec | None = None) -> bool:
    """All-digit strings of one width, zero-padded (values that start with '0') or with a
    code-like name (zip, postal, ...): nominal codes, not numbers. With a policy, fewer rows
    than its minimum off the digits or the width, and fewer zero-led values, decide nothing
    (ADR-0031)."""
    if smp.len() == 0 or not holds_on_all_but_few(
            ~smp.str.contains(r"^[0-9]+$").to_numpy(), policy):
        return False
    lengths = smp.str.len_chars()
    width = lengths.mode().sort()[-1] if lengths.len() else 0
    if not holds_on_all_but_few((lengths != width).to_numpy(), policy) or int(width) < 2:
        return False
    return hint or not few(int(smp.str.starts_with("0").sum()), policy)


def _code_name_hint(name: str) -> bool:
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", snake) if t]
    return any(t in CODE_NAME_TOKENS for t in tokens)


def _string(s: pl.Series, sample: pl.Series, base: dict[str, Any], k: int, nn: int,
            policy: DisclosurePolicySpec, *, kept: int | None = None) -> ColumnSchema:
    notes: list[str] = []
    if k == 2 and _boolean_pair(s.drop_nulls().unique().to_list()):
        labels = _bool_labels(s.drop_nulls().unique().to_list(), policy, _value_counts(s))
        return ColumnSchema(**base, logical_type=LogicalType.BOOLEAN, bool_labels=labels,
                            notes=["string coded boolean"])

    probe = _probe_datetime(s, sample)
    if probe is not None:
        fmt, is_date, _, full_frac = probe
        # every value but fewer rows than the minimum parses: the few are empty cells
        # (ADR-0031)
        if few(int(round((1.0 - full_frac) * s.drop_nulls().len())), policy):
            target = pl.Date if is_date else pl.Datetime("us")
            parsed = s.str.strip_chars().str.strptime(target, fmt, strict=False)
            stray = int(parsed.null_count() - s.null_count())
            if stray:
                shown = stored_count(stray, int(s.drop_nulls().len()), policy)
                notes.append(f"{shown if shown else 'a few'} values that are not dates are "
                             f"read as empty cells (ADR-0031)")
            v, unit = _temporal_values(parsed)
            lo, hi = _bounds(v, policy)
            return ColumnSchema(**base, logical_type=LogicalType.DATETIME, min_value=lo,
                                max_value=hi, pattern=fmt, confidence=0.9,
                                **_datetime_meta(parsed.dtype, unit),
                                notes=[f"ISO {'date' if is_date else 'datetime'} strings "
                                       f"parsed with format {fmt!r}; cast to a temporal dtype "
                                       "before generation", *notes])
        notes.append(f"{stored_rate(full_frac, int(s.drop_nulls().len()), policy):.1%} of "
                     f"values parse as ISO dates/datetimes ({fmt!r}); "
                     "kept as string because parsing is not unambiguous")

    smp = sample.drop_nulls()
    hint = _name_hint(str(s.name))
    ratio = (nn - stored_count(nn - k, nn, policy)) / nn     # (ADR-0031)
    lengths = smp.str.len_chars()
    # the mean length is a magnitude: the m - 1 longest and shortest values enter it by rank
    # only, so one very long value does not make free text (ADR-0031, R5)
    if count_minimum(policy) > 1 and lengths.len():
        mean_len = float(rank_only(lengths.cast(pl.Float64).to_numpy(), policy).mean())
    else:
        mean_len = float(cast(float, lengths.mean() or 0.0))
    space_frac = float(cast(float, smp.str.contains(r"\s").mean() or 0.0))
    id_threshold = IDENTIFIER_HINT_UNIQUE_RATIO if hint else IDENTIFIER_MIN_UNIQUE_RATIO
    id_like = (nn >= IDENTIFIER_MIN_ROWS and ratio >= id_threshold
               and space_frac < TEXT_SPACE_FRACTION)

    # the limit reads the stored count of the filled rows (ADR-0031, R4: 5% of the exact
    # count moved with each empty cell above 1,000 rows)
    nn_limit = (stored_count(nn, s.len(), policy) or nn) if count_minimum(policy) > 1 else nn
    cat_limit = max(STRING_CATEGORICAL_MIN_LEVELS, STRING_CATEGORICAL_MAX_FRACTION * nn_limit)
    # (the labels left when m - 1 rows are taken away, the rarest first: a label of fewer
    # rows refuses nothing, it is pooled as rare labels are; ADR-0031, R4)
    kk = k if kept is None else kept
    kc = _stored_levels(kk, nn, policy)          # (what the stored confidences read, R6)
    if kk <= cat_limit and not id_like:
        conf = _margin(kc, cat_limit + 0.5, max(5.0, 0.2 * cat_limit))
        return ColumnSchema(**base, logical_type=LogicalType.CATEGORICAL, confidence=conf,
                            notes=notes)

    code = _fixed_width_code(smp, _code_name_hint(str(s.name)), policy)
    if code and not id_like:
        # zero-padded fixed-width codes (zip codes, ...) are nominal: model them as categories
        # (levels below the support minimum are pooled) instead of excluding the column
        shown = _coarse_n_unique(stored_count(kk, nn, policy), policy)
        extra = ([] if kk <= CODE_CATEGORICAL_MAX_LEVELS else
                 [f"high-cardinality code ({shown} levels): levels below the "
                  "support minimum are pooled into '__other__'"])
        return ColumnSchema(**base, logical_type=LogicalType.CATEGORICAL, confidence=0.8,
                            notes=[*notes, "fixed-width digit codes (leading zeros kept) "
                                   "modeled as categorical", *extra])
    if not code:
        numeric_col = _numeric_string(s, sample, base, policy)
        if numeric_col is not None:
            return numeric_col.model_copy(update={"notes": [*notes, *numeric_col.notes]})

    pattern, share = _most_common_shape(smp, policy)
    if id_like:
        conf = _margin(ratio, id_threshold, 1.0 - id_threshold) if ratio < 1.0 else 1.0
        why = "name hint, " if hint else ""
        return ColumnSchema(**base, logical_type=LogicalType.STRING, role=Role.IDENTIFIER,
                            pattern=pattern, confidence=conf,
                            notes=[*notes, f"identifier ({why}unique ratio {ratio:.3f})"])

    if mean_len > TEXT_MEAN_LENGTH or space_frac >= TEXT_SPACE_FRACTION:
        conf = max(_margin(mean_len, TEXT_MEAN_LENGTH, 15), _margin(space_frac,
                                                                     TEXT_SPACE_FRACTION, 0.3))
        return ColumnSchema(**base, logical_type=LogicalType.TEXT, role=Role.EXCLUDED,
                            confidence=conf,
                            notes=[*notes, "free text (high cardinality, long or multi-word "
                                   "values); excluded from generation"])

    conf = _margin(kc, cat_limit, max(5.0, 0.2 * cat_limit))
    return ColumnSchema(**base, logical_type=LogicalType.STRING, role=Role.EXCLUDED,
                        pattern=pattern, confidence=conf,
                        notes=[*notes, _STRUCTURED_NOTE,
                               f"most common shape covers {share:.0%} of sampled values"
                               if pattern is not None else
                               "no shape is common to the policy's minimum of rows"])


# ---------------------------------------------------------------------------------------------
# Overrides
# ---------------------------------------------------------------------------------------------


def _check_overrides(overrides: dict[str, dict] | None, columns: list[str]) -> dict[str, dict]:
    if overrides is None:
        return {}
    if not isinstance(overrides, dict):
        raise ProfilingError("overrides must be a dict of column name -> dict of fields")
    allowed = set(ColumnSchema.model_fields) - _OVERRIDE_FORBIDDEN
    known = set(columns)
    for name, spec in overrides.items():
        if name not in known:
            raise ProfilingError(f"override for unknown column {name!r}; "
                                 f"columns are {columns}")
        if not isinstance(spec, dict):
            raise ProfilingError(f"override for {name!r} must be a dict, got "
                                 f"{type(spec).__name__}")
        bad = sorted(set(spec) - allowed)
        if bad:
            raise ProfilingError(f"override for {name!r} has unknown or forbidden fields {bad}; "
                                 f"allowed: {sorted(allowed)}")
    return overrides


def _apply_override(col: ColumnSchema, spec: dict, s: pl.Series,
                    policy: DisclosurePolicySpec, sample: pl.Series | None = None
                    ) -> ColumnSchema:
    data = col.model_dump()
    data.update(spec)
    data["overridden"] = True
    try:
        new = ColumnSchema.model_validate(data)
    except ValidationError as exc:
        raise ProfilingError(f"invalid override for column {col.name!r}: {exc}") from None

    # Keep derived facts consistent when the logical type changes (explicit values win).
    updates: dict[str, Any] = {}
    lt = new.logical_type
    if "logical_type" in spec and lt != col.logical_type:
        if ("role" not in spec and new.role in (Role.IDENTIFIER, Role.EXCLUDED)
                and lt not in (LogicalType.TEXT, LogicalType.STRING)):
            updates["role"] = Role.FEATURE
        numeric_src = s.dtype.is_numeric() or s.dtype == pl.Boolean
        if lt in (LogicalType.CONTINUOUS, LogicalType.DISCRETE) and numeric_src:
            v = _numeric_values(s.fill_nan(None) if s.dtype.is_float() else s)
            if "min_value" not in spec and "max_value" not in spec:
                updates["min_value"], updates["max_value"] = _bounds(v, policy)
            if lt == LogicalType.DISCRETE and "integer_valued" not in spec:
                updates["integer_valued"] = True
            if "decimals" not in spec and new.decimals is None:
                updates["decimals"] = 0 if lt == LogicalType.DISCRETE else _detect_decimals(v)
        if col.logical_type == LogicalType.DATETIME and "pattern" not in spec:
            updates["pattern"] = None          # the strptime format no longer applies
    if updates:
        new = new.model_copy(update=updates)
    if new.role == Role.REFERENCE:
        return _override_reference(col, new, spec, s, policy)
    return _override_pseudonym(col, new, spec, s, policy, s if sample is None else sample)


def _whole_but_few(s: pl.Series, policy: DisclosurePolicySpec | None) -> bool:
    """Whether the values of ``s`` are whole numbers, or whole but for fewer rows than the
    policy's minimum while at least the minimum are whole (ADR-0031, reading R1 with its
    support side; ``whole_values`` makes those few whole before any reader); True for a
    column that is not a float."""
    if not s.dtype.is_float():
        return True
    nn = s.fill_nan(None).drop_nulls()
    if nn.len() == 0:
        return True
    off = int((nn != nn.round(0)).sum())
    return off == 0 or (few(off, policy) and not few(nn.len() - off, policy))


def _override_reference(col: ColumnSchema, new: ColumnSchema, spec: dict,
                        s: pl.Series, policy: DisclosurePolicySpec | None = None
                        ) -> ColumnSchema:
    """``role: "reference"`` opts a text or whole-number column in (ADR-0013)."""
    if "logical_type" in spec and new.logical_type != LogicalType.DISCRETE:
        raise ProfilingError(
            f"invalid override for column {col.name!r}: the role 'reference' is modeled by "
            f"group sizes; it cannot have logical_type '{new.logical_type.value}'")
    if not supports_reference(s.dtype, _whole_but_few(s, policy)):
        raise ProfilingError(
            f"invalid override for column {col.name!r}: a {s.dtype} column cannot have the "
            f"role 'reference'; it needs text or integer keys")
    if col.role == Role.REFERENCE:
        return new
    out = _as_reference(new, s, "role 'reference' set by override")
    return out.model_copy(update={"overridden": True})


def _override_pseudonym(col: ColumnSchema, new: ColumnSchema, spec: dict, s: pl.Series,
                        policy: DisclosurePolicySpec, sample: pl.Series) -> ColumnSchema:
    """Keep the ``pseudonym`` role consistent under an override (ADR-0010).

    * ``role: "pseudonym"`` opts a text or integer-coded column in; the column becomes a
      categorical.
    * Any other explicit role opts a detected column out.
    * Without an explicit role, a detected column stays protected when the override makes or
      keeps it categorical; a ``logical_type`` override to anything else is taken as a
      statement about the column and drops the default.
    """
    def noted(c: ColumnSchema, note: str, **update: Any) -> ColumnSchema:
        return c.model_copy(update={**update, "notes": [*c.notes, note]})

    explicit_role = "role" in spec
    explicit_type = "logical_type" in spec
    lt = new.logical_type
    was = col.role == Role.PSEUDONYM
    if explicit_role and new.role != Role.PSEUDONYM:
        if was and new.role == Role.FEATURE:
            return noted(new, "real values kept: role 'feature' set by override")
        return new
    if not explicit_role and was and explicit_type and lt != LogicalType.CATEGORICAL:
        role = (Role.EXCLUDED if lt in (LogicalType.TEXT, LogicalType.STRING)
                else Role.FEATURE)
        return noted(new, f"personal-data default dropped: logical_type '{lt.value}' set by "
                          f"override", role=role)
    text = s.cast(pl.String) if s.dtype == pl.Categorical or isinstance(s.dtype, pl.Enum) else s
    reason = "role 'pseudonym' set by override"
    if (not explicit_role and not was and explicit_type and lt == LogicalType.CATEGORICAL
            and col.role == Role.EXCLUDED and new.role == Role.FEATURE
            and not (policy.sensitive or policy.profile == "research")):
        # a detected column that was excluded for want of repeats, now made categorical
        k = int(text.drop_nulls().n_unique())
        probe = col.model_copy(update={"role": Role.FEATURE})
        if _personal_hint(probe, text, sample.cast(text.dtype, strict=False), k) is not None:
            new = new.model_copy(update={"role": Role.PSEUDONYM})
            reason = ("looks like personal data: role 'pseudonym' applies with the categorical "
                      f"override ({_OPT_OUT})")
    if new.role != Role.PSEUDONYM:
        return new
    if explicit_type and lt != LogicalType.CATEGORICAL:
        raise ProfilingError(f"invalid override for column {col.name!r}: the role 'pseudonym' "
                             f"is a categorical; it cannot have logical_type '{lt.value}'")
    if not supports_pseudonym(s.dtype, _whole_but_few(s, policy)):
        raise ProfilingError(
            f"invalid override for column {col.name!r}: a {s.dtype} column cannot have the "
            f"role 'pseudonym'; it needs text or integer codes (cast the column to strings "
            f"to pseudonymise it anyway)")
    if was and new.logical_type == LogicalType.CATEGORICAL and not explicit_role:
        return new
    if was and explicit_role:
        return new
    return _as_pseudonym(new, text, reason)
