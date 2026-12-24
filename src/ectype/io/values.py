"""Conversions between polars columns and the engine's numeric value domain.

See docs/guide/03-concepts.md ("Value conventions"). Everything statistical works on float64 arrays with
NaN for null; this module is the single place that maps to and from source dtypes.
"""

from __future__ import annotations

import re

import numpy as np
import polars as pl

from ectype.fingerprint.schema import ColumnSchema
from ectype.types import LogicalType

OTHER = "__other__"

_UNIT_SCALE = {"ns": 1, "us": 1_000, "ms": 1_000_000, "s": 1_000_000_000}


def category_labels(s: pl.Series) -> pl.Series:
    """Canonical string labels for a categorical column (the single labelling rule used by
    marginals, metrics and the encoder). Integral floats are labelled like ints ("1", not "1.0");
    booleans become "True"/"False". A float NaN is always a missing value (null label), like
    everywhere else in the value domain."""
    if s.dtype == pl.Boolean:
        return s.cast(pl.String).str.replace("true", "True").str.replace("false", "False")
    if s.dtype.is_float():
        s = s.fill_nan(None)
        nn = s.drop_nulls()
        if nn.len() == 0 or bool((nn == nn.round(0)).all()):
            return s.cast(pl.Int64, strict=False).cast(pl.String)
    if isinstance(s.dtype, (pl.Categorical, pl.Enum)):
        return s.cast(pl.String)
    return s.cast(pl.String)


_labels = category_labels


def category_codes(s: pl.Series, categories: np.ndarray) -> np.ndarray:
    """Map labels to integer codes (float64, NaN for null). Unknown labels map to the
    ``__other__`` code if present, else NaN."""
    cats = [str(c) for c in categories]
    lookup = {c: float(i) for i, c in enumerate(cats)}
    other = lookup.get(OTHER, np.nan)
    labels = category_labels(s)
    out = labels.replace_strict(lookup, default=other, return_dtype=pl.Float64) \
        .to_numpy().astype(np.float64)
    out[labels.is_null().to_numpy()] = np.nan    # (a null takes no default)
    return out


_TRUE = {"1", "true", "t", "yes", "y", "1.0"}
_FALSE = {"0", "false", "f", "no", "n", "0.0"}


def _truthy(label: str) -> bool:
    """Case-insensitive truth of a boolean label ("Y", "yes", "True", "1", ...)."""
    return label.strip().lower() in _TRUE


def _boolean_output(name: str, truth: list[bool | None], col: ColumnSchema) -> pl.Series:
    """Decoded boolean values in the source representation: the source's own spellings when
    ``col.bool_labels`` is known, 0/1 for integer-coded flags, else ``pl.Boolean``."""
    if col.bool_labels is not None:
        false_label, true_label = col.bool_labels
        out = pl.Series(name, [None if t is None else (true_label if t else false_label)
                               for t in truth], dtype=pl.String)
        if col.physical_dtype.startswith("Categorical"):
            return out.cast(pl.Categorical)
        return out
    b = pl.Series(name, truth, dtype=pl.Boolean)
    target = _target_dtype(col)
    if target.is_integer():
        return b.cast(target)          # 0/1 coded source
    return b


def as_boolean(s: pl.Series) -> pl.Series:
    """Normalise a boolean-like column (Boolean, 0/1 ints, yes/no strings) to pl.Boolean."""
    if s.dtype == pl.Boolean:
        return s
    low = s.cast(pl.String).str.to_lowercase()
    return pl.Series(s.name, [None if v is None else (True if v in _TRUE else
                                                      False if v in _FALSE else None)
                              for v in low.to_list()], dtype=pl.Boolean)


#: ``ColumnSchema.pattern`` prefix of numbers stored as strings ("12.5", "40%"), see
#: ``profiling.structural.parse_numeric_strings``
NUMERIC_PARSE_PREFIX = "numeric_parse"


#: ``ColumnSchema.pattern`` of a date written as a whole number ``YYYYMMDD`` (ADR-0022): the
#: column is a ``datetime`` date whose source dtype is a number
DATE_NUMBER_PATTERN = "%Y%m%d"


def is_date_number_column(col: ColumnSchema) -> bool:
    """A date column written as whole numbers ``YYYYMMDD`` (ADR-0022)."""
    return (col.logical_type == LogicalType.DATETIME and col.pattern == DATE_NUMBER_PATTERN
            and not col.physical_dtype.startswith(("String", "Utf8", "Date", "Datetime")))


def date_number_days(values: np.ndarray) -> np.ndarray:
    """Days since 1970-01-01 of ``YYYYMMDD`` numbers; NaN for a value that is not a valid
    date (or not finite)."""
    v = np.asarray(values, dtype=np.float64)
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v) & (v >= 0) & (v < 1e8)
    ok[ok] = v[ok] == np.rint(v[ok])
    if not ok.any():
        return out
    s = pl.Series(np.rint(v[ok]).astype(np.int64)).cast(pl.String).str.to_date(
        DATE_NUMBER_PATTERN, strict=False)
    out[ok] = s.cast(pl.Int32).cast(pl.Float64).fill_null(np.nan).to_numpy()
    return out


def days_date_number(days: np.ndarray) -> np.ndarray:
    """``YYYYMMDD`` numbers of whole days since 1970-01-01 (NaN stays NaN)."""
    d = np.asarray(days, dtype=np.float64)
    out = np.full(d.shape, np.nan)
    ok = np.isfinite(d)
    if ok.any():
        s = pl.Series(np.rint(d[ok]).astype(np.int64)).cast(pl.Int32).cast(pl.Date)
        out[ok] = (s.dt.year().cast(pl.Int64) * 10_000 + s.dt.month().cast(pl.Int64) * 100
                   + s.dt.day().cast(pl.Int64)).cast(pl.Float64).to_numpy()
    return out


#: separates the parse rule of a numeric-string ``pattern`` from its written form (ADR-0022):
#: ``numeric_parse;w=12;d=0:1,1:1,3:0;na=-`` is the rule ``numeric_parse`` with values right-
#: aligned to 12 characters (``w=-12``: left-aligned), written with 1 decimal in the decades
#: [1, 10) and [10, 100) and none from 1000 on, and missing values written as ``-``. A reader
#: that knows only the rule writes the numbers its own way.
STYLE_SEPARATOR = ";"
#: decade key of the value zero in the ``d=`` list
ZERO_DECADE = -99


def numeric_rule(pattern: str | None) -> str | None:
    """The parse rule of a numeric-string pattern, without its written form."""
    return None if pattern is None else str(pattern).split(STYLE_SEPARATOR, 1)[0]


def numeric_style(pattern: str | None) -> tuple[int, dict[int, int], str | None]:
    """``(width, decimals by decade, NA token)`` of a numeric-string pattern: width 0 when
    values are not padded (negative: left-aligned), an empty map when no decade has a form of
    its own, ``None`` when missing values are written as nulls. Unknown parts are ignored."""
    width, decimals, na = 0, {}, None
    for part in str(pattern or "").split(STYLE_SEPARATOR)[1:]:
        key, _, val = part.partition("=")
        try:
            if key == "w":
                width = int(val)
            elif key == "d":
                decimals = {int(b): int(d) for b, d in
                            (item.split(":") for item in val.split(",") if item)}
            elif key == "na":
                na = val
        except ValueError:
            continue
    return width, decimals, na


def decade_of(x: np.ndarray) -> np.ndarray:
    """Decade of each value: ``floor(log10 |x|)``, ``ZERO_DECADE`` for zero."""
    a = np.abs(np.asarray(x, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.floor(np.log10(np.where(a > 0, a, 1.0)))
    return np.where(a > 0, d, ZERO_DECADE).astype(np.int64)


def _is_numeric_string(col: ColumnSchema) -> bool:
    return col.logical_type in (LogicalType.CONTINUOUS, LogicalType.DISCRETE)         and bool(col.pattern) and str(col.pattern).startswith(NUMERIC_PARSE_PREFIX)


def _numeric_strings(name: str, vals: np.ndarray, null: np.ndarray, col: ColumnSchema
                     ) -> pl.Series:
    """Numbers written back in the source's string style: integers without a decimal point,
    other values with the source's detected number of decimals (``col.decimals``; positional
    notation without trailing zeros when unknown), a ``%`` suffix for the ``numeric_parse:%``
    pattern, nulls as null."""
    suffix = "%" if str(numeric_rule(col.pattern)).endswith(":%") else ""
    width, by_decade, na = numeric_style(col.pattern)
    decade = decade_of(np.where(np.isfinite(vals), vals, 0.0)) if by_decade else None
    out: list[str | None] = []
    for i, (x, m) in enumerate(zip(vals, null)):
        if m or not np.isfinite(x):
            out.append(na)
            continue
        if decade is not None and int(decade[i]) in by_decade:
            text = f"{float(x):.{by_decade[int(decade[i])]}f}"
        elif col.integer_valued:
            text = f"{int(x)}"
        elif col.decimals is not None:
            text = f"{float(x):.{int(col.decimals)}f}"
        else:
            text = np.format_float_positional(float(x), trim="-")
        text += suffix
        out.append(text.rjust(width) if width > 0 else text.ljust(-width) if width < 0
                   else text)
    if na is not None:
        na_text = na.rjust(width) if width > 0 else na.ljust(-width) if width < 0 else na
        out = [na_text if (m or not np.isfinite(x)) else t for t, x, m in zip(out, vals, null)]
    return pl.Series(name, out, dtype=pl.String)


def column_to_values(s: pl.Series, col: ColumnSchema,
                     categories: np.ndarray | None = None) -> np.ndarray:
    lt = col.logical_type
    if lt == LogicalType.BOOLEAN:
        if categories is not None and s.dtype != pl.Boolean \
                and not {str(c) for c in categories} <= {"True", "False", OTHER}:
            # labels recorded in source form (e.g. "0"/"1" for an integer flag): match them
            # directly; normalising to True/False first would miss every label
            return category_codes(s, categories)
        s = as_boolean(s)
    if lt in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
        if categories is None:
            if lt == LogicalType.BOOLEAN and s.dtype == pl.Boolean:
                return s.cast(pl.Float64).to_numpy().astype(np.float64)
            raise ValueError(f"categories required to encode column {col.name!r}")
        return category_codes(s, categories)
    if lt == LogicalType.DATETIME:
        if (col.pattern == DATE_NUMBER_PATTERN
                and (s.dtype.is_numeric() or s.dtype == pl.String)):
            num = s.cast(pl.Float64, strict=False).fill_null(np.nan).to_numpy()
            return date_number_days(num)
        if s.dtype == pl.Date:
            return s.cast(pl.Int32).cast(pl.Float64).fill_null(np.nan).to_numpy()
        if isinstance(s.dtype, pl.Datetime):
            unit = s.dtype.time_unit or "us"
            ints = s.dt.cast_time_unit("us") if unit != "us" else s
            return ints.cast(pl.Int64).cast(pl.Float64).fill_null(np.nan).to_numpy()
        if s.dtype == pl.String:
            fmt = col.pattern or None
            if col.is_date or col.datetime_unit == "d":
                parsed = s.str.to_date(format=fmt, strict=False)
                return parsed.cast(pl.Int32).cast(pl.Float64).fill_null(np.nan).to_numpy()
            parsed = s.str.to_datetime(format=fmt, strict=False, time_unit="us")
            if isinstance(parsed.dtype, pl.Datetime) and parsed.dtype.time_zone is not None:
                parsed = parsed.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
            return parsed.cast(pl.Int64).cast(pl.Float64).fill_null(np.nan).to_numpy()
    if _is_numeric_string(col) and s.dtype in (pl.String, pl.Categorical):
        from ectype.profiling.structural import parse_numeric_strings
        s = parse_numeric_strings(s, col.pattern)
    if s.dtype == pl.Boolean:
        s = s.cast(pl.Int8)
    # (a Float64 null is NaN in ``to_numpy``: the values of ``.fill_null(np.nan)``)
    return s.cast(pl.Float64, strict=False).to_numpy().astype(np.float64)


_DT_RE = re.compile(r"time_unit='(\w+)'(?:, time_zone=(?:'([^']*)'|None))?")
_DEC_RE = re.compile(r"precision=(\d+|None), scale=(\d+)")


def _target_dtype(col: ColumnSchema) -> pl.DataType:
    """Reconstruct the source polars dtype from its recorded string form."""
    text = col.physical_dtype
    base = text.split("(")[0]
    if base == "Datetime":
        m = _DT_RE.search(text)
        return pl.Datetime(m.group(1) if m else "us", m.group(2) if m else None)  # type: ignore[arg-type]
    if base == "Decimal":
        m = _DEC_RE.search(text)
        if m:
            prec = None if m.group(1) == "None" else int(m.group(1))
            return pl.Decimal(prec, int(m.group(2)))
        return pl.Float64()
    if base in ("Enum", "Categorical", "Utf8"):
        return pl.String()
    try:
        dt = getattr(pl, base)
    except AttributeError:
        return pl.Float64()
    try:
        return dt() if isinstance(dt, type) else dt
    except TypeError:
        return pl.Float64()


def inward(v: np.ndarray, rounded: np.ndarray, bounds: tuple[float, float] | None,
           step: float, origin: np.ndarray | float = 0.0) -> np.ndarray:
    """``rounded`` (``v`` rounded to the lattice ``origin + k * step``) with every value that
    rounding took beyond a hard bound of the model (``bounds``; ``v`` itself within it) put on
    the lattice point next to the bound on the inside instead (ADR-0031: a generated value
    never lies outside a bound the fit stored as hard; a stored bound is coarsened and need
    not lie on the column's step). Where no lattice point lies within the bounds the value is
    left as rounded."""
    if bounds is None or not step > 0:
        return rounded
    lo, hi = float(bounds[0]), float(bounds[1])
    v = np.asarray(v, dtype=np.float64)
    out = np.array(rounded, dtype=np.float64, copy=True)
    org = np.broadcast_to(np.asarray(origin, dtype=np.float64), v.shape)
    with np.errstate(invalid="ignore"):
        low = (out < lo) & (v >= lo) & (v <= hi)
        high = (out > hi) & (v >= lo) & (v <= hi)
    if low.any():
        up = org[low] + np.ceil((lo - org[low]) / step - 1e-9) * step
        out[low] = np.where(up <= hi, up, out[low])
    if high.any():
        down = org[high] + np.floor((hi - org[high]) / step + 1e-9) * step
        out[high] = np.where(down >= lo, down, out[high])
    return out


def values_to_column(v: np.ndarray, col: ColumnSchema,
                     categories: np.ndarray | None = None,
                     bounds: tuple[float, float] | None = None) -> pl.Series:
    """Generated model values as the column's values. ``bounds``: the hard bounds of the
    marginal that generated ``v`` (``models.marginals.hard_bounds``); rounding to the column's
    step never takes a value beyond them (``inward``)."""
    v = np.asarray(v, dtype=np.float64)
    null = np.isnan(v)
    lt = col.logical_type
    name = col.name
    if lt in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
        if categories is None:
            if lt == LogicalType.BOOLEAN:
                out = [None if m else bool(round(x)) for x, m in zip(v, null)]
                if col.bool_labels is not None:
                    return _boolean_output(name, out, col)
                return pl.Series(name, out, dtype=pl.Boolean)
            raise ValueError(f"categories required to decode column {col.name!r}")
        cats = np.asarray(categories).astype(str)
        k = len(cats)
        codes = np.clip(np.where(null, 0, np.rint(v)), 0, k - 1).astype(int)
        labels = [None if m else cats[c] for c, m in zip(codes, null)]
        if lt == LogicalType.BOOLEAN or col.physical_dtype == "Boolean":
            return _boolean_output(name, [None if x is None else _truthy(x) for x in labels],
                                   col)
        s = pl.Series(name, labels, dtype=pl.String)
        if col.physical_dtype.startswith(("String", "Enum", "Utf8")):
            return s
        if col.physical_dtype.startswith("Categorical"):
            return s.cast(pl.Categorical)
        if OTHER in labels:
            # A pooled bucket cannot be represented in a numeric dtype: keep labels as strings
            # rather than silently turning "__other__" into null.
            return s
        target = _target_dtype(col)
        num = s.cast(pl.Float64, strict=False) if target.is_numeric() else s
        return num.cast(target, strict=False)
    if lt == LogicalType.DATETIME:
        if is_date_number_column(col):
            num = pl.Series(name, days_date_number(np.where(null, np.nan, v))).fill_nan(None)
            return num.cast(_target_dtype(col), strict=False)
        # a last guard: every generated date is one a date can hold (years 1 to 9999, and
        # the range of the column's time unit), so generation never returns a column that
        # cannot be read or written; the models keep within the stored bounds before this
        if col.is_date or col.datetime_unit == "d":
            days = np.clip(v, *DATE_DAYS)
            ints = np.where(null, 0, inward(days, np.rint(days), bounds, 1.0)).astype(np.int64)
            s = pl.Series(name, ints).cast(pl.Int32).cast(pl.Date)
        else:
            target = _target_dtype(col)
            unit = target.time_unit if isinstance(target, pl.Datetime) and target.time_unit \
                else "us"
            us = np.clip(v, *_datetime_us_range(unit))
            ints = np.where(null, 0, inward(us, np.rint(us), bounds, 1.0))
            if unit in ("ms", "s") and bounds is not None:
                # the cast to a coarser unit below truncates: a value at a bound is put on
                # that unit's step inside it
                size = 1e3 if unit == "ms" else 1e6
                ints = np.where(null, 0, inward(us, np.floor(ints / size) * size, bounds, size))
            s = pl.Series(name, ints.astype(np.int64)).cast(pl.Datetime("us"))
            if isinstance(target, pl.Datetime) and target.time_unit not in (None, "us"):
                s = s.dt.cast_time_unit(target.time_unit)
            if col.timezone:
                s = s.dt.replace_time_zone("UTC").dt.convert_time_zone(col.timezone)
        if null.any():
            s = s.scatter(np.flatnonzero(null), None)
        if col.physical_dtype.startswith(("String", "Utf8")):
            fmt = col.pattern or ("%Y-%m-%d" if (col.is_date or col.datetime_unit == "d")
                                  else "%Y-%m-%dT%H:%M:%S%.f")
            # "%#z" parses any UTC offset ("+02:00", "+0200", "Z") but cannot format one
            s = s.dt.to_string(fmt.replace("%#z", "%:z"))
        return s
    vals = v.copy()
    if col.decimals is not None and not col.integer_valued:
        vals = inward(v, np.round(vals, col.decimals), bounds, 10.0 ** -int(col.decimals))
    if col.integer_valued:
        vals = inward(v, np.rint(vals), bounds, 1.0)
    target = _target_dtype(col)
    if _is_numeric_string(col) and target == pl.String:
        return _numeric_strings(name, vals, null, col)
    if target.is_integer():
        # saturate at the dtype's range rather than letting the cast turn the value into null
        bounds = _int_bounds(target)
        if bounds is not None:
            vals = np.clip(vals, *bounds)
    # (NaN to null in the constructor: the values of ``.fill_nan(None)``, without a query)
    s = pl.Series(name, np.where(null, np.nan, vals), nan_to_null=True)
    return s.cast(target, strict=False)


#: days since 1970-01-01 of 0001-01-01 and 9999-12-31: the dates Python and every writer read
DATE_DAYS = (-719_162.0, 2_932_896.0)


def _datetime_us_range(unit: str) -> tuple[float, float]:
    """Microseconds since 1970 that a datetime of ``unit`` can hold and Python can read:
    years 1 to 9999, and for nanoseconds the range of a 64-bit count (1677 to 2262)."""
    lo, hi = DATE_DAYS[0] * 86_400e6, (DATE_DAYS[1] + 1) * 86_400e6 - 1.0
    if unit == "ns":
        lo, hi = max(lo, -9.2e15), min(hi, 9.2e15)
    return lo, hi


def datetime_value_range(col: ColumnSchema) -> tuple[float, float]:
    """The values (day numbers, or microseconds) a date or datetime column's type can hold
    and Python can read (``DATE_DAYS``, ``_datetime_us_range``)."""
    if col.is_date or col.datetime_unit == "d":
        return DATE_DAYS
    unit = "ns" if "'ns'" in str(col.physical_dtype) or '"ns"' in str(col.physical_dtype)         else "us"
    return _datetime_us_range(unit)


def _int_bounds(dtype: pl.DataType) -> tuple[float, float] | None:
    """The integer dtype's range as floats that convert back without overflow (``None`` for
    widths NumPy does not have, e.g. Int128)."""
    try:
        info = np.iinfo(str(dtype).lower())
    except (TypeError, ValueError):
        return None
    lo, hi = float(info.min), float(info.max)
    if hi > info.max:                  # 2**63 - 1 and 2**64 - 1 round up as float64
        hi = float(np.nextafter(hi, -np.inf))
    return lo, hi
