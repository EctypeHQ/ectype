"""The fit-time checks of the data quality analysis (ADR-0027).

:func:`analyse` is called by the profiler once every detector has run. It reads

* ``raw``: the source frame as read (every row; NaN already missing), before pseudonyms,
  reference keys and the parsing of numbers kept as text, so that a token in any column is
  seen. Nothing of a value is kept: every check returns counts;
* the column schema, the disclosure policy, and the detectors' diagnostics and suggestions
  (``evidence``), measured on the rows the fit learns from (``fit_rows``).

It returns the record of :mod:`ectype.quality.record`: counts and shares under the policy, never
a row, an entity, a period or an example value.

Costs. The checks of single columns work on each column's distinct values and their counts,
so a text column costs what its number of distinct values costs. Duplicate rows hash every row
once (twice with a key column). The ordering screen of column pairs runs on at most
:data:`PAIR_ROWS` of the fit's rows.
"""

from __future__ import annotations

import datetime as _dt
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.disclosure import clip_bounds
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.quality.record import CHECKS, SMALL_SHARE, CheckRun, Raw, build_record
from ectype.types import LogicalType, Role

DAY_US = 86_400_000_000

#: missing-value words (lower case, stripped): the fixed vocabulary of ``disguised_missing``
MISSING_TOKENS = frozenset({
    "", "na", "n/a", "n.a.", "n.a", "nan", "null", "none", "nil", "-", "--", "---", "?",
    "??", ".", "unknown", "unk", "missing", "not available", "not applicable", "not known",
    "no data", "#n/a", "#na", "(blank)", "blank", "(null)", "undefined", "tbd", "#value!",
    "#ref!", "not stated", "not reported",
})
#: numeric sentinels: all nines (either sign), and -1 where nothing else is negative
SENTINEL_NINES = tuple(float(int("9" * k)) for k in range(2, 10))
#: default dates (day numbers since the epoch are computed below)
DEFAULT_DATES = ("0001-01-01", "1753-01-01", "1800-01-01", "1899-12-30", "1899-12-31",
                 "1900-01-01", "1901-01-01", "1970-01-01", "2099-12-31", "2100-01-01",
                 "2999-12-31", "9999-01-01", "9999-12-31")
#: least rows of one sentinel or default date before it is called one
SENTINEL_MIN_ROWS = 3
#: a sentinel lies beyond this multiple of the 99th percentile of the other values
SENTINEL_FACTOR = 3.0

EMPTY_COLUMN_SHARE = 0.95
KEY_MIN_ROWS = 100
#: without an identifier, repeated rows count as duplicates only when at least this share of
#: the rows is distinct
DISTINCT_MIN_SHARE = 0.5
KEY_MIN_UNIQUE = 0.99
#: ... and for a column named as a key or taken as an identifier (the engine's hint ratio)
KEY_HINT_UNIQUE = 0.90
TEXT_MIN_SHARE = 0.90
#: ... or on at least this share, the rest at most CODES_MAX_VALUES distinct codes
CODES_MIN_SHARE = 0.5
CODES_MAX_VALUES = 5
SECOND_FORMAT_MIN_SHARE = 0.02
WHOLE_MIN_SHARE = 0.99
FORMAT_MIN_SHARE = 0.95
#: a code column has at least this many distinct values
FORMAT_MIN_DISTINCT = 50
SIGN_MAX_SHARE = 0.01
SIGN_MIN_ROWS = 200
SIGN_MIN_POSITIVE_VALUES = 20
#: negatives at most this share of the values between 0 and their own size (95th percentile)
SIGN_CONTINUITY = 0.1
LABEL_MAX_DISTINCT = 100_000
EXTREME_IQR = 5.0
#: the zone before the fence a side's extremes must outnumber
EXTREME_ZONE = 2.5
EXTREME_MIN_DISTINCT = 50
#: quantile skewness ((p90 + p10 - 2 p50) / (p90 - p10)) above which a positive column is
#: judged on the log scale
LOG_SKEW = 0.2
#: a column whose 1st to 99th percentile spans this many IQRs is judged on asinh scale
HEAVY_SPAN = 50.0
HEAP_BASES = (5, 10, 50, 100, 500, 1000, 5000, 10000, 50000, 100000)
HEAP_MIN_ROWS = 200
HEAP_MIN_EXCESS = 0.02
HEAP_SPAN = 5
DOMINANT_SHARE = 0.95
SHORT_HISTORY_SHARE = 0.15
SHORT_HISTORY_MIN = 3
STUCK_RUN = 4
STUCK_MAX_BASE_RATE = 0.05
#: runs must be this many times more than the column's rate of equal steps gives by chance
STUCK_CHANCE = 5.0
LEVEL_SHIFT_MIN_PERIODS = 30
GAP_MIN_PERIODS = 20
GAP_MIN_MEDIAN = 10
GAP_THIN_SHARE = 0.1
GAP_WINDOW = 7
#: above this share of empty or thin periods a date column is bursty, not gapped
GAP_MAX_SHARE = 0.25
WEEKDAY_EMPTY_SHARE = 0.9
PHASE_MIN_SHARE = 0.9
FUTURE_MAX_SHARE = 0.05
#: a relation is checked on at most this many of the fit's rows by the pair screen
PAIR_ROWS = 20_000
#: the pair screen looks at most at this many columns of each kind
PAIR_MAX_COLUMNS = 60
#: an ordering found by the pair screen: at most this share out of order ...
PAIR_MAX_BREAKS = 0.02
#: ... and at least this many times fewer than with one column shuffled
PAIR_MIN_EVIDENCE = 20.0
#: ... and out of order by at least this share of the median gap of the rows in order (a
#: tenth: two small counts out of order by one unit are a coincidence; deposits above assets
#: by a few percent of the usual gap are not)
PAIR_MIN_BREAK = 0.1
#: a detector's relation counts when its rate of breaks is at most this share of the rate
#: with one column shuffled
RELATION_MAX_NULL_RATIO = 0.2
#: a relation broken on more than 5% and at most this share of rows, far stronger than chance,
#: is stated as a tendency and not scored
TENDENCY_MAX = 0.25
#: for a pair equal on most of its rows: the share out of order must be at most a third of
#: the share with one column shuffled
TIED_EVIDENCE = 1 / 3
#: ... and the other direction must break on at least this share of rows
TIED_REVERSE_MIN = 0.001
#: number columns whose medians chain within this factor of each other form a family of
#: similar measures; in a family of at least SIBLING_FAMILY columns (the branches or stations
#: of a wide table) an ordering of two members is a coincidence of their sizes
SIBLING_SCALE = 3.0
SIBLING_FAMILY = 4
#: name words too common to say that two columns measure the same thing
GENERIC_WORDS = frozenset({
    "the", "of", "and", "in", "on", "per", "by", "to", "a", "an", "for", "at", "total",
    "count", "number", "no", "num", "nbr", "amount", "value", "rate", "pct", "percent", "sum",
    "avg", "mean", "min", "max", "x", "y", "n"})
#: a relation the engine did not adopt (a near miss) counts only up to the share of rows the
#: engine's own rule for dirty rows allows (``profiling.tolerance``, ADR-0015); beyond it, one
#: key with two airports or a status that mostly follows a state is a tendency, not a rule
NEAR_MISS_MAX = 0.02
#: the largest grid of entities by periods the panel checks build
MAX_GRID_CELLS = 30_000_000

_ENCODING = re.compile(r"�|Ã[\u0080-¿]|â€|Â[ -¿]")
_DATE_FORMATS = ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M",
                 "%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%d %H:%M:%S%.f", "%Y/%m/%d", "%d/%m/%Y",
                 "%m/%d/%Y", "%d.%m.%Y", "%d-%m-%Y", "%m-%d-%Y", "%d %b %Y", "%b %d, %Y",
                 "%d-%b-%Y", "%Y%m%d", "%m/%d/%Y %H:%M", "%m/%d/%Y %I:%M:%S %p",
                 "%d/%m/%Y %H:%M", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m")
_KEY_TOKENS = frozenset({"id", "key", "code", "no", "nr", "num", "number", "ref", "uuid",
                         "guid", "pk", "identifier"})
_PERSONAL_ROLES = frozenset({Role.PSEUDONYM, Role.IDENTIFIER, Role.REFERENCE, Role.EXCLUDED})


def _tokens(name: str) -> list[str]:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    return [t for t in re.split(r"[^A-Za-z0-9]+", s.lower()) if t]


def _iso(days: float) -> str:
    try:
        return (_dt.date(1970, 1, 1) + _dt.timedelta(days=int(math.floor(days)))).isoformat()
    except (OverflowError, ValueError):
        return f"day {int(days)}"


def _day_of(text: str) -> int:
    d = _dt.date.fromisoformat(text)
    return (d - _dt.date(1970, 1, 1)).days


_DEFAULT_DAYS = {_day_of(d): d for d in DEFAULT_DATES}


class _Run:
    """Collects findings and the status of every check."""

    def __init__(self) -> None:
        self.raws: list[Raw] = []
        self.runs: dict[str, CheckRun] = {}

    def ran(self, check: str, rows: str = "all") -> None:
        r = self.runs.get(check)
        if r is None or r.status != "ran":
            self.runs[check] = CheckRun(check, "ran", "", rows)

    def skip(self, check: str, status: str, reason: str) -> None:
        if check not in self.runs:
            self.runs[check] = CheckRun(check, status, reason)

    def add(self, raw: Raw) -> None:
        if raw.count > 0:
            self.raws.append(raw)
        self.ran(raw.check, raw.rows)


# -- reading columns ---------------------------------------------------------------------------


def _is_date_dtype(dt: pl.DataType) -> bool:
    return dt == pl.Date or isinstance(dt, pl.Datetime)


def _date_us(s: pl.Series, col: ColumnSchema | None) -> np.ndarray | None:
    """Epoch microseconds of a date column as float (NaN missing), or None if not a date."""
    from ectype.io.values import date_number_days, is_date_number_column

    try:
        if s.dtype == pl.Date:
            return s.cast(pl.Int64).cast(pl.Float64).to_numpy() * DAY_US
        if isinstance(s.dtype, pl.Datetime):
            return s.dt.epoch("us").cast(pl.Float64).to_numpy()
        if col is None:
            return None
        if col.logical_type == LogicalType.DATETIME and s.dtype == pl.String and col.pattern:
            target = pl.Date if "%H" not in col.pattern else pl.Datetime("us")
            p = s.str.strip_chars().str.strptime(target, col.pattern, strict=False)
            return _date_us(p, None)
        if is_date_number_column(col):
            days = date_number_days(s.cast(pl.Float64, strict=False).fill_null(np.nan)
                                    .to_numpy())
            return np.asarray(days, dtype=np.float64) * DAY_US
    except Exception:  # noqa: BLE001 - a column that does not read as dates is not one
        return None
    return None


def _numeric(s: pl.Series, col: ColumnSchema | None) -> np.ndarray | None:
    """The values of a number column as float (NaN missing), numbers kept as text parsed;
    None for anything else (booleans and dates included)."""
    from ectype.io.values import is_date_number_column, numeric_rule
    from ectype.profiling.structural import NUMERIC_PATTERNS, parse_numeric_strings

    if s.dtype == pl.Boolean or _is_date_dtype(s.dtype):
        return None
    if col is not None and (is_date_number_column(col)
                            or col.logical_type == LogicalType.BOOLEAN):
        return None
    if s.dtype.is_numeric():
        return s.cast(pl.Float64).fill_nan(None).fill_null(np.nan).to_numpy()
    if (col is not None and s.dtype == pl.String
            and numeric_rule(col.pattern) in NUMERIC_PATTERNS):
        return parse_numeric_strings(s, col.pattern).fill_null(np.nan).to_numpy()
    return None


def _counts(s: pl.Series) -> pl.DataFrame:
    """Distinct non-null values of a text column with their row counts: ``v`` and ``n``."""
    t = s.cast(pl.String).drop_nulls()
    vc = t.value_counts(sort=False)
    return vc.rename({vc.columns[0]: "v", vc.columns[1]: "n"})


# -- completeness ------------------------------------------------------------------------------


def _missing(run: _Run, raw: pl.DataFrame) -> dict[str, int]:
    nulls = {c: int(v) for c, v in zip(raw.columns, raw.null_count().row(0))}
    n = raw.height
    for c, k in nulls.items():
        run.add(Raw("missing_cells", [c], k, n))
        if n and k / n >= EMPTY_COLUMN_SHARE:
            run.add(Raw("empty_columns", [c], 1, 1, detail={"entirely": k == n}))
    run.ran("missing_cells")
    run.ran("empty_columns")
    if raw.width >= 2:
        per_row = raw.select(pl.sum_horizontal([pl.col(c).is_null() for c in raw.columns])
                             ).to_series()
        sparse = int((per_row > raw.width / 2).sum())
        run.add(Raw("sparse_rows", [], sparse, n))
    else:
        run.skip("sparse_rows", "not_applicable", "the table has one column")
    return nulls


def _tokens_in(run: _Run, name: str, vc: pl.DataFrame, n: int) -> int:
    """Missing-value words of a text column: one finding per word held by the most rows
    (named when the policy allows), all counted. Returns the rows they hold."""
    low = vc.with_columns(pl.col("v").str.strip_chars().str.to_lowercase().alias("t"))
    hit = low.filter(pl.col("t").is_in(sorted(MISSING_TOKENS)))
    if hit.height == 0:
        return 0
    # (sorted on the full key: on equal counts the first word, and below the first spelling,
    # in text order; an unordered result's first is not a function of the table)
    by = hit.group_by("t").agg(pl.col("n").sum()).sort(["n", "t"], descending=[True, False])
    total = int(by["n"].sum())
    top = by.row(0)
    word = str(top[0]) if top[0] != "" else "(empty text)"
    # the token is named in the spelling most rows use
    spelled = hit.filter(pl.col("t") == top[0]).sort(["n", "v"], descending=[True, False]
                                                     )["v"][0]
    spelled = str(spelled).strip() or "(empty text)"
    run.add(Raw("disguised_missing", [name], total, n, value=spelled if word else None,
                value_rows=int(top[1]), detail={"kind": "token", "words": int(by.height)}))
    return total


def _sentinels(run: _Run, name: str, x: np.ndarray, n: int) -> np.ndarray:
    """Numeric sentinels of a column; returns a mask of the rows they hold."""
    ok = np.isfinite(x)
    mask = np.zeros(x.shape, dtype=bool)
    if ok.sum() < 20:
        return mask
    v = x[ok]
    cands = [c for s in SENTINEL_NINES for c in (s, -s)] + [-1.0]
    is_c = np.isin(v, cands)
    if not is_c.any():
        return mask
    others = v[~is_c]
    if others.size < 10:
        return mask
    p99 = float(np.quantile(np.abs(others), 0.99))
    any_negative = bool((others < 0).any())
    found: list[tuple[float, int]] = []
    vals, cnt = np.unique(v[is_c], return_counts=True)
    for val, k in zip(vals, cnt):
        if k < SENTINEL_MIN_ROWS:
            continue
        if val < 0 and not any_negative and (val == -1.0 or abs(val) > SENTINEL_FACTOR * p99
                                              or abs(val) >= 99):
            found.append((float(val), int(k)))
        elif val > 0 and val > SENTINEL_FACTOR * max(p99, 1e-12) and val > float(others.max()):
            found.append((float(val), int(k)))
    if not found:
        return mask
    total = sum(k for _, k in found)
    top_val, top_k = max(found, key=lambda t: t[1])
    shown = str(int(top_val)) if float(top_val).is_integer() else repr(float(top_val))
    run.add(Raw("disguised_missing", [name], total, n, value=shown, value_rows=top_k,
                detail={"kind": "sentinel", "values": len(found)}))
    mask = ok & np.isin(x, [f for f, _ in found])
    return mask


def _default_dates(run: _Run, name: str, us: np.ndarray, n: int) -> np.ndarray:
    ok = np.isfinite(us)
    mask = np.zeros(us.shape, dtype=bool)
    if ok.sum() < 20:
        return mask
    days = np.floor(us[ok] / DAY_US)
    is_d = np.isin(days, list(_DEFAULT_DAYS))
    if not is_d.any():
        return mask
    others = days[~is_d]
    if others.size < 10:
        return mask
    lo, hi = np.quantile(others, [0.01, 0.99])
    vals, cnt = np.unique(days[is_d], return_counts=True)
    found = [(float(d), int(k)) for d, k in zip(vals, cnt)
             if k >= SENTINEL_MIN_ROWS and (d < lo or d > hi)]
    if not found:
        return mask
    total = sum(k for _, k in found)
    top_day, top_k = max(found, key=lambda t: t[1])
    run.add(Raw("disguised_missing", [name], total, n, value=_DEFAULT_DAYS[int(top_day)],
                value_rows=top_k, detail={"kind": "default_date", "values": len(found)}))
    full = np.floor(np.where(ok, us, np.nan) / DAY_US)
    return ok & np.isin(full, [d for d, _ in found])


# -- uniqueness --------------------------------------------------------------------------------


def _duplicates(run: _Run, raw: pl.DataFrame, columns: Mapping[str, ColumnSchema],
                m: int = 1) -> None:
    """Duplicate rows. Every decision is taken on what the record may hold: fewer than m
    repeated rows are none, and a key unique on all but fewer than m rows is a key."""
    n = raw.height
    try:
        distinct = int(raw.n_unique())
    except Exception as e:  # noqa: BLE001 - columns polars cannot hash
        run.skip("duplicate_rows", "not_run", f"the rows could not be compared ({type(e).__name__})")
        return
    dups = n - distinct
    if dups < m:
        dups = 0                          # (fewer than m repeated rows: none, for the record)
    run.ran("natural_repeats")            # (one count decides which of the two it is)
    if dups > 0 and not _distinguishable(raw, columns, dups):
        # a table of a few categories and no key: rows repeat by construction (each row is
        # one more case with the same attributes); stated, not scored
        run.add(Raw("natural_repeats", [], dups, n))
        run.ran("duplicate_rows")
        return
    run.add(Raw("duplicate_rows", [], dups, n))
    if dups > 0 or raw.width < 3:
        run.ran("duplicate_rows_but_key")
        return
    keys = [c for c in raw.columns if raw[c].null_count() == 0
            and (columns.get(c) is None or columns[c].role == Role.IDENTIFIER
                 or raw[c].dtype.is_integer())
            and raw[c].n_unique() > n - m]
    if len(keys) == 1:
        rest = [c for c in raw.columns if c != keys[0]]
        try:
            d2 = int(raw.select(rest).n_unique())
        except Exception:  # noqa: BLE001
            return
        run.add(Raw("duplicate_rows_but_key", keys, n - d2, n))
    else:
        run.ran("duplicate_rows_but_key")


def _distinguishable(raw: pl.DataFrame, columns: Mapping[str, ColumnSchema], dups: int
                     ) -> bool:
    """Whether a repeated row is a repeat: the table has an identifier or a column unique on
    at least 90% of its rows, or most of its rows are distinct (at least half). Where fewer
    than half the rows are distinct, rows repeat by construction (each is one more case with
    the same few attributes), and a repeat says nothing about the data's quality."""
    n = raw.height
    distinct = n - dups
    for c in raw.columns:
        col = columns.get(c)
        if col is not None and col.role == Role.IDENTIFIER:
            return True
        s = raw[c]
        try:
            # (measured against the distinct rows: an orders file loaded three times still
            # has its order number on every distinct row)
            if s.drop_nulls().n_unique() >= 0.9 * distinct:
                return True
        except Exception:  # noqa: BLE001
            continue
    return distinct >= DISTINCT_MIN_SHARE * n


def _key_like(name: str, s: pl.Series, col: ColumnSchema | None) -> bool:
    if col is not None and col.role == Role.IDENTIFIER:
        return True
    if s.dtype.is_float() or _is_date_dtype(s.dtype) or s.dtype == pl.Boolean:
        return False
    if set(_tokens(name)) & _KEY_TOKENS:
        return True
    if s.dtype == pl.String:
        sample = s.drop_nulls().head(2000)
        return bool(sample.len()) and float(np.mean(sample.str.contains(" ").to_numpy())) < 0.01
    return False


def _keys(run: _Run, raw: pl.DataFrame, columns: Mapping[str, ColumnSchema]) -> None:
    for c in raw.columns:
        s = raw[c]
        if s.dtype in (pl.String, pl.Categorical, pl.Enum):
            # values already flagged as missing (N/A repeated) are not repeats of a key
            t = s.cast(pl.String)
            s = t.filter(~t.str.strip_chars().str.to_lowercase().is_in(sorted(MISSING_TOKENS))
                         | t.is_null())
        filled = s.len() - s.null_count()
        if filled < KEY_MIN_ROWS:
            continue
        try:
            distinct = int(s.drop_nulls().n_unique())
        except Exception:  # noqa: BLE001
            continue
        if distinct == filled:
            continue
        col = columns.get(c)
        named = (col is not None and col.role == Role.IDENTIFIER) or bool(
            set(_tokens(c)) & _KEY_TOKENS)
        if distinct / filled < (KEY_HINT_UNIQUE if named else KEY_MIN_UNIQUE):
            continue
        if not _key_like(c, s, col):
            continue
        run.add(Raw("key_duplicates", [c], filled - distinct, filled))
    run.ran("key_duplicates")


def _same_columns(run: _Run, raw: pl.DataFrame, m: int = 1) -> None:
    """Columns equal to an earlier column of the same type on all but fewer than m rows (every
    row when m = 1): candidates agree on a fixed sample of rows, then every row is compared.
    Mostly empty and constant columns are left out: they are equal to each other by being
    empty or constant, which their own findings say."""
    n = raw.height
    hashes: dict[str, np.ndarray] = {}
    for c in raw.columns:
        s = raw[c]
        if s.null_count() >= EMPTY_COLUMN_SHARE * n:
            continue                          # (mostly) empty columns are completeness only
        try:
            filled = n - s.null_count()
            top = int(s.drop_nulls().value_counts(sort=True)[:, 1][0]) if filled else 0
        except Exception:  # noqa: BLE001
            top = 0
        if filled and filled - top < m:
            continue                          # a constant column (constant_column says so)
        try:
            hashes[c] = s.hash(seed=7).to_numpy()
        except Exception:  # noqa: BLE001
            continue
    names = list(hashes)
    if n and len(names) >= 2:
        pick = np.random.default_rng(0).choice(n, size=min(n, 2000), replace=False)
        sample = np.stack([hashes[c][pick] for c in names], axis=1)
        dtype = [str(raw.schema[c]) for c in names]
        taken: set[str] = set()
        for i, first in enumerate(names):
            if first in taken:
                continue
            agree = (sample[:, i + 1:] == sample[:, i:i + 1]).mean(axis=0)
            for j in np.flatnonzero(agree >= 0.99):
                other = names[i + 1 + int(j)]
                if other in taken or dtype[i + 1 + int(j)] != dtype[i]:
                    continue
                if int((hashes[first] != hashes[other]).sum()) < m:
                    taken.add(other)
                    run.add(Raw("duplicate_columns", [other, first], n, n, cell_column=other))
    run.ran("duplicate_columns")


# -- validity ----------------------------------------------------------------------------------


def _number_text(vc: pl.DataFrame) -> pl.Series:
    t = (vc["v"].str.strip_chars().str.strip_prefix("$").str.strip_prefix("€")
         .str.strip_prefix("£").str.strip_suffix("%").str.strip_chars())
    grouped = t.str.contains(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")
    t = pl.select(pl.when(grouped).then(t.str.replace_all(",", "", literal=True))
                  .otherwise(t)).to_series()
    return t.cast(pl.Float64, strict=False)


def _text_validity(run: _Run, name: str, vc: pl.DataFrame, n: int, tokens: int,
                   col: ColumnSchema | None) -> str | None:
    """The validity checks of a text column; returns the date format the column is written
    in when it is a column of dates kept as text."""
    low = vc["v"].str.strip_chars().str.to_lowercase()
    real = vc.filter(~low.is_in(sorted(MISSING_TOKENS)))
    filled = int(real["n"].sum()) if real.height else 0
    if filled == 0:
        return None
    # numbers kept as text
    num = _number_text(real)
    parsed = real.filter(num.is_not_null())
    p_rows = int(parsed["n"].sum()) if parsed.height else 0
    # a column of numbers: numbers on at least 90% of its filled rows, or on at least half
    # of them with the rest a handful of codes ("Exempt", "n.r.") written among the numbers
    others = real.height - parsed.height
    number_column = parsed.height >= 10 and (
        p_rows / filled >= TEXT_MIN_SHARE
        or (p_rows / filled >= CODES_MIN_SHARE and 0 < others <= CODES_MAX_VALUES))
    if number_column:
        run.add(Raw("numbers_as_text", [name], filled - p_rows, filled + tokens))
    run.ran("numbers_as_text")
    # dates kept as text (not when the column reads as numbers)
    date_column: str | None = None
    if not number_column and real.height:
        date_column = _dates_text(run, name, real, filled, tokens)
    run.ran("dates_as_text")
    run.ran("mixed_date_formats")
    # codes off their format
    if not number_column and not date_column:
        _format(run, name, real, filled, col)
    run.ran("format_outliers")
    # labels that differ only by case or spaces
    if real.height <= LABEL_MAX_DISTINCT:
        norm = real.with_columns(pl.col("v").str.strip_chars().str.replace_all(r"\s+", " ")
                                 .str.to_lowercase().alias("k"))
        g = norm.group_by("k").agg(pl.len().alias("spellings"), pl.col("n").sum().alias("t"),
                                   pl.col("n").max().alias("top"))
        g = g.filter(pl.col("spellings") > 1)
        if g.height:
            off = int((g["t"] - g["top"]).sum())
            run.add(Raw("label_variants", [name], off, filled + tokens,
                        detail={"labels": int(g.height)}))
    run.ran("label_variants")
    # broken encoding
    bad = real.filter(pl.col("v").str.contains(_ENCODING.pattern))
    run.add(Raw("encoding_errors", [name], int(bad["n"].sum()) if bad.height else 0,
                filled + tokens))
    run.ran("encoding_errors")
    return date_column


def _dates_text(run: _Run, name: str, real: pl.DataFrame, filled: int, tokens: int
                ) -> str | None:
    # (sorted on the full key: on equal counts at the cut, the values in text order)
    probe = real.sort(["n", "v"], descending=[True, False]).head(5000)
    probe_rows = int(probe["n"].sum())
    shares: list[tuple[float, str]] = []
    for fmt in _DATE_FORMATS:
        target = pl.Datetime("us") if ("%H" in fmt or "%I" in fmt) else pl.Date
        try:
            ok = probe["v"].str.strip_chars().str.strptime(target, fmt, strict=False)
        except Exception:  # noqa: BLE001
            continue
        rows = int(probe.filter(ok.is_not_null())["n"].sum()) if ok.is_not_null().any() else 0
        if rows:
            shares.append((rows / probe_rows, fmt))
    if not shares:
        return None
    shares.sort(reverse=True)
    if shares[0][0] < TEXT_MIN_SHARE * 0.5:
        return None

    def parsed(fmt: str) -> pl.Series:
        target = pl.Datetime("us") if ("%H" in fmt or "%I" in fmt) else pl.Date
        return real["v"].str.strip_chars().str.strptime(target, fmt, strict=False).is_not_null()

    best = shares[0][1]
    ok1 = parsed(best)
    any_ok = ok1
    second: tuple[str, int] | None = None
    for _, fmt in shares[1:6]:
        extra = parsed(fmt) & ~any_ok
        rows_x = int(real.filter(extra)["n"].sum()) if extra.any() else 0
        if rows_x and (second is None or rows_x > second[1]):
            second = (fmt, rows_x)
        any_ok = any_ok | parsed(fmt)
    rows_any = int(real.filter(any_ok)["n"].sum())
    if rows_any / filled < TEXT_MIN_SHARE:
        return None
    run.add(Raw("dates_as_text", [name], filled - rows_any, filled + tokens))
    if second is not None and (second[1] >= SENTINEL_MIN_ROWS
                               or second[1] / filled >= SECOND_FORMAT_MIN_SHARE):
        run.add(Raw("mixed_date_formats", [name], second[1], filled + tokens,
                    detail={"formats": [best, second[0]]}))
    return best


def _format(run: _Run, name: str, real: pl.DataFrame, filled: int,
            col: ColumnSchema | None) -> None:
    if filled < KEY_MIN_ROWS or real.height < FORMAT_MIN_DISTINCT:
        return                            # (a handful of labels is a category, not a code)
    if col is not None and col.logical_type == LogicalType.TEXT:
        return
    has_space = real.filter(pl.col("v").str.strip_chars().str.contains(r"\s"))
    if has_space.height and int(has_space["n"].sum()) / filled > 0.01:
        return
    shapes = real.with_columns(pl.col("v").str.strip_chars().str.replace_all(r"[0-9]", "9")
                               .str.replace_all(r"[^\W\d_]", "A").alias("s"))
    if float(shapes["s"].str.len_chars().cast(pl.Float64).mean() or 0.0) > 40:  # type: ignore[arg-type]
        return
    by = shapes.group_by("s").agg(pl.col("n").sum()).sort("n", descending=True)
    if by.height < 2:
        return
    top_shape, top_rows = by.row(0)
    if top_rows / filled < FORMAT_MIN_SHARE:
        return
    # (the shape is made of 9s, As and punctuation: it names no value of the column)
    run.add(Raw("format_outliers", [name], filled - int(top_rows), filled,
                detail={"shape": str(top_shape)[:40]}))


def _number_validity(run: _Run, name: str, x: np.ndarray, skip: np.ndarray) -> None:
    ok = np.isfinite(x) & ~skip
    v = x[ok]
    if v.size < KEY_MIN_ROWS:
        return
    frac = np.abs(v - np.round(v)) > 1e-9
    nf = int(frac.sum())
    if 0 < nf <= (1 - WHOLE_MIN_SHARE) * v.size:
        run.add(Raw("stray_decimals", [name], nf, int(np.isfinite(x).sum())))
    neg = int((v < 0).sum())
    if (0 < neg <= SIGN_MAX_SHARE * v.size and v.size >= SIGN_MIN_ROWS
            and np.unique(v[v > 0]).size >= SIGN_MIN_POSITIVE_VALUES):
        # a column whose values cross zero smoothly (a temperature near freezing) has about
        # as many values just above zero as below it; a few negatives in a positive column
        # are far rarer than the positive values of the same size
        reach = float(np.quantile(-v[v < 0], 0.95))
        near = int(((v >= 0) & (v <= reach)).sum())
        if neg <= SIGN_CONTINUITY * near:
            run.add(Raw("sign_exceptions", [name], neg, int(np.isfinite(x).sum())))


# -- plausibility ------------------------------------------------------------------------------


def _skew(v: np.ndarray) -> float:
    s = float(np.std(v))
    return float(np.mean((v - v.mean()) ** 3) / s ** 3) if s > 0 else 0.0


def _extremes(run: _Run, name: str, x: np.ndarray, skip: np.ndarray, date: bool = False
              ) -> None:
    ok = np.isfinite(x) & ~skip
    v = x[ok]
    if v.size < 50 or np.unique(v[: 20000]).size < EXTREME_MIN_DISTINCT:
        return
    log = False
    w = v
    if not date and float(np.mean(v >= 0)) >= 1 - SIGN_MAX_SHARE and (v > 0).sum() >= 50:
        pos = v[v > 0]
        p10, p50, p90 = np.quantile(pos, [0.1, 0.5, 0.9])
        # (a quantile skewness: the extremes themselves must not decide the scale)
        if p90 > p10 and (p90 + p10 - 2 * p50) / (p90 - p10) > LOG_SKEW:
            # (zeros are not extreme on the log scale: outages and point masses are other
            # checks)
            w, log = np.log(pos), True
    if not log and not date:
        p1, q1_, q3_, p99 = np.quantile(w, [0.01, 0.25, 0.75, 0.99])
        if q3_ > q1_ and (p99 - p1) > HEAVY_SPAN * (q3_ - q1_):
            # a column that spans orders of magnitude either side of zero (net income,
            # balances) is judged on a signed log scale
            scale = float(np.median(np.abs(w))) or 1.0
            w, log = np.arcsinh(w / scale), True
    q1, q3 = np.quantile(w, [0.25, 0.75])
    iqr = q3 - q1
    if not iqr > 0:
        return
    # each side counts only when its values beyond the fence outnumber those in the zone
    # before it (2.5 to 5 IQR): a smooth heavy tail thins out on its way, values detached
    # from the bulk do not
    out = 0
    for beyond, zone in (((w > q3 + EXTREME_IQR * iqr),
                          (w > q3 + EXTREME_ZONE * iqr) & (w <= q3 + EXTREME_IQR * iqr)),
                         ((w < q1 - EXTREME_IQR * iqr),
                          (w < q1 - EXTREME_ZONE * iqr) & (w >= q1 - EXTREME_IQR * iqr))):
        k = int(beyond.sum())
        if k and k > int(zone.sum()):
            out += k
    run.add(Raw("extreme_values", [name], out, int(np.isfinite(x).sum()), detail={"log": log}))


def _heaping(run: _Run, name: str, x: np.ndarray, skip: np.ndarray,
             col: ColumnSchema | None, m: int = 1) -> None:
    ok = np.isfinite(x) & ~skip
    v = x[ok]
    if v.size < HEAP_MIN_ROWS:
        return
    unit = 0.0
    for dec in range(0, 5):
        u = 10.0 ** -dec
        if float(np.mean(np.abs(v / u - np.round(v / u)) < 1e-6)) >= WHOLE_MIN_SHARE:
            unit = u                      # the precision of 99% of the values
            break
    if unit == 0.0:
        return
    k = np.round(v / unit)
    k = k[k != 0]
    if k.size < HEAP_MIN_ROWS:
        return
    lo, hi = np.quantile(k, [0.05, 0.95])
    best: tuple[float, int, float, float] | None = None
    for b in HEAP_BASES:
        if (hi - lo) < HEAP_SPAN * b:
            continue
        obs = float(np.mean(np.mod(k, b) == 0))
        exp = 1.0 / b
        excess = obs - exp
        if obs >= 2 * exp and excess >= HEAP_MIN_EXCESS:
            if best is None or b > best[1]:
                best = (excess, b, obs, exp)
    if best is None:
        return
    excess, b, obs, exp = best
    mult = b * unit
    on = int(round(obs * k.size))
    off = k.size - on
    run.add(Raw("round_heaping", [name], int(round(excess * k.size)), int(np.isfinite(x).sum()),
                detail={"multiple": f"{mult:g}", "expected": round(exp, 4),
                        **({"observed": round(obs, 4)} if on >= m and off >= m else {})}))


def _dominance(run: _Run, raw: pl.DataFrame, columns: Mapping[str, ColumnSchema],
               nulls: Mapping[str, int], top: dict[str, float], m: int = 1) -> int:
    """Constant columns and dominant values; fills ``top`` with each column's share of its
    most common value. Returns the number of columns examined."""
    k = 0
    n = raw.height
    for c in raw.columns:
        s = raw[c]
        filled = n - nulls.get(c, 0)
        if filled == 0:
            continue
        col = columns.get(c)
        if nulls.get(c, 0) >= EMPTY_COLUMN_SHARE * n:
            continue                          # counted once, as a mostly empty column
        if col is not None and col.role == Role.EXCLUDED and col.logical_type == LogicalType.TEXT:
            continue
        k += 1
        try:
            vc = s.drop_nulls().value_counts(sort=True)
        except Exception:  # noqa: BLE001
            continue
        top[c] = float(vc[vc.columns[1]][0]) / filled
        if filled - int(vc[vc.columns[1]][0]) < m:
            # one value on every filled row, or on all but fewer than m of them
            run.add(Raw("constant_column", [c], filled, filled))
            continue
        if s.dtype == pl.Boolean or (col is not None
                                     and col.logical_type == LogicalType.BOOLEAN):
            continue
        most = int(vc[vc.columns[1]][0])
        if most / filled >= DOMINANT_SHARE:
            run.add(Raw("dominant_value", [c], most, filled))
    run.ran("constant_column")
    run.ran("dominant_value")
    return k


# -- timeliness --------------------------------------------------------------------------------


def _period(span_days: float) -> tuple[str, float]:
    if span_days <= 400:
        return "day", 1.0
    if span_days <= 2800:
        return "week", 7.0
    if span_days <= 400 * 30.44:
        return "month", 30.4375
    return "year", 365.25


def _period_index(days: np.ndarray, period: str) -> np.ndarray:
    if period == "day":
        return np.floor(days)
    if period == "week":
        return np.floor((days + 3) / 7)            # weeks starting on Monday
    d = (np.floor(days).astype("int64")).astype("datetime64[D]")
    if period == "month":
        return d.astype("datetime64[M]").astype(np.int64).astype(np.float64)
    return d.astype("datetime64[Y]").astype(np.int64).astype(np.float64)


def _timeliness(run: _Run, name: str, us: np.ndarray, skip: np.ndarray, n: int,
                policy: DisclosurePolicySpec, today: _dt.date | None, m: int = 1) -> None:
    """Span, coverage, future values and recency of one date column. A period is covered
    when it holds at least m rows; one with fewer (none included) is a gap, so every count of
    periods says only which periods hold a group of at least m rows."""
    ok = np.isfinite(us) & ~skip
    if ok.sum() < 20:
        run.skip("coverage_gaps", "not_run", "too few dated rows")
        return
    days = us[ok] / DAY_US
    lo, hi = clip_bounds(days, policy)
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        run.skip("coverage_gaps", "not_run",
                 "too few dated rows inside the policy's clip bounds to measure a span")
        return
    period, _ = _period(hi - lo)
    p = _period_index(days, period)
    plo, phi = _period_index(np.array([lo, hi]), period)
    inside = (p >= plo) & (p <= phi)
    counts = np.bincount((p[inside] - plo).astype(np.int64), minlength=int(phi - plo) + 1)
    n_periods = int(counts.size)
    run.add(Raw("span", [name], 1, 1, detail={"low": _iso(lo), "high": _iso(hi),
                                              "period": period, "periods": n_periods}))
    expected = np.ones(n_periods, dtype=bool)
    if period == "day" and n_periods >= 28:
        wd = ((np.arange(n_periods) + plo + 3) % 7).astype(int)   # 0 = Monday
        for d in range(7):
            sel = wd == d
            if sel.sum() and float(np.mean(counts[sel] < m)) >= WEEKDAY_EMPTY_SHARE:
                expected[sel] = False
    # the span is judged between its first and last period of ordinary size (a sparse tail
    # of the distribution is not a gap), and those two are often partial: not judged
    ordinary = np.flatnonzero(expected & (counts >= max(float(m), GAP_THIN_SHARE * max(
        float(np.median(counts[expected])) if expected.any() else 0.0, 1.0))))
    if ordinary.size:
        expected[: ordinary[0] + 1] = False
        expected[ordinary[-1]:] = False
    exp_counts = counts[expected]
    if exp_counts.size < GAP_MIN_PERIODS:
        run.skip("coverage_gaps", "not_run", "fewer than 20 periods in the span")
    elif float(np.median(exp_counts)) < max(GAP_MIN_MEDIAN, 2 * m):
        run.skip("coverage_gaps", "not_run",
                 f"fewer than {max(GAP_MIN_MEDIAN, 2 * m)} rows a period")
    else:
        idx = np.flatnonzero(expected)
        vals = counts[idx].astype(np.float64)
        flagged = np.zeros(idx.size, dtype=bool)
        half = GAP_WINDOW // 2
        for i in range(idx.size):
            a, b = max(0, i - half), min(idx.size, i + half + 1)
            nb = np.r_[vals[a:i], vals[i + 1:b]]
            med = float(np.median(nb)) if nb.size else 0.0
            flagged[i] = vals[i] < m or vals[i] < GAP_THIN_SHARE * med
        gaps = int((vals < m).sum())
        if flagged.mean() > GAP_MAX_SHARE:
            # a column whose rows come in bursts (a date of last change, a batch date) has
            # no even coverage to break: stated in the check's reason, not flagged
            run.skip("coverage_gaps", "not_run", "a date column whose rows come in bursts")
            flagged[:] = False
        longest = 0
        cur = 0
        for e in vals < m:
            cur = cur + 1 if e else 0
            longest = max(longest, cur)
        run.add(Raw("coverage_gaps", [name], int(flagged.sum()), int(idx.size),
                    detail={"period": period, "gaps": gaps, "longest_gap": longest,
                            "min_rows": m}))
    # future values and recency
    if today is not None:
        t = (today - _dt.date(1970, 1, 1)).days + 1.0
        after = int((days >= t).sum())
        if 0 < after <= FUTURE_MAX_SHARE * days.size and float(np.quantile(days, 0.95)) < t:
            run.add(Raw("future_dates", [name], after, int(np.isfinite(us).sum())))
        run.ran("future_dates")
        lag = int(math.floor(t - 1 - hi))
        last_partial = bool(counts.size >= 7 and counts[-1] < 0.5 * np.median(counts[-7:-1]))
        run.add(Raw("recency", [name], 1, 1, detail={
            "lag_days": lag if lag >= 0 else None,
            "lag_share": round(lag / (hi - lo), 4) if lag >= 0 else None,
            "last_partial": last_partial}))
    else:
        run.skip("future_dates", "not_run", "the profile date is not known")


# -- panels and series -------------------------------------------------------------------------


def _cadence_index(us: np.ndarray, cadence: str) -> tuple[np.ndarray, str, np.ndarray] | None:
    """Period numbers of the times ``us`` (float µs), the name of the phase within a period
    and the phase of each time (for the off-grid check)."""
    from ectype.temporal.detect import duration_us, is_calendar, months_of

    try:
        if is_calendar(cadence):
            k = months_of(cadence)
            d = (np.floor(us / DAY_US).astype("int64")).astype("datetime64[D]")
            months = d.astype("datetime64[M]").astype(np.int64)
            dom = (d - d.astype("datetime64[M]")).astype(np.int64)
            return np.floor(months / k), "day of the month", dom.astype(np.float64)
        step = float(duration_us(cadence))
    except Exception:  # noqa: BLE001
        return None
    if step <= 0:
        return None
    if step == 7 * DAY_US:
        days = np.floor(us / DAY_US)
        return np.floor((us - us.min()) / step + 1e-9), "weekday", (days + 3) % 7
    if step == DAY_US:
        return np.floor(us / step), "time of day", np.mod(us, DAY_US)
    return np.floor((us - us.min()) / step + 1e-9), "phase", np.mod(us - us.min(), step)


def _value_columns(raw: pl.DataFrame, columns: Mapping[str, ColumnSchema], skip: set[str]
                   ) -> list[str]:
    out = []
    for c in raw.columns:
        if c in skip:
            continue
        col = columns.get(c)
        if col is None or col.role not in (Role.FEATURE,) or col.logical_type not in (
                LogicalType.CONTINUOUS, LogicalType.DISCRETE):
            continue
        if raw[c].dtype.is_numeric():
            out.append(c)
    return out


def _panels(run: _Run, raw: pl.DataFrame, columns: Mapping[str, ColumnSchema],
            suggestions: Sequence[Mapping[str, Any]], policy: DisclosurePolicySpec,
            m: int = 1) -> set[str]:
    """The checks of regular panels and series the engine suggested; returns the columns
    whose outages and stuck runs were measured."""
    from ectype.temporal.panel import detect_level_shifts
    from ectype.temporal.panel_parts import discrete_state, exposure_rows, outage_mask

    seen: set[str] = set()
    done: set[tuple[str, str | None]] = set()
    n = raw.height
    for sug in suggestions:
        shape = sug.get("shape")
        cadence = sug.get("cadence")
        t_col = sug.get("time_col")
        e_col = sug.get("entity_col")
        if shape not in ("panel", "series") or not cadence or t_col not in raw.columns:
            continue
        if e_col is not None and e_col not in raw.columns:
            continue
        if (t_col, e_col) in done:
            continue
        done.add((t_col, e_col))
        us = _date_us(raw[t_col], columns.get(t_col))
        if us is None:
            continue
        got = _cadence_index(us, str(cadence))
        if got is None:
            continue
        per, phase_name, phase = got
        if e_col is not None:
            ent = raw[e_col].cast(pl.String).to_physical() if raw[e_col].dtype == pl.Categorical \
                else raw[e_col]
            codes = ent.rank("dense").cast(pl.Float64).fill_null(np.nan).to_numpy() - 1
        else:
            codes = np.zeros(n)
        ok = np.isfinite(per) & np.isfinite(codes)
        if ok.sum() < 20:
            continue
        p0 = per[ok].min()
        pi = (per - p0)
        # off-grid times
        ph = phase[ok]
        vals, cnt = np.unique(ph, return_counts=True)
        top = int(np.argmax(cnt))
        share = cnt[top] / ph.size
        if PHASE_MIN_SHARE <= share < 1.0:
            run.add(Raw("off_grid_times", [t_col], int(ph.size - cnt[top]), int(ph.size),
                        detail={"phase": phase_name}))
        run.ran("off_grid_times")
        if e_col is None:
            # a single series: periods are its rows
            codes = np.zeros(n)
        e = codes[ok].astype(np.int64)
        t = pi[ok].astype(np.int64)
        n_e = int(e.max()) + 1
        n_t = int(t.max()) + 1
        if n_e * n_t > MAX_GRID_CELLS:
            run.skip("panel_gaps", "not_run", "the grid of entities and periods is too large")
            continue
        key = e * n_t + t
        uk, first_idx = np.unique(key, return_index=True)
        if shape == "panel":
            dup = int(key.size - uk.size)
            run.add(Raw("grid_duplicates", [e_col or t_col, t_col], dup, int(key.size)))
            ue = uk // n_t
            ut = uk % n_t
            first = np.full(n_e, np.iinfo(np.int64).max)
            last = np.full(n_e, -1)
            np.minimum.at(first, ue, ut)
            np.maximum.at(last, ue, ut)
            present = np.bincount(ue, minlength=n_e)
            live = present > 0
            span = (last - first + 1)[live]
            gaps = int((span - present[live]).sum())
            run.add(Raw("panel_gaps", [e_col or t_col, t_col], gaps, int(span.sum())))
            med = float(np.median(present[live]))
            cut = max(SHORT_HISTORY_MIN, SHORT_HISTORY_SHARE * med)
            short = int((present[live] < cut).sum())
            run.add(Raw("short_histories", [e_col or t_col], short, int(live.sum()),
                        detail={"median": int(med)}))
        # value columns on the grid
        values = _value_columns(raw, columns, {t_col, *( [e_col] if e_col else [])})
        state_specs = {}
        for c in values:
            x = raw[c].cast(pl.Float64).fill_null(np.nan).to_numpy()[ok]
            whole = bool(np.all(np.abs(x[np.isfinite(x)] - np.round(x[np.isfinite(x)])) < 1e-9))
            spec = discrete_state(x, whole, policy)
            if spec is not None:
                state_specs[c] = spec
        for c in values:
            if c in state_specs:
                continue
            x = raw[c].cast(pl.Float64).fill_null(np.nan).to_numpy()[ok]
            y = np.full(n_e * n_t, np.nan)
            y[uk] = x[first_idx]
            y = y.reshape(n_e, n_t)  # type: ignore[assignment]
            col = columns.get(c)
            fin = x[np.isfinite(x)]
            whole = bool(fin.size) and bool(np.all(np.abs(fin - np.round(fin)) < 1e-9))
            unit = 1.0 if whole else (10.0 ** -col.decimals if col is not None
                                      and col.decimals is not None else 1.0)
            mask, info = outage_mask(y, unit)
            seen.add(c)
            run.add(Raw("outage_runs", [c], int(info["periods"]), int(np.isfinite(y).sum()),
                        detail={"runs": int(info["runs"]),
                                "entities": int(info["entities"])}))
            # stuck runs (non-zero values repeated)
            same = (y[:, 1:] == y[:, :-1]) & np.isfinite(y[:, 1:]) & (y[:, 1:] != 0)
            steps = int((np.isfinite(y[:, 1:]) & np.isfinite(y[:, :-1])).sum())
            if steps >= 50:
                base = float(same.sum() / steps)
                if base < STUCK_MAX_BASE_RATE:
                    stuck = _run_cells(same, STUCK_RUN - 1) & ~mask
                    starts = stuck[:, 1:] & ~stuck[:, :-1]
                    # more runs than equal steps at the column's own rate give by chance
                    chance = steps * base ** (STUCK_RUN - 1)
                    if int(starts.sum()) >= max(2.0, STUCK_CHANCE * chance):
                        run.add(Raw("stuck_runs", [c], int(stuck.sum()),
                                    int(np.isfinite(y).sum())))
                run.ran("stuck_runs")
            # partial periods (ADR-0026): a state column and a series lower in proportion
            for sc, spec in state_specs.items():
                s = raw[sc].cast(pl.Float64).fill_null(np.nan).to_numpy()[ok]
                st = np.full(n_e * n_t, np.nan)
                st[uk] = s[first_idx]
                part = exposure_rows(y, st.reshape(n_e, n_t), spec, mask)
                if part is not None:
                    run.add(Raw("partial_periods", [c], int(part.sum()), int(key.size),
                                detail={"state": sc, "dominant": f"{spec.dominant:g}"}))
                    break
            # level shifts of the mean over entities
            # (each entity relative to its own median, so that entities joining or leaving
            # do not read as a shift)
            with np.errstate(all="ignore"):
                kept = np.where(mask, np.nan, y)
                typical = np.nanmedian(np.where(kept > 0, kept, np.nan), axis=1)
                rel = kept / np.where(typical > 0, typical, np.nan)[:, None]
                level = np.nanmean(rel, axis=0)
            # (a period counts only with at least m rows behind its level)
            good = np.isfinite(level) & (np.isfinite(kept).sum(axis=0) >= m)
            if good.sum() >= LEVEL_SHIFT_MIN_PERIODS:
                lv = level[good]
                if float(np.min(lv)) > 0:
                    lv = np.log(lv)
                try:
                    shifts = detect_level_shifts(lv, max_changepoints=3)
                except Exception:  # noqa: BLE001
                    shifts = []
                if shifts:
                    run.add(Raw("level_shifts", [c], len(shifts), int(good.sum()),
                                detail={"shifts": len(shifts), "periods": int(good.sum())}))
                run.ran("level_shifts")
        run.ran("outage_runs")
        run.ran("partial_periods")
    if not done:
        for chk in ("panel_gaps", "short_histories", "grid_duplicates", "outage_runs",
                    "stuck_runs", "partial_periods", "off_grid_times", "level_shifts"):
            run.skip(chk, "not_applicable", "the engine found no regular series or panel")
    return seen


def _run_cells(same: np.ndarray, length: int) -> np.ndarray:
    """Cells of the grid in runs of at least ``length`` equal steps (``same`` marks a step
    equal to the one before), as a mask the shape of the grid."""
    rows, steps = same.shape
    out = np.zeros((rows, steps + 1), dtype=bool)
    run_len = np.zeros(rows, dtype=np.int64)
    for j in range(steps):
        run_len = np.where(same[:, j], run_len + 1, 0)
        hit = run_len >= length
        if hit.any():
            r = np.flatnonzero(hit)
            for back in range(length + 1):
                out[r, j + 1 - back] = True
    return out


# -- consistency -------------------------------------------------------------------------------


def _rate(x: Any) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
        return None
    return float(x)


def _consistency(run: _Run, evidence: Mapping[str, Any], fit_rows: int,
                 known: set[str], top: Mapping[str, float] | None = None,
                 keys: set[str] | None = None, m: int = 1) -> int:
    """Findings from the detectors' records; returns how many relations were checked.

    A relation that decides a column (a computed column, a key's attribute) must also beat the
    column's own most common value: guessing that value on every row breaks the relation on
    ``1 - top share`` of the rows, and the relation's rate of breaks must be at most a fifth
    of that (a column that is 0 on 97% of its rows is "a function" of anything with 3%
    exceptions). One finding is kept per check and columns: the one with the fewest breaks.

    A relation counts (and is scored) only when it can be evaluated on at least m rows, and
    each relation counts once, whichever detectors report it: the number returned is the
    number of distinct relations, so that a few rows that make a detector report a relation
    it would otherwise not cannot change it."""
    checked_keys: set[tuple[str, tuple[str, ...]]] = set()
    top = dict(top or {})
    keys = set(keys or ())
    # columns a total and its parts tie together (ADR-0014): an ordering of a part against its
    # total is a rule whatever the names say
    related: set[frozenset[str]] = set()
    sm_ = evidence.get("sums") or {}
    for rec in [*(sm_.get("applied") or []), *(sm_.get("not_enforced") or []),
                *(sm_.get("not_selected") or [])]:
        cs = _columns_in(str(rec.get("sum") or ""), known)
        related |= {frozenset((a, b)) for a in cs for b in cs if a != b}
    siblings = _sibling_families(evidence.get("frame"), known, keys)
    best: dict[tuple[str, tuple[str, ...]], Raw] = {}
    rows = max(int(fit_rows), 1)
    frame = evidence.get("frame")

    def add(check: str, cols: list[str], rate: float, relation: str | None = None,
            detail: dict[str, Any] | None = None, of: int = rows,
            decides: str | None = None, tendency: bool = False) -> None:
        if of < m:
            return                        # evaluable on fewer than m rows: not a relation
        if decides is not None and decides in top and rate > RELATION_MAX_NULL_RATIO * (
                1.0 - top[decides]):
            return                        # no better than the column's most common value
        if rate > SMALL_SHARE:
            # beyond 5% a relation is a tendency: stated with its share, not scored
            if tendency and rate <= TENDENCY_MAX:
                cols_ = [c for c in cols if c]
                key_ = ("relation_tendencies", tuple(sorted(cols_)))
                if key_ not in best:
                    best[key_] = Raw("relation_tendencies", cols_, int(round(rate * of)), of,
                                     relation=relation, detail={"kind": check, **(detail or {})},
                                     rows="fit")
            run.ran(check, "fit")
            return
        checked_keys.add((check, tuple(sorted(c for c in cols if c))))
        if rate <= 0:
            run.ran(check, "fit")
            return
        k = int(round(rate * of))
        if k <= 0:
            k = 1
        cols = [c for c in cols if c]
        raw_ = Raw(check, cols, k, of, relation=relation, detail=detail or {}, rows="fit")
        key = (check, tuple(sorted(cols)))
        if key not in best or raw_.count / max(raw_.of, 1) < best[key].count / max(
                best[key].of, 1):
            best[key] = raw_

    for s in evidence.get("suggestions") or []:
        fam = getattr(s, "family", None)
        v = int(getattr(s, "violations", 0) or 0)
        n = int(getattr(s, "support", 0) or 0)
        ev = dict(getattr(s, "evidence", None) or {})
        if fam not in ("ordering", "identity", "nullability", "fd") or n <= 0:
            continue
        null = _rate(ev.get("null_violation_rate"))
        rate = v / n
        if v and null is not None and rate > RELATION_MAX_NULL_RATIO * null:
            continue
        expr = str(getattr(s, "expression", ""))
        if fam == "fd":
            det, dep = ev.get("determinant"), ev.get("dependent")
            if not det or not dep:
                continue
            add("key_attribute_conflicts", [str(det), str(dep)], rate, f"{det} -> {dep}", of=n,
                decides=str(dep))
            continue
        cols = _columns_in(expr, known)
        check = {"ordering": "ordering_breaks", "identity": "identity_breaks",
                 "nullability": "nullability_breaks"}[str(fam)]
        if fam == "ordering" and not _ordered_pair_related(cols, frame, related, siblings):
            continue
        if fam == "ordering" and v:
            # a strict ordering broken only by ties is a non-strict ordering that holds:
            # only rows out of order count
            loose = _loose_breaks(expr, frame, known)
            if loose is not None:
                rate, expr, small = loose
                if small:
                    rate = 0.0            # broken by a hair where both values are small: holds
        add(check, cols, rate, expr, of=n)
    fn = evidence.get("functions") or {}
    for rec in [*(fn.get("applied") or []), *(fn.get("not_selected") or [])]:
        r = _rate(rec.get("exception_rate"))
        if r is None:
            continue
        if rec in (fn.get("not_selected") or []) and r > NEAR_MISS_MAX:
            continue
        if str(rec.get("base")) in keys:
            continue                      # a function of an identifier's value is no rule
        add("computed_breaks", [str(rec.get("column")), str(rec.get("base"))], r,
            detail={"family": rec.get("family")} if rec.get("family") else None,
            decides=str(rec.get("column")))
    cp = evidence.get("copies") or {}
    for rec in cp.get("applied") or []:
        r = _rate(rec.get("exception_rate"))
        chance = _rate(rec.get("chance_agreement"))
        if r is None:
            continue
        if chance is not None and r > RELATION_MAX_NULL_RATIO * (1 - chance):
            continue
        func = rec.get("function")
        rel = None
        if isinstance(func, str) and len(func) <= 80 and "'" not in func and '"' not in func:
            rel = func                       # round(x, 0), x * 1000: names and digits only
        add("near_copy_breaks", [str(rec.get("column")), str(rec.get("base"))], r, rel,
            of=int(rec.get("rows") or rows), decides=str(rec.get("column")), tendency=True)
    en = evidence.get("entities") or {}
    for grp in en.get("applied") or []:
        key = str(grp.get("key"))
        for a in [*(grp.get("attributes") or []), *([grp["anchor"]] if grp.get("anchor")
                                                     else [])]:
            r = _rate(a.get("exception_rate"))
            null = _rate(a.get("shuffled_exception_rate"))
            if r is None or (null is not None and r > RELATION_MAX_NULL_RATIO * null):
                continue
            add("key_attribute_conflicts", [key, str(a.get("attribute"))], r,
                f"{key} -> {a.get('attribute')}", decides=str(a.get("attribute")))
    for rec in en.get("not_selected") or []:
        r = _rate(rec.get("exception_rate"))
        if r is None or not rec.get("key") or not rec.get("attribute") or r > NEAR_MISS_MAX:
            continue
        add("key_attribute_conflicts", [str(rec["key"]), str(rec["attribute"])], r,
            f"{rec['key']} -> {rec['attribute']}", decides=str(rec["attribute"]))
    sm = evidence.get("sums") or {}
    for rec in [*(sm.get("applied") or []), *(sm.get("not_enforced") or []),
                *(sm.get("not_selected") or [])]:
        r = _rate(rec.get("violation_rate"))
        hold = _rate(rec.get("shuffled_hold_rate"))
        if r is None:
            continue
        if hold is not None and hold > 0.2:
            continue
        text = str(rec.get("sum") or "")
        add("sum_breaks", _columns_in(text, known), r, text or None,
            of=int(rec.get("support") or rows), tendency=True)
    for rec in evidence.get("pairs") or []:
        if keys & set(rec["columns"]):
            continue
        if not _ordered_pair_related(rec["columns"], frame, related, siblings):
            continue
        rate = float(rec["rate"])
        # the screen's rate is from a sample: the count stored is measured on every row the
        # fit learned from, so that a few sampled rows never stand for many
        loose = _loose_breaks(str(rec["relation"]), frame, known)
        if loose is not None:
            rate, _expr, small = loose
            if small:
                rate = 0.0
        add("ordering_breaks", rec["columns"], rate, rec["relation"], of=rows,
            tendency=bool(rec.get("tendency")))
    for raw_ in best.values():
        run.add(raw_)
    return len(checked_keys)


_ORDER = re.compile(r"^(.+?) (<=|<|>=|>) (.+)$")


def _loose_breaks(expr: str, frame: Any, known: set[str]) -> tuple[float, str, bool] | None:
    """For an ordering ``a < b`` (or ``<=``): the share of rows with ``a > b`` (ties are not
    breaks), the non-strict expression, and whether the rows out of order are out by less
    than :data:`PAIR_MIN_BREAK` of the median gap of the others (a coincidence of small
    values, not a rule), measured on the fit's rows."""
    m = _ORDER.match(expr.strip())
    if m is None or not isinstance(frame, pl.DataFrame):
        return None
    a, op, b = m.group(1).strip().strip("`"), m.group(2), m.group(3).strip().strip("`")
    if a not in known or b not in known or a not in frame.columns or b not in frame.columns:
        return None
    if op in (">", ">="):
        a, b = b, a
    xa, xb = (_date_us(frame[c], None) if _is_date_dtype(frame[c].dtype)
              else _numeric(frame[c], None) for c in (a, b))
    if xa is None or xb is None:
        return None
    both = np.isfinite(xa) & np.isfinite(xb)
    if not both.any():
        return None
    gap = xb[both] - xa[both]
    small = bool((gap < 0).any() and (gap > 0).any() and float(np.median(-gap[gap < 0]))
                 < PAIR_MIN_BREAK * float(np.median(gap[gap > 0])))
    return float(np.sum(gap < 0)) / float(both.sum()), f"{a} <= {b}", small


def _ordered_pair_related(cols: Sequence[str], frame: Any, related: set[frozenset[str]],
                          siblings: Mapping[str, int] | None = None) -> bool:
    """Whether an ordering between two columns can be a rule. Two dates always can, and so
    can a part against its total, or two numbers whose names share a word (`Beds Available`
    and `Beds`); otherwise two numbers of one family of at least :data:`SIBLING_FAMILY`
    similar measures (medians chaining within :data:`SIBLING_SCALE` of each other: the
    branches of a library, the stations of a network) cannot: they are ordered by their
    sizes, not by a rule."""
    if len(cols) != 2:
        return True
    a, b = cols
    if isinstance(frame, pl.DataFrame) and a in frame.columns and b in frame.columns             and _is_date_dtype(frame[a].dtype) and _is_date_dtype(frame[b].dtype):
        return True
    if frozenset((a, b)) in related:
        return True
    if _name_words(a) & _name_words(b):
        return True
    fam = siblings or {}
    return not (a in fam and fam.get(a) == fam.get(b))


def _name_words(name: str) -> set[str]:
    return {t for t in _tokens(name) if len(t) > 1 and t not in GENERIC_WORDS
            and not t.isdigit()}


def _sibling_families(frame: Any, known: set[str], keys: set[str]) -> dict[str, int]:
    """Families of similar number columns: columns (not keys, not dates, more than two
    distinct values) linked when their medians of absolute values are within
    :data:`SIBLING_SCALE` of each other, the links followed transitively; returns the family
    of each column in a family of at least :data:`SIBLING_FAMILY` columns."""
    if not isinstance(frame, pl.DataFrame):
        return {}
    med: dict[str, float] = {}
    for c in frame.columns:
        if c in keys or c not in known or _is_date_dtype(frame[c].dtype):
            continue
        if not frame[c].dtype.is_numeric() or frame[c].dtype == pl.Boolean:
            continue
        x = frame[c].cast(pl.Float64).to_numpy()
        x = np.abs(x[np.isfinite(x)])
        if x.size < 100 or np.unique(x[:5000]).size <= 2:
            continue
        v = float(np.median(x))
        if v > 0:
            med[c] = v
    names = sorted(med, key=med.get)            # type: ignore[arg-type]
    fam: dict[str, int] = {}
    group = 0
    for i, c in enumerate(names):
        # sorted by median: a chain of links is a run of neighbours within the factor
        if i and med[c] / med[names[i - 1]] > SIBLING_SCALE:
            group += 1
        fam[c] = group
    sizes: dict[int, int] = {}
    for g in fam.values():
        sizes[g] = sizes.get(g, 0) + 1
    return {c: g for c, g in fam.items() if sizes[g] >= SIBLING_FAMILY}


def _columns_in(text: str, known: set[str]) -> list[str]:
    """The column names of an expression (``a <= b``, ``t = a + b - c``), in order: the
    expression is cut at its operators, so a name inside a longer name is not read twice."""
    parts = re.split(r"\s(?:<=|>=|==|!=|<|>|=|\+|-|\*|/|implies)\s|^\s*-\s*", text)
    out: list[str] = []
    for part in parts:
        name = part.strip().strip("`").strip()
        if name.startswith("is_not_null(") and name.endswith(")"):
            name = name[len("is_not_null("):-1].strip().strip("`")
        if name in known and name not in out:
            out.append(name)
    if not out:
        # (names that start at one place by the name: a set's order is drawn in each process)
        out = sorted((w for w in known if w and w in text), key=lambda w: (text.find(w), w))
    return out[:6]


def pair_orderings(df: pl.DataFrame, columns: Sequence[ColumnSchema], seed: int,
                   exclude: set[str]) -> list[dict[str, Any]]:
    """Orderings between two date columns, or two number columns on the same scale, that all
    but a few rows keep (at most :data:`PAIR_MAX_BREAKS`) and far more often than with one
    column shuffled (:data:`PAIR_MIN_EVIDENCE`), on at most :data:`PAIR_ROWS` rows."""
    rng = np.random.default_rng(seed + 27)
    d = df if df.height <= PAIR_ROWS else df.sample(PAIR_ROWS, seed=seed + 27)
    by = {c.name: c for c in columns}
    dates: list[tuple[str, np.ndarray]] = []
    nums: list[tuple[str, np.ndarray]] = []
    for c in d.columns:
        col = by.get(c)
        if c in exclude or col is None or col.role not in (Role.FEATURE,):
            continue
        us = _date_us(d[c], col)
        if us is not None:
            dates.append((c, us))
            continue
        if col.logical_type in (LogicalType.CONTINUOUS, LogicalType.DISCRETE):
            x = _numeric(d[c], col)
            if x is not None and np.isfinite(x).sum() >= 100:
                nums.append((c, x))
    out: list[dict[str, Any]] = []
    for group, is_date in ((dates[:PAIR_MAX_COLUMNS], True), (nums[:PAIR_MAX_COLUMNS], False)):
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                (a, xa), (b, xb) = group[i], group[j]
                both = np.isfinite(xa) & np.isfinite(xb)
                if both.sum() < 100:
                    continue
                va, vb = xa[both], xb[both]
                if not is_date:
                    ma, mb = np.median(np.abs(va)), np.median(np.abs(vb))
                    if ma <= 0 or mb <= 0 or max(ma, mb) / min(ma, mb) > 10:
                        continue
                for lo, hi, x_lo, x_hi in ((a, b, va, vb), (b, a, vb, va)):
                    brk = float(np.mean(x_lo > x_hi))
                    if brk == 0 or brk > TENDENCY_MAX:
                        continue
                    tied = float(np.mean(x_lo == x_hi)) > 0.5
                    null = float(np.mean(x_lo > rng.permutation(x_hi)))
                    # a pair equal on most rows (taxable and total receipts) is no rule: a
                    # strict order between them is a tie broken; but it can show a tendency,
                    # judged on all its rows, the equal ones counting as kept
                    rule = (not tied and brk <= PAIR_MAX_BREAKS
                            and null >= PAIR_MIN_EVIDENCE * brk)
                    tendency = brk > SMALL_SHARE and (
                        null * TIED_EVIDENCE >= brk if tied
                        else null * RELATION_MAX_NULL_RATIO >= brk)
                    if tied and float(np.mean(x_hi > x_lo)) < TIED_REVERSE_MIN:
                        # the other direction holds on (almost) every row: the pair is that
                        # ordering with ties (entire homes <= all listings), not a tendency
                        tendency = False
                    if not (rule or tendency):
                        continue
                    # rows out of order by about as much as the others are in order (swapped
                    # or mistyped values), not by a hair where both values are small
                    gap = x_hi - x_lo
                    if (gap > 0).any() and float(np.median(-gap[gap < 0])) < PAIR_MIN_BREAK * \
                            float(np.median(gap[gap > 0])):
                        continue
                    out.append({"columns": [lo, hi], "rate": brk, "of": int(both.sum()),
                                "breaks": int(np.sum(x_lo > x_hi)),
                                "relation": f"{lo} <= {hi}", "tendency": tendency})
    return out


# -- the analysis ------------------------------------------------------------------------------


def analyse(raw: pl.DataFrame, columns: Sequence[ColumnSchema], policy: DisclosurePolicySpec,
            *, evidence: Mapping[str, Any] | None = None, fit_rows: int | None = None,
            today: _dt.date | None = None,
            local: dict[str, Any] | None = None) -> dict[str, Any]:
    """The stored quality record of a source table (see the module docstring).

    ``local``, when given, is filled with the same analysis with exact counts
    (``local["findings"]``) and the number of findings the stored record leaves out because
    fewer than m rows hold them (``local["withheld"]``): for the owner of the data at fit
    time, never stored."""
    evidence = dict(evidence or {})
    fit_rows = int(fit_rows if fit_rows is not None else raw.height)
    m = max(1, int(policy.min_category_support))
    record = _analysis(raw, columns, policy, evidence, fit_rows, today, m)
    if local is not None:
        # the owner's view: the same checks on the table as read, every count exact
        exact = record if m == 1 else _analysis(raw, columns, policy, evidence, fit_rows,
                                                today, 1, owner=True)
        local["findings"] = exact["findings"]
        local["record"] = exact
        # findings on fewer than m rows (or periods with fewer than m rows): not in the file
        local["withheld"] = sum(1 for f in exact["findings"] if f.get("basis") != "columns"
                                and int(f.get("count") or 0) < m)
    return record


def reduce_to_stored(raw: pl.DataFrame, columns: Sequence[ColumnSchema],
                     evidence: Mapping[str, Any], m: int
                     ) -> tuple[pl.DataFrame, list[ColumnSchema], dict[str, Any], set[str]]:
    """The one reduction from the table as read to what the stored record may depend on
    (ADR-0027, section 4): a column with fewer than m filled values is, for every check, an
    entirely empty column (its values, its type and role, and every relation the engine found
    with it are set aside). Returns the reduced frame, the column schema without those
    columns, the evidence without their relations, and the names of the columns set aside.
    With m = 1 nothing changes."""
    if m <= 1:
        return raw, list(columns), dict(evidence), set()
    n = raw.height
    gone = {c for c, k in zip(raw.columns, raw.null_count().row(0)) if 0 < n - int(k) < m}
    if not gone:
        return raw, list(columns), dict(evidence), set()
    raw = raw.with_columns([pl.lit(None).cast(raw.schema[c]).alias(c) for c in sorted(gone)])
    cols = [c for c in columns if c.name not in gone]
    ev = dict(evidence)
    frame = ev.get("frame")
    if isinstance(frame, pl.DataFrame):
        here = [c for c in sorted(gone) if c in frame.columns]
        if here:
            ev["frame"] = frame.with_columns([pl.lit(None).cast(frame.schema[c]).alias(c)
                                              for c in here])
    known = set(raw.columns)

    def free(names: Any) -> bool:
        return not ({str(x) for x in names if x is not None} & gone)

    ev["suggestions"] = [s for s in ev.get("suggestions") or []
                         if free(_columns_in(str(getattr(s, "expression", "")), known))
                         and free([(getattr(s, "evidence", None) or {}).get("determinant"),
                                   (getattr(s, "evidence", None) or {}).get("dependent")])]
    fn = dict(ev.get("functions") or {})
    for k in ("applied", "not_selected"):
        fn[k] = [r for r in fn.get(k) or [] if free([r.get("column"), r.get("base")])]
    ev["functions"] = fn
    cp = dict(ev.get("copies") or {})
    cp["applied"] = [r for r in cp.get("applied") or [] if free([r.get("column"), r.get("base")])]
    ev["copies"] = cp
    en = dict(ev.get("entities") or {})
    groups = []
    for g in en.get("applied") or []:
        if not free([g.get("key")]):
            continue
        g = dict(g)
        g["attributes"] = [a for a in g.get("attributes") or [] if free([a.get("attribute")])]
        if g.get("anchor") and not free([g["anchor"].get("attribute")]):
            g["anchor"] = None
        groups.append(g)
    en["applied"] = groups
    en["not_selected"] = [r for r in en.get("not_selected") or []
                          if free([r.get("key"), r.get("attribute")])]
    ev["entities"] = en
    sm = dict(ev.get("sums") or {})
    for k in ("applied", "not_enforced", "not_selected"):
        sm[k] = [r for r in sm.get(k) or [] if free(_columns_in(str(r.get("sum") or ""), known))]
    ev["sums"] = sm
    ev["pairs"] = [r for r in ev.get("pairs") or [] if free(r.get("columns") or [])]
    tm = dict(ev.get("temporal") or {})
    tm["suggested"] = [t for t in tm.get("suggested") or []
                       if free([t.get("time_col"), t.get("entity_col")])]
    ev["temporal"] = tm
    return raw, cols, ev, gone


def _analysis(raw: pl.DataFrame, columns: Sequence[ColumnSchema],
              policy: DisclosurePolicySpec, evidence: Mapping[str, Any], fit_rows: int,
              today: _dt.date | None, m: int, owner: bool = False) -> dict[str, Any]:
    """The record for minimum m: the reduction first, every check and status after it
    (``owner``: the exact view for whoever holds the data, which also names values)."""
    raw, columns, evidence, _gone = reduce_to_stored(raw, columns, evidence, m)
    n = raw.height
    by = {c.name: c for c in columns}
    run = _Run()
    nulls = _missing(run, raw)
    unnameable = {c.name for c in columns if c.role in _PERSONAL_ROLES}
    unnameable |= {c.name for c in columns
                   if any("looks like personal data" in x for x in c.notes)}

    # single columns
    dated: list[str] = []
    numbered = 0
    for c in raw.columns:
        s = raw[c]
        col = by.get(c)
        if nulls.get(c, 0) == n:
            continue
        us = _date_us(s, col)
        skip = np.zeros(n, dtype=bool)
        if us is not None:
            dated.append(c)
            skip = _default_dates(run, c, us, n)
            _timeliness(run, c, us, skip, n, policy, today, m)
            _extremes(run, c, us, skip, date=True)
            continue
        tokens = 0
        if s.dtype in (pl.String, pl.Categorical, pl.Enum):
            vc = _counts(s)
            tokens = _tokens_in(run, c, vc, n)
            numeric_text = col is not None and _numeric(s, col) is not None
            if not numeric_text:
                fmt = _text_validity(run, c, vc, n, tokens, col)
                if fmt is not None:
                    # dates kept as text in a format the engine does not read as dates: their
                    # coverage is measured all the same
                    target = pl.Datetime("us") if ("%H" in fmt or "%I" in fmt) else pl.Date
                    us = _date_us(s.cast(pl.String).str.strip_chars().str.strptime(
                        target, fmt, strict=False), None)
                    if us is not None and np.isfinite(us).sum() >= 20:
                        dated.append(c)
                        skip = _default_dates(run, c, us, n)
                        _timeliness(run, c, us, skip, n, policy, today, m)
                        continue
        x = _numeric(s, col)
        if x is None:
            continue
        if col is not None and col.role in (Role.IDENTIFIER, Role.REFERENCE):
            continue
        numbered += 1
        skip = _sentinels(run, c, x, n)
        _number_validity(run, c, x, skip)
        _extremes(run, c, x, skip)
        _heaping(run, c, x, skip, col, m)
    for chk in ("disguised_missing", "stray_decimals", "sign_exceptions", "extreme_values",
                "round_heaping"):
        run.ran(chk)
    for chk in ("numbers_as_text", "dates_as_text", "mixed_date_formats", "format_outliers",
                "label_variants", "encoding_errors"):
        run.skip(chk, "not_applicable", "the table has no text column")
    _coordinates(run, raw)
    _duplicates(run, raw, by, m)
    _keys(run, raw, by)
    _same_columns(run, raw, m)
    top: dict[str, float] = {}
    plaus_k = _dominance(run, raw, by, nulls, top, m)
    temporal = evidence.get("temporal") or {}
    _panels(run, raw, by, list(temporal.get("suggested") or []), policy, m)
    if not dated:
        for chk in ("span", "coverage_gaps", "future_dates", "recency"):
            run.skip(chk, "not_applicable", "the table has no date or time column")
    keyish = {c.name for c in columns if c.role in (Role.IDENTIFIER, Role.REFERENCE)} | {
        c for c in raw.columns if set(_tokens(c)) & _KEY_TOKENS}
    checked = _consistency(run, evidence, fit_rows, set(raw.columns), top, keyish, m)
    for chk in ("ordering_breaks", "sum_breaks", "identity_breaks", "computed_breaks",
                "key_attribute_conflicts", "near_copy_breaks", "nullability_breaks",
                "relation_tendencies"):
        # (relation_tendencies reads the same sources: it ran whenever relations were checked,
        # whether or not one of them broke on more than 5% of rows)
        run.ran(chk, "fit") if checked else run.skip(
            chk, "not_applicable", "the engine found no relation between columns to check")
    applicable: dict[str, str | None] = {
        "timeliness": None if dated else "the table has no date or time column",
        "consistency": None if checked else "the engine found no relation between columns "
                                            "that holds on most rows, so there is none to check",
    }
    k_all = max(raw.width, 1)
    examined = {"completeness": k_all, "uniqueness": k_all, "validity": k_all,
                "consistency": k_all, "timeliness": max(len(dated), 1),
                "plausibility": max(plaus_k, 1)}
    summary = {"date_columns": len(dated), "number_columns": numbered,
               "relations_checked": checked}
    return build_record(run.raws, list(run.runs.values()), rows=n, columns=raw.width,
                        fit_rows=fit_rows, m=m, policy=policy.profile, examined=examined,
                        applicable=applicable, unnameable=() if owner else unnameable,
                        summary=summary)


def _coordinates(run: _Run, raw: pl.DataFrame) -> None:
    from ectype.profiling.coordinates import name_pairs

    try:
        pairs, _ = name_pairs(raw.columns)
    except Exception:  # noqa: BLE001
        pairs = []
    n = raw.height
    for lat, lon, kind in pairs:
        if kind != "geographic" or not (raw[lat].dtype.is_numeric() and raw[lon].dtype.is_numeric()):
            continue
        a = raw[lat].cast(pl.Float64).fill_null(np.nan).to_numpy()
        b = raw[lon].cast(pl.Float64).fill_null(np.nan).to_numpy()
        both = np.isfinite(a) & np.isfinite(b)
        if both.sum() < 20:
            continue
        zero = int((both & (a == 0) & (b == 0)).sum())
        if zero >= SENTINEL_MIN_ROWS and zero / both.sum() < 0.5:
            run.add(Raw("disguised_missing", [lat, lon], zero, n, value="(0, 0)",
                        value_rows=zero, detail={"kind": "null_island"}, cell_column=lat))
        run.add(Raw("coordinate_range", [lat], int((np.abs(a[np.isfinite(a)]) > 90).sum()), n))
        run.add(Raw("coordinate_range", [lon], int((np.abs(b[np.isfinite(b)]) > 180).sum()), n))
    if not pairs:
        run.skip("coordinate_range", "not_applicable", "the table has no coordinate pair")


__all__ = ["MISSING_TOKENS", "analyse", "pair_orderings"]
_ = CHECKS
