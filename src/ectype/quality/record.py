"""The quality record: vocabulary of the checks, the policy rule for what is stored, the score.

ADR-0027. :mod:`ectype.quality.checks` measures the source table and returns raw findings with
exact counts; :func:`build_record` turns them into the stored record under the disclosure
policy; :func:`score_pillar` computes a pillar's score from stored values only, so the score
can be recomputed from the record (and from the page, which shows every input).

The policy rule (``m`` = the policy's ``min_category_support``):

* every count of the data (rows, cells, entities, periods, runs) goes through
  :func:`stored_count`: 0 below m (and then the finding is not stored), the total when its
  complement is below m, else the nearest multiple of m; exact under ``research``. Counts of
  columns and
  of periods are not suppressed: they say nothing about a row;
* a value is named (``value``) only when it is a word of the check's fixed vocabulary (a
  missing-value token, a sentinel pattern, a default date), at least ``m`` rows hold it, and
  the column is not personal, pseudonymised, an identifier, a reference key or excluded;
* no row, entity, period or example value is ever stored.

Standard library only: the record is plain JSON.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

#: version of the record's layout (not of the fingerprint format)
RECORD_VERSION = 1

#: the six pillars, in page order, with the one line the page and the CLI use
PILLARS: tuple[tuple[str, str, str], ...] = (
    ("completeness", "Completeness", "Is every value there?"),
    ("uniqueness", "Uniqueness", "Is each row, key and column there once?"),
    ("validity", "Validity", "Does each value fit its column's form?"),
    ("consistency", "Consistency", "Do rows keep the relations the rest of the table keeps?"),
    ("timeliness", "Timeliness", "Do the dates cover their span evenly?"),
    ("plausibility", "Plausibility", "Are values free of suspicious patterns?"),
)
PILLAR_NAMES = tuple(p[0] for p in PILLARS)

#: the units a check's share is of
BASES = ("cells", "rows", "periods", "entities", "columns")

#: largest number of findings a record lists (the rest are counted)
MAX_FINDINGS = 400
#: a share at most this is "small" for a relation (consistency) and for several checks
SMALL_SHARE = 0.05


@dataclass(frozen=True)
class Check:
    """A named check: its pillar, the unit its share is of, its weight and its words."""

    name: str
    pillar: str
    basis: str
    weight: float
    label: str
    about: str


def _c(name: str, pillar: str, basis: str, weight: float, label: str, about: str) -> Check:
    return Check(name, pillar, basis, weight, label, about)


#: every check, in page order within its pillar (ADR-0027, section 1)
CHECKS: dict[str, Check] = {c.name: c for c in (
    # completeness
    _c("missing_cells", "completeness", "cells", 1.0, "Empty cells",
       "Cells with no value (empty, null or NaN), per column."),
    _c("disguised_missing", "completeness", "cells", 1.0, "Missing values written as values",
       "A missing-value token (N/A, -, unknown, ...), a numeric sentinel (all nines, or -1 or "
       "-9... where nothing else is negative) held by at least 3 rows outside the bulk of the "
       "column, a default date (1900-01-01, 1970-01-01, 9999-12-31, ...) held by at least 3 "
       "rows outside the column's 1st to 99th percentile, or the point (0, 0) of a coordinate "
       "pair."),
    _c("empty_columns", "completeness", "columns", 0.0, "Mostly empty columns",
       "Columns at least 95% empty. Stated, not scored: their cells are counted as empty "
       "cells."),
    _c("sparse_rows", "completeness", "rows", 0.0, "Mostly empty rows",
       "Rows with more than half of their cells empty. Stated, not scored: their cells are "
       "counted as empty cells."),
    _c("panel_gaps", "completeness", "rows", 1.0, "Missing periods",
       "In a table of one row per entity per period, periods with no row between an "
       "entity's first and last row."),
    _c("short_histories", "completeness", "entities", 0.5, "Very short histories",
       "Entities with fewer than 15% of the median entity's periods (at least 3). A late "
       "opener with a history of ordinary length is not flagged."),
    _c("partial_periods", "completeness", "rows", 0.0, "Partial periods",
       "Rows whose state column (days open in a week) is below its usual value and whose "
       "values are lower in proportion. Stated, not scored: they are measured values of a "
       "shorter period."),
    # uniqueness
    _c("duplicate_rows", "uniqueness", "rows", 1.0, "Duplicate rows",
       "Rows equal in every column to an earlier row, over every row of the table."),
    _c("natural_repeats", "uniqueness", "rows", 0.0, "Rows that repeat by construction",
       "Rows equal to an earlier row in a table with no column that tells rows apart and "
       "fewer than half of its rows distinct. Stated, not scored: each row is one more case "
       "with the same few attributes."),
    _c("duplicate_rows_but_key", "uniqueness", "rows", 0.5, "Duplicates apart from a key",
       "Rows equal to an earlier row in every column except a column that is unique on "
       "every row (a row number or a record id)."),
    _c("key_duplicates", "uniqueness", "rows", 1.0, "Keys with repeats",
       "A column unique on at least 99% of its filled rows but not on all: the rows that "
       "repeat a value."),
    _c("grid_duplicates", "uniqueness", "rows", 1.0, "Repeated entity-period pairs",
       "In a table of one row per entity per period, rows that share their entity and "
       "period with another row."),
    _c("duplicate_columns", "uniqueness", "cells", 0.5, "Duplicate columns",
       "A column equal to an earlier column on every row."),
    # validity
    _c("numbers_as_text", "validity", "cells", 1.0, "Text in a number column",
       "In a text column whose values are numbers on at least 90% of its filled rows (or on "
       "at least half, the rest at most 5 distinct codes), the values that are not numbers "
       "and not a missing-value token."),
    _c("dates_as_text", "validity", "cells", 1.0, "Unreadable dates",
       "In a text column whose values are dates on at least 90% of its filled rows, the "
       "values that are not a date in any known format, impossible dates included."),
    _c("mixed_date_formats", "validity", "cells", 0.5, "Mixed date formats",
       "In a text column of dates, the values written in a second format."),
    _c("stray_decimals", "validity", "cells", 0.5, "Stray decimals",
       "In a number column whole on at least 99% of its values, the values with a fraction."),
    _c("format_outliers", "validity", "cells", 0.5, "Values off the column's format",
       "In a code column (no spaces, at least 50 distinct values) whose values share one "
       "shape (99999, AA-9999) on at least 95% of its rows, the values of another shape."),
    _c("label_variants", "validity", "cells", 0.5, "Labels that differ only by case or spaces",
       "Category labels that equal another label of the column apart from upper and lower "
       "case or surrounding and repeated spaces: the rows in the less common spelling."),
    _c("sign_exceptions", "validity", "cells", 0.5, "Negative values in a positive column",
       "Negative values in a number column that is otherwise never negative (at most 1% of "
       "its values)."),
    _c("encoding_errors", "validity", "cells", 1.0, "Broken text encoding",
       "Text holding the replacement character or the marks of UTF-8 read as Latin-1."),
    _c("coordinate_range", "validity", "cells", 1.0, "Coordinates out of range",
       "A latitude outside -90 to 90 or a longitude outside -180 to 180."),
    # consistency
    _c("ordering_breaks", "consistency", "rows", 1.0, "Orderings broken",
       "Rows out of order for an ordering between two columns (a <= b, dates in order) that "
       "every other row keeps."),
    _c("sum_breaks", "consistency", "rows", 1.0, "Totals that do not add up",
       "Rows whose parts do not add up to their total, where the rest of the rows do."),
    _c("identity_breaks", "consistency", "rows", 1.0, "Products and sums broken",
       "Rows where a column is not the product or sum of two others, where the rest are."),
    _c("computed_breaks", "consistency", "rows", 1.0, "Computed columns broken",
       "Rows where a column that is a function of another column (a weekday, a band, a "
       "year) does not follow it."),
    _c("key_attribute_conflicts", "consistency", "rows", 1.0, "Keys with two values",
       "Rows whose attribute differs from the value the other rows of the same key hold "
       "(one ZIP code, two cities)."),
    _c("near_copy_breaks", "consistency", "rows", 1.0, "Copies that differ",
       "Rows where a column that copies another column (or the same value rounded or in "
       "another unit) does not."),
    _c("relation_tendencies", "consistency", "rows", 0.0, "Relations kept on most rows",
       "A relation (an ordering, a total, a copy) far stronger than chance that more than 5% "
       "and at most 25% of the rows break. Stated with its share, not scored: beyond 5% it is "
       "a tendency of the table, not a rule the rest of the rows keep."),
    _c("nullability_breaks", "consistency", "rows", 1.0, "Filled-together rules broken",
       "Rows where a column is empty although the rule the other rows keep says it is "
       "filled when another is."),
    # timeliness
    _c("span", "timeliness", "columns", 0.0, "Span",
       "The bulk of the column, with at least the policy's minimum of rows beyond each end, "
       "and the period used for the coverage check."),
    _c("coverage_gaps", "timeliness", "periods", 1.0, "Gaps in coverage",
       "Periods inside the span with no rows, or with fewer than a tenth of the median of "
       "the 7 periods around them. Weekdays empty in at least 90% of weeks are not expected, "
       "and a column with more than a quarter of its periods empty or thin comes in bursts "
       "(a date of last change) and is not judged."),
    _c("off_grid_times", "timeliness", "cells", 0.5, "Times off the cadence",
       "In a regular series or panel, rows whose time is off the cadence's usual day (a "
       "Tuesday in weeks that otherwise end on Saturday)."),
    _c("future_dates", "timeliness", "cells", 0.5, "Dates after the profile date",
       "Values after the day the table was profiled, in a column whose 95th percentile is "
       "before it (at most 5% of the values)."),
    _c("recency", "timeliness", "columns", 0.0, "Newest values",
       "How long before the profile date the newest values lie, as a share of the column's "
       "span, and whether the last period is partial. Stated, not scored: whether that is "
       "recent enough depends on the use."),
    # plausibility
    _c("extreme_values", "plausibility", "cells", 0.5, "Extreme values",
       "Values beyond five interquartile ranges outside the quartiles (on the log scale for "
       "a positive, skewed column)."),
    _c("outage_runs", "plausibility", "cells", 0.5, "Outages",
       "In a panel, values at most 1% of the entity's typical value, on entities whose "
       "typical value is at least 20, when at most 10% of rows would be flagged."),
    _c("stuck_runs", "plausibility", "cells", 0.5, "Repeated values in a series",
       "Runs of 4 or more equal consecutive values (not zero) in a series whose consecutive "
       "values otherwise rarely repeat."),
    _c("round_heaping", "plausibility", "cells", 0.5, "Heaping on round numbers",
       "More values on round multiples (5, 10, 50, 100, ... in the column's own unit) than a "
       "smooth distribution puts there: at least twice the expected share, an excess of at "
       "least 2% of the values, over a span of at least 5 multiples."),
    _c("constant_column", "plausibility", "cells", 0.0, "Constant columns",
       "A column with one value on every filled row. Stated, not scored: it carries no "
       "information, which is not an error."),
    _c("dominant_value", "plausibility", "cells", 0.0, "One dominant value",
       "One value on at least 95% of the filled rows. Stated, not scored."),
    _c("level_shifts", "plausibility", "periods", 0.0, "Level shifts",
       "Sudden shifts in the level of a series over time. Stated, not scored: a shift is as "
       "often a real change as a fault."),
)}

#: the sentence every page and summary carries
CANNOT = ("No analysis of a table alone can tell whether a value is true: a well-formed, "
          "plausible, consistent value can still be wrong. These are checks of form, "
          "coverage and agreement between columns; the scores measure what the checks flag.")


# -- raw findings (exact, never stored as they are) -------------------------------------------


@dataclass
class Raw:
    """One finding as measured: exact counts. :func:`build_record` decides what is stored."""

    check: str
    columns: list[str]
    count: int
    of: int
    #: a value of the check's fixed vocabulary, and the rows that hold it (named only when
    #: the policy allows: see :func:`build_record`)
    value: str | None = None
    value_rows: int = 0
    relation: str | None = None
    #: numbers of the finding that are not about rows (periods, a span, a base of heaping)
    detail: dict[str, Any] = field(default_factory=dict)
    #: "all" (every row) or "fit" (the rows the fit learned from)
    rows: str = "all"
    #: the column the finding's cells belong to, for a cell finding over several columns
    cell_column: str | None = None


@dataclass
class CheckRun:
    """Whether a check ran: ``"ran"``, ``"not_applicable"`` or ``"not_run"`` with a reason."""

    check: str
    status: str = "ran"
    reason: str = ""
    rows: str = "all"


# -- formatting of counts ---------------------------------------------------------------------


def fmt_int(n: int) -> str:
    return f"{int(n):,}"


def fmt_share(s: float | None) -> str:
    """A share in words: ``"0%"`` and ``"100%"`` only when exactly so; ``"<0.1%"`` and
    ``">99.9%"`` for what would otherwise round to them."""
    if s is None or not math.isfinite(s):
        return ""
    if s <= 0:
        return "0%"
    if s >= 1:
        return "100%"
    if s < 0.001:
        return "<0.1%"
    if s > 0.999:
        return ">99.9%"
    if s >= 0.1:
        text = f"{s:.0%}"
        return text if text != "100%" else f"{s:.1%}"
    if s >= 0.01:
        return f"{s:.1%}"
    return f"{s:.2%}"


def plural(n: int, one: str, many: str | None = None) -> str:
    """``"1 month"``, ``"3 months"``."""
    return f"{fmt_int(n)} {one if int(n) == 1 else (many or one + 's')}"


def count_words(count: int | None, of: int | None = None, m: int = 1) -> str:
    """A stored count in words: ``"1,234"`` (exact, under ``research``), ``"about 1,230"``
    (rounded to the policy's minimum), ``"all"`` when it is the whole under ``research``, and
    ``"more than 2,980"`` (of 3,000, m = 20) when the rule stored the whole because fewer than
    m rows were left: the stored count cannot tell those apart, so the words do not either."""
    if count is None:
        return "?"
    if of is not None and count == of:
        return "all" if m <= 1 else f"more than {fmt_int(max(0, int(of) - m))}"
    if m > 1:
        return f"about {fmt_int(count)}"
    return fmt_int(count)


# -- the record -------------------------------------------------------------------------------


def stored_count(count: int | float, total: int | float, m: int) -> int:
    """The one rule for every count the record stores (the semantics of the engine's shared
    small-count rule, ADR-0031; the quality package will call that function when it lands):

    * a count below m is stored as 0 (and a finding whose count is 0 is not stored at all);
    * a count whose complement in the total is below m is stored as the total;
    * any other count is the nearest multiple of m (halves up), kept between m and the
      largest multiple of m that leaves at least m to the total;
    * under ``research`` (m = 1) counts are exact.

    ``total`` is the table's row count, or a count that already went through this rule."""
    c, t, m = int(round(float(count))), int(round(float(total))), max(1, int(m))
    if m <= 1:
        return c
    if c < m:
        return 0
    if t - c < m:
        return t
    near = ((2 * c + m) // (2 * m)) * m            # nearest multiple, halves up
    hi = ((t - m) // m) * m
    return max(m, min(near, hi))


#: detail numbers that count something of the data: each goes through :func:`stored_count`,
#: with the total named here ("of": the finding's stored denominator, "count": its stored
#: count, "rows": the table's rows)
COUNT_DETAILS = {"runs": "count", "entities": "rows"}
#: ... and per check, where the same name counts rows of one entity (a history's length)
COUNT_DETAILS_OF = {"short_histories": {"periods": "rows", "median": "rows"}}
#: numbers of periods (a period with at least m rows, or a gap: fewer than m rows) are
#: exact: they count groups of at least m rows or their absence (section 4)
#: detail numbers never stored: distinct-value counts, and shares or flags derived from an
#: exact count (the observed share of heaping, an entirely empty column, a partial last period)
DROPPED_DETAILS = frozenset({"words", "values", "labels", "observed", "entirely",
                             "last_partial", "cut"})


def stored_finding(raw: Raw, m: int, *, nameable: bool, rows: int | None = None,
                   fit_rows: int | None = None) -> dict[str, Any] | None:
    """One finding as stored, or ``None`` when its stored count is 0: fewer than m rows
    decide nothing in a fingerprint, not even that a finding exists.

    The denominator is the table's rows (or the rows the fit learned from, for the
    relations; both exact), or for entities and periods their number through
    :func:`stored_count`; the count goes through :func:`stored_count` with that denominator
    as its total. The share is computed from the stored count."""
    chk = CHECKS[raw.check]
    count = int(raw.count)
    of = int(raw.of)
    if chk.basis in ("cells", "rows"):
        whole = fit_rows if raw.rows == "fit" else rows
        if whole:
            of = int(whole)
            count = min(count, of)
    elif chk.basis == "entities" and rows:
        of = stored_count(of, rows, m)
    if chk.basis == "periods":
        if count == 0:
            return None
    elif chk.basis != "columns":
        count = stored_count(count, of, m)
        if count == 0:
            return None
    share = (count / of) if of > 0 else None
    out: dict[str, Any] = {
        "pillar": chk.pillar, "check": chk.name, "basis": chk.basis, "weight": chk.weight,
        "columns": list(raw.columns), "count": count, "of": of,
        "share": None if share is None else round(share, 6), "rows": raw.rows,
    }
    if raw.cell_column is not None:
        out["column"] = raw.cell_column
    if raw.value is not None and nameable and raw.value_rows >= m:
        out["value"] = raw.value
    if raw.relation:
        out["relation"] = raw.relation
    detail: dict[str, Any] = {}
    totals = {"of": of, "count": count, "rows": int(rows or of)}
    rounded = {**COUNT_DETAILS, **COUNT_DETAILS_OF.get(chk.name, {})}
    for k, v in (raw.detail or {}).items():
        if k in DROPPED_DETAILS or v is None:
            continue
        if k in rounded:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                c = stored_count(v, totals[rounded[k]], m)
                if c:
                    detail[k] = c
            continue
        detail[k] = v
    if detail:
        out["detail"] = detail
    return out


def scored_share(f: Mapping[str, Any]) -> float:
    """The share a stored finding enters the score with: its stored ``count / of``."""
    of = _num(f.get("of"))
    if not of or of <= 0:
        return 0.0
    count = _num(f.get("count")) or 0.0
    return max(0.0, min(1.0, count / of))


def _num(x: Any) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if math.isfinite(float(x)) else None


def _combine(shares: Iterable[float]) -> float:
    keep = 1.0
    for s in shares:
        keep *= 1.0 - max(0.0, min(1.0, s))
    return 1.0 - keep


def score_pillar(findings: Sequence[Mapping[str, Any]], k: int) -> dict[str, Any]:
    """A pillar's score from its stored findings and ``k``, the number of columns it examined.

    ``R = 1 - prod(1 - w s)`` over row findings; per column ``c_j = 1 - prod(1 - w s)`` over its
    cell and period findings and ``C = sum(c_j) / k``; ``E = 1 - prod(1 - w s)`` over entity
    findings; ``score = floor(100 (1 - R)(1 - C)(1 - E))``, capped at 99 when anything scored
    is flagged. Column findings (``basis == "columns"``) are not scored.
    """
    rows: list[float] = []
    ents: list[float] = []
    cols: dict[str, list[float]] = {}
    for f in findings:
        w = _num(f.get("weight")) or 0.0
        if w <= 0:
            continue
        s = scored_share(f)
        if s <= 0:
            continue
        basis = f.get("basis")
        if basis == "rows":
            rows.append(w * s)
        elif basis == "entities":
            ents.append(w * s)
        elif basis in ("cells", "periods"):
            col = f.get("column") or (f.get("columns") or [""])[0]
            cols.setdefault(str(col), []).append(w * s)
    r = _combine(rows)
    e = _combine(ents)
    k = max(int(k), len(cols), 1)
    c = sum(_combine(v) for v in cols.values()) / k
    keep = (1.0 - r) * (1.0 - c) * (1.0 - e)
    score = int(math.floor(100.0 * keep + 1e-9))
    flagged = bool(rows or ents or cols)
    if flagged:
        score = min(score, 99)
    return {"score": score, "R": round(r, 6), "C": round(c, 6), "E": round(e, 6), "K": k}


def points(f: Mapping[str, Any], k: int) -> float:
    """How much of the table a finding flags, in score points (its weighted share, divided by
    ``k`` for a cell or period finding): the order of importance on the page."""
    w = _num(f.get("weight")) or 0.0
    s = scored_share(f)
    if f.get("basis") in ("cells", "periods"):
        s = s / max(int(k), 1)
    elif f.get("basis") not in ("rows", "entities"):
        return 0.0
    return round(100.0 * w * s, 4)


def _q(name: Any) -> str:
    return f"`{name}`"


def _cols(names: Sequence[Any]) -> str:
    names = [_q(n) for n in names]
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def _amount(f: Mapping[str, Any], unit: str) -> str:
    """``"about 120 of 4,000 rows (3.0%)"``, ``"all 4,000 rows"``, or exact under research."""
    m = int(f.get("_m") or 1)
    count, of = f.get("count"), f.get("of")
    n = count_words(count, of, m)
    if n == "all":
        return f"all {fmt_int(of or 0)} {unit}"
    if n.startswith("more than"):
        return f"{n} of {fmt_int(of or 0)} {unit}"
    return f"{n} of {fmt_int(of or 0)} {unit}{_share_words(f.get('share'), m)}"


def _share_words(share: Any, m: int) -> str:
    """`` (about 3.0%)`` from a rounded count, `` (3.0%)`` from an exact one, and
    `` (under 0.1%)`` / `` (over 99.9%)`` either way."""
    text = fmt_share(share)
    if not text:
        return ""
    if text.startswith("<"):
        return f" (under {text[1:]})"
    if text.startswith(">"):
        return f" (over {text[1:]})"
    return f" (about {text})" if m > 1 else f" ({text})"


_UNIT = {"cells": "rows", "rows": "rows", "entities": "entities", "periods": "periods",
         "columns": "columns"}


def _about(n: int, m: int) -> str:
    return fmt_int(n) if m <= 1 else f"about {fmt_int(n)}"


def finding_text(f: Mapping[str, Any]) -> str:
    """One sentence for a stored finding, from stored values only (names and counts)."""
    m = int(f.get("_m") or 1)
    chk = f.get("check")
    cols = list(f.get("columns") or [])
    c0 = _q(cols[0]) if cols else "a column"
    d = f.get("detail") or {}
    unit = _UNIT.get(str(f.get("basis")), "rows")
    amt = _amount(f, unit)
    rel = f.get("relation")
    value = f.get("value")
    if chk == "missing_cells":
        return f"{c0} is empty on {amt}."
    if chk == "disguised_missing":
        kind = d.get("kind", "token")
        what = {"token": "a missing-value word", "sentinel": "a sentinel number",
                "default_date": "a default date", "null_island": "the point (0, 0)"}.get(
                    kind, "a stand-in for a missing value")
        named = ("" if value is None else f" {value}" if str(value).startswith("(")
                 else f" ({value})")
        where = _cols(cols) if kind == "null_island" else c0
        return f"{where} holds {what}{named} on {amt}."
    if chk == "empty_columns":
        return f"{c0} is at least 95% empty."
    if chk == "sparse_rows":
        return f"{amt} have more than half of their cells empty."
    if chk == "panel_gaps":
        ent = c0
        return (f"{_amount(f, 'expected rows')} are missing: periods with no row between a "
                f"{ent}'s first and last row.")
    if chk == "short_histories":
        med = d.get("median")
        tail = (f" (the median entity has {_about(int(med), m)} periods)" if med else "")
        return (f"{amt} ({c0}) have very short histories: fewer than 15% of the median "
                f"entity's periods{tail}.")
    if chk == "partial_periods":
        return (f"{amt} are partial periods: {_q(d.get('state', '?'))} is below its usual "
                f"{d.get('dominant', '?')} and {c0} is lower in proportion.")
    if chk == "duplicate_rows":
        return f"{amt} repeat an earlier row in every column."
    if chk == "natural_repeats":
        return (f"{amt} repeat an earlier row; the table has no key and few distinct "
                f"combinations, so rows repeat by construction (stated, not scored).")
    if chk == "duplicate_rows_but_key":
        return f"{amt} repeat an earlier row in every column except {c0}."
    if chk == "key_duplicates":
        return f"{c0} is unique on all but {amt}, which repeat a value."
    if chk == "grid_duplicates":
        return (f"{amt} share their {_q(cols[0]) if cols else 'entity'} and "
                f"{_q(cols[1]) if len(cols) > 1 else 'period'} with another row.")
    if chk == "duplicate_columns":
        other = _q(cols[1]) if len(cols) > 1 else "another column"
        if m > 1:
            return (f"{c0} equals {other} on every row, or on all but fewer than "
                    f"{fmt_int(m)} rows.")
        return f"{c0} equals {other} on every row."
    if chk == "numbers_as_text":
        return f"{c0} holds numbers as text, and {amt} are not numbers."
    if chk == "dates_as_text":
        return f"{c0} holds dates as text, and {amt} are not dates in any known format."
    if chk == "mixed_date_formats":
        fmts = d.get("formats") or []
        how = f" ({' and '.join(_q(x) for x in fmts[:2])})" if fmts else ""
        return f"{c0} writes its dates in two formats{how}: {amt} are in the less common one."
    if chk == "stray_decimals":
        return f"{c0} is a whole number on all but {amt}."
    if chk == "format_outliers":
        shape = d.get("shape")
        how = f" ({_q(shape)})" if shape else ""
        return f"{c0} has one format{how} on all but {amt}."
    if chk == "label_variants":
        return (f"{c0} spells some of its labels in more than one way "
                f"(case or spaces): {amt} use a less common spelling.")
    if chk == "sign_exceptions":
        return f"{c0} is never negative except on {amt}."
    if chk == "encoding_errors":
        return f"{c0} has text with broken encoding on {amt}."
    if chk == "coordinate_range":
        return f"{c0} is out of range for a coordinate on {amt}."
    if chk in ("ordering_breaks", "sum_breaks", "identity_breaks", "nullability_breaks"):
        what = {"ordering_breaks": "ordering", "sum_breaks": "total",
                "identity_breaks": "identity", "nullability_breaks": "rule"}[str(chk)]
        return (f"The {what} {_q(str(rel).replace('`', '')) if rel else _cols(cols)} is "
                f"broken on {amt}.")
    if chk == "relation_tendencies":
        what = _q(str(rel).replace("`", "")) if rel else _cols(cols)
        held = None if f.get("share") is None else 1 - float(f["share"])
        kept = ((f"about {fmt_share(held)}" if m > 1 else fmt_share(held))
                if held is not None else "most")
        return f"{what} holds on {kept} of the rows; {amt} break it (a tendency, not scored)."
    if chk == "computed_breaks":
        fam = d.get("family")
        how = f" ({fam})" if fam else ""
        base = _q(cols[1]) if len(cols) > 1 else "another column"
        return f"{c0} is a function of {base}{how} except on {amt}."
    if chk == "key_attribute_conflicts":
        key = _q(cols[0]) if cols else "a key"
        attr = _q(cols[1]) if len(cols) > 1 else "an attribute"
        return (f"Each {key} has one {attr}, except on {amt}, which hold another value than "
                f"the rest of their {key}'s rows.")
    if chk == "near_copy_breaks":
        base = _q(cols[1]) if len(cols) > 1 else "another column"
        how = f" ({rel})" if rel else ""
        return f"{c0} copies {base}{how} except on {amt}."
    if chk == "span":
        per = str(d.get("period", "period"))
        k = int(d.get("periods") or 0)
        return (f"{c0} runs from {d.get('low', '?')} to {d.get('high', '?')} (the bulk of its "
                f"values), {fmt_int(k)} {per if k == 1 else per + 's'}.")
    if chk == "coverage_gaps":
        per = str(d.get("period", "period"))
        few = int(d.get("min_rows") or m)
        thin = "no rows" if few <= 1 else f"fewer than {fmt_int(few)} rows"
        gaps = int(d.get("gaps") or 0)
        run = int(d.get("longest_gap") or 0)
        n = int(f.get("count") or 0)
        of = int(f.get("of") or 0)
        verb = "has" if n == 1 else "have"
        bits = []
        if gaps:
            bits.append(f"{fmt_int(gaps)} with {thin}")
        if run > 1:
            bits.append(f"the longest run of them is {fmt_int(run)} {per}s")
        return (f"{c0}: {fmt_int(n)} of {fmt_int(of)} {per}s in its span {verb} {thin} or "
                f"far fewer than the {per}s around them"
                + (f" ({'; '.join(bits)})" if bits else "") + ".")
    if chk == "off_grid_times":
        return f"{c0} is off its cadence's usual {d.get('phase', 'day')} on {amt}."
    if chk == "future_dates":
        return f"{c0} is after the profile date on {amt}."
    if chk == "recency":
        lag = d.get("lag_days")
        part = ""
        if lag is None:
            return f"{c0}: the newest values are after the profile date.{part}"
        share = d.get("lag_share")
        span = (f"{float(share):.1f} times the column's span"
                if isinstance(share, (int, float)) and share > 1
                else f"{fmt_share(share)} of the column's span")
        return (f"{c0}: the newest values lie {lag:,} days before the profile date, "
                f"{span}.{part}")
    if chk == "extreme_values":
        scale = " on the log scale" if d.get("log") else ""
        return f"{c0} has values far beyond its bulk{scale} on {amt}."
    if chk == "outage_runs":
        bits = [f"{_about(int(d['runs']), m)} runs" if d.get("runs") else "",
                f"on {_about(int(d['entities']), m)} entities" if d.get("entities") else ""]
        how = " ".join(b for b in bits if b)
        return (f"{c0} drops to almost nothing on {amt} of entities that otherwise report "
                f"well above it" + (f" ({how})" if how else "") + ".")
    if chk == "stuck_runs":
        return f"{c0} repeats the same value in runs of 4 or more on {amt}."
    if chk == "round_heaping":
        seen = (f"{fmt_share(d.get('observed'))} of its values, where a smooth column has "
                f"{fmt_share(d.get('expected'))}; " if d.get("observed") is not None else "")
        return (f"{c0} heaps on multiples of {d.get('multiple', '?')}: {seen}{amt} in "
                f"excess.")
    if chk == "constant_column":
        if m > 1:
            return (f"{c0} has one value on every filled row, or on all but fewer than "
                    f"{fmt_int(m)} of them.")
        return f"{c0} has one value on every filled row."
    if chk == "dominant_value":
        return f"{c0} has one value on {amt}."
    if chk == "level_shifts":
        k = int(d.get("shifts") or f.get("count") or 0)
        times = "once" if k == 1 else "twice" if k == 2 else f"{k} times"
        return (f"{c0} shifts its level {times} over its {fmt_int(int(f.get('of') or 0))} "
                f"periods.")
    return f"{c0}: {chk} on {amt}."


def build_record(raws: Sequence[Raw], runs: Sequence[CheckRun], *, rows: int, columns: int,
                 fit_rows: int, m: int, policy: str, examined: Mapping[str, int],
                 applicable: Mapping[str, str | None], unnameable: Iterable[str],
                 summary: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The stored record (JSON). ``examined`` is ``K`` per pillar; ``applicable`` maps a pillar
    to ``None`` (applicable) or the reason it is not."""
    hidden = set(unnameable)
    stored = []
    for raw_ in raws:
        f_ = stored_finding(raw_, m, nameable=not (set(raw_.columns) & hidden), rows=rows,
                            fit_rows=fit_rows)
        if f_ is not None:
            stored.append(f_)
    for f in stored:
        f["_m"] = m
        text = finding_text(f)
        del f["_m"]
        f["text"] = text[:1].upper() + text[1:]
    k_of = {p: max(int(examined.get(p, columns) or 1), 1) for p in PILLAR_NAMES}
    for f in stored:
        f["points"] = points(f, k_of[f["pillar"]])
    n_more = max(0, len(stored) - MAX_FINDINGS)
    if n_more:
        # the findings that flag the least are the ones not listed; the scores are computed
        # from the listed ones, so that they can be recomputed from the record
        stored = sorted(stored, key=lambda f: (-f["points"], -(f["count"] or 0)))[:MAX_FINDINGS]
    stored.sort(key=lambda f: (PILLAR_NAMES.index(f["pillar"]), -f["points"],
                               -(f["count"] or 0), f["check"], f["columns"]))
    by_pillar: dict[str, list[dict[str, Any]]] = {p: [] for p in PILLAR_NAMES}
    for f in stored:
        by_pillar[f["pillar"]].append(f)
    pillars = []
    status_of = {r.check: r for r in runs}
    for p, title, line in PILLARS:
        checks = [c for c in CHECKS.values() if c.pillar == p]
        ran = [c for c in checks if status_of.get(c.name, CheckRun(c.name, "not_run")).status
               == "ran"]
        why = applicable.get(p)
        rec: dict[str, Any] = {"pillar": p, "title": title, "question": line}
        if why is not None:
            rec.update(status="not_applicable", reason=why, score=None)
        elif not ran:
            rec.update(status="not_measured", reason="none of its checks could run",
                       score=None)
        else:
            rec.update(status="scored", **score_pillar(by_pillar[p], k_of[p]))
        rec["findings"] = sum(1 for f in by_pillar[p] if f["weight"] > 0)
        rec["stated"] = sum(1 for f in by_pillar[p] if f["weight"] <= 0)
        pillars.append(rec)
    checks_out = []
    for c in CHECKS.values():
        r = status_of.get(c.name, CheckRun(c.name, "not_run",
                                            "the analysis did not reach this check"))
        checks_out.append({"check": c.name, "pillar": c.pillar, "label": c.label,
                           "about": c.about, "basis": c.basis, "weight": c.weight,
                           "status": r.status, "reason": r.reason, "rows": r.rows})
    scored = [p for p in pillars if p["status"] == "scored"]
    lowest = min(scored, key=lambda p: p["score"]) if scored else None
    return {
        "version": RECORD_VERSION, "rows": int(rows), "columns": int(columns),
        "rows_checked": {"all": int(rows), "fit": int(fit_rows)},
        "min_count": int(m), "policy": policy,
        "pillars": pillars,
        "lowest": None if lowest is None else {"pillar": lowest["pillar"],
                                               "score": lowest["score"]},
        "findings": stored, "findings_not_listed": n_more,
        "checks": checks_out,
        "summary": dict(summary or {}),
        "cannot": CANNOT,
    }


__all__ = ["BASES", "CANNOT", "CHECKS", "Check", "CheckRun", "MAX_FINDINGS", "PILLARS",
           "PILLAR_NAMES", "RECORD_VERSION", "Raw", "SMALL_SHARE", "build_record",
           "count_words", "fmt_int", "fmt_share", "points", "score_pillar", "scored_share",
           "stored_finding"]
