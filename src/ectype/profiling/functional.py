"""Columns that are a pure function of one other column (ADR-0011).

A weekday name, a calendar year, a fiscal year or a valuation band is not a random variable
next to the column it is computed from: it is that column, read differently. Modeled as a
feature it is drawn from a joint model that at best knows a rank correlation with its base, and
when the base itself is computed after decoding (``issue = applied + gap``, ADR-0005) no model
ever sees the value the function applies to. The synthetic weekday then contradicts the
synthetic date in six rows out of seven.

:func:`detect_functions` finds such columns and writes each as an expression of the closed
grammar of :mod:`ectype.fingerprint.expressions`. The profiler records it in
``manifest.model.derived``, so the generator computes the column from the generated base, after
the transforms and orderings. The column is not modeled (no marginal, no slot in the joint
model) but stays a feature of the table: its targets are measured, sealed and validated like
those of any other column.

Families
--------
``calendar``
    A part of a date or datetime column: ``year``, ``quarter``, ``month``, ``day``,
    ``weekday``, ``week`` (ISO) or ``fiscal_year(d, m)`` for a start month ``m`` learned from
    the data. A numeric column equal to the part is written as the part (a fiscal year also
    as ``fiscal_year(d, m) - 1``, when it is named by the year it starts in). Any other column
    that is a function of a part with at most :data:`MAX_KEYS` values is a
    ``lookup(part, key, value, ...)`` whose table is learned: weekday names, month
    abbreviations, a numbering that starts on Sunday, a weekend flag. Of several parts that
    explain a column the one with the fewest keys is used.
``periodic``
    A function of ``base % p`` for an integer-valued base and a small period ``p``: a weekday
    from a day number (``p = 7``), a parity, the last digit. The periods of :data:`PERIODS` are
    tried in increasing order and the first that fits is used: if ``p`` fits, so does every
    multiple of it, and the smallest is the period itself (the larger ones only repeat its
    table). Every residue must be seen, at :data:`MIN_CYCLES` distinct base values or more.
``step``
    A column that is constant on intervals of a numeric base: a band, or a year computed from a
    day number. The cut points are learned (:func:`_round_cut`).

Acceptance
----------
* **It holds**, by the rule every relationship is held to (:mod:`ectype.profiling.tolerance`,
  ADR-0015). At most :data:`MAX_EXCEPTIONS` of the rows may disagree with the function
  wherever they are (``floor(0.005 n)``: none below 200 rows): a recorded weekday or year
  that contradicts its date in a handful of rows is a typing error. Up to
  ``tolerance.DIRTY`` of them may when the rows are isolated: not gathered in a stretch of
  the base (the days before a year ends, the values around a cut point), in one value of the
  column itself (its empty cells, a second spelling) or in a category of another column,
  which would be information the function does not have. A null where the function gives a
  value, or a value where it gives null, is a disagreement. The count is taken by evaluating
  the final expression on the source rows, so it is the generator's own arithmetic that is
  tested.
* **It is not a coincidence.** The base takes at least :data:`MIN_DISTINCT_BASE` distinct
  values, and at least :data:`MIN_BASE_PER_VALUE` times as many as the function has segments
  or keys; the function takes at least two values. A dependence between two low-cardinality
  columns is therefore never a function here, however exact: the conditional tables of the
  joint model hold those.
* **It is not merely statistical.** A column that follows its base only on average (a year of
  a *later* date, a band of a noisy copy) breaks the function in far more rows than the
  tolerance allows.

Exceptions are not reproduced: the generated column follows the function on every row. The
share of source rows that do not is recorded in the column's notes and in the diagnostics.

Disclosure
----------
What is stored is the expression text: the names of the two columns, the function, and its
table. A ``pseudonym`` column (ADR-0010) may be computed like any categorical: detection runs
on the frame ``pseudonymise`` returned, so its table holds stand-in tokens and never a source
label. Every entry of a table stands for at least ``min_category_support`` source rows:

* a ``lookup`` key is kept only when that many rows hold its value, like a category label;
  rarer keys are left out (their rows count as exceptions, and the function gives null there);
* a ``step`` segment holds that many rows that agree with it; a thinner run of values is
  merged into its neighbours (its rows count as exceptions). A cut point is therefore a value
  with that many rows on either side, as a stored quantile is, and it is not a value of the
  data: it is the roundest number in the gap between the two segments (the value with the
  fewest significant digits above the largest base value of the lower segment and not above
  the smallest of the upper one), which is also where a band's nominal limit is.

Nothing else about the rows is kept. Rates in the diagnostics are coarsened.

Planning
--------
One base per column. Of several candidates the base with the most distinct values is used (the
date itself before a column computed from it), then the family in the order above. A column
may be computed from a computed column, never from itself through a chain: columns are settled
from the fewest distinct values up, and a candidate whose base depends on the column is
dropped, so two columns that determine each other get one direction.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.disclosure import coarsen, resolve_policy
from ectype.fingerprint.expressions import (
    MAX_LENGTH,
    Binary,
    Call,
    Column,
    Literal,
    Node,
    Unary,
    check,
    to_polars,
    unparse,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.profiling import tolerance
from ectype.types import MODELED_ROLES, LogicalType, Role

__all__ = [
    "FAMILIES",
    "MAX_EXCEPTIONS",
    "MAX_KEYS",
    "MAX_SEGMENTS",
    "MIN_BASE_PER_VALUE",
    "MIN_CYCLES",
    "MIN_DISTINCT_BASE",
    "PERIODS",
    "FunctionSpec",
    "detect_functions",
]

FAMILIES = ("calendar", "periodic", "step")
#: largest share of rows that may disagree with a function wherever they are (the shared
#: rule of ``profiling.tolerance``, which also allows ``tolerance.DIRTY`` of isolated rows)
MAX_EXCEPTIONS = tolerance.STRAY
#: fewest distinct base values a function must be seen on
MIN_DISTINCT_BASE = 30
#: ... and fewest per segment or key of the function, on average
MIN_BASE_PER_VALUE = 3
#: periods tried for ``base % p``, in this order: 2 to 12 (parity, weekdays, months, small
#: cycles), then hours, minutes and the last two digits
PERIODS = (*range(2, 13), 24, 60, 100)
#: fewest distinct base values at which every residue of a period must be seen
MIN_CYCLES = 3
#: most keys of a ``lookup`` and most segments of a ``step``
MAX_KEYS = 64
MAX_SEGMENTS = 150
#: a candidate is recorded as not selected when it fails with at most this share of exceptions
_NEAR_MISS = tolerance.NEAR_MISS
#: most (column, base) pairs examined
_MAX_PAIRS = 4000

_PARTS = ("year", "quarter", "month", "day", "weekday", "week")
_NUMERIC = (LogicalType.CONTINUOUS, LogicalType.DISCRETE)


@dataclass
class FunctionSpec:
    """One detected function: ``column = expression(base)``."""

    column: str
    base: str
    family: str
    expression: str
    exceptions: int               # source rows that do not follow the function
    rows: int
    detail: dict[str, Any] = field(default_factory=dict)
    #: how the exceptions were judged (``profiling.tolerance``)
    verdict: tolerance.Verdict | None = None

    @property
    def exception_rate(self) -> float:
        return self.exceptions / max(self.rows, 1)

    def judged(self) -> tolerance.Verdict:
        return self.verdict if self.verdict is not None else tolerance.judge(
            self.exceptions, self.rows)

    def note(self, policy: DisclosurePolicySpec | str | None = None) -> str:
        """The text added to the column's notes."""
        text = self.expression if len(self.expression) <= 80 else self.expression[:77] + "..."
        out = f"computed from {self.base!r} ({self.family}): {text}"
        if self.exceptions:
            out += "; " + tolerance.note(self.judged(), resolve_policy(policy),
                                         breaks="do not follow the function")
        return out


# ---------------------------------------------------------------------------------------------
# Values and literals
# ---------------------------------------------------------------------------------------------


@dataclass
class _Target:
    """A candidate column: its values as codes (``-1`` for null) and the literal of each."""

    col: ColumnSchema
    codes: np.ndarray             # int64 per row
    values: list[Any]             # python value per code
    kind: str                     # "num" | "str" | "bool"
    numbers: np.ndarray | None    # float per row (NaN for null) when kind == "num"

    @property
    def n_values(self) -> int:
        return len(self.values)


def _literal(value: Any) -> Node:
    if isinstance(value, bool):
        return Literal(value, "bool")
    if isinstance(value, str):
        return Literal(value, "str")
    v = float(value)
    if v == int(v) and abs(v) < 2**53:
        lit: Node = Literal(abs(int(v)), "int")
    else:
        lit = Literal(abs(v), "float")
    return Unary("-", lit) if v < 0 else lit


def _target(df: pl.DataFrame, col: ColumnSchema, max_values: int) -> _Target | None:
    """``col`` as a candidate, or ``None`` when it cannot be the value of a function here: a
    datetime, more than ``max_values`` distinct values, fewer than two, or a column whose
    stored form differs from its modeled one (numbers kept as strings)."""
    s = df.get_column(col.name)
    dt = s.dtype
    if dt.is_numeric():
        if not col.physical_dtype.startswith(("Int", "UInt", "Float")):
            return None
        kind = "num"
        s = s.cast(pl.Float64).fill_nan(None)
    elif dt == pl.Boolean:
        kind = "bool"
    elif dt == pl.String or isinstance(dt, pl.Categorical | pl.Enum):
        kind = "str"
        s = s.cast(pl.String)
    else:
        return None
    uniq = s.drop_nulls().unique().sort()
    if not 2 <= uniq.len() <= max_values:
        return None
    values = uniq.to_list()
    null = s.is_null().to_numpy()
    if kind == "str":
        codes = uniq.search_sorted(s.fill_null(values[0])).to_numpy()
    else:
        as_float = s.cast(pl.Float64)
        codes = np.searchsorted(uniq.cast(pl.Float64).to_numpy(),
                                as_float.fill_null(float(values[0])).to_numpy())
    codes = np.where(null, -1, np.asarray(codes, dtype=np.int64))
    numbers = (s.to_numpy().astype(np.float64) if kind == "num" else None)
    return _Target(col, codes, values, kind, numbers)


def _majority(keys: np.ndarray, codes: np.ndarray, n_keys: int, n_codes: int
              ) -> tuple[np.ndarray, np.ndarray]:
    """For key ``0..n_keys-1`` (a small table): the most frequent code among its rows and how
    many rows hold it (rows with a negative key or code are ignored)."""
    ok = (keys >= 0) & (codes >= 0)
    table = np.bincount(keys[ok] * n_codes + codes[ok],
                        minlength=n_keys * n_codes).reshape(n_keys, n_codes)
    return table.argmax(axis=1), table.max(axis=1)


def _majority_along(x: np.ndarray, codes: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each distinct value of ``x`` (in increasing order): the value, the most frequent
    code among its rows, and how many rows hold it. Needs no table, so ``x`` may take any
    number of values."""
    order = np.lexsort((codes, x))
    xs, cs = x[order], codes[order]
    first = np.flatnonzero(np.r_[True, (xs[1:] != xs[:-1]) | (cs[1:] != cs[:-1])])
    held = np.diff(np.r_[first, xs.size])            # rows per (value, code)
    px, pc = xs[first], cs[first]
    group = np.cumsum(np.r_[True, px[1:] != px[:-1]]) - 1
    by = np.lexsort((held, group))                   # within a value: the largest count last
    last = np.r_[group[by][1:] != group[by][:-1], True]
    top = by[last]
    return px[top], pc[top], held[top]


# ---------------------------------------------------------------------------------------------
# The detector
# ---------------------------------------------------------------------------------------------


class _Detector:
    def __init__(self, df: pl.DataFrame, columns: Sequence[ColumnSchema],
                 policy: DisclosurePolicySpec, exclude: set[str]) -> None:
        self.df = df
        self.n = df.height
        self.policy = policy
        self.support = max(int(policy.min_category_support), 1)
        #: most exceptions any tier of the rule allows: candidates above it are dropped
        #: early; the rest are judged in :meth:`accept`
        self.allowed = tolerance.dirty_limit(self.n)
        self.context = tolerance.Context(df, columns, policy)
        self.schemas = {c.name: c for c in columns if c.name in df.columns}
        #: modeled columns: features, and pseudonym columns (ADR-0010), whose values in
        #: ``df`` are stand-in tokens by now, so a table learned for one holds tokens only
        self.usable = [c for c in self.schemas.values()
                       if c.role in MODELED_ROLES and c.name not in exclude
                       and not c.name.startswith("__")]
        self._numbers: dict[str, np.ndarray] = {}
        self._parts: dict[str, dict[str, np.ndarray]] = {}
        self._distinct: dict[str, int] = {}
        #: (column, base, family) -> fewest exceptions of a candidate that was refused, and
        #: the reason
        self.near: dict[tuple[str, str, str], tuple[int, str]] = {}

    # -- bases --------------------------------------------------------------------------------
    def distinct(self, name: str) -> int:
        if name not in self._distinct:
            self._distinct[name] = int(self.df.get_column(name).drop_nulls().n_unique())
        return self._distinct[name]

    def is_date(self, col: ColumnSchema) -> bool:
        dt = self.df.schema[col.name]
        return col.role == Role.FEATURE and col.logical_type == LogicalType.DATETIME and (
            dt == pl.Date or isinstance(dt, pl.Datetime))

    def is_number(self, col: ColumnSchema) -> bool:
        return col.role == Role.FEATURE and col.logical_type in _NUMERIC \
            and self.df.schema[col.name].is_numeric() \
            and col.physical_dtype.startswith(("Int", "UInt", "Float"))

    def numbers(self, name: str) -> np.ndarray:
        if name not in self._numbers:
            self._numbers[name] = self.df.get_column(name).cast(pl.Float64).fill_null(
                np.nan).to_numpy().astype(np.float64)
        return self._numbers[name]

    def parts(self, name: str) -> dict[str, np.ndarray]:
        """The calendar parts of a date column, as the expression grammar computes them
        (``-1`` for null)."""
        if name not in self._parts:
            exprs = [to_polars(Call(p, (Column(name),)), self.schemas).alias(p) for p in _PARTS]
            frame = self.df.select(exprs)
            self._parts[name] = {p: frame.get_column(p).fill_null(-1).to_numpy().astype(np.int64)
                                 for p in _PARTS}
        return self._parts[name]

    # -- checking a finished expression -------------------------------------------------------
    def exceptions(self, node: Node, target: _Target) -> np.ndarray | None:
        """The rows of the source on which ``node`` does not give the target's value
        (``None`` when the expression does not compile to the target's kind)."""
        try:
            text = unparse(node)
            if len(text) > MAX_LENGTH:
                return None
            check(text, self.schemas)
            got = self.df.select(to_polars(node, self.schemas).alias("r")).to_series()
        except Exception:  # noqa: BLE001 - a candidate that does not compile is no candidate
            return None
        want = self.df.get_column(target.col.name)
        try:
            if target.kind == "num":
                a, b = got.cast(pl.Float64).fill_nan(None), want.cast(pl.Float64).fill_nan(None)
            elif target.kind == "bool":
                a, b = got.cast(pl.Boolean), want
            else:
                a, b = got.cast(pl.String), want.cast(pl.String)
        except pl.exceptions.PolarsError:
            return None
        return np.asarray(a.ne_missing(b).to_numpy(), dtype=bool)

    def accept(self, node: Node, target: _Target, base: str, family: str,
               detail: dict[str, Any]) -> FunctionSpec | None:
        wrong = self.exceptions(node, target)
        if wrong is None:
            return None
        exc = int(wrong.sum())
        # the shared rule: stray rows anywhere, or isolated ones (not gathered in a stretch
        # of the base, a value of the column itself or a category of another column)
        verdict = tolerance.judge(exc, self.n, lambda: self.context.scattered(
            wrong, [base, target.col.name], levels={target.col.name: target.codes}))
        if not verdict.holds:
            self.refuse(target, base, family, exc, verdict)
            return None
        return FunctionSpec(target.col.name, base, family, unparse(node), exc, self.n, detail,
                            verdict)

    def refuse(self, target: _Target, base: str, family: str, exc: int,
               verdict: tolerance.Verdict | None = None) -> None:
        """Remember a candidate that breaks its function in more rows than the rule allows,
        when it is close enough to be worth reporting."""
        if verdict is None:
            if exc <= self.allowed:
                return                    # not refused for its exceptions
            verdict = tolerance.judge(exc, self.n)
        if verdict.near_miss:
            key = (target.col.name, base, family)
            if key not in self.near or exc < self.near[key][0]:
                self.near[key] = (exc, verdict.reason("do not follow the function"))

    def near_misses(self, chosen: set[str]) -> list[dict[str, Any]]:
        return [{"column": column, "base": base, "family": family,
                 "exception_rate": coarsen(exc / max(self.n, 1), self.policy),
                 "reason": reason}
                for (column, base, family), (exc, reason) in sorted(self.near.items())
                if column not in chosen]

    def evident(self, base: str, n_values: int) -> bool:
        """Whether the base takes enough distinct values for a function with ``n_values``
        segments or keys not to be a coincidence."""
        return self.distinct(base) >= max(MIN_DISTINCT_BASE, MIN_BASE_PER_VALUE * n_values)

    # -- lookups ------------------------------------------------------------------------------
    def table(self, keys: np.ndarray, target: _Target
              ) -> tuple[list[tuple[int, Any]], int] | None:
        """The function ``key -> target`` for small integer keys (negative: null), and the
        rows it gets wrong. For each key the value most of its rows hold is kept, when
        ``min_category_support`` rows hold it (a rarer key is left out: the function gives null
        there). ``None`` when the keys are too many or fewer than two values are left."""
        valid = keys >= 0
        if not valid.any():
            return None
        present, index = np.unique(keys[valid], return_inverse=True)
        if present.size > MAX_KEYS:
            return None
        full = np.full(keys.size, -1, dtype=np.int64)
        full[valid] = index
        best, count = _majority(full, target.codes, present.size, target.n_values)
        kept = count >= self.support
        if np.unique(best[kept]).size < 2:
            return None
        code_of = np.where(kept, best, -1)
        wrong = int(np.sum(np.where(valid, code_of[np.maximum(full, 0)], -1) != target.codes))
        pairs = [(int(present[i]), target.values[int(best[i])])
                 for i in range(present.size) if kept[i]]
        return pairs, wrong

    @staticmethod
    def lookup(arg: Node, pairs: Sequence[tuple[int, Any]]) -> Node:
        args: list[Node] = [arg]
        for key, value in pairs:
            args += [_literal(key), _literal(value)]
        return Call("lookup", tuple(args))

    # -- families -----------------------------------------------------------------------------
    def calendar(self, target: _Target, base: ColumnSchema) -> FunctionSpec | None:
        name = base.name
        if self.distinct(name) < MIN_DISTINCT_BASE:
            return None
        parts = self.parts(name)
        col = Column(name)
        year, month = parts["year"], parts["month"]
        present = year >= 0

        def fiscal(start: int) -> np.ndarray:
            return np.where(present, year + (month >= start), -1)

        # a numeric column equal to a part
        if target.numbers is not None:
            y = np.where(np.isfinite(target.numbers), target.numbers, -1.0)
            direct: list[tuple[int, int, Node, dict[str, Any]]] = []
            for rank, part in enumerate(_PARTS):
                miss = int(np.sum(y != parts[part]))
                direct.append((miss, rank, Call(part, (col,)), {"part": part}))
            for start in range(2, 13):
                fy = fiscal(start)
                call = Call("fiscal_year", (col, Literal(start, "int")))
                named: tuple[tuple[int, Node], ...] = (
                    (0, call), (1, Binary("-", call, Literal(1, "int"))))
                for offset, node in named:
                    miss = int(np.sum(y != np.where(present, fy - offset, -1)))
                    direct.append((miss, 100 + 2 * start + offset, node,
                                   {"part": "fiscal_year", "start_month": start,
                                    "named_by": "end" if offset == 0 else "start"}))
            miss, _, node, detail = min(direct, key=lambda t: (t[0], t[1]))
            if miss <= self.allowed and self.evident(name, 2):
                spec = self.accept(node, target, name, "calendar", detail)
                if spec is not None:
                    return spec
            self.refuse(target, name, "calendar", miss)
        # any column that is a function of a part with few values
        best: tuple[int, int, Node, dict[str, Any]] | None = None
        keyed: list[tuple[int, Node, np.ndarray, dict[str, Any]]] = [
            (rank, Call(part, (col,)), parts[part], {"part": part})
            for rank, part in enumerate(_PARTS)]
        keyed += [(100 + start, Call("fiscal_year", (col, Literal(start, "int"))), fiscal(start),
                   {"part": "fiscal_year", "start_month": start}) for start in range(2, 13)]
        for rank, arg, keys, detail in keyed:
            found = self.table(keys, target)
            if found is None:
                continue
            pairs, wrong = found
            if best is not None and (len(pairs), rank) >= best[:2]:
                continue
            if wrong <= self.allowed and self.evident(name, len(pairs)):
                best = (len(pairs), rank, self.lookup(arg, pairs),
                        {**detail, "keys": len(pairs)})
            else:
                self.refuse(target, name, "calendar", wrong)
        if best is not None:
            return self.accept(best[2], target, name, "calendar", best[3])
        return None

    def periodic(self, target: _Target, base: ColumnSchema) -> FunctionSpec | None:
        name = base.name
        x = self.numbers(name)
        ok = np.isfinite(x)
        if not ok.any() or np.any(x[ok] != np.rint(x[ok])) or np.max(np.abs(x[ok])) >= 2**53:
            return None
        whole = np.where(ok, x, 0).astype(np.int64)
        seen = np.unique(whole[ok])
        for p in PERIODS:
            if seen.size < max(MIN_DISTINCT_BASE, MIN_CYCLES * p, MIN_BASE_PER_VALUE * p):
                break
            if int(np.min(np.bincount(seen % p, minlength=p))) < MIN_CYCLES:
                continue                          # a residue seen at too few base values
            found = self.table(np.where(ok, whole % p, -1), target)
            if found is None or len(found[0]) != p:
                continue                          # no function, or a residue too thinly held
            if found[1] > self.allowed:
                self.refuse(target, name, "periodic", found[1])
                continue
            pairs = found[0]
            arg = Binary("%", Column(name), Literal(p, "int"))
            if all(not isinstance(v, bool | str) and float(v) == k for k, v in pairs):
                node: Node = arg                  # the column is the residue itself
            else:
                node = self.lookup(arg, pairs)
            spec = self.accept(node, target, name, "periodic", {"period": p})
            if spec is not None:
                return spec
        return None

    def step(self, target: _Target, base: ColumnSchema) -> FunctionSpec | None:
        name = base.name
        x = self.numbers(name)
        ok = np.isfinite(x) & (target.codes >= 0)
        if int(ok.sum()) < 2 * self.support:
            return None
        if not self.evident(name, 2):
            return None
        # one value per distinct base value: the one most of its rows hold
        points, best, count = _majority_along(x[ok], target.codes[ok])
        # runs of equal values along the base; a run too thin to be stored is left out
        starts = np.flatnonzero(np.r_[True, best[1:] != best[:-1]])
        if starts.size > MAX_SEGMENTS + 2 * self.allowed + 2:
            return None                           # the value changes too often: not a step
        ends = np.r_[starts[1:], points.size]
        rows = np.add.reduceat(count, starts)
        runs = [(int(best[s]), float(points[s]), float(points[e - 1]))
                for s, e, r in zip(starts, ends, rows) if r >= self.support]
        segments: list[tuple[int, float, float]] = []
        for code, lo, hi in runs:
            if segments and segments[-1][0] == code:
                segments[-1] = (code, segments[-1][1], hi)
            else:
                segments.append((code, lo, hi))
        if not 2 <= len(segments) <= MAX_SEGMENTS or not self.evident(name, len(segments)):
            return None
        args: list[Node] = [Column(name), _literal(target.values[segments[0][0]])]
        for (_, _, below), (code, above, _) in zip(segments, segments[1:]):
            args += [_literal(_round_cut(below, above)), _literal(target.values[code])]
        return self.accept(Call("step", tuple(args)), target, name, "step",
                           {"segments": len(segments)})


def _round_cut(below: float, above: float) -> float:
    """The roundest number ``c`` with ``below < c <= above``: the multiple of the largest
    power of ten that falls in the gap (the smallest such multiple). For a gap that holds no
    rounder number than its upper end, that end."""
    if not below < above:
        return above
    top = int(math.ceil(math.log10(max(abs(below), abs(above), 1.0)))) + 1
    for e in range(top, -13, -1):
        p = 10.0 ** e
        c = (math.floor(below / p) + 1) * p
        c = round(c, max(-e, 0))
        if below < c <= above:
            return float(c)
    return above


def detect_functions(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                     policy: DisclosurePolicySpec | str | None = None, *,
                     exclude: Sequence[str] = ()) -> tuple[list[FunctionSpec], dict[str, Any]]:
    """The feature columns of ``df`` that are a function of one other feature column (see the
    module docstring), as :class:`FunctionSpec` in an order in which every base comes before
    the columns computed from it, and a JSON-safe record of what was found and of the near
    misses. Columns named in ``exclude`` are neither computed nor used as a base."""
    pol = resolve_policy(policy)
    det = _Detector(df, columns, pol, set(exclude))
    diag: dict[str, Any] = {
        "applied": [], "not_selected": [],
        "thresholds": {**tolerance.thresholds(),
                       "min_distinct_base": MIN_DISTINCT_BASE,
                       "min_base_per_value": MIN_BASE_PER_VALUE,
                       "min_support": det.support}}
    if det.n < 2 or len(det.usable) < 2:
        return [], diag
    dates = [c for c in det.usable if det.is_date(c)]
    numbers = [c for c in det.usable if det.is_number(c)
               and det.distinct(c.name) >= MIN_DISTINCT_BASE]
    targets = [t for t in (_target(df, c, max(MAX_SEGMENTS, MAX_KEYS)) for c in det.usable
                           if c.logical_type != LogicalType.DATETIME) if t is not None]
    candidates: dict[str, list[FunctionSpec]] = {}
    pairs = 0
    for t in targets:
        found: list[FunctionSpec] = []
        for base in (*dates, *numbers):
            if base.name == t.col.name or pairs >= _MAX_PAIRS:
                continue
            pairs += 1
            if det.is_date(base):
                spec = det.calendar(t, base)
            else:
                spec = det.periodic(t, base) or det.step(t, base)
            if spec is not None:
                found.append(spec)
        if found:
            found.sort(key=lambda s: (-det.distinct(s.base), FAMILIES.index(s.family),
                                      s.exceptions))
            candidates[t.col.name] = found

    # one base per column, no cycles: settle the columns with the fewest distinct values first
    chosen: dict[str, FunctionSpec] = {}

    def depends(name: str, on: str) -> bool:
        while name in chosen:
            name = chosen[name].base
            if name == on:
                return True
        return False

    order = {c.name: i for i, c in enumerate(det.usable)}
    for name in sorted(candidates, key=lambda c: (det.distinct(c), order[c])):
        for spec in candidates[name]:
            if spec.base != name and not depends(spec.base, name):
                chosen[name] = spec
                break
    out: list[FunctionSpec] = []
    placed: set[str] = set()

    def place(name: str) -> None:
        if name in placed or name not in chosen:
            return
        placed.add(name)
        place(chosen[name].base)
        out.append(chosen[name])

    for name in chosen:
        place(name)
    for spec in out:
        diag["applied"].append({
            "column": spec.column, "base": spec.base, "family": spec.family,
            "expression": spec.expression, **spec.judged().record(pol), **spec.detail})
    diag["not_selected"] = det.near_misses(set(chosen))
    return out, diag
