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
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.disclosure import (
    allowed_strays,
    coarsen,
    count_minimum,
    distinct_kept,
    few,
    resolve_policy,
)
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


def _target(df: pl.DataFrame, col: ColumnSchema, max_values: int,
            policy: DisclosurePolicySpec | None = None) -> _Target | None:
    """``col`` as a candidate, or ``None`` when it cannot be the value of a function here: a
    datetime, more than ``max_values`` distinct values, fewer than two, or a column whose
    stored form differs from its modeled one (numbers kept as strings). The distinct values
    are counted with ``m - 1`` rows taken away (ADR-0031, R3 and R4): values of fewer than
    ``m`` rows neither make a second value nor exceed the limit; they stay among the codes,
    and a function gives them no row (fewer than ``m`` exceptions are none)."""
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
    held = s.drop_nulls().unique_counts().to_numpy()      # no result column beside s
    if not 2 <= distinct_kept(held, policy) <= max_values:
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


def _residues(ok: np.ndarray, whole: np.ndarray, p: int) -> np.ndarray:
    """``whole % p`` where ``ok``, else -1."""
    return np.where(ok, whole % p, -1)


def _majority(keys: np.ndarray, codes: np.ndarray, n_keys: int, n_codes: int
              ) -> tuple[np.ndarray, np.ndarray]:
    """For key ``0..n_keys-1`` (a small table): the most frequent code among its rows and how
    many rows hold it (rows with a negative key or code are ignored)."""
    ok = (keys >= 0) & (codes >= 0)
    table = np.bincount(keys[ok] * n_codes + codes[ok],
                        minlength=n_keys * n_codes).reshape(n_keys, n_codes)
    return table.argmax(axis=1), table.max(axis=1)


def _majority_along(x: np.ndarray, codes: np.ndarray, rank: np.ndarray | None = None
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each distinct value of ``x`` (in increasing order): the value, the most frequent
    code among its rows, and how many rows hold it. Needs no table, so ``x`` may take any
    number of values. ``rank`` (optional) is the dense rank of each ``x`` among the values of
    its column: with it the rows are put in the same order by one integer sort."""
    if rank is not None and codes.size:
        order = np.argsort(rank * (int(codes.max()) + 1) + codes, kind="stable")
    else:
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


#: largest (value, code) table :func:`_majority_sorted` counts in (cells)
_TABLE_CELLS = 1 << 23


def _majority_sorted(x: np.ndarray, codes: np.ndarray, rank: np.ndarray, order: np.ndarray,
                     ok: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`_majority_along` of ``x[ok]`` and ``codes[ok]``, from the rows of the base in
    the order of their value (``order``, a stable sort of ``rank``), counted without sorting
    again: values held by one row give their own code, the others are counted in a table of
    values by codes. Among codes held by equally many rows of a value, the largest wins, as
    in :func:`_majority_along`. Falls back to it when the table would be too large."""
    o = order[ok[order]]
    if o.size == 0:
        return _majority_along(x[ok], codes[ok], rank[ok])
    r, c = rank[o], codes[o]
    new = np.r_[True, r[1:] != r[:-1]]
    start = np.flatnonzero(new)
    size = np.diff(np.r_[start, r.size])
    k = int(c.max()) + 1
    multi = size > 1
    m = int(multi.sum())
    if m * k > _TABLE_CELLS:
        return _majority_along(x[ok], codes[ok], rank[ok])
    best = c[start].copy()
    count = np.ones(start.size, dtype=np.int64)
    if m:
        seg = np.cumsum(new) - 1                       # the value each row belongs to
        slot = np.full(start.size, -1, dtype=np.int64)
        slot[multi] = np.arange(m)
        rows = slot[seg] >= 0
        table = np.bincount(slot[seg[rows]] * k + c[rows], minlength=m * k).reshape(m, k)
        best[multi] = k - 1 - np.argmax(table[:, ::-1], axis=1)
        count[multi] = table.max(axis=1)
    return x[o[start]], best, count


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
        # (and never fewer than m - 1: fewer rows than the minimum refuse nothing, ADR-0031)
        self.allowed = max(tolerance.dirty_limit(self.n), allowed_strays(0, 0.0, policy))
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
        #: per base and key array (a calendar part, a fiscal year, a residue): the keys
        #: present and each row's index among them, which do not depend on the target
        self._keys: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray] | None] = {}
        self._fiscal: dict[tuple[str, int], np.ndarray] = {}
        self._whole: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._rank: dict[str, np.ndarray] = {}
        self._order: dict[str, np.ndarray] = {}
        #: (column, base, family) -> fewest exceptions of a candidate that was refused, and
        #: the reason
        self.near: dict[tuple[str, str, str], tuple[int, str]] = {}

    # -- bases --------------------------------------------------------------------------------
    def distinct(self, name: str) -> int:
        if name not in self._distinct:
            # the distinct values with m - 1 rows taken away (ADR-0031, R3)
            # (unique_counts: a bare series, whatever the column is called)
            counts = self.df.get_column(name).drop_nulls().unique_counts()
            self._distinct[name] = distinct_kept(counts.to_numpy(), self.policy)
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

    def rank(self, name: str) -> np.ndarray:
        """The dense rank of each finite value of a numeric base among its distinct values
        (-1 for none): the order of the values as integers."""
        if name not in self._rank:
            x = self.numbers(name)
            ok = np.isfinite(x)
            r = np.full(x.size, -1, dtype=np.int64)
            r[ok] = np.unique(x[ok], return_inverse=True)[1].ravel()
            self._rank[name] = r
        return self._rank[name]

    def order(self, name: str) -> np.ndarray:
        """The rows of a numeric base in the order of their value (a stable sort of
        :meth:`rank`; rows without a value first)."""
        if name not in self._order:
            self._order[name] = np.argsort(self.rank(name), kind="stable")
        return self._order[name]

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
        return FunctionSpec(target.col.name, base, family, unparse(node), verdict.exceptions,
                            self.n, detail, verdict)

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
                self.near[key] = (exc, verdict.reason("do not follow the function",
                                                         self.policy))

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
    def keyed(self, key: tuple[Any, ...], keys: Callable[[], np.ndarray]
              ) -> tuple[np.ndarray, np.ndarray] | None:
        """``(present, full)`` of a key array, computed once per ``key`` (see :meth:`table`):
        the distinct non-negative keys, and each row's index among them (-1 for none).
        ``None`` when there is no key or more than ``MAX_KEYS`` (counted with ``m - 1`` rows
        taken away, ADR-0031 R4: a key of fewer than ``m`` rows is left out of the table as
        a rare key is, and its rows are none for the function)."""
        if key not in self._keys:
            k = keys()
            valid = k >= 0
            if not valid.any():
                self._keys[key] = None
            else:
                present, index = np.unique(k[valid], return_inverse=True)
                if self._too_many_keys(index, present.size):
                    self._keys[key] = None
                else:
                    full = np.full(k.size, -1, dtype=np.int64)
                    full[valid] = index
                    self._keys[key] = (present, full)
        return self._keys[key]

    def _too_many_keys(self, index: np.ndarray, n_keys: int) -> bool:
        """More than ``MAX_KEYS`` keys with ``m - 1`` rows taken away (ADR-0031, R4)."""
        if n_keys <= MAX_KEYS:
            return False
        held = np.bincount(np.asarray(index).ravel(), minlength=n_keys)
        return distinct_kept(held, self.policy) > MAX_KEYS

    def table(self, keys: np.ndarray | tuple[np.ndarray, np.ndarray] | None, target: _Target
              ) -> tuple[list[tuple[int, Any]], int] | None:
        """The function ``key -> target`` for small integer keys (negative: null), and the
        rows it gets wrong. For each key the value most of its rows hold is kept, when
        ``min_category_support`` rows hold it (a rarer key is left out: the function gives null
        there). ``None`` when the keys are too many or fewer than two values are left."""
        if keys is None:
            return None
        if isinstance(keys, tuple):
            present, full = keys
            valid = full >= 0
        else:
            valid = keys >= 0
            if not valid.any():
                return None
            present, index = np.unique(keys[valid], return_inverse=True)
            if self._too_many_keys(index, present.size):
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
            if (name, start) not in self._fiscal:
                self._fiscal[(name, start)] = np.where(present, year + (month >= start), -1)
            return self._fiscal[(name, start)]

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
        keyed: list[tuple[int, Node, tuple[Any, ...], Callable[[], np.ndarray],
                          dict[str, Any]]] = [
            (rank, Call(part, (col,)), ("part", name, part), partial(parts.__getitem__, part),
             {"part": part})
            for rank, part in enumerate(_PARTS)]
        keyed += [(100 + start, Call("fiscal_year", (col, Literal(start, "int"))),
                   ("fiscal", name, start), partial(fiscal, start),
                   {"part": "fiscal_year", "start_month": start}) for start in range(2, 13)]
        for rank, arg, key, keys, detail in keyed:
            found = self.table(self.keyed(key, keys), target)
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
        if name not in self._whole:
            x = self.numbers(name)
            ok = np.isfinite(x)
            # fewer than m values that are not whole (or too large to be), beside at least m
            # that are, are none for the lookup (ADR-0031, R1): they have no residue
            bad = np.zeros(x.size, dtype=bool)
            bad[ok] = (x[ok] != np.rint(x[ok])) | (np.abs(x[ok]) >= 2**53)
            if bad.any():
                if not few(int(bad.sum()), self.policy) or few(int((ok & ~bad).sum()),
                                                               self.policy):
                    return None
                ok = ok & ~bad
            if not ok.any():
                return None
            whole = np.where(ok, x, 0).astype(np.int64)
            seen, held = np.unique(whole[ok], return_counts=True)
            self._whole[name] = (ok, whole, seen, held)
        ok, whole, seen, held = self._whole[name]
        n_seen = distinct_kept(held, self.policy)
        for p in PERIODS:
            if n_seen < max(MIN_DISTINCT_BASE, MIN_CYCLES * p, MIN_BASE_PER_VALUE * p):
                break
            # each residue at MIN_CYCLES base values, with m - 1 rows taken away (R3)
            residue = seen % p
            if min(distinct_kept(held[residue == j], self.policy) for j in range(p)) \
                    < MIN_CYCLES:
                continue                          # a residue seen at too few base values
            found = self.table(self.keyed(("mod", name, p),
                                          partial(_residues, ok, whole, p)), target)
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
        points, best, count = _majority_sorted(x, target.codes, self.rank(name),
                                               self.order(name), ok)
        # runs of equal values along the base; a run too thin to be stored is left out
        starts = np.flatnonzero(np.r_[True, best[1:] != best[:-1]])
        if starts.size > MAX_SEGMENTS + 2 * self.allowed + 2:
            return None                           # the value changes too often: not a step
        ends = np.r_[starts[1:], points.size]
        rows = np.add.reduceat(count, starts)
        runs = [(int(best[s]), int(s), int(e))
                for s, e, r in zip(starts, ends, rows) if r >= self.support]
        segments: list[tuple[int, int, int]] = []
        for code, lo, hi in runs:
            if segments and segments[-1][0] == code:
                segments[-1] = (code, segments[-1][1], hi)
            else:
                segments.append((code, lo, hi))
        if not 2 <= len(segments) <= MAX_SEGMENTS or not self.evident(name, len(segments)):
            return None
        # the gap between two segments runs from the m-th largest base value of the lower
        # segment's rows to the m-th smallest of the upper one's (ADR-0031, fourth form): the
        # m - 1 most extreme rows of a segment toward its neighbour decide no breakpoint; if
        # they fall on the other side of it they break the function, as fewer than m rows
        # that the rule counts as none
        m = count_minimum(self.policy)

        def inner(a: int, b: int, from_top: bool) -> float:
            idx = range(b - 1, a - 1, -1) if from_top else range(a, b)
            seen = 0
            for i in idx:
                seen += int(count[i])
                if seen >= m:
                    return float(points[i])
            return float(points[a if from_top else b - 1])

        args: list[Node] = [Column(name), _literal(target.values[segments[0][0]])]
        for (_, a0, b0), (code, a1, b1) in zip(segments, segments[1:]):
            below, above = inner(a0, b0, True), inner(a1, b1, False)
            # under a minimum of 1 (``research``) the released cut, bit for bit
            cut = (_round_cut(below, above) if m <= 1
                   else _round_cut_centred(below, max(above, below)))
            args += [_literal(cut), _literal(target.values[code])]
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


def _round_cut_centred(below: float, above: float) -> float:
    """Like :func:`_round_cut`, but among the multiples of the largest power of ten in the gap
    the one nearest its middle (the smaller on a tie): the gap between two segments' m-th most
    extreme values (ADR-0031) is wider than the one between their extremes, and its smallest
    round number would lean to the lower segment."""
    c0 = _round_cut(below, above)
    if not below < above:
        return c0
    top = int(math.ceil(math.log10(max(abs(below), abs(above), 1.0)))) + 1
    for e in range(top, -13, -1):
        p = 10.0 ** e
        lo = math.floor(below / p) + 1
        hi = math.floor(above / p)
        if lo <= hi:
            mid = (below + above) / 2.0
            k = min(range(lo, hi + 1), key=lambda j: (abs(j * p - mid), j))
            return float(round(k * p, max(-e, 0)))
    return c0


def detect_functions(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                     policy: DisclosurePolicySpec | str | None = None, *,
                     exclude: Sequence[str] = (), not_targets: Sequence[str] = ()
                     ) -> tuple[list[FunctionSpec], dict[str, Any]]:
    """The feature columns of ``df`` that are a function of one other feature column (see the
    module docstring), as :class:`FunctionSpec` in an order in which every base comes before
    the columns computed from it, and a JSON-safe record of what was found and of the near
    misses. Columns named in ``exclude`` are neither computed nor used as a base; columns named
    in ``not_targets`` may be a base but are never computed (the conditioning inputs of a
    panel fill, ADR-0030)."""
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
    given = set(not_targets)
    targets = [t for t in (_target(df, c, max(MAX_SEGMENTS, MAX_KEYS), pol) for c in det.usable
                           if c.logical_type != LogicalType.DATETIME and c.name not in given)
               if t is not None]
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
