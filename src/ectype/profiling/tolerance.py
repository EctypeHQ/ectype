"""One rule for a relationship that holds on all but a few rows (ADR-0015).

Real tables are dirty. A date typed a year off puts ``issued`` before ``applied`` in three rows
of ten thousand; a weekday column contradicts its date where someone corrected one and not the
other; five amounts add up to the valuation except where a clerk keyed a digit twice; a
company has a second phone line. Four features of the profiler decide whether such a
relationship *holds* and is then modeled as one: orderings (``profiling.structure``), computed
columns (``profiling.functional``), sums (``profiling.sums``) and entity groups
(``profiling.entity``). They all ask this module, so that "holds despite dirty rows" means one
thing.

The rule (:func:`judge`)
------------------------
Let ``e`` of the ``n`` rows the relationship is about break it.

``exact``
    ``e = 0``.
``stray``
    ``e <= floor(STRAY * n)``: at most 0.5 % of the rows, **wherever they are**. A handful of
    rows is dirt, and nothing can be learned from where five rows sit.
``isolated``
    ``e <= floor(DIRTY * n)``, at most 2 %, **and the exceptions look like dirt**: isolated
    incidents, not a second rule that some part of the table follows. What "isolated" means
    is the feature's to say, because it depends on what the relationship is about:

    * a relationship between the columns of a *row* (an ordering, a function, a sum): the
      exception rows are scattered (:func:`scattered`). They are *not* scattered when at
      least ``SYSTEMATIC_SHARE`` of them lie in places where the relationship is broken as
      a rule: a category of some column, or a stretch of the values of some column, in
      which at least ``DENSE_RATE`` of the rows break it. All late dates in one office, a
      total that excludes one part above a threshold, a placeholder value that is not a
      measurement: those are rules of their own, and enforcing the relationship there would
      rewrite them;
    * a relationship about an *entity* (a key and its attributes): the exceptions are
      confined to a few entities, and at least ``CONSISTENT_KEYS`` of the kept keys are
      consistent on their own (``profiling.entity``). An attribute that leaks a little in
      most keys is a statistical relationship, not a property of the entity.

    This tier needs ``floor(STRAY * n) >= 1`` (200 rows): a table that small does not show
    whether an exception is dirt, and it is held to "no exception" as before.
anything else
    The relationship is not adopted (``systematic`` or ``too_many``); the reason and the rate
    are in the diagnostics of the feature, as a near miss when the rate is at most
    ``NEAR_MISS``.

The rule says how many exceptions are tolerated and where. It does not replace the evidence
each feature asks for that the relationship is not a coincidence: a sum must fail once its
total is shuffled, an ordering must be unlikely between unrelated columns, an attribute must
break under a shuffled key, a function needs enough distinct base values. Those guards are
unchanged and apply at every tier.

Why these numbers
-----------------
``STRAY = 0.005``
    The lower tail-clip level of the standard policy: half a percent of a column is what the
    policy already treats as tail that no stored statistic describes. The largest rate of
    out-of-order rows among the date pairs ADR-0009 was built on was 0.2 %.
``DIRTY = 0.02``
    A judgement, set on cases: the phone number of a company (0.61 % of the rows of a real
    permits table), the NAICS description of a code (0.73 % of a public loans table), a
    five-part valuation sum (0.68 %). It is four times the stray rate and still means that 49
    rows in 50 follow the rule. Beyond it a relationship is for the user to confirm.
``DENSE_RATE = 0.25``, ``MIN_DENSE_ROWS = 5``, ``SYSTEMATIC_SHARE = 0.5``
    Judgements. One row in four is 12 times the dirtiest table the rule accepts: where a
    relationship fails that often it is not the rule. Five rows is the smallest number of
    rows any policy lets a stored statistic stand for. And when most of the exceptions sit
    in such places, the place explains them better than chance does. Scattered dirt at 2 %
    puts about one exception in a thousand into a dense stretch by chance, so the test does
    not refuse dirt (``tests/unit/test_tolerance.py`` measures it).
``CONSISTENT_KEYS = 0.9``
    A judgement from ADR-0013: nine kept keys in ten are functions on their own.

What generation does with the exceptions
----------------------------------------
One principle: **an exception is reproduced only where the model of the relationship has a
place for it that costs the other rows nothing; otherwise it is dropped and counted.**

* An *unconfirmed ordering* is modeled as a difference whose gap keeps its sign
  (``signed``): an out-of-order row is a negative gap, a value the gap's marginal holds
  like any other. About the source's share of out-of-order rows is generated.
* An *equality* (a computed column, a sum, an entity attribute) has no such place: an
  exception is some other value, and to generate it the model would need a second model of
  "which wrong value", which invents errors where the source has none. The generated rows
  all satisfy the relationship.
* A relationship the *user confirms* (a hard constraint, a declared entity group) always
  holds on every generated row.

Either way the share of source rows that break the relationship is written to the notes of
the column it computes (:func:`note`) and to the diagnostics of the feature
(:meth:`Verdict.record`), coarsened by the policy.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.disclosure import coarsen, count_minimum, stored_rate
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.types import LogicalType, Role

__all__ = [
    "CONSISTENT_KEYS",
    "DENSE_RATE",
    "DIRTY",
    "MAX_CONTEXT_COLUMNS",
    "MAX_CONTEXT_LEVELS",
    "MIN_DENSE_ROWS",
    "NEAR_MISS",
    "STRAY",
    "SYSTEMATIC_SHARE",
    "TIERS",
    "Context",
    "Isolation",
    "Verdict",
    "dirty_limit",
    "judge",
    "note",
    "scattered",
    "stray_limit",
    "thresholds",
]

#: largest share of rows that may break a relationship wherever they are (stray rows)
STRAY = 0.005
#: ... and the largest share when the exceptions are isolated (dirt, not a second rule)
DIRTY = 0.02
#: a category or a stretch of values is *dense* when at least this share of its rows break
#: the relationship ...
DENSE_RATE = 0.25
#: ... and at least this many do
MIN_DENSE_ROWS = 5
#: the exceptions of a row-level relationship are systematic when at least this share of
#: them lie in dense categories or stretches of one column
SYSTEMATIC_SHARE = 0.5
#: an entity relationship is dirty, not statistical, when at least this share of the kept
#: keys are consistent on their own
CONSISTENT_KEYS = 0.9
#: a refused relationship is reported as a near miss up to this share of exceptions
NEAR_MISS = 0.05
#: a categorical column is looked at for dense categories when it has at most this many
#: levels in the table, and at most this many columns beside the relationship's own are
#: looked at (in table order)
MAX_CONTEXT_LEVELS = 1000
MAX_CONTEXT_COLUMNS = 64
#: the verdicts of :func:`judge`; the first three adopt the relationship. (A feature may
#: build a :class:`Verdict` with the tier ``"declared"`` for a relationship the user stated:
#: it is used as stated, and only its exceptions are counted.)
TIERS = ("exact", "stray", "isolated", "systematic", "too_many")


#: the policy's count minimum of the fit that is running (``Profiler.fit`` sets it, ADR-0031):
#: fewer exceptions than this are none, so a relationship that only they break is exact and
#: nothing stored counts them. 1 outside a fit and under ``research``.
MINIMUM: ContextVar[int] = ContextVar("ectype_tolerance_minimum", default=1)


@contextmanager
def fit_minimum(m: int) -> Iterator[None]:
    """:data:`MINIMUM` set to ``m`` for a block: a fit, or the component fits of a panel fill
    (which do not go through ``Profiler.fit``)."""
    token = MINIMUM.set(int(m))
    try:
        yield
    finally:
        MINIMUM.reset(token)


def _stray_share_limit(rows: int) -> int:
    return int(math.floor(STRAY * max(int(rows), 0)))


def stray_limit(rows: int) -> int:
    """Most rows that may break a relationship about ``rows`` rows wherever they are; in a
    fit under a count minimum ``m`` above 1 never fewer than ``m - 1`` (ADR-0031, R1: fewer
    than ``m`` rows refuse nothing)."""
    return max(_stray_share_limit(rows), MINIMUM.get() - 1)


def dirty_limit(rows: int) -> int:
    """Most rows that may break it when they are isolated: ``floor(DIRTY * rows)``, and no
    more than the stray share while that is zero (fewer than 200 rows); in a fit under a
    count minimum ``m`` above 1 never fewer than ``m - 1`` (ADR-0031, R1)."""
    stray = _stray_share_limit(rows)
    limit = int(math.floor(DIRTY * max(int(rows), 0))) if stray >= 1 else stray
    return max(limit, MINIMUM.get() - 1)


def thresholds() -> dict[str, float]:
    """The numbers of the rule, for a feature's diagnostics."""
    return {"max_exception_rate": STRAY, "max_dirty_rate": DIRTY,
            "dense_rate": DENSE_RATE, "systematic_share": SYSTEMATIC_SHARE}


@dataclass(frozen=True)
class Isolation:
    """What a feature found about where its exceptions are."""

    isolated: bool
    #: why not, or what was looked at, in words (goes into a refusal's reason)
    detail: str = ""
    #: JSON-safe numbers behind it (already coarsened by the caller where they are rates)
    evidence: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Verdict:
    """Whether a relationship holds despite its exceptions (:func:`judge`)."""

    tier: str
    exceptions: int
    rows: int
    isolation: Isolation | None = None

    @property
    def holds(self) -> bool:
        return self.tier in ("exact", "stray", "isolated")

    @property
    def rate(self) -> float:
        return self.exceptions / max(self.rows, 1)

    @property
    def near_miss(self) -> bool:
        """Refused, and close enough to be worth reporting."""
        return not self.holds and self.exceptions <= NEAR_MISS * self.rows

    def reason(self, breaks: str = "break it",
               policy: DisclosurePolicySpec | None = None) -> str:
        """Why the relationship was refused (empty when it holds). ``breaks`` says what an
        exception row does, e.g. ``"do not follow the function"``. Under a ``policy`` whose
        count minimum ``m`` is above 1 the text quotes the share of the stored count of the
        exceptions, not the counts (ADR-0031, R6: with a few empty cells left out, the rows
        checked would give their number back); otherwise the counts, as released."""
        if self.holds:
            return ""
        m = 1 if policy is None else count_minimum(policy)
        if m <= 1:
            head = f"{self.exceptions} of {self.rows} rows {breaks}"
        else:
            assert policy is not None
            share = float(coarsen(stored_rate(self.rate, self.rows, policy), policy))
            head = f"{share:.2%} of the rows {breaks}"
        if self.tier == "systematic":
            detail = self.isolation.detail if self.isolation is not None else ""
            return (f"{head} (more than {STRAY:.1%}), and they are not isolated"
                    f"{': ' + detail if detail else ''}")
        if self.rows and _stray_share_limit(self.rows) < 1:
            if m > 1:
                return (f"{head} (fewer than {m} are tolerated in fewer than "
                        f"{math.ceil(1 / STRAY)} rows)")
            return f"{head} (none is tolerated in fewer than {math.ceil(1 / STRAY)} rows)"
        return f"{head} (more than {DIRTY:.0%})"

    def record(self, policy: DisclosurePolicySpec) -> dict[str, Any]:
        """The verdict for a feature's diagnostics: the coarsened exception rate, the tier
        and what the isolation test found."""
        out: dict[str, Any] = {
            "exception_rate": coarsen(self.rate, policy) if self.exceptions else 0.0,
            "tolerance": self.tier}
        if self.isolation is not None and self.isolation.evidence:
            out["isolation"] = dict(self.isolation.evidence)
        return out


def judge(exceptions: int, rows: int,
          isolated: Callable[[], Isolation] | None = None) -> Verdict:
    """The rule of this module: do ``exceptions`` of ``rows`` rows leave the relationship
    standing? ``isolated`` is the feature's test of where the exceptions are; it is called
    only when the count is above the stray limit and within the dirty one. Without it the
    stray limit is the only tolerance."""
    exceptions, rows = int(exceptions), int(rows)
    if exceptions <= 0 or exceptions < MINIMUM.get():
        return Verdict("exact", 0, rows)
    if exceptions <= stray_limit(rows):
        return Verdict("stray", exceptions, rows)
    if exceptions > dirty_limit(rows) or isolated is None:
        return Verdict("too_many", exceptions, rows)
    found = isolated()
    return Verdict("isolated" if found.isolated else "systematic", exceptions, rows, found)


def note(verdict: Verdict, policy: DisclosurePolicySpec, *, breaks: str,
         reproduced: bool = False) -> str:
    """The clause a column's note gets about the exceptions of the relationship that
    computes it (empty without exceptions): the coarsened share of source rows, which
    tolerance let it stand, and what generation does with them."""
    if verdict.exceptions <= 0:
        return ""
    kind = {"isolated": " (isolated dirty rows)", "stray": " (stray rows)"}.get(verdict.tier, "")
    fate = ("about that share is reproduced" if reproduced else "they are not reproduced")
    if count_minimum(policy) <= 1:
        # ``research``: the released clause, bit for bit (ADR-0031)
        return f"{float(coarsen(verdict.rate, policy)):.2%} of {verdict.rows} source rows " \
               f"{breaks}{kind}; {fate}"
    rate = float(coarsen(stored_rate(verdict.rate, verdict.rows, policy), policy))
    if rate <= 0:
        return ""                          # fewer exceptions than the minimum: none
    kind = {"isolated": " (isolated dirty rows)", "stray": " (stray rows)"}.get(verdict.tier, "")
    fate = ("about that share is reproduced" if reproduced else "they are not reproduced")
    # (the number of rows checked is not quoted: with a few empty cells left out it would give
    # their number back, ADR-0031)
    return f"{rate:.2%} of the source rows {breaks}{kind}; {fate}"


# ---------------------------------------------------------------------------------------------
# Row-level relationships: are the exceptions scattered?
# ---------------------------------------------------------------------------------------------


def _dense_levels(codes: np.ndarray, exc: np.ndarray) -> int:
    """Exceptions that lie in dense levels of ``codes`` (non-negative integers per row)."""
    n_levels = int(codes.max()) + 1 if codes.size else 0
    if not n_levels:
        return 0
    rows = np.bincount(codes, minlength=n_levels)
    hits = np.bincount(codes[exc], minlength=n_levels)
    dense = (hits >= MIN_DENSE_ROWS) & (hits >= DENSE_RATE * rows)
    return int(hits[dense].sum())


def _dense_stretches(x: np.ndarray, exc: np.ndarray) -> int:
    """Exceptions that lie in dense stretches of the values ``x`` (finite, one per row): runs
    of ``MIN_DENSE_ROWS`` exceptions that are consecutive in the order of ``x`` and, with
    every row that has a value between their smallest and largest (ties included), still make
    up ``DENSE_RATE`` of those rows."""
    ev = np.sort(x[exc])
    m = MIN_DENSE_ROWS
    if ev.size < m:
        return 0
    xs = np.sort(x)
    first, last = ev[:ev.size - m + 1], ev[m - 1:]
    span = np.searchsorted(xs, last, side="right") - np.searchsorted(xs, first, side="left")
    inside = np.searchsorted(ev, last, side="right") - np.searchsorted(ev, first, side="left")
    starts = np.flatnonzero(inside >= DENSE_RATE * span)
    if not starts.size:
        return 0
    # the exceptions covered by a dense run: positions start .. start + m - 1 (and the ties
    # of its ends, which the run's span already counts)
    lo = np.searchsorted(ev, first[starts], side="left")
    hi = np.searchsorted(ev, last[starts], side="right")
    cover = np.zeros(ev.size + 1, dtype=np.int64)
    np.add.at(cover, lo, 1)
    np.add.at(cover, hi, -1)
    return int((np.cumsum(cover[:-1]) > 0).sum())


def scattered(exceptions: np.ndarray, *, scope: np.ndarray | None = None,
              ranges: Mapping[str, np.ndarray] | None = None,
              levels: Mapping[str, np.ndarray] | None = None,
              flags: tuple[Sequence[str], np.ndarray] | None = None,
              policy: DisclosurePolicySpec | None = None) -> Isolation:
    """Whether the exception rows of a row-level relationship are scattered (see the module
    docstring).

    ``exceptions`` marks the rows that break it, among the rows of ``scope`` (default: all).
    ``ranges`` are columns whose order means something (numbers, dates as numbers; NaN for
    an empty cell); ``levels`` are columns of categories as integer codes (negative for an
    empty cell). The empty cells of either kind are one more category. ``flags`` is a list of
    descriptions and a boolean matrix with one column for each: conditions a row meets or
    not (the rows in which some column is filled), each looked at as a category of its own.
    The position of a row in the table is always looked at as a range. Returns the column in
    which the largest share of the exceptions lies in dense categories or stretches, and
    that share.
    """
    exc = np.asarray(exceptions, dtype=bool)
    inside = np.ones(exc.size, dtype=bool) if scope is None else np.asarray(scope, dtype=bool)
    exc = exc & inside
    total = int(exc.sum())
    worst, where = 0, ""
    if total >= MIN_DENSE_ROWS:
        rows = np.flatnonzero(inside)
        e = exc[rows]
        found = _dense_stretches(rows.astype(np.float64), e)
        if found > worst:
            worst, where = found, "the order of the rows"
        for name, values in (ranges or {}).items():
            x = np.asarray(values, dtype=np.float64)[rows]
            ok = np.isfinite(x)
            found = _dense_stretches(x[ok], e[ok]) if ok.any() else 0
            if not ok.all():
                found += _dense_levels(np.zeros(int((~ok).sum()), dtype=np.int64), e[~ok])
            if found > worst:
                worst, where = found, f"the values of {name!r}"
        for name, codes in (levels or {}).items():
            c = np.asarray(codes, dtype=np.int64)[rows]
            found = _dense_levels(np.where(c < 0, 0, c + 1), e)
            if found > worst:
                worst, where = found, f"the categories of {name!r}"
        if flags is not None and len(flags[0]):
            met = np.asarray(flags[1], dtype=bool)[rows]
            size = met.sum(axis=0)
            hits = met[e].sum(axis=0)
            dense = np.where((hits >= MIN_DENSE_ROWS) & (hits >= DENSE_RATE * size), hits, 0)
            k = int(np.argmax(dense))
            if int(dense[k]) > worst:
                worst, where = int(dense[k]), str(flags[0][k])
    share = worst / max(total, 1)
    isolated = share < SYSTEMATIC_SHARE
    shown = float(coarsen(share, policy)) if policy is not None else round(share, 3)
    evidence: dict[str, Any] = {"dense_share": shown if worst else 0.0}
    if worst:
        evidence["column"] = where
    detail = "" if isolated else (
        f"{share:.0%} of them lie where at least {DENSE_RATE:.0%} of the rows break it, in "
        f"{where}")
    return Isolation(isolated, detail, evidence)


class Context:
    """The columns of a table in which the exceptions of a row-level relationship are looked
    for a pattern: numbers and dates as ranges, categories and flags as levels. Reads the
    frame the profiler fits (after pseudonymisation) when a test asks for a column."""

    def __init__(self, df: pl.DataFrame, columns: Sequence[ColumnSchema],
                 policy: DisclosurePolicySpec | None = None) -> None:
        self.df = df
        self.policy = policy
        self.schemas = {c.name: c for c in columns
                        if c.name in df.columns and c.role == Role.FEATURE
                        and not c.name.startswith("__")}
        #: whether a categorical column has few enough levels (nothing else is cached: the
        #: test runs for the few relationships between the two limits, and a wide table's
        #: columns as arrays would cost more memory than the test is worth)
        self._few: dict[str, bool] = {}

    def range(self, name: str) -> np.ndarray | None:
        """The values of a numeric or datetime feature column as floats (NaN: empty)."""
        from ectype.io.values import column_to_values

        col = self.schemas.get(name)
        if col is None or col.logical_type not in (
                LogicalType.CONTINUOUS, LogicalType.DISCRETE, LogicalType.DATETIME):
            return None
        try:
            return np.asarray(column_to_values(self.df.get_column(name), col),
                              dtype=np.float64)
        except Exception:  # noqa: BLE001 - a column that does not convert is no context
            return None

    def level(self, name: str) -> np.ndarray | None:
        """The values of a categorical or boolean feature column as codes (-1: empty), when
        it has at most ``MAX_CONTEXT_LEVELS`` of them."""
        col = self.schemas.get(name)
        if col is None or col.logical_type not in (LogicalType.CATEGORICAL,
                                                   LogicalType.BOOLEAN):
            return None
        if name not in self._few:
            self._few[name] = self.df.get_column(name).n_unique() <= MAX_CONTEXT_LEVELS + 1
        if not self._few[name]:
            return None
        s = self.df.get_column(name).cast(pl.String, strict=False)
        codes = s.cast(pl.Categorical).to_physical().cast(pl.Int64).fill_null(-1)
        return codes.to_numpy().astype(np.int64)

    def scattered(self, exceptions: np.ndarray, own: Sequence[str] = (), *,
                  scope: np.ndarray | None = None,
                  ranges: Mapping[str, np.ndarray] | None = None,
                  levels: Mapping[str, np.ndarray] | None = None,
                  flags: tuple[Sequence[str], np.ndarray] | None = None) -> Isolation:
        """:func:`scattered` over the relationship's ``own`` columns, the arrays the feature
        passes itself (``ranges``, ``levels``, ``flags``: its own view of its columns) and
        up to ``MAX_CONTEXT_COLUMNS`` other feature columns of the table."""
        rng: dict[str, np.ndarray] = dict(ranges or {})
        lev: dict[str, np.ndarray] = dict(levels or {})
        others = [n for n in self.schemas if n not in own][:MAX_CONTEXT_COLUMNS]
        for name in (*own, *others):
            if name in rng or name in lev:
                continue
            r = self.range(name)
            if r is not None:
                rng[name] = r
                continue
            lv = self.level(name)
            if lv is not None:
                lev[name] = lv
        return scattered(exceptions, scope=scope, ranges=rng, levels=lev, flags=flags,
                         policy=self.policy)
