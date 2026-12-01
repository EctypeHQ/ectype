"""The weekly pattern of date columns (format 0.4, ADR-0012).

Real events happen on working days. A marginal fitted to dates is smooth over the week (its
quantile grid is far coarser than a day), and a date computed as ``base + gap`` is smooth too
unless the gap happens to be a multiple of seven: two generated dates in seven fall on a
weekend, on days the source never uses. A date's weekday is not a property of its marginal's
shape but of the lattice it lives on, so it is restored where the lattice is: on the generated
values, after decoding.

Slots
-----
The *slot* of a value is its day number modulo :data:`PERIOD` (7). The day number is the value
itself for a date (days since 1970-01-01) and for a whole-number column, and the whole UTC day
for a timestamp (:func:`day_scale`). Day 0 was a Thursday, so slots 2 and 3 are Saturday and
Sunday. Nothing here knows about weekdays: the slots that are rare are whatever the data says.

Detection (:func:`weekly_evidence`)
-----------------------------------
A column gets a calendar when its slot shares are clearly not what a locally smooth
distribution would give. Per slot, the rows observed are compared with the rows *expected* if
every row were spread evenly over the seven days centred on it (a centred seven-day average,
which follows any trend of the column, so a column that merely grows or decays over its range
shows nothing). All of the following must hold:

* at least :data:`MIN_ROWS` rows over at least :data:`MIN_WEEKS` distinct weeks;
* some slot's share differs from its expected share by at least :data:`MIN_DEVIATION`
  (2 points: below that a uniform week is as good);
* the difference is significant in the even weeks alone and in the odd weeks alone
  (chi-square with 6 degrees of freedom, ``p <`` :data:`MAX_PVALUE` in each half);
* the two halves show the *same* pattern: the cosine of their deviation vectors is at least
  :data:`MIN_AGREEMENT`. A heap on a single value (a zero, a migration date) is in one half
  only and fails this, whatever its size.

The test looks at values, not at the dtype: a whole-number column of day numbers qualifies
like a ``Date`` column. So does any other whole-number column with a consistent 7-periodic
profile (durations heaped at whole weeks); there the model usually has the pattern already and
the kernel below is close to the identity.

The model (:func:`fit_calendars`, :func:`snap`)
-----------------------------------------------
Everything upstream is unchanged: marginals, differences (in days), orderings and the joint
model are fitted and generated as before. A calendar is one more step after them. For a column
with a calendar, a generated row in slot ``j`` is moved to slot ``k`` with probability
``kernel[j][k]``, by the shortest whole-day shift (at most 3 days).

The kernel is fitted on *model* rows, not on source rows. A seeded sample is drawn from the
fitted model and its slot shares ``q`` are compared with the source profile ``p``: slots the
model overproduces give up their surplus to the nearest slots it underproduces
(:func:`transport`, nearest first), and every other row stays where it is. Where the model
already has the pattern nothing moves.

Related dates stay related. The *anchors* of a column are the columns it is computed from or
bounded by (the base of its ``difference``, the bounds of its ordering). Columns are processed
anchors first, and a row keeps its relation to each anchor exactly:

* a value that was computed as ``base +/- gap`` first takes its base's move along
  (``CalendarSpec.base``), so the gap is the one the model drew;
* a row that equals an anchor before the move takes the anchor's new value (a same-day tie
  stays a tie, and takes no part in the kernel);
* a row before (after) an anchor stays strictly before (after) it. When the drawn day is on
  the wrong side, the nearest allowed day in a slot the column actually uses is taken instead
  (a date one day after a Friday becomes the Monday).

Ties and the order between a column and its anchors are therefore exactly what the model
generated: out-of-order rates and same-day shares do not change. The share of tied rows is
taken into account when the kernel is fitted (their slot is their anchor's), and the fit is
repeated a few times against the shares it actually achieves on the sample. A column that is
tied to a column with a calendar but has no weekly profile of its own gets a spec without a
kernel: it only follows its anchors. A column of an ``identity`` transform never moves.

Randomness: one uniform number per row and calendar, from the decode stream of the chunk
(``rng.stream(seed, "chunk", i, "decode")``), which nothing else consumes. Generation stays a
deterministic function of fingerprint, seed and chunk, and parallel generation equals
sequential generation.

Disclosure
----------
A spec stores ``profile``, the seven slot shares of the source column, and ``kernel``. A share
that stands for fewer than ``min_category_support`` rows is stored as 0 (the rule of the
granularity target, ADR-0007), the others are coarsened to the policy's significant digits:
each stored share is a count of at least ``min_category_support`` rows out of all rows of the
column, like a category frequency. The kernel is computed from that profile and from rows
drawn from the model, never from source rows. Nothing else about the rows is kept; the rates in
the diagnostics are coarsened. Under a minimum ``m`` above 1 the ``m - 1`` most extreme values
on each side enter by rank only and abstain (ADR-0031): the tests, the profile and the
recorded statistics read the other values (``marginals.lattice_voters``), and "all rows" above
means those.

Generalisation
--------------
The mechanism is "a periodic lattice with a learned profile, restored by a transport kernel":
hour of the day for timestamps (period 24 on hours) or the last days of a month would be other
``period`` / ``unit`` pairs of the same spec. Only the week is built; a reader rejects any
other period.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from ectype.fingerprint.disclosure import coarsen, count_minimum, resolve_policy, stored_count
from ectype.fingerprint.schema import (
    CalendarSpec,
    ColumnSchema,
    DisclosurePolicySpec,
    OrderingSpec,
    TransformSpec,
)
from ectype.io.values import column_to_values, values_to_column
from ectype.models.marginals import lattice_voters
from ectype.types import LogicalType, Role

__all__ = [
    "ACTIVE_SHARE",
    "FIT_ROUNDS",
    "FIT_TOLERANCE",
    "MAX_PVALUE",
    "METHODS",
    "MIN_AGREEMENT",
    "MIN_DEVIATION",
    "MIN_ROWS",
    "MIN_WEEKS",
    "PERIOD",
    "SIM_ROWS",
    "US_PER_DAY",
    "apply_calendars",
    "check_calendars",
    "day_scale",
    "detect_calendars",
    "fit_calendars",
    "plan_calendars",
    "slots",
    "snap",
    "transport",
    "weekly_evidence",
]

#: the only period this engine models: the week, in days
PERIOD = 7
#: microseconds per day (timestamps are read as whole UTC days)
US_PER_DAY = 86_400_000_000.0
#: how a calendar moves rows (``CalendarSpec.method``)
METHODS = ("transport",)
#: fewest rows and distinct weeks a weekly profile is read from
MIN_ROWS = 200
MIN_WEEKS = 26
#: smallest difference between a slot's share and its locally smooth expectation that is worth
#: modeling (2 points)
MIN_DEVIATION = 0.02
#: the profile must be significant at this level in the even weeks and in the odd weeks
MAX_PVALUE = 1e-3
#: ... and the same in both: smallest cosine between the two deviation vectors
MIN_AGREEMENT = 0.8
#: smallest expected count per slot and half for the chi-square test
MIN_EXPECTED = 5.0
#: a slot is one the column "uses" (a row that cannot go where the kernel sends it may land
#: there) when its share is at least this: half of a uniform week's
ACTIVE_SHARE = 0.5 / PERIOD
#: model rows the kernels are fitted on
SIM_ROWS = 20_000
#: the kernel is refitted against the shares it achieves at most this many times, until no
#: slot is further off than the tolerance
FIT_ROUNDS = 5
FIT_TOLERANCE = 0.002
#: decimals of a stored kernel entry
KERNEL_DECIMALS = 6
#: day offsets tried, nearest first, for a row that cannot go where the kernel sends it
_NEAREST = tuple(o for d in range(0, 11) for o in ((0,) if d == 0 else (-d, d)))


# ---------------------------------------------------------------------------------------------
# Values and slots
# ---------------------------------------------------------------------------------------------


def _domain(col: ColumnSchema) -> str | None:
    """The value domain of a numeric or datetime column, as ``structure`` names it: ``"d"``
    for dates, ``"us"`` for timestamps, ``"num"`` for numbers; ``None`` for any other."""
    if col.logical_type == LogicalType.DATETIME:
        return "d" if (col.is_date or col.datetime_unit == "d") else "us"
    if col.logical_type in (LogicalType.CONTINUOUS, LogicalType.DISCRETE):
        return "num"
    return None


def day_scale(col: ColumnSchema) -> float | None:
    """Value units per day: 1 for dates and whole-number columns, :data:`US_PER_DAY` for
    timestamps (epoch microseconds, so days are UTC days). ``None`` when the column's values
    are not days: any other type, and numbers that are not whole."""
    domain = _domain(col)
    if domain is None or (domain == "num" and not col.integer_valued):
        return None
    return US_PER_DAY if domain == "us" else 1.0


def _values(df: pl.DataFrame, name: str, schemas: Mapping[str, ColumnSchema]) -> np.ndarray:
    return np.asarray(column_to_values(df.get_column(name), schemas[name]), dtype=np.float64)


def slots(values: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Day number modulo :data:`PERIOD` of finite ``values`` (``int64``)."""
    day = np.floor(np.asarray(values, dtype=np.float64) / scale).astype(np.int64)
    return np.asarray(np.mod(day, PERIOD), dtype=np.int64)


def _shares(values: np.ndarray, scale: float) -> np.ndarray:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return np.zeros(PERIOD)
    return np.bincount(slots(v, scale), minlength=PERIOD) / v.size


# ---------------------------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------------------------


def _distinct_without(group_rows: np.ndarray, few: int) -> int:
    """Distinct groups (``group_rows`` rows each) left when ``few`` rows are taken away, the
    smallest groups first (ADR-0031: a count threshold must hold with ``m - 1`` rows taken
    away; a group of one row costs one removal)."""
    c = np.sort(np.asarray(group_rows, dtype=np.int64))
    return int(c.size - np.searchsorted(np.cumsum(c), int(few), side="right"))


def weekly_evidence(values: np.ndarray, scale: float = 1.0,
                    rows: int | None = None, few: int = 0) -> dict[str, Any]:
    """Whether the day numbers of ``values`` have a weekly profile (see the module docstring).

    Returns ``detected``, the statistics (``rows``, ``weeks``, ``deviation``: the largest
    difference between a slot's share and its locally smooth expectation, ``pvalues`` of the
    two halves, ``agreement``) and, when not detected, the ``reason``. NaN is ignored.
    ``rows``, when given, is the column's number of values (``values`` are then its voters,
    ADR-0031): the row minimum is read on it, everything else on ``values``. ``few`` rows
    (``m - 1``) taken away must leave the row minimum and :data:`MIN_WEEKS` distinct weeks
    (the smallest weeks taken away first); ``weeks`` is the count they leave."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    n_rows = int(v.size) if rows is None else int(rows)
    out: dict[str, Any] = {"detected": False, "rows": n_rows, "weeks": 0}
    if v.size == 0:
        out["reason"] = "no values"
        return out
    day = np.floor(v / scale).astype(np.int64)
    uniq, cnt = np.unique(day, return_counts=True)
    week = np.floor_divide(uniq, PERIOD)
    week_ids, week_of = np.unique(week, return_inverse=True)
    out["weeks"] = _distinct_without(np.bincount(week_of.ravel(), weights=cnt,
                                                 minlength=week_ids.size), few)
    if n_rows - int(few) < MIN_ROWS or out["weeks"] < MIN_WEEKS:
        out["reason"] = (f"needs {MIN_ROWS} rows over {MIN_WEEKS} distinct weeks (has "
                         f"{n_rows} rows over {out['weeks']})")
        return out
    # rows observed per slot, and expected when each row is spread evenly over the seven days
    # centred on it; both over the days at least half a week inside the column's range, so
    # that every day counted has its whole window
    lo, hi = int(uniq[0]) + PERIOD // 2, int(uniq[-1]) - PERIOD // 2
    slot = np.mod(uniq, PERIOD)
    observed = np.zeros((2, PERIOD))
    expected = np.zeros((2, PERIOD))
    inside = (uniq >= lo) & (uniq <= hi)
    np.add.at(observed, (np.mod(week[inside], 2), slot[inside]), cnt[inside])
    for k in range(PERIOD):
        at = uniq + np.mod(k - slot + PERIOD // 2, PERIOD) - PERIOD // 2
        ok = (at >= lo) & (at <= hi)
        np.add.at(expected, (np.mod(np.floor_divide(at[ok], PERIOD), 2),
                             np.full(int(ok.sum()), k)), cnt[ok] / PERIOD)
    if observed.sum() <= 0 or expected.sum() <= 0:
        out["reason"] = "too narrow a range"
        return out
    total = observed.sum(axis=0) / observed.sum() - expected.sum(axis=0) / expected.sum()
    out["deviation"] = float(np.max(np.abs(total)))
    pvalues: list[float] = []
    halves: list[np.ndarray] = []
    for h in range(2):
        o, e = observed[h], expected[h]
        if o.sum() <= 0 or e.sum() <= 0:
            pvalues.append(1.0)
            halves.append(np.zeros(PERIOD))
            continue
        e = e * (o.sum() / e.sum())
        if float(e.min()) < MIN_EXPECTED:
            pvalues.append(1.0)
        else:
            pvalues.append(float(stats.chi2.sf(float(np.sum((o - e) ** 2 / e)), PERIOD - 1)))
        halves.append(o / o.sum() - e / e.sum())
    norm = float(np.linalg.norm(halves[0]) * np.linalg.norm(halves[1]))
    agreement = float(halves[0] @ halves[1]) / norm if norm > 0 else 0.0
    out.update(pvalues=pvalues, agreement=agreement)
    if out["deviation"] < MIN_DEVIATION:
        out["reason"] = (f"no slot is {MIN_DEVIATION:.0%} off a smooth week (largest "
                         f"difference {out['deviation']:.3g})")
    elif max(pvalues) >= MAX_PVALUE:
        out["reason"] = (f"not significant in both halves of the weeks (p-values "
                         f"{pvalues[0]:.3g} and {pvalues[1]:.3g}, needed below {MAX_PVALUE})")
    elif agreement < MIN_AGREEMENT:
        out["reason"] = (f"even and odd weeks disagree (cosine {agreement:.3g} < "
                         f"{MIN_AGREEMENT}): heaps on single values, not a weekly pattern")
    else:
        out["detected"] = True
    return out


def _profile(values: np.ndarray, scale: float, policy: DisclosurePolicySpec) -> np.ndarray:
    """The slot shares of a source column as they may be stored: a slot held by fewer than
    ``min_category_support`` rows gets 0, the others are coarsened, and the result sums to 1."""
    v = values[np.isfinite(values)]
    counts = np.bincount(slots(v, scale), minlength=PERIOD).astype(np.float64)
    counts[counts < policy.min_category_support] = 0.0
    if counts.sum() <= 0:
        return np.full(PERIOD, 1.0 / PERIOD)
    shares = np.array([coarsen(float(c) / float(v.size), policy) for c in counts])
    return np.asarray(shares / shares.sum(), dtype=np.float64)


def detect_calendars(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                     policy: DisclosurePolicySpec | str | None
                     ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The modeled columns of ``df`` with a weekly profile: ``{column: profile}`` (the shares
    of :func:`_profile`) and a JSON-safe record of what was found and what came close.

    Only feature columns whose values are days are looked at (:func:`day_scale`); internal
    ``__*`` columns never are."""
    pol = resolve_policy(policy)
    found: dict[str, np.ndarray] = {}
    diag: dict[str, Any] = {
        "thresholds": {"min_rows": MIN_ROWS, "min_weeks": MIN_WEEKS,
                       "min_deviation": MIN_DEVIATION, "max_pvalue": MAX_PVALUE,
                       "min_agreement": MIN_AGREEMENT},
        "applied": [], "not_selected": []}
    for col in columns:
        scale = day_scale(col)
        if (scale is None or col.role != Role.FEATURE or col.name.startswith("__")
                or col.name not in df.columns):
            continue
        values = _values(df, col.name, {col.name: col})
        finite = values[np.isfinite(values)]
        # the m - 1 most extreme values on each side enter by rank only and abstain from
        # every calendar property: the tests, the profile and what is recorded (ADR-0031)
        voters = lattice_voters(finite, pol)
        ev = weekly_evidence(voters, scale, rows=int(finite.size),
                             few=count_minimum(pol) - 1)
        # what is recorded counts rows and weeks as stored counts (ADR-0031): none below the
        # minimum, a multiple of it otherwise; the thresholds were read on the exact numbers
        rec: dict[str, Any] = {"column": col.name,
                               "rows": stored_count(ev["rows"], df.height, pol),
                               "weeks": stored_count(ev["weeks"], df.height, pol)}
        if "deviation" in ev:
            rec["deviation"] = coarsen(float(ev["deviation"]), pol)
        if "agreement" in ev:
            rec["agreement"] = coarsen(float(ev["agreement"]), pol)
            rec["pvalues"] = [coarsen(float(p), pol) for p in ev["pvalues"]]
        if ev["detected"]:
            found[col.name] = _profile(voters, scale, pol)
            diag["applied"].append(rec)
        elif ev.get("deviation", 0.0) >= MIN_DEVIATION:
            diag["not_selected"].append({**rec, "reason": ev["reason"]})
    return found, diag


# ---------------------------------------------------------------------------------------------
# Planning: which columns move, in which order, tied to what
# ---------------------------------------------------------------------------------------------


def plan_calendars(detected: Sequence[str], transforms: Sequence[TransformSpec],
                   orderings: Sequence[OrderingSpec], columns: Sequence[str]
                   ) -> list[tuple[str, list[str], str | None]]:
    """``(column, anchors, base)`` for every column a calendar touches, in the order they run.

    The anchors of a column are the columns its value was made from or bounded by: the base of
    its ``difference`` transform, the bounds of its ordering. ``base`` is the first kind, when
    that column moves too: the value was computed as ``base +/- gap`` before the base moved,
    so it first takes the base's move along (the gap is kept). A column tied to a column that
    moves must follow it, so the plan is closed under "has an anchor in the plan", whether or
    not the column has a profile of its own. Columns of an ``identity`` transform never move
    (the formula would no longer hold). ``columns`` gives the order of the untied columns."""
    fixed = {name for t in transforms if t.kind == "identity" for name in (t.target, *t.inputs)}
    parents: dict[str, list[str]] = {}
    computed_from: dict[str, str] = {}
    for t in transforms:
        # (the target of a near-copy, ADR-0021, follows its base like a difference)
        if t.kind in ("difference", "copy"):
            parents.setdefault(t.target, []).extend(t.inputs)
            computed_from[t.target] = t.inputs[0]
    for o in orderings:
        parents.setdefault(o.target, []).extend([*o.lower, *o.upper])
    wanted = {c for c in detected if c not in fixed}
    plan: list[tuple[str, list[str], str | None]] = [
        (c, [], None) for c in columns if c in wanted and c not in parents]
    moving = {c for c, _, _ in plan}
    pending = [c for c in columns if c in parents and c not in fixed]
    progress = True
    while progress:                       # parents before children, whatever the given order
        progress = False
        for c in list(pending):
            if any(p in pending for p in parents[c]):
                continue
            pending.remove(c)
            progress = True
            if c in wanted or any(p in moving for p in parents[c]):
                base = computed_from.get(c)
                plan.append((c, list(dict.fromkeys(parents[c])),
                             base if base in moving else None))
                moving.add(c)
    return plan


# ---------------------------------------------------------------------------------------------
# The kernel
# ---------------------------------------------------------------------------------------------


def transport(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """A :data:`PERIOD` x :data:`PERIOD` table of probabilities that turns slot shares
    ``source`` into ``target`` while moving as few rows as little as possible: every slot
    keeps what the target allows, and its surplus goes to the slots that lack rows, nearest
    first (one day earlier, one day later, two days earlier, ...). Row ``j`` is the
    distribution of the new slot of a row in slot ``j``; a slot the source never produces
    keeps its rows when the target uses it and sends them to the nearest used slot
    otherwise."""
    q = np.clip(np.asarray(source, dtype=np.float64), 0.0, None)
    r = np.clip(np.asarray(target, dtype=np.float64), 0.0, None)
    q = q / q.sum() if q.sum() > 0 else np.full(PERIOD, 1.0 / PERIOD)
    r = r / r.sum() if r.sum() > 0 else q.copy()
    flow = np.zeros((PERIOD, PERIOD))
    surplus, need = q.copy(), r.copy()
    for dist in range(PERIOD // 2 + 1):
        for j in range(PERIOD):
            for sign in ((0,) if dist == 0 else (-1, 1)):
                k = (j + sign * dist) % PERIOD
                f = min(surplus[j], need[k])
                if f > 0:
                    flow[j, k] += f
                    surplus[j] -= f
                    need[k] -= f
    kernel = np.zeros((PERIOD, PERIOD))
    for j in range(PERIOD):
        if flow[j].sum() > 1e-12:
            kernel[j] = flow[j] / flow[j].sum()
        elif r[j] > 0:
            kernel[j, j] = 1.0
        else:
            used = [k for k in sorted(range(PERIOD), key=lambda k: (
                min((k - j) % PERIOD, (j - k) % PERIOD), (k - j) % PERIOD)) if r[k] > 0]
            kernel[j, used[0] if used else j] = 1.0
    return kernel


def _clean_kernel(kernel: np.ndarray) -> np.ndarray:
    """``kernel`` as it is stored: rounded, every row summing to 1."""
    k = np.round(np.clip(kernel, 0.0, None), KERNEL_DECIMALS)
    for j in range(PERIOD):
        if k[j].sum() <= 0:
            k[j, j] = 1.0
    return np.asarray(np.round(k / k.sum(axis=1, keepdims=True), KERNEL_DECIMALS + 2),
                      dtype=np.float64)


def _active(profile: np.ndarray | None) -> np.ndarray:
    """Slots a row may land in when it cannot go where the kernel sends it."""
    if profile is None or len(profile) != PERIOD:
        return np.ones(PERIOD, dtype=bool)
    active = np.asarray(profile, dtype=np.float64) >= ACTIVE_SHARE
    return active if active.any() else np.ones(PERIOD, dtype=bool)


# ---------------------------------------------------------------------------------------------
# Moving rows
# ---------------------------------------------------------------------------------------------


def _tied(values: np.ndarray, anchors: Sequence[tuple[np.ndarray, np.ndarray]],
          carry: np.ndarray | None = None
          ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(out, free, lower, upper)``: the values, shifted by ``carry`` (the move of the column
    they were computed from; NaN counts as 0), with every row that equals an anchor set to the
    anchor's new value (the first such anchor); the rows that are left to move; and the
    exclusive bounds their relation to the anchors puts on them (``-inf`` / ``inf`` without
    one). Relations are read from the values and the anchors as they were before any move."""
    v = np.asarray(values, dtype=np.float64)
    out = v.copy()
    if carry is not None:
        out = out + np.where(np.isfinite(carry), carry, 0.0)
    ok = np.isfinite(v)
    free = ok.copy()
    lower = np.full(v.size, -np.inf)
    upper = np.full(v.size, np.inf)
    for before, after in anchors:
        both = ok & np.isfinite(before) & np.isfinite(after)
        tie = both & free & (v == before)
        out[tie] = after[tie]
        free &= ~tie
        lower = np.where(both & (v > before), np.maximum(lower, after), lower)
        upper = np.where(both & (v < before), np.minimum(upper, after), upper)
    return out, free, lower, upper


def snap(values: np.ndarray, anchors: Sequence[tuple[np.ndarray, np.ndarray]],
         kernel: np.ndarray | None, profile: np.ndarray | None, scale: float,
         u: np.ndarray, carry: np.ndarray | None = None) -> np.ndarray:
    """Move ``values`` (NaN for null) onto the column's weekly pattern.

    ``anchors`` are ``(before, after)`` pairs: the values of each column this one is tied to,
    before and after that column's own move. ``u`` holds one uniform number per row. ``carry``
    is the move of the column the values were computed from (``after - before`` of the base of
    their ``difference`` transform): every row takes it along first, so the gap to the base is
    what it was.

    * A row equal to an anchor (the first one it equals) takes the anchor's new value.
    * Any other row in slot ``j`` draws its new slot from ``kernel[j]`` and moves there by the
      shortest whole-day shift, if that keeps it strictly on the side of every anchor it was
      on. Otherwise it takes the nearest day (up to 10 days away) that does and whose slot the
      column uses (``profile`` at least :data:`ACTIVE_SHARE`), and failing that the smallest
      whole-day shift onto the right side of the anchor it is on the wrong side of.
    * Without a kernel a row only moves with its base, or when an anchor has moved past it.

    Rows are independent of each other, so the result does not depend on how the rows are
    chunked."""
    out, free, lower, upper = _tied(values, anchors, carry)
    idx = np.flatnonzero(free)
    if idx.size == 0:
        return out
    x, lo, hi = out[idx], lower[idx], upper[idx]
    j = slots(x, scale)
    if kernel is None:
        new = x.copy()
    else:
        cum = np.cumsum(np.asarray(kernel, dtype=np.float64), axis=1)
        cum[:, -1] = np.inf
        k = np.sum(np.asarray(u, dtype=np.float64)[idx, None] >= cum[j], axis=1)
        new = x + (np.mod(k - j + PERIOD // 2, PERIOD) - PERIOD // 2) * scale
    todo = ~((new > lo) & (new < hi))
    if todo.any():
        xt, lt, ht, jt = x[todo], lo[todo], hi[todo], j[todo]
        res = np.full(xt.size, np.nan)
        pending = np.ones(xt.size, dtype=bool)
        active = _active(None if kernel is None else profile)
        for o in _NEAREST:
            cand = xt + o * scale
            good = pending & (cand > lt) & (cand < ht) & active[np.mod(jt + o, PERIOD)]
            res[good] = cand[good]
            pending &= ~good
            if not pending.any():
                break
        if pending.any():
            xs, ls, hs = xt[pending], lt[pending], ht[pending]
            with np.errstate(invalid="ignore"):
                up = np.where(np.isfinite(ls), np.floor((ls - xs) / scale) + 1.0, 0.0)
                down = np.where(np.isfinite(hs), np.ceil((hs - xs) / scale) - 1.0, 0.0)
            shift = np.where(xs <= ls, up, np.where(xs >= hs, down, 0.0))
            res[pending] = xs + shift * scale
        new = new.copy()
        new[todo] = res
    out[idx] = new
    return out


def _spec_arrays(spec: CalendarSpec) -> tuple[np.ndarray | None, np.ndarray | None]:
    kernel = np.asarray(spec.kernel, dtype=np.float64) if spec.kernel else None
    profile = np.asarray(spec.profile, dtype=np.float64) if spec.profile else None
    return kernel, profile


def apply_calendars(df: pl.DataFrame, calendars: Sequence[CalendarSpec],
                    schemas: Mapping[str, ColumnSchema],
                    rng: np.random.Generator | None = None) -> pl.DataFrame:
    """Run ``calendars`` in order on decoded columns (after transforms and orderings): each
    column is moved by :func:`snap`, against its anchors' values before and after their own
    move. One uniform number per row is drawn from ``rng`` for every spec, whether or not the
    column is present, so the stream does not depend on the frame. A spec whose column is
    missing from ``df`` is skipped, and so is an anchor that is missing."""
    if not calendars:
        return df
    if rng is None:
        from ectype.rng import stream
        rng = stream(0, "calendar")
    before: dict[str, np.ndarray] = {}
    after: dict[str, np.ndarray] = {}

    def original(name: str) -> np.ndarray:
        if name not in before:
            before[name] = _values(df, name, schemas)
        return before[name]

    present = [s for s in calendars if s.column in df.columns]
    for name in sorted({n for s in present for n in (s.column, *s.anchors)
                        if n in df.columns}):
        original(name)                       # every value as decoded, before anything moves
    for spec in calendars:
        u = rng.random(df.height)
        if spec.column not in df.columns:
            continue
        scale = day_scale(schemas[spec.column]) or 1.0
        kernel, profile = _spec_arrays(spec)
        v = original(spec.column)
        anchors = [(original(a), after.get(a, original(a))) for a in spec.anchors
                   if a in df.columns]
        carry = after[spec.base] - original(spec.base) if spec.base in after else None
        new = snap(v, anchors, kernel, profile, scale, u, carry)
        after[spec.column] = new
        changed = ~((new == v) | (np.isnan(new) & np.isnan(v)))
        if changed.any():
            col = values_to_column(new, schemas[spec.column]).alias(spec.column)
            df = df.with_columns(col.cast(df.schema[spec.column], strict=False))
    return df


# ---------------------------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------------------------


def fit_calendars(sim: pl.DataFrame, plan: Sequence[tuple[str, list[str], str | None]],
                  profiles: Mapping[str, np.ndarray], schemas: Mapping[str, ColumnSchema],
                  policy: DisclosurePolicySpec | str | None, rng: np.random.Generator
                  ) -> tuple[list[CalendarSpec], dict[str, dict[str, Any]]]:
    """The calendar specs for ``plan`` (:func:`plan_calendars`), fitted on ``sim``: rows
    decoded from the fitted model with transforms and orderings applied and no calendar.

    For each column in turn (anchors first, so the sample already carries the moves of the
    columns before it): the rows tied to an anchor are set aside, the slot shares the other
    rows must end with are what the profile leaves after the tied rows, and the kernel is the
    :func:`transport` from the shares those rows have to the shares they need. The kernel is
    then applied, and refitted against the shares the whole column actually ends with (rows
    that could not go where the kernel sent them are not where it expected), at most
    :data:`FIT_ROUNDS` times. Returns the specs and, per column, the slot shares of the model
    before and after and the share of rows moved (all measured on model rows)."""
    pol = resolve_policy(policy)
    before = {name: _values(sim, name, schemas)
              for name in {n for c, a, _ in plan for n in (c, *a)} if name in sim.columns}
    after: dict[str, np.ndarray] = {}
    specs: list[CalendarSpec] = []
    diag: dict[str, dict[str, Any]] = {}
    for column, anchor_names, base in plan:
        if column not in before:
            continue
        col = schemas[column]
        scale = day_scale(col) or 1.0
        v = before[column]
        names = [a for a in anchor_names if a in before]
        anchors = [(before[a], after.get(a, before[a])) for a in names]
        base = base if base in after and base in names else None
        carry = after[base] - before[base] if base is not None else None
        u = rng.random(v.size)
        ok = np.isfinite(v)
        profile = profiles.get(column)
        kernel: np.ndarray | None = None
        if profile is not None and ok.any():
            tied, free, _, _ = _tied(v, anchors, carry)
            n_ok, n_free = int(ok.sum()), int(free.sum())
            if n_free:
                have = np.bincount(slots(tied[free], scale), minlength=PERIOD) / n_free
                held = np.bincount(slots(tied[ok & ~free], scale),
                                   minlength=PERIOD).astype(np.float64)
                want: np.ndarray = np.clip(np.asarray(profile, dtype=np.float64) * n_ok - held,
                                           0.0, None)
                want = want / want.sum() if want.sum() > 0 else have
                best: tuple[float, np.ndarray] | None = None
                for _ in range(FIT_ROUNDS):
                    trial = _clean_kernel(transport(have, want))
                    got = _shares(snap(v, anchors, trial, profile, scale, u, carry), scale)
                    err = profile - got
                    worst = float(np.max(np.abs(err)))
                    if best is None or worst < best[0]:
                        best = (worst, trial)
                    if worst <= FIT_TOLERANCE:
                        break
                    want = np.clip(want + err * n_ok / n_free, 0.0, None)
                    if want.sum() <= 0:
                        break
                    want = want / want.sum()
                kernel = best[1] if best is not None else None
        new = snap(v, anchors, kernel, profile, scale, u, carry)
        after[column] = new
        specs.append(CalendarSpec(
            column=column, period=PERIOD, unit=_domain(col) or "num", method=METHODS[0],
            profile=[] if kernel is None or profile is None else [float(x) for x in profile],
            kernel=[] if kernel is None else [[float(x) for x in row] for row in kernel],
            anchors=names, base=base))
        moved = float(np.mean(new[ok] != v[ok])) if ok.any() else 0.0
        rec: dict[str, Any] = {
            "anchors": names, "base": base, "moved": coarsen(moved, pol),
            "generated": [coarsen(float(x), pol) for x in _shares(v, scale)],
            "achieved": [coarsen(float(x), pol) for x in _shares(new, scale)]}
        if kernel is None:
            rec["note"] = ("no weekly profile of its own: follows its anchors"
                           if profile is None else "every row is tied to an anchor")
        diag[column] = rec
    return specs, diag


# ---------------------------------------------------------------------------------------------
# Validation of recorded calendars
# ---------------------------------------------------------------------------------------------


def _is_table(rows: Any, n_rows: int) -> bool:
    if not isinstance(rows, list) or len(rows) != n_rows:
        return False
    for row in rows:
        if not isinstance(row, list) or len(row) != PERIOD:
            return False
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                   and math.isfinite(x) and x >= 0 for x in row):
            return False
        if abs(sum(row) - 1.0) > 1e-3:
            return False
    return True


def check_calendars(calendars: Sequence[CalendarSpec], schemas: Mapping[str, ColumnSchema],
                    generated: Sequence[str]) -> list[str]:
    """Problems with recorded calendars (``model.calendars``) that make a fingerprint unusable
    by this engine: an unknown method or period, a column that is unknown, listed twice, not
    one of the ``generated`` (decoded) columns or not a column of days, a unit that does not
    match the column, a profile or kernel of the wrong shape, an anchor that is unknown, not
    generated, of another unit, or that has a calendar of its own later in the list. Empty
    when everything is understood."""
    problems: list[str] = []
    made = set(generated)
    seen: list[str] = []
    for i, spec in enumerate(calendars):
        what = f"calendar for {spec.column!r}"
        if spec.method not in METHODS:
            problems.append(f"{what}: unknown method {spec.method!r} (this engine supports "
                            f"{list(METHODS)})")
        if spec.period != PERIOD:
            problems.append(f"{what}: period {spec.period!r} is not understood by this engine "
                            f"version (it supports {PERIOD})")
            continue
        if spec.column in seen:
            problems.append(f"{what}: the column has more than one calendar")
        seen.append(spec.column)
        if spec.column not in schemas or spec.column not in made:
            problems.append(f"{what}: not a column the model generates by decoding")
            continue
        unit = _domain(schemas[spec.column])
        if unit is None or unit != spec.unit:
            problems.append(f"{what}: unit {spec.unit!r} does not match the column's value "
                            f"domain ({unit})")
        if spec.kernel and day_scale(schemas[spec.column]) is None:
            problems.append(f"{what}: the column's values are not whole days")
        if spec.profile and not _is_table([spec.profile], 1):
            problems.append(f"{what}: profile must be {PERIOD} shares that sum to 1")
        if spec.kernel and not _is_table(spec.kernel, PERIOD):
            problems.append(f"{what}: kernel must be a {PERIOD} x {PERIOD} table of "
                            f"probabilities whose rows sum to 1")
        if bool(spec.kernel) != bool(spec.profile):
            problems.append(f"{what}: a kernel needs its profile, and a profile its kernel")
        later = {s.column for s in calendars[i + 1:]}
        if len(set(spec.anchors)) != len(spec.anchors) or spec.column in spec.anchors:
            problems.append(f"{what}: anchors must be distinct columns other than the column "
                            f"itself, got {spec.anchors}")
        if spec.base is not None and spec.base not in spec.anchors:
            problems.append(f"{what}: base {spec.base!r} must be one of the anchors")
        for a in spec.anchors:
            if a not in schemas or a not in made:
                problems.append(f"{what}: anchor {a!r} is not a column the model generates "
                                f"by decoding")
            elif _domain(schemas[a]) != unit:
                problems.append(f"{what}: anchor {a!r} has another value domain")
            elif a in later:
                problems.append(f"{what}: anchor {a!r} has a calendar of its own that runs "
                                f"later (anchors must come first)")
    return problems
