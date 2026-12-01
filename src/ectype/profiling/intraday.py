"""The time of day of timestamp columns (ADR-0018).

A timestamp is modeled as one number, its epoch. The marginal's quantile grid is far coarser
than a day, so the time of day of a generated value is whatever the interpolation between two
grid points gives: smooth over the day, at microsecond resolution. Real timestamps have a
working day, round minutes (:00, :15, :30), seconds that are always zero in some sources, a
spike at midnight where a date was stored as a timestamp, and a day shape that changes with
the weekday. A time written as a number (``1435`` for 14:35) has the same problem, and on top
of it generated values with "minutes" from 60 to 99. As with the weekly pattern of
ADR-0012, the cause is not the shape of the marginal but the lattice the values live on, so it
is restored where the lattice is: on the generated values, after decoding (and after the
calendars, so the day a calendar chose is kept).

Clock
-----
A value is read as a *day* and a *time of day*: for a timestamp (``unit`` ``"us"``) in UTC
days, the days the weekly calendar reads, in microseconds (only naive and UTC timestamps get
a spec; a column in another zone is declined, see :data:`ZONE_REASON`); for a number that writes a time as ``HHMM`` (``unit`` ``"hhmm"``) in minutes,
with no day. The day never changes here; only the time of day does.

What is detected (:func:`detect_intraday`)
------------------------------------------
* **Step**: the coarsest of 1 microsecond, 1 millisecond, 1 second, 1, 5, 15, 30 and 60
  minutes and a whole day that divides the time of day of *every* source row. It binds
  (every generated time of day is a multiple of it), which is why it must hold on every row.
  A step of a whole day is a date stored as a timestamp: every generated value is at
  midnight.
* **Heaping**: the share of rows rounded to a coarser level than the step (whole seconds,
  minutes, 5, 15, 30, 60 minutes, midnight), as mixture weights fitted by EM to which levels
  divide each row's time of day: a value rounded to 15 minutes is on the hour one time in
  four, so on-the-hour rows are not all attributed to the hour level. A level is kept when
  the data attribute at least ``min_category_support`` rows (and 5) to it and its likelihood
  ratio statistic is at least 10.83 (chi-square, p = 0.001), as for the rounding levels of
  ADR-0007.
* **Shape of the day**: the share of rows in each of ``bins`` equal parts of the day, kept
  when the hour-of-day histogram differs from a uniform day (chi-square, p < 0.001, and a
  total variation distance of at least 0.02). It is kept per weekday slot (``slots = 7``)
  when the hour-of-day histograms of the weekdays differ (chi-square test of independence,
  p < 0.001, and one weekday at least 0.05 from the pooled histogram).

The model (:func:`fit_intraday`, :func:`place`)
------------------------------------------------
For each column, fitted on rows drawn from the fitted model (as the calendar kernel is): the
quantile grid of the model's time of day per slot (``model``). At generation a row at level
``u`` of that grid (randomised within a tie) takes the profile's quantile at ``u``: a monotone
map from the model's day to the source's, which moves rows as little as a map that keeps their
order within the day can (one-dimensional optimal transport). Then a heaping level is drawn
and the time is rounded to it (a whole day means midnight; rounding never leaves the day), and
the result is floored to the step.

Related timestamps stay related, as in ADR-0012: the anchors of a column are the base of its
``difference`` and the bounds of its ordering. Columns are processed anchors first. A value
computed as ``base + gap`` first takes its base's move along. A row equal to an anchor takes
the anchor's new value (a same-second tie stays a tie). A row before (after) an anchor stays
strictly before (after) it: when the new time would cross it, the row keeps its time as moved
by its base, floored to the step (and one step further when flooring alone would make it a
tie). A column whose base moves keeps its own time-of-day map only when the model, with the
base's move taken along, is still at least 0.03 (total variation, hours of the day) from the
source; otherwise it only follows its base, so the gaps the model drew are kept.

Randomness: two uniform numbers per row and spec from the chunk's decode stream, after the
calendars' draws. A fingerprint without these specs draws nothing.

Disclosure
----------
``step`` is one of a fixed list. A heaping weight is the share of at least
``min_category_support`` rows, coarsened. ``profile`` holds shares of fixed parts of the day
(not edges taken from the data); a part held by fewer than ``min_category_support`` rows is
stored as 0, and a weekday slot with fewer than :data:`MIN_SLOT_ROWS` rows stores the pooled
shares. The number of parts is at most the policy's quantile resolution (strict: 30-minute
parts) and leaves on average :data:`ROWS_PER_BIN` times ``min_category_support`` rows per
part. ``model`` is computed from rows drawn from the fitted model, never from source rows.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from ectype.fingerprint.disclosure import (
    coarsen,
    count_without,
    distinct_kept,
    few,
    holds_on_all_but_few,
    resolve_policy,
    stored_count,
)
from ectype.fingerprint.schema import (
    ColumnSchema,
    DisclosurePolicySpec,
    IntradaySpec,
    OrderingSpec,
    TransformSpec,
)
from ectype.io.values import column_to_values, values_to_column
from ectype.types import LogicalType, Role

__all__ = [
    "METHODS",
    "UNITS",
    "check_intraday",
    "detect_intraday",
    "fit_intraday",
    "apply_intraday",
    "place",
    "plan_intraday",
    "heap_weights",
]

METHODS = ("transport",)
UNITS = ("us", "hhmm")

US_PER_SECOND = 1_000_000
US_PER_DAY = 86_400 * US_PER_SECOND
MINUTES_PER_DAY = 1_440

#: steps a timestamp's time of day may have, finest first (microseconds)
US_STEPS = (1, 1_000, US_PER_SECOND, 60 * US_PER_SECOND, 300 * US_PER_SECOND,
            900 * US_PER_SECOND, 1_800 * US_PER_SECOND, 3_600 * US_PER_SECOND, US_PER_DAY)
#: the same for a number written as HHMM (minutes)
HHMM_STEPS = (1, 5, 15, 30, 60, MINUTES_PER_DAY)
#: heaping levels coarser than the step that are looked for (each divides the next)
US_LEVELS = US_STEPS[2:]
HHMM_LEVELS = HHMM_STEPS[1:]

#: rows needed for a step coarser than the codec's (and as many distinct values / 2)
MIN_STEP_ROWS = 20
#: rows needed for heaping and the shape of the day
MIN_ROWS = 500
#: rows a weekday slot needs for a profile of its own
MIN_SLOT_ROWS = 200
#: average rows per part of the day, in units of ``max(min_category_support, 5)``
ROWS_PER_BIN = 4
#: parts of the day a profile may have, finest first
BIN_CHOICES = (288, 96, 48, 24)
#: significance and effect for the shape of the day and its dependence on the weekday
MAX_PVALUE = 1e-3
MIN_SHAPE_TV = 0.02
MIN_WEEKDAY_TV = 0.05
#: likelihood-ratio statistic a heaping level needs (chi-square, 1 d.f., p = 0.001)
MIN_LEVEL_LR = 10.83
#: distance (hours of the day) beyond which a column whose base moves keeps a map of its own
FOLLOW_TV = 0.03
#: levels of a model grid, and the rows a slot of the model sample needs for a grid of its own
MODEL_LEVELS = 201
MIN_MODEL_SLOT_ROWS = 100
#: decimals of the stored model grid (seconds or minutes) and of the stored shares
MODEL_DECIMALS = 3
PERIOD = 7


# ---------------------------------------------------------------------------------------------
# Clock
# ---------------------------------------------------------------------------------------------


def unit_of(col: ColumnSchema) -> str | None:
    """``"us"`` for a timestamp column (not a date), ``"hhmm"`` for a whole-number column,
    ``None`` otherwise. (Whether a whole-number column really writes times is for detection.)"""
    if col.logical_type == LogicalType.DATETIME:
        return None if (col.is_date or col.datetime_unit == "d") else "us"
    if col.logical_type in (LogicalType.CONTINUOUS, LogicalType.DISCRETE) and col.integer_valued:
        return "hhmm"
    return None


#: time zones whose wall clock is UTC: a column in one of them has the days the weekly
#: calendar reads (ADR-0012 reads timestamps as whole UTC days)
UTC_ZONES = frozenset({"UTC", "Etc/UTC", "Etc/UCT", "UCT", "Etc/GMT", "GMT", "Etc/Zulu",
                       "Zulu", "Universal", "Etc/Universal", "+00:00", "Z"})
ZONE_REASON = ("a time zone other than UTC: the weekly calendar reads this column's days in "
               "UTC and the time of day would be read on the local clock, so the two would "
               "disagree about which day a value is on (and daylight-saving time moves the "
               "local day against UTC); the time of day is generated as before")


def utc_clock(col: ColumnSchema) -> bool:
    """Whether a timestamp column's days are UTC days: a naive column or one in UTC."""
    return not col.timezone or col.timezone in UTC_ZONES


def zone_note(col: ColumnSchema) -> str:
    """The column note for a timestamp whose time of day is not restored (its zone)."""
    return (f"time of day (ADR-0018): not restored, the column is in time zone "
            f"{col.timezone!r} and its weekly pattern is read in UTC days; generated times "
            f"of day are as before")


def day_length(unit: str) -> int:
    return US_PER_DAY if unit == "us" else MINUTES_PER_DAY


def _values(df: pl.DataFrame, name: str, schemas: Mapping[str, ColumnSchema]) -> np.ndarray:
    return np.asarray(column_to_values(df.get_column(name), schemas[name]), dtype=np.float64)


def to_clock(values: np.ndarray, col: ColumnSchema, unit: str) -> np.ndarray:
    """Values on the column's clock (NaN stays NaN): wall-clock microseconds for a timestamp,
    minutes since midnight for ``HHMM``. For ``HHMM`` values that are not valid times (the
    model draws "minutes" up to 99) the map is the monotone one that spreads each hundred
    over sixty minutes; on valid times it is ``60 * HH + MM`` exactly."""
    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v)
    out = np.full(v.shape, np.nan)
    if unit == "hhmm":
        x = np.clip(v[ok], 0.0, 2399.0)
        h = np.floor(x / 100.0)
        r = x - 100.0 * h
        out[ok] = 60.0 * h + np.where(r < 60.0, r, 59.0 + (r - 59.0) / 41.0)
        return out
    tz = col.timezone
    if not tz or not ok.any():
        out[ok] = np.rint(v[ok])
        return out
    s = pl.Series(np.rint(v[ok]).astype(np.int64)).cast(pl.Datetime("us", "UTC"))
    wall = s.dt.convert_time_zone(tz).dt.replace_time_zone(None).cast(pl.Int64)
    out[ok] = wall.to_numpy().astype(np.float64)
    return out


def from_clock(clock: np.ndarray, col: ColumnSchema, unit: str) -> np.ndarray:
    """The inverse of :func:`to_clock` on the values this module produces (whole steps of the
    clock). A wall-clock time that does not exist (the hour skipped when daylight-saving time
    starts) is moved forward by an hour; an ambiguous one (the hour repeated when it ends)
    takes the earlier instant."""
    c = np.asarray(clock, dtype=np.float64)
    ok = np.isfinite(c)
    out = np.full(c.shape, np.nan)
    if unit == "hhmm":
        m = np.clip(np.floor(c[ok] + 1e-9), 0, MINUTES_PER_DAY - 1)
        out[ok] = 100.0 * np.floor(m / 60.0) + np.mod(m, 60.0)
        return out
    tz = col.timezone
    if not tz or not ok.any():
        out[ok] = c[ok]
        return out
    wall = np.rint(c[ok]).astype(np.int64)

    def back(w: np.ndarray) -> pl.Series:
        s = pl.Series(w).cast(pl.Datetime("us"))
        local = s.dt.replace_time_zone(tz, ambiguous="earliest", non_existent="null")
        return local.dt.convert_time_zone("UTC").dt.replace_time_zone(None).cast(pl.Int64)

    utc = back(wall)
    if utc.null_count():
        later = back(wall + 3_600 * US_PER_SECOND)
        utc = utc.fill_null(later)
    res = utc.cast(pl.Float64).to_numpy()
    res = np.where(np.isnan(res), c[ok], res)       # left as it was if still not resolvable
    out[ok] = res
    return out


def split_day(clock: np.ndarray, unit: str) -> tuple[np.ndarray, np.ndarray]:
    """(day number, time of day) of finite clock values."""
    d = day_length(unit)
    day = np.floor(clock / d)
    return day, clock - day * d


# ---------------------------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------------------------


def _step(tod: np.ndarray, steps: Sequence[int],
          policy: DisclosurePolicySpec | None = None) -> int:
    """The coarsest of ``steps`` that the times of day are multiples of; with a policy, fewer
    rows than its count minimum off a step do not decide it (ADR-0031)."""
    t = np.rint(tod).astype(np.int64)
    best = steps[0]
    for s in steps:
        if holds_on_all_but_few(np.mod(t, s) != 0, policy):
            best = s
        else:
            break
    return int(best)


def _top_level(tod: np.ndarray, levels: Sequence[int]) -> np.ndarray:
    """Index of the coarsest of ``levels`` (index 0 is the step) dividing each time of day."""
    t = np.rint(tod).astype(np.int64)
    k = np.zeros(t.size, dtype=np.int64)
    for i, lev in enumerate(levels):
        if i:
            k = np.where(np.mod(t, lev) == 0, i, k)
    return k


def _level_likelihood(levels: Sequence[int]) -> np.ndarray:
    """``P[k, i]``: chance that a value rounded at level ``i`` has ``k`` as its coarsest
    dividing level (a value at level ``i`` is uniform on the multiples of ``levels[i]``)."""
    lv = np.asarray(levels, dtype=np.float64)
    n = lv.size
    p = np.zeros((n, n))
    for i in range(n):
        for k in range(i, n):
            p[k, i] = lv[i] / lv[k] - (lv[i] / lv[k + 1] if k + 1 < n else 0.0)
    return p


def _em(counts: np.ndarray, like: np.ndarray, active: np.ndarray, rounds: int = 500
        ) -> tuple[np.ndarray, float]:
    w = np.where(active, 1.0, 0.0)
    w = w / w.sum()
    n = counts.sum()
    for _ in range(rounds):
        mix = like @ w
        with np.errstate(divide="ignore", invalid="ignore"):
            resp = np.where(mix[:, None] > 0, like * w[None, :] / mix[:, None], 0.0)
        new = (counts[:, None] * resp).sum(axis=0) / n
        new = np.where(active, new, 0.0)
        if np.max(np.abs(new - w)) < 1e-10:
            w = new
            break
        w = new
    mix = like @ w
    with np.errstate(divide="ignore"):
        ll = float(np.sum(np.where(counts > 0, counts * np.log(np.maximum(mix, 1e-300)), 0.0)))
    return w, ll


def heap_weights(tod: np.ndarray, levels: Sequence[int], min_rows: int) -> np.ndarray:
    """Mixture weights of ``levels`` (index 0 is the step, always kept) for the times of day
    ``tod``: EM on which levels divide each value, then levels are removed, weakest first,
    while one is attributed fewer than ``min_rows`` rows or has a likelihood-ratio statistic
    below :data:`MIN_LEVEL_LR`."""
    n_lv = len(levels)
    if n_lv < 2 or tod.size == 0:
        return np.r_[1.0, np.zeros(max(0, n_lv - 1))]
    counts = np.bincount(_top_level(tod, levels), minlength=n_lv).astype(np.float64)
    like = _level_likelihood(levels)
    active = np.ones(n_lv, dtype=bool)
    active[1:] = counts[1:] > 0
    # a level no row is on cannot carry weight; nor can a level below one without rows
    while True:
        w, ll = _em(counts, like, active)
        cand = [i for i in range(1, n_lv) if active[i]]
        if not cand:
            return w
        worst: tuple[float, int] | None = None
        for i in cand:
            rows = w[i] * tod.size
            trial = active.copy()
            trial[i] = False
            _, ll_i = _em(counts, like, trial)
            lr = 2.0 * (ll - ll_i)
            score = min(rows / max(min_rows, 1), lr / MIN_LEVEL_LR)
            if rows < min_rows or lr < MIN_LEVEL_LR:
                if worst is None or score < worst[0]:
                    worst = (score, i)
        if worst is None:
            return w
        active[worst[1]] = False


@dataclass
class SourceDay:
    """What detection found in one source column."""

    column: str
    unit: str
    step: int
    levels: list[tuple[int, float]] = field(default_factory=list)
    slots: int = 1
    bins: int = 0
    profile: np.ndarray | None = None          # slots x bins shares
    rows: int = 0
    record: dict[str, Any] = field(default_factory=dict)

    @property
    def date_only(self) -> bool:
        return self.unit == "us" and self.step == US_PER_DAY

    def hourly(self) -> np.ndarray | None:
        """Pooled share of rows per hour of the day (from the profile)."""
        if self.profile is None:
            return None
        pooled = self.profile.mean(axis=0) if self.slots > 1 else self.profile[0]
        return np.asarray(pooled.reshape(24, -1).sum(axis=1), dtype=np.float64)


def _tv(a: np.ndarray, b: np.ndarray) -> float:
    return float(0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum())


def _hours(tod: np.ndarray, unit: str) -> np.ndarray:
    return np.clip(np.floor(tod / (day_length(unit) / 24.0)), 0, 23).astype(np.int64)


def _hhmm_valid(v: np.ndarray) -> np.ndarray:
    """The values that write a valid time as HHMM: whole, 0 to 2359, minutes below 60."""
    with np.errstate(invalid="ignore"):
        return (v == np.rint(v)) & (v >= 0) & (v <= 2359) & (np.mod(v, 100) < 60)


def _is_hhmm(v: np.ndarray, policy: DisclosurePolicySpec | None = None) -> bool:
    """Whether every value writes a valid time as HHMM, with enough variety that a number which
    is not a time would not do so by chance (30 distinct values, 6 distinct hours: a smooth
    integer column puts four values in ten on "minutes" 60 to 99). With a policy (ADR-0031):
    fewer than its count minimum of values that are no valid time, beside at least that minimum
    that are, do not refuse it (R1; they are none for the clock time, ``detect_column``), and the
    row, value and hour minimums hold with ``m - 1`` rows taken away (R3)."""
    if count_without(v.size, policy) < MIN_STEP_ROWS:
        return False
    valid = _hhmm_valid(v)
    if not valid.all() and (not few(int((~valid).sum()), policy)
                            or few(int(valid.sum()), policy)):
        return False
    g = v[valid]
    values = np.unique(g, return_counts=True)[1]
    hours = np.unique(np.floor(g / 100), return_counts=True)[1]
    return distinct_kept(values, policy) >= 30 and distinct_kept(hours, policy) >= 6


def _profile(tod: np.ndarray, day: np.ndarray, unit: str, slots: int, bins: int,
             pol: DisclosurePolicySpec) -> np.ndarray:
    width = day_length(unit) / bins
    b = np.clip(np.floor(tod / width), 0, bins - 1).astype(np.int64)
    m = max(1, pol.min_category_support)

    def shares(sel: np.ndarray) -> np.ndarray:
        counts = np.bincount(b[sel], minlength=bins).astype(np.float64)
        n = float(sel.sum())
        counts[counts < m] = 0.0
        if counts.sum() <= 0:
            return np.full(bins, 1.0 / bins)
        s = np.array([coarsen(float(c) / n, pol) for c in counts])
        return np.asarray(s / s.sum(), dtype=np.float64)

    pooled = shares(np.ones(tod.size, dtype=bool))
    if slots == 1:
        return pooled[None, :]
    slot = np.mod(day, PERIOD).astype(np.int64)
    rows = []
    for j in range(PERIOD):
        sel = slot == j
        rows.append(shares(sel) if count_without(int(sel.sum()), pol) >= MIN_SLOT_ROWS
                    else pooled)
    return np.vstack(rows)


def _bins(rows: float, pol: DisclosurePolicySpec) -> int:
    need = ROWS_PER_BIN * max(pol.min_category_support, 5)
    rows = float(count_without(int(math.floor(rows)), pol)) + (rows - math.floor(rows))
    for b in BIN_CHOICES:
        if b <= pol.quantile_resolution and rows / b >= need:
            return b
    return 0


def detect_column(values: np.ndarray, col: ColumnSchema, unit: str,
                  pol: DisclosurePolicySpec) -> SourceDay | None:
    """What :func:`detect_intraday` finds in one column's values (``None`` for nothing)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if unit == "hhmm":
        if not _is_hhmm(v, pol):
            return None
        # the fewer than m values that write no valid time are none for it (ADR-0031, R1)
        v = v[_hhmm_valid(v)]
    if (count_without(v.size, pol) < MIN_STEP_ROWS
            or distinct_kept(np.unique(v, return_counts=True)[1], pol) < MIN_STEP_ROWS // 2):
        return None
    clock = to_clock(v, col, unit)
    day, tod = split_day(clock, unit)
    steps = US_STEPS if unit == "us" else HHMM_STEPS
    step = _step(tod, steps, pol)
    src = SourceDay(column=col.name, unit=unit, step=step, rows=int(v.size))
    rec: dict[str, Any] = {"column": col.name, "unit": unit,
                           "rows": stored_count(int(v.size), int(np.asarray(values).size), pol),
                           "step": step}
    src.record = rec
    if step == day_length(unit):
        rec["date_only"] = True
        return src if unit == "us" else None
    if count_without(v.size, pol) < MIN_ROWS:
        return src if (unit == "us" and step > 1) else None
    # heaping
    cands = [lv for lv in (US_LEVELS if unit == "us" else HHMM_LEVELS)
             if lv > step and lv % step == 0]
    levels = [step, *cands]
    m = max(pol.min_category_support, 5)
    w = heap_weights(tod, levels, m)
    src.levels = [(int(levels[i]), coarsen(float(w[i]), pol)) for i in range(1, len(levels))
                  if w[i] > 0]
    if src.levels:
        rec["levels"] = [[lv, wt] for lv, wt in src.levels]
    midnight = any(lv == day_length(unit) for lv, _ in src.levels)
    keep = ~(midnight & (np.rint(tod) == 0))
    t_p, d_p = tod[keep], day[keep]
    # shape of the day
    if count_without(t_p.size, pol) >= MIN_ROWS:
        hours = np.bincount(_hours(t_p, unit), minlength=24).astype(np.float64)
        tv = _tv(hours / hours.sum(), np.full(24, 1.0 / 24))
        p = float(stats.chisquare(hours).pvalue)
        rec["hour_tv"] = coarsen(tv, pol)
        if p < MAX_PVALUE and tv >= MIN_SHAPE_TV:
            slots = 1
            if unit == "us":
                slot = np.mod(d_p, PERIOD).astype(np.int64)
                big = [j for j in range(PERIOD)
                       if count_without(int(np.sum(slot == j)), pol) >= MIN_SLOT_ROWS]
                if len(big) >= 2:
                    table = np.vstack([np.bincount(_hours(t_p[slot == j], unit),
                                                   minlength=24) for j in big])
                    table = table[:, table.sum(axis=0) > 0]
                    pooled = table.sum(axis=0) / table.sum()
                    worst = max(_tv(r / r.sum(), pooled) for r in table)
                    pw = float(stats.chi2_contingency(table).pvalue)
                    rec["weekday_tv"] = coarsen(worst, pol)
                    if pw < MAX_PVALUE and worst >= MIN_WEEKDAY_TV:
                        slots = PERIOD
                    counts = [int(np.sum(slot == j)) for j in big]
                    rows_per_profile = float(np.median(counts)) if slots > 1 else t_p.size
                else:
                    rows_per_profile = float(t_p.size)
            else:
                rows_per_profile = float(t_p.size)
            bins = _bins(rows_per_profile, pol)
            if bins == 0 and slots > 1:
                slots, bins = 1, _bins(float(t_p.size), pol)
            if bins:
                src.slots, src.bins = slots, bins
                src.profile = _profile(t_p, d_p, unit, slots, bins, pol)
                rec["slots"], rec["bins"] = slots, bins
    if unit == "hhmm" and src.profile is None and not src.levels:
        return None
    if src.profile is None and not src.levels and step == 1:
        return None
    return src


def detect_intraday(df: pl.DataFrame, columns: Sequence[ColumnSchema],
                    policy: DisclosurePolicySpec | str | None
                    ) -> tuple[dict[str, SourceDay], dict[str, Any]]:
    """The feature columns of ``df`` whose time of day has structure: ``{column: found}``
    and a JSON-safe record. Timestamps are looked at in any case; whole-number columns only
    when every value is a valid ``HHMM`` time."""
    pol = resolve_policy(policy)
    found: dict[str, SourceDay] = {}
    diag: dict[str, Any] = {
        "thresholds": {"min_rows": MIN_ROWS, "max_pvalue": MAX_PVALUE,
                       "min_shape_tv": MIN_SHAPE_TV, "min_weekday_tv": MIN_WEEKDAY_TV,
                       "min_level_lr": MIN_LEVEL_LR, "follow_tv": FOLLOW_TV},
        "applied": [], "not_selected": []}
    for col in columns:
        unit = unit_of(col)
        if (unit is None or col.role != Role.FEATURE or col.name.startswith("__")
                or col.name not in df.columns):
            continue
        if unit == "us" and not utc_clock(col):
            diag["not_selected"].append({"column": col.name, "unit": unit,
                                         "time_zone": col.timezone, "reason": ZONE_REASON})
            continue
        src = detect_column(_values(df, col.name, {col.name: col}), col, unit, pol)
        if src is not None:
            found[col.name] = src
            diag["applied"].append(src.record)
    return found, diag


# ---------------------------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------------------------


def plan_intraday(detected: Mapping[str, SourceDay], transforms: Sequence[TransformSpec],
                  orderings: Sequence[OrderingSpec], columns: Sequence[str],
                  schemas: Mapping[str, ColumnSchema]
                  ) -> tuple[list[tuple[str, list[str], str | None]], dict[str, str]]:
    """``(column, anchors, base)`` for every column a spec touches, in the order they run, as
    for the calendars (``profiling.calendar.plan_calendars``), restricted to timestamps; and
    the columns left out, with the reason. An ``HHMM`` column takes part only when nothing
    else computes, bounds or uses it."""
    from ectype.profiling.calendar import plan_calendars

    left: dict[str, str] = {}
    used = {c for t in transforms for c in (t.target, *t.inputs)}
    used |= {c for o in orderings for c in (o.target, *o.lower, *o.upper)}
    fixed = {c for t in transforms if t.kind == "identity" for c in (t.target, *t.inputs)}
    stamps: list[str] = []
    for c, src in detected.items():
        if src.unit == "hhmm" and c in used:
            left[c] = "a time written as a number that a transform or an ordering uses"
        elif c in fixed:
            left[c] = "part of an identity transform: the value is a formula of other columns"
        elif src.unit == "us":
            stamps.append(c)
    plan = []
    for column, anchors, base in plan_calendars(stamps, transforms, orderings, columns):
        if (column not in schemas or unit_of(schemas[column]) != "us"
                or not utc_clock(schemas[column])):
            continue
        keep = [a for a in anchors if a in schemas and unit_of(schemas[a]) == "us"
                and utc_clock(schemas[a])]
        plan.append((column, keep, base if base in keep else None))
    plan += [(c, [], None) for c, src in detected.items()
             if src.unit == "hhmm" and c not in left]
    return plan, left


# ---------------------------------------------------------------------------------------------
# The maps
# ---------------------------------------------------------------------------------------------


def _model_cdf(t: np.ndarray, grid: np.ndarray, d: float, u: np.ndarray) -> np.ndarray:
    """Level of each time of day ``t`` in a model grid (quantiles at evenly spaced levels from
    0 to 1, in clock units), linear between grid points and from 0 and to the end of the day
    beyond them; a time held by several grid points (a tie in the model) gets a level drawn
    uniformly (``u``) between the first and the last."""
    q = np.concatenate([[0.0], np.asarray(grid, dtype=np.float64), [float(d)]])
    p = np.concatenate([[0.0], np.linspace(0.0, 1.0, len(grid)), [1.0]])
    uq, first = np.unique(q, return_index=True)
    last = q.size - 1 - np.unique(q[::-1], return_index=True)[1]
    lo_p, hi_p = p[first], p[last]
    j = np.clip(np.searchsorted(uq, t, side="right") - 1, 0, uq.size - 1)
    on = uq[j] == t
    nxt = np.clip(j + 1, 0, uq.size - 1)
    span = uq[nxt] - uq[j]
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(span > 0, (t - uq[j]) / span, 0.0)
    between = hi_p[j] + frac * (lo_p[nxt] - hi_p[j])
    at = lo_p[j] + u * (hi_p[j] - lo_p[j])
    return np.clip(np.where(on, at, between), 0.0, 1.0)


def _profile_ppf(u: np.ndarray, shares: np.ndarray, d: float) -> np.ndarray:
    s = np.asarray(shares, dtype=np.float64)
    cdf = np.concatenate([[0.0], np.cumsum(s)])
    cdf /= cdf[-1]
    b = s.size
    j = np.clip(np.searchsorted(cdf, u, side="right") - 1, 0, b - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        within = np.where(s[j] > 0, (u - cdf[j]) / (cdf[j + 1] - cdf[j]), 0.5)
    return (j + np.clip(within, 0.0, 1.0 - 1e-9)) * (d / b)


def _round_levels(t: np.ndarray, levels: Sequence[Sequence[float]], u: np.ndarray,
                  d: float) -> np.ndarray:
    if not levels:
        return t
    lv = np.asarray([x[0] for x in levels], dtype=np.float64)
    wt = np.asarray([x[1] for x in levels], dtype=np.float64)
    cum = np.cumsum(wt)
    k = np.searchsorted(cum, u, side="right")       # == len(levels): no extra rounding
    out = t.copy()
    for i in range(lv.size):
        sel = k == i
        if not sel.any():
            continue
        if lv[i] >= d:
            out[sel] = 0.0
            continue
        r = np.rint(t[sel] / lv[i]) * lv[i]
        r = np.where(r >= d, np.floor(t[sel] / lv[i]) * lv[i], r)
        out[sel] = r
    return out


def _scale(unit: str) -> float:
    """Clock units per stored model unit (seconds for timestamps, minutes for HHMM)."""
    return float(US_PER_SECOND) if unit == "us" else 1.0


def place(clock: np.ndarray, anchors: Sequence[tuple[np.ndarray, np.ndarray]],
          spec: IntradaySpec, u_pit: np.ndarray, u_level: np.ndarray,
          carry: np.ndarray | None = None, keep_day: bool = False,
          bounds: tuple[float, float] | None = None) -> np.ndarray:
    """New clock values for one column (NaN for null): ties to anchors and the move of the
    base first (``profiling.calendar._tied``), then for every other row the time-of-day map,
    the heaping levels and the step; the day is kept. A row whose new value would cross an
    anchor it was strictly on one side of keeps its time as moved by its base, floored to the
    step (one step further if that would make it a tie). With ``keep_day`` (the column has a
    weekly calendar, which chose its day) a row that the base's move took to another day keeps
    that time of day on its own day. ``bounds``: the hard bounds of the column's marginal on
    the clock; a row within them is not floored beyond them (``io.values.inward``, ADR-0031).
    """
    from ectype.profiling.calendar import _tied

    out, free, lo, hi = _tied(clock, anchors, carry)
    idx = np.flatnonzero(free)
    if idx.size == 0:
        return out
    d = float(day_length(spec.unit))
    step = float(spec.step)
    x = out[idx]
    if keep_day and carry is not None:
        own = np.floor(np.asarray(clock, dtype=np.float64)[idx] / d) * d
        x = x - (np.floor(x / d) * d - own)
    day, t = split_day(x, spec.unit)
    new_t = t
    if spec.model and spec.profile:
        grids = [np.asarray(g, dtype=np.float64) * _scale(spec.unit) for g in spec.model]
        profiles = [np.asarray(p, dtype=np.float64) for p in spec.profile]
        slot = (np.mod(day, PERIOD).astype(np.int64) if spec.slots > 1
                else np.zeros(idx.size, dtype=np.int64))
        new_t = np.empty_like(t)
        for j in np.unique(slot):
            sel = slot == j
            g = grids[min(int(j), len(grids) - 1)]
            p = profiles[min(int(j), len(profiles) - 1)]
            new_t[sel] = _profile_ppf(_model_cdf(t[sel], g, d, u_pit[idx][sel]), p, d)
    new_t = _round_levels(new_t, spec.levels, u_level[idx], d)
    new_t = np.floor(new_t / step + 1e-9) * step
    new = day * d + new_t
    lo_i, hi_i = lo[idx], hi[idx]
    bad = ~((new > lo_i) & (new < hi_i))
    if bad.any():
        alt = np.floor(x[bad] / step + 1e-9) * step
        lb, hb = lo_i[bad], hi_i[bad]
        with np.errstate(invalid="ignore"):
            alt = np.where(alt <= lb, (np.floor(lb / step) + 1.0) * step, alt)
            alt = np.where(alt >= hb, (np.ceil(hb / step) - 1.0) * step, alt)
        ok = (alt > lb) & (alt < hb)
        new[bad] = np.where(ok, alt, x[bad])
    if bounds is not None:
        from ectype.io.values import inward
        moved = inward(x, new, bounds, step, day * d)
        # the step decides the time of day, never the day: where the lattice point inside
        # the bound is on another day, the row keeps the step's value
        same_day = np.floor(moved / d) == day
        keep = (moved == new) | ((moved > lo_i) & (moved < hi_i) & same_day)
        new = np.where(keep, moved, new)
    out[idx] = new
    return out


def apply_intraday(df: pl.DataFrame, specs: Sequence[IntradaySpec],
                   schemas: Mapping[str, ColumnSchema],
                   rng: np.random.Generator | None = None,
                   keep_day: Sequence[str] = (),
                   bounds: Mapping[str, tuple[float, float] | None] | None = None
                   ) -> pl.DataFrame:
    """Run ``specs`` in order on decoded columns (after the calendars): each column is moved
    by :func:`place`, against its anchors' clock values before and after their own move. Two
    uniform numbers per row are drawn from ``rng`` for every spec, whether or not the column
    is present, so the stream does not depend on the frame. ``keep_day`` names the columns
    whose day a calendar chose (:func:`place`). ``bounds``: the hard bounds of each column's
    marginal (``models.marginals.hard_bounds``), which the step's rounding keeps within."""
    if not specs:
        return df
    if rng is None:
        from ectype.rng import stream
        rng = stream(0, "intraday")
    before: dict[str, np.ndarray] = {}
    after: dict[str, np.ndarray] = {}

    def original(name: str, unit: str) -> np.ndarray:
        if name not in before:
            before[name] = to_clock(_values(df, name, schemas), schemas[name], unit)
        return before[name]

    for spec in specs:
        u_pit = rng.random(df.height)
        u_level = rng.random(df.height)
        if spec.column not in df.columns:
            continue
        col = schemas[spec.column]
        v = original(spec.column, spec.unit)
        anchors = [(original(a, spec.unit), after.get(a, original(a, spec.unit)))
                   for a in spec.anchors if a in df.columns]
        carry = (after[spec.base] - original(spec.base, spec.unit)
                 if spec.base in after else None)
        hard = (bounds or {}).get(spec.column)
        if hard is not None:
            ends = np.array(hard, dtype=np.float64)
            fin = np.isfinite(ends)
            ends[fin] = to_clock(ends[fin], col, spec.unit)
            hard = (float(ends[0]), float(ends[1]))
        new = place(v, anchors, spec, u_pit, u_level, carry, spec.column in keep_day, hard)
        after[spec.column] = new
        changed = ~((new == v) | (np.isnan(new) & np.isnan(v)))
        if changed.any():
            vals = from_clock(new, col, spec.unit)
            out = values_to_column(vals, col).alias(spec.column)
            df = df.with_columns(out.cast(df.schema[spec.column], strict=False))
    return df


# ---------------------------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------------------------


def _model_grid(t: np.ndarray, unit: str) -> list[float]:
    q = np.quantile(t, np.linspace(0.0, 1.0, MODEL_LEVELS)) / _scale(unit)
    return [round(float(x), MODEL_DECIMALS) for x in np.maximum.accumulate(q)]


def _hour_shares(t: np.ndarray, unit: str) -> np.ndarray:
    if t.size == 0:
        return np.full(24, 1.0 / 24)
    return np.bincount(_hours(t, unit), minlength=24) / t.size


def _extra_levels(levels: Sequence[tuple[int, float]], t: np.ndarray, step: int,
                  pol: DisclosurePolicySpec) -> list[tuple[int, float]]:
    """The heaping a column without a map of its own still needs: its rows keep the times
    the model gave them, and a model with atoms (a number written as HHMM, whose marginal
    holds its heaps) already has some of it. Per level, the source weight less the model's
    (measured on the model rows ``t`` by the same mixture fit), as a share of the rows the
    model leaves at the step."""
    lv = [int(step), *[int(x) for x, _ in levels]]
    counts = np.bincount(_top_level(t, lv), minlength=len(lv)).astype(np.float64)
    w_model, _ = _em(counts, _level_likelihood(lv), np.ones(len(lv), dtype=bool))
    room = max(float(w_model[0]), 1e-9)
    out = []
    for i, (x, w) in enumerate(levels, start=1):
        extra = min(1.0, max(0.0, (w - float(w_model[i])) / room))
        if extra > 0:
            out.append((int(x), coarsen(extra, pol)))
    total = sum(w for _, w in out)
    if total > 1:
        out = [(x, w / total) for x, w in out]
    return out


def fit_intraday(sim: pl.DataFrame, plan: Sequence[tuple[str, list[str], str | None]],
                 found: Mapping[str, SourceDay], schemas: Mapping[str, ColumnSchema],
                 policy: DisclosurePolicySpec | str | None, rng: np.random.Generator,
                 keep_day: Sequence[str] = ()
                 ) -> tuple[list[IntradaySpec], dict[str, dict[str, Any]]]:
    """The specs for ``plan`` (:func:`plan_intraday`), fitted on ``sim``: rows decoded from
    the fitted model with transforms, orderings and calendars applied. Column by column,
    anchors first (the sample carries the moves of the columns before it): the model grid is
    taken from the rows that are not tied to an anchor, after the base's move. Returns the
    specs and, per column, the hour-of-day distance of the model to the source before and
    after and the share of rows moved (measured on model rows)."""
    pol = resolve_policy(policy)
    units = {c: (found[c].unit if c in found else "us") for c, _, _ in plan}
    before: dict[str, np.ndarray] = {}
    for c, plan_anchors, _ in plan:
        for name in (c, *plan_anchors):
            if name in sim.columns and name not in before:
                before[name] = to_clock(_values(sim, name, schemas), schemas[name], units[c])
    after: dict[str, np.ndarray] = {}
    specs: list[IntradaySpec] = []
    diag: dict[str, dict[str, Any]] = {}
    from ectype.profiling.calendar import _tied

    for column, anchor_names, base in plan:
        if column not in before:
            continue
        unit = units[column]
        src = found.get(column)
        names = [a for a in anchor_names if a in before]
        anchors = [(before[a], after.get(a, before[a])) for a in names]
        base = base if base in after and base in names else None
        carry = after[base] - before[base] if base is not None else None
        v = before[column]
        u_pit, u_level = rng.random(v.size), rng.random(v.size)
        tied, free, _, _ = _tied(v, anchors, carry)
        day, t = split_day(tied[free], unit)
        rec: dict[str, Any] = {"anchors": names, "base": base}
        step = src.step if src is not None else 1
        mapped = False
        model: list[list[float]] = []
        if src is not None and src.profile is not None and t.size >= MIN_MODEL_SLOT_ROWS:
            hourly = src.hourly()
            tv0 = _tv(_hour_shares(t, unit), hourly) if hourly is not None else 0.0
            rec["hour_tv_model"] = coarsen(tv0, pol)
            mapped = base is None or tv0 >= FOLLOW_TV
            if mapped:
                pooled = _model_grid(t, unit)
                if src.slots > 1:
                    slot = np.mod(day, PERIOD).astype(np.int64)
                    model = [_model_grid(t[slot == j], unit)
                             if np.sum(slot == j) >= MIN_MODEL_SLOT_ROWS else pooled
                             for j in range(PERIOD)]
                else:
                    model = [pooled]
        levels = list(src.levels) if src else []
        if levels and not mapped and t.size:
            levels = _extra_levels(levels, t, step, pol)
            rec["levels_applied"] = [[lv, w] for lv, w in levels]
        spec = IntradaySpec(
            column=column, unit=unit, method=METHODS[0], step=int(step),
            levels=[[float(lv), float(w)] for lv, w in levels],
            slots=src.slots if (mapped and src is not None) else 1,
            bins=src.bins if (mapped and src is not None) else 0,
            profile=([[float(x) for x in row] for row in src.profile]
                     if (mapped and src is not None and src.profile is not None) else []),
            model=model, anchors=names, base=base)
        new = place(v, anchors, spec, u_pit, u_level, carry, column in keep_day)
        after[column] = new
        specs.append(spec)
        ok = np.isfinite(v)
        rec["moved"] = coarsen(float(np.mean(new[ok] != v[ok])) if ok.any() else 0.0, pol)
        rec["mapped"] = mapped
        if src is not None and src.profile is not None:
            _, t_new = split_day(new[np.isfinite(new)], unit)
            hourly = src.hourly()
            if hourly is not None:
                rec["hour_tv_after"] = coarsen(_tv(_hour_shares(t_new, unit), hourly), pol)
        if src is None:
            rec["note"] = "no time-of-day structure of its own: follows its anchors"
        elif src.profile is not None and not mapped:
            rec["note"] = ("follows its base: the model with the base's move is close to the "
                           "source's day")
        diag[column] = rec
    return specs, diag


def note(spec: IntradaySpec, policy: DisclosurePolicySpec) -> str:
    """The column note for a spec (``ColumnSchema.notes``)."""
    unit = spec.unit
    d = day_length(unit)
    parts: list[str] = []

    def size(x: float) -> str:
        if unit == "hhmm":
            return f"{int(x)} minute(s)"
        s = x / US_PER_SECOND
        if s >= 3600:
            return f"{s / 3600:g} hour(s)"
        if s >= 60:
            return f"{s / 60:g} minute(s)"
        if s >= 1:
            return f"{s:g} second(s)"
        return f"{x:g} microsecond(s)"

    if spec.step >= d:
        return ("time of day (ADR-0018): every value is at midnight (a date stored as a "
                "timestamp); generated values are too")
    if spec.step > 1:
        parts.append(f"every value on whole multiples of {size(spec.step)}")
    for lv, w in spec.levels:
        where = "at midnight" if lv >= d else f"rounded to {size(lv)}"
        parts.append(f"{w:.1%} of the rows {where}")
    if spec.profile:
        by = "by weekday" if spec.slots > 1 else "pooled over the week"
        parts.append(f"the shape of the day is restored ({spec.bins} parts of the day, {by})")
    elif spec.base:
        parts.append(f"the time of day follows {spec.base!r}")
    if unit == "hhmm":
        parts.insert(0, "a time written as HHMM; generated values are valid times")
    return "time of day (ADR-0018): " + "; ".join(parts) if parts else ""


# ---------------------------------------------------------------------------------------------
# Validation of recorded specs
# ---------------------------------------------------------------------------------------------


def _shares_ok(row: Any, n: int) -> bool:
    if not isinstance(row, list) or len(row) != n:
        return False
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
               and x >= 0 for x in row):
        return False
    return abs(sum(row) - 1.0) <= 1e-3


def check_intraday(specs: Sequence[IntradaySpec], schemas: Mapping[str, ColumnSchema],
                   generated: Sequence[str]) -> list[str]:
    """Problems with recorded specs (``model.intraday``) that make a fingerprint unusable by
    this engine; empty when everything is understood."""
    problems: list[str] = []
    made = set(generated)
    seen: list[str] = []
    for i, spec in enumerate(specs):
        what = f"time-of-day spec for {spec.column!r}"
        if spec.method not in METHODS:
            problems.append(f"{what}: unknown method {spec.method!r} (this engine supports "
                            f"{list(METHODS)})")
        if spec.unit not in UNITS:
            problems.append(f"{what}: unknown unit {spec.unit!r} (this engine supports "
                            f"{list(UNITS)})")
            continue
        if spec.column in seen:
            problems.append(f"{what}: the column has more than one spec")
        seen.append(spec.column)
        if spec.column not in schemas or spec.column not in made:
            problems.append(f"{what}: not a column the model generates by decoding")
            continue
        if unit_of(schemas[spec.column]) != spec.unit:
            problems.append(f"{what}: unit {spec.unit!r} does not match the column")
        elif spec.unit == "us" and not utc_clock(schemas[spec.column]):
            problems.append(f"{what}: the column is in time zone "
                            f"{schemas[spec.column].timezone!r}; this engine restores the "
                            f"time of day of naive and UTC timestamps only")
        d = day_length(spec.unit)
        steps = US_STEPS if spec.unit == "us" else HHMM_STEPS
        if spec.step not in steps:
            problems.append(f"{what}: step {spec.step!r} is not one of {list(steps)}")
        for lv in spec.levels:
            if (not isinstance(lv, list) or len(lv) != 2 or not 0 < lv[1] <= 1
                    or lv[0] <= 0 or lv[0] > d or d % lv[0] != 0):
                problems.append(f"{what}: malformed heaping level {lv!r}")
        if sum(w for _, w in spec.levels if isinstance(w, (int, float))) > 1 + 1e-6:
            problems.append(f"{what}: heaping weights sum to more than 1")
        if bool(spec.model) != bool(spec.profile):
            problems.append(f"{what}: a model grid needs its profile, and a profile its grid")
        if spec.profile:
            if spec.slots not in (1, PERIOD) or len(spec.profile) != spec.slots:
                problems.append(f"{what}: profile must have {spec.slots} slot(s) (1 or 7)")
            if spec.bins not in BIN_CHOICES or not all(_shares_ok(r, spec.bins)
                                                       for r in spec.profile):
                problems.append(f"{what}: profile rows must be {spec.bins} shares that sum "
                                f"to 1, with {list(BIN_CHOICES)} parts of the day")
            if len(spec.model) != spec.slots or not all(
                    isinstance(g, list) and len(g) >= 2
                    and all(isinstance(x, (int, float)) and math.isfinite(x) for x in g)
                    and all(b >= a for a, b in zip(g, g[1:])) for g in spec.model):
                problems.append(f"{what}: model must hold one non-decreasing grid per slot")
        later = {s.column for s in specs[i + 1:]}
        if len(set(spec.anchors)) != len(spec.anchors) or spec.column in spec.anchors:
            problems.append(f"{what}: anchors must be distinct columns other than the column "
                            f"itself, got {spec.anchors}")
        if spec.anchors and spec.unit != "us":
            problems.append(f"{what}: only timestamps have anchors")
        if spec.base is not None and spec.base not in spec.anchors:
            problems.append(f"{what}: base {spec.base!r} must be one of the anchors")
        for a in spec.anchors:
            if a not in schemas or a not in made:
                problems.append(f"{what}: anchor {a!r} is not a column the model generates "
                                f"by decoding")
            elif unit_of(schemas[a]) != spec.unit:
                problems.append(f"{what}: anchor {a!r} is not a timestamp")
            elif a in later:
                problems.append(f"{what}: anchor {a!r} has a spec of its own that runs later "
                                f"(anchors must come first)")
    return problems
