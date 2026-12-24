"""Temporal shape detection (M18).

``detect_temporal_shape`` classifies a table as one of:

* ``"series"``: one regular ordered series (unique timestamps on a regular cadence).
* ``"panel"``: repeated regular series, one per entity (timestamps repeat across entities but
  not within one).
* ``"events"``: irregular timestamps in time order (transactions, logs).
* ``"cross_sectional"``: no usable time column, or dates that carry no ordering (rows are not
  in time order and the timestamps are irregular).

It also reports the cadence as a polars duration string (``"1d"``, ``"1h"``, ``"1mo"``...), a
regularity score (the fraction of consecutive distinct timestamps one cadence apart), gaps,
duplicates and a confidence. Users can override the time and entity columns.

``detect_periods`` (FFT period detection) and ``infer_cadence`` are shared helpers used by the
regular-series model and the temporal metrics.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import polars as pl

from ectype.errors import ProfilingError
from ectype.rng import stream

if TYPE_CHECKING:
    from ectype.fingerprint.schema import DisclosurePolicySpec

Shape = Literal["series", "panel", "events", "cross_sectional"]

US_PER: dict[str, int] = {
    "w": 7 * 86_400_000_000,
    "d": 86_400_000_000,
    "h": 3_600_000_000,
    "m": 60_000_000,
    "s": 1_000_000,
    "ms": 1_000,
    "us": 1,
}
DAY_US = US_PER["d"]

#: relative tolerance for "one cadence apart" (covers 28-31 day months)
CADENCE_TOL = 0.1
#: thresholds for classification
SERIES_REGULARITY = 0.7
SERIES_MAX_DUP_FRACTION = 0.01
PANEL_MIN_SCORE = 0.7
#: a peak at period P/h (h <= this) of a stronger period P is treated as its harmonic
MAX_HARMONIC = 12
EVENTS_MIN_MONOTONICITY = 0.9

#: well-known seasonal periods (in steps) per cadence, used to snap FFT estimates
KNOWN_PERIODS: dict[str, tuple[float, ...]] = {
    "1d": (7.0, 30.4375, 365.25),
    "1h": (24.0, 168.0),
    "30m": (48.0, 336.0),
    "15m": (96.0, 672.0),
    "1m": (60.0, 1440.0),
    "7d": (52.1775,),
    "1w": (52.1775,),
    "1mo": (12.0,),
    "3mo": (4.0,),
}


@dataclass
class TemporalShape:
    shape: Shape
    time_col: str | None = None
    entity_col: str | None = None
    cadence: str | None = None            # polars duration string, e.g. "1d"
    regularity: float = 0.0               # fraction of distinct-time steps == cadence
    n_gaps: int = 0                       # steps longer than 1.5 x cadence
    n_duplicate_timestamps: int = 0       # rows sharing a timestamp (within entity for panels)
    monotonicity: float = 0.0             # fraction of non-decreasing consecutive rows
    confidence: float = 0.0
    n_entities: int | None = None
    candidates: dict[str, dict[str, float]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------------------------


def is_temporal_dtype(dtype: pl.DataType) -> bool:
    return dtype == pl.Date or isinstance(dtype, pl.Datetime)


def epoch_us(s: pl.Series) -> np.ndarray:
    """Microseconds since the Unix epoch as int64 (nulls dropped by the caller)."""
    if s.dtype == pl.Date:
        return s.cast(pl.Int64).to_numpy().astype(np.int64) * DAY_US
    if isinstance(s.dtype, pl.Datetime):
        return s.dt.epoch("us").to_numpy().astype(np.int64)
    raise ProfilingError(f"column {s.name!r} is not a Date/Datetime column (dtype {s.dtype})")


def format_duration(us: float) -> str:
    """Fixed-length duration (microseconds) as the coarsest exact polars duration string."""
    v = int(round(us))
    if v <= 0:
        raise ValueError("duration must be positive")
    for unit in ("d", "h", "m", "s", "ms", "us"):
        if v % US_PER[unit] == 0:
            return f"{v // US_PER[unit]}{unit}"
    return f"{v}us"  # pragma: no cover


def _calendar_cadence(med_us: float) -> str | None:
    days = med_us / DAY_US
    if 27.5 <= days <= 31.5:
        return "1mo"
    if 88.5 <= days <= 92.5:
        return "3mo"
    if 180.5 <= days <= 184.5:
        return "6mo"
    if 364.5 <= days <= 366.5:
        return "1y"
    return None


@dataclass
class Cadence:
    cadence: str | None
    step_us: float                 # nominal step (median distinct-time difference)
    regularity: float
    n_gaps: int
    n_duplicates: int


def infer_cadence(t_us: np.ndarray) -> Cadence:
    """Cadence of the *distinct* sorted timestamps ``t_us`` (int64 microseconds)."""
    t = np.asarray(t_us, dtype=np.int64)
    u = np.unique(t)
    dups = int(t.size - u.size)
    if u.size < 3:
        return Cadence(None, float("nan"), 0.0, 0, dups)
    d = np.diff(u).astype(np.float64)
    med = float(np.median(d))
    on = np.abs(d - med) <= CADENCE_TOL * med
    regularity = float(on.mean())
    gaps = int((d > 1.5 * med).sum())
    cal = _calendar_cadence(med)
    cadence: str | None
    if cal is not None:
        cadence = cal
    else:
        # the modal exact step if most steps share it, else the median
        vals, counts = np.unique(d[on], return_counts=True) if on.any() else (np.array([med]),
                                                                              np.array([1]))
        cadence = format_duration(float(vals[np.argmax(counts)]))
    if regularity < 0.5:
        cadence = None   # no meaningful cadence for irregular timestamps
    return Cadence(cadence, med, regularity, gaps, dups)


def parse_duration(freq: str) -> list[tuple[int, str]]:
    """Parse a polars duration string (``"1d"``, ``"2h30m"``, ``"1mo"``) into parts."""


    s = freq.strip()
    parts = re.findall(r"(\d+)(mo|ms|us|ns|y|q|w|d|h|m|s)", s)
    if not parts or "".join(f"{n}{u}" for n, u in parts) != s:
        raise ValueError(f"invalid duration string {freq!r}; use polars syntax such as "
                         f"'1d', '1h', '15m', '1w', '1mo', '1q' or '1y'")
    out = [(int(n), u) for n, u in parts]
    if all(n == 0 for n, _ in out):
        raise ValueError(f"duration {freq!r} must be positive")
    return out


def is_calendar(freq: str) -> bool:
    return any(u in ("mo", "q", "y") for _, u in parse_duration(freq))


def duration_us(freq: str) -> int:
    """Fixed length of a non-calendar duration in microseconds."""
    total = 0
    for n, u in parse_duration(freq):
        if u in ("mo", "q", "y"):
            raise ValueError(f"duration {freq!r} has no fixed length (calendar units)")
        total += n // 1000 if u == "ns" else n * US_PER[u]
    return total


def months_of(freq: str) -> int:
    """Number of months in a pure calendar duration (``"1mo"``, ``"1q"``, ``"1y"``)."""
    total = 0
    for n, u in parse_duration(freq):
        if u == "mo":
            total += n
        elif u == "q":
            total += 3 * n
        elif u == "y":
            total += 12 * n
        else:
            raise ValueError(f"duration {freq!r} mixes calendar and fixed units")
    return total


# ---------------------------------------------------------------------------------------------
# Periods
# ---------------------------------------------------------------------------------------------


#: the cycle test (``_cycles_agree``): the shortest period it reads (a shorter one has too few
#: harmonics to hide in), the numbers of cycles it takes, the least mean correlation between
#: cycles, and the largest share of shifted copies that may agree as well as the series does.
#: Calibrated on AR(1), random-walk, curved-trend, level-shift and outlier series of 3 to 6
#: cycles: it adds at most 3 false finds in 100, most kinds below 1
MIN_CYCLE_PERIOD = 12.0
CYCLE_RANGE = (3, 20)
MIN_CYCLE_CORR = 0.3
CYCLE_P = 0.005
CYCLE_SHIFTS = 999
#: how much of a well-known season's pattern a fraction of it must repeat to be a season too
#: (echoes of one peak: at most 0.12; quarters beside a yearly peak as high: 0.40 and more)
MIN_OWN_SHARE = 0.35
#: how far above its neighbours' power a period found by the FFT must still stand when the
#: ``m - 1`` rows that carry most of it are taken out: less than the FFT's own threshold (25),
#: because those rows are chosen against the period (a period only they make falls to the level
#: of noise, which passes 10 in fewer than 1 series in 100)
REST_THRESHOLD = 10.0


def _cycles(n: int, period: float) -> np.ndarray:
    """First steps of the whole cycles of ``period`` in ``n`` steps."""
    starts = np.round(np.arange(int(n // period) + 2) * period).astype(np.int64)
    return starts[starts + int(period) <= n]


def _cycles_agree(y: np.ndarray, period: float, min_rows: int = 1,
                  without: Callable[[np.ndarray], np.ndarray] | None = None) -> bool:
    """Whether the cycles of ``period`` repeat one another in place.

    The FFT misses a season that is a short peak (a holiday): its power lies in many harmonics,
    each too weak on its own in the few years of a table (2026-12-23). Here the cycles are
    compared as they are: the mean correlation between them, with a cubic trend of the series
    and each cycle's own line removed, must be at least ``MIN_CYCLE_CORR`` and be reached by at
    most ``CYCLE_P`` of the copies in which every cycle is turned by a random number of steps
    (which keeps each cycle's shape and its autocorrelation, and breaks the common calendar).

    ``min_rows``: the policy's minimum. The agreement must then hold as well without the
    ``min_rows - 1`` source rows that carry most of it, taken out one at a time, so that fewer
    rows than the minimum do not make a season (ADR-0031). A step of ``y`` is one row, unless
    ``without`` is given: it takes the weight of each step in the agreement, takes out the row
    that adds most to it and returns the series estimated from the rest.
    """
    n, size = y.size, int(period)
    starts = _cycles(n, period)
    k = starts.size
    if period < MIN_CYCLE_PERIOD or not CYCLE_RANGE[0] <= k <= CYCLE_RANGE[1]:
        return False
    u = np.linspace(-1.0, 1.0, n)
    v = np.arange(size) - (size - 1) / 2.0
    at = starts[:, None] + np.arange(size)[None, :]
    turns = stream(0, "temporal", "cycles", size).integers(0, size, (CYCLE_SHIFTS, k))

    def shapes(x: np.ndarray, use: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """The cycles, each scaled to length one, and those lengths. The steps left out take
        no part in the trend or in their cycle's line, and count as zero."""
        floor = 1e-9 * max(float(np.max(np.abs(x))), 1e-300)
        fit = np.polynomial.legendre.legfit(u[use], x[use], 3)
        z = (x - np.polynomial.legendre.legval(u, fit))[at]
        w = use[at].astype(np.float64)
        rows = np.maximum(w.sum(axis=1, keepdims=True), 1.0)
        vc = v - (w @ v)[:, None] / rows
        z = z - (w * z).sum(axis=1, keepdims=True) / rows
        slope = (w * z * vc).sum(axis=1) / np.maximum((w * vc ** 2).sum(axis=1), 1e-300)
        z = (z - slope[:, None] * vc) * w
        length = np.sqrt((z ** 2).sum(axis=1))
        return (z / length[:, None], length) if np.all(length > floor) else None

    def agreement(total: np.ndarray) -> np.ndarray:
        return ((total ** 2).sum(axis=-1) - k) / (k * (k - 1))

    def agree(z: np.ndarray) -> bool:
        seen = float(agreement(z.sum(axis=0)))
        if seen < MIN_CYCLE_CORR:
            return False
        total = np.zeros((CYCLE_SHIFTS, size))
        for c in range(k):
            total += z[c][(np.arange(size)[None, :] + turns[:, c, None]) % size]
        as_good = int((agreement(total) >= seen).sum())
        return (1 + as_good) / (CYCLE_SHIFTS + 1) <= CYCLE_P

    use = np.ones(n, dtype=bool)
    got = shapes(y, use)
    if got is None or not agree(got[0]):
        return False
    for _ in range(max(int(min_rows), 1) - 1):
        z, length = got
        others = z.sum(axis=0) - z
        if without is None:
            use[at.ravel()[int(np.argmax(np.where(use[at], z * others, -np.inf)))]] = False
        else:
            weight = np.zeros(n)
            weight[at] = others / length[:, None]
            y = without(weight)
        got = shapes(y, use)
        if got is None or float(agreement(got[0].sum(axis=0))) < MIN_CYCLE_CORR:
            return False
    return min_rows <= 1 or agree(got[0])


def _without_season(y: np.ndarray, period: float) -> np.ndarray:
    """``y`` less its mean at each step of the cycle (after a straight line)."""
    t = np.arange(y.size, dtype=np.float64)
    x = y - np.polyval(np.polyfit(t, y, 1), t)
    size = int(period)
    pos = np.minimum(np.mod(t, period).astype(np.int64), size - 1)
    count = np.bincount(pos, minlength=size)
    return np.asarray(x - (np.bincount(pos, weights=x, minlength=size)
                           / np.maximum(count, 1))[pos])


def _repeats_within(y: np.ndarray, period: float, q: float) -> bool:
    """Whether ``q``, a whole fraction of ``period``, is a season of its own (a quarter that
    comes back four times a year) and not a harmonic of a peak that comes once.

    Folded at ``period / h``, a pattern that comes once keeps ``1 / h`` of its variance, and
    one that comes ``h`` times keeps all of it: the share kept, rescaled so that these are 0
    and 1, must be at least ``MIN_OWN_SHARE``."""
    h = round(period / q)
    if h < 2 or abs(y.size / q - h * y.size / period) > 1.0:
        return False
    t = np.arange(y.size, dtype=np.float64)
    x = y - np.polyval(np.polyfit(t, y, 1), t)
    whole = float(np.sum((x - _without_season(y, period)) ** 2))
    part = float(np.sum((x - _without_season(y, period / h)) ** 2))
    return whole > 0.0 and (part / whole - 1.0 / h) / (1.0 - 1.0 / h) >= MIN_OWN_SHARE


def whole_fractions(periods: list[float], n: int, cadence: str | None) -> list[float]:
    """The periods of a fit over ``n`` steps, with one that is a whole fraction of a longer one,
    as far as ``n`` steps can tell, set to that fraction. A quarter estimated as 3.0015 months
    beside a year of 12 is nearly, not exactly, the year's fourth harmonic: the two together
    then take large weights that cancel at some years and not at others. A well-known period of
    the cadence stays as it is (7 days are not a fraction of a year)."""
    known = KNOWN_PERIODS.get(cadence or "", ())
    out = []
    for q in periods:
        for p in periods:
            h = round(p / q)
            if q not in known and h >= 2 and abs(n / q - h * n / p) <= 0.5:
                q = p / h
                break
        out.append(q)
    return out


def _less_strongest(y: np.ndarray, period: float, min_rows: int,
                    without: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    """``y`` without the ``min_rows - 1`` rows that add most to its wave of ``period``, taken
    out one at a time (ADR-0031). A step taken out is set to what the line and the wave fitted
    to the other steps say, so that a season they show stays whole. ``without``: as in
    :func:`_cycles_agree`, for steps of more rows than one."""
    n = y.size
    t = np.arange(n, dtype=np.float64)
    turn = 2.0 * np.pi * t / period
    basis = np.column_stack([np.ones(n), t / n - 0.5, np.cos(turn), np.sin(turn)])
    use = np.ones(n, dtype=bool)
    for _ in range(max(int(min_rows), 1) - 1):
        beta = np.linalg.lstsq(basis[use], y[use], rcond=None)[0]
        wave = basis[:, 2:] @ beta[2:]
        if without is not None:
            y = without(wave)
            continue
        use[int(np.argmax(np.where(use, (y - basis[:, :2] @ beta[:2]) * wave, -np.inf)))] = False
    if use.all():
        return y
    beta = np.linalg.lstsq(basis[use], y[use], rcond=None)[0]
    return np.where(use, y, basis @ beta)


def _guarded_fft_periods(y: np.ndarray, *, min_rows: int,
                         without: Callable[[], Callable[[np.ndarray], np.ndarray]] | None,
                         **options: Any) -> list[float]:
    """:func:`_fft_periods`, each period found again without the ``min_rows - 1`` rows that
    carry most of it, so that fewer rows than the minimum make no season (ADR-0031). Where one
    is refused, the periods of the series without its rows (a quarter it had hidden as its
    harmonic) are read in the same way."""
    found = _fft_periods(y, **options)
    if min_rows <= 1 or y.size <= 2 * min_rows:
        return found
    kept: list[float] = []
    seen: list[float] = []

    def near(p: float, others: list[float]) -> bool:
        return any(abs(y.size / p - y.size / q) <= 1.0 for q in others)

    queue = list(found)
    while queue and len(seen) < 4 * options["max_periods"]:
        p = queue.pop(0)
        seen.append(p)
        rest = _less_strongest(y, p, min_rows, without() if without is not None else None)
        if near(p, _fft_periods(rest, **{**options, "max_periods": 16,
                                         "threshold": min(REST_THRESHOLD, options["threshold"])})):
            kept.append(p)
        else:
            again = _fft_periods(rest, **options)
            queue += [q for q in again if not near(q, seen) and not near(q, queue)]
    return sorted(kept[:options["max_periods"]])


def detect_periods(y: np.ndarray, *, max_periods: int = 3, cadence: str | None = None,
                   min_cycles: float = 2.0, threshold: float = 25.0,
                   min_rows: int = 1,
                   without: Callable[[], Callable[[np.ndarray], np.ndarray]] | None = None
                   ) -> list[float]:
    """Dominant seasonal periods (in steps) of the series.

    The peaks of the FFT (:func:`_fft_periods`), and the well-known periods for ``cadence``
    whose cycles repeat one another (:func:`_cycles_agree`), which finds a season that is a
    short peak. With a well-known period of 3 to 20 cycles, the other periods are read with its
    season taken out, so that the harmonics of a peak are not taken for seasons of their own;
    a fraction of it that repeats within it (a quarter) stays (:func:`_repeats_within`).
    ``min_rows`` and ``without`` (which starts anew, with every row, at each call): see
    :func:`_cycles_agree`; the FFT's peaks are held to them too (:func:`_guarded_fft_periods`).
    """
    x = np.asarray(y, dtype=np.float64)
    x = x[np.isfinite(x)]
    options: dict[str, Any] = {"max_periods": max_periods, "cadence": cadence,
                               "min_cycles": min_cycles, "threshold": threshold}
    found = _guarded_fft_periods(x, min_rows=min_rows, without=without, **options)
    if x.size < 8:
        return found
    for p in KNOWN_PERIODS.get(cadence or "", ()):
        if (p < MIN_CYCLE_PERIOD
                or not CYCLE_RANGE[0] <= _cycles(x.size, p).size <= CYCLE_RANGE[1]):
            continue
        short = [q for q in found if q < 0.5 * p]

        def less(z: np.ndarray, short: list[float] = short) -> np.ndarray:
            for q in short:
                z = _without_season(z, q)
            return z

        again = None
        if without is not None and min_rows > 1:
            step = without()

            def again(w: np.ndarray, step: Any = step, less: Any = less) -> np.ndarray:
                return np.asarray(less(step(w)))

        if p in found or _cycles_agree(less(x), p, min_rows, again):
            bare = None
            if without is not None:
                def bare(p: float = p) -> Callable[[np.ndarray], np.ndarray]:
                    step = without()
                    return lambda w: _without_season(np.asarray(step(w)), p)
            rest = _guarded_fft_periods(_without_season(x, p), min_rows=min_rows,
                                        without=bare, **options)
            # (what is left beside the season's own peak, within the window's lobe, is its
            # remainder: cycles of a source calendar are not exactly the period long)
            own = [q for q in found if q < p and _repeats_within(x, p, q)]
            keep = own + [q for q in rest if abs(x.size / q - x.size / p) > 2.0
                          and all(abs(x.size / q - x.size / o) > 2.0 for o in own)]
            keep = keep[:max(max_periods - 1, 0)]
            found = sorted([p, *keep])
    return found


def _fft_periods(y: np.ndarray, *, max_periods: int, cadence: str | None,
                 min_cycles: float, threshold: float) -> list[float]:
    """Seasonal periods by FFT of the linearly detrended series.

    A peak must be a local maximum with power above ``threshold`` x the median power of the
    neighbouring frequency bins (a local background, robust to red AR noise) and span
    at least ``min_cycles`` cycles. Harmonics (integer fractions) of a stronger period are
    dropped. Estimates within 3% of a well-known period for ``cadence`` (7 and 365.25 for daily
    data, 24 and 168 for hourly...) are snapped to it.
    """
    x = np.asarray(y, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 8:
        return []
    tt = np.arange(n, dtype=np.float64)
    x = x - np.polyval(np.polyfit(tt, x, 1), tt)
    p = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    k = np.arange(p.size)
    ok = (k >= min_cycles) & (k >= 1)
    if p.size < 4 or not ok.any():
        return []
    peaks = []
    for i in range(1, p.size - 1):
        if not (ok[i] and p[i] >= p[i - 1] and p[i] >= p[i + 1]):
            continue
        # local background (red noise is not flat): neighbouring bins outside the peak lobe
        w = max(8, i // 2)
        nb = np.r_[p[max(1, i - w): max(1, i - 2)], p[i + 3: i + w + 1]]
        bg = float(np.median(nb)) if nb.size else float(np.median(p[1:]))
        if p[i] > threshold * max(bg, 1e-300):
            # parabolic interpolation on log power for a sub-bin frequency estimate
            a, b, c = np.log(p[i - 1] + 1e-300), np.log(p[i]), np.log(p[i + 1] + 1e-300)
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if den != 0 else 0.0
            freq = (i + float(np.clip(off, -0.5, 0.5))) / n
            peaks.append((float(p[i]), n / (i * 1.0) if freq <= 0 else 1.0 / freq))
    peaks.sort(reverse=True)
    known = KNOWN_PERIODS.get(cadence or "", ())
    chosen: list[float] = []
    for _, per in peaks:
        if per < 2.0:
            continue
        for kp in known:
            if abs(per - kp) <= 0.03 * kp:
                per = kp
                break
        harmonic = False
        for c in chosen:
            h = round(c / per)
            if abs(per - c) <= 0.05 * c or (2 <= h <= MAX_HARMONIC
                                            and abs(per * h - c) <= 0.02 * c):
                harmonic = True
                break
        if not harmonic:
            chosen.append(float(per))
        if len(chosen) >= max_periods:
            break
    return sorted(chosen)


# ---------------------------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------------------------


def _monotonicity(t_us: np.ndarray) -> float:
    if t_us.size < 2:
        return 1.0
    d = np.diff(t_us)
    return float((d >= 0).mean())


def _time_candidates(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if is_temporal_dtype(df.schema[c])]


def _entity_candidates(df: pl.DataFrame, exclude: set[str],
                       policy: DisclosurePolicySpec | None = None) -> list[str]:
    """Key columns with 2 to ``n // 3`` distinct values. With a policy (ADR-0031, R3 and R4)
    the distinct count is read with the policy's ``m - 1`` rows taken away, the rarest values
    first (``distinct_kept``), so that fewer rows than the minimum neither add nor refuse a
    candidate."""
    from ectype.fingerprint.disclosure import distinct_kept

    out = []
    n = df.height
    for c in df.columns:
        if c in exclude:
            continue
        dt = df.schema[c]
        if not (dt in (pl.String, pl.Categorical) or isinstance(dt, pl.Enum)
                or dt.is_integer()):
            continue
        k = (int(df[c].n_unique()) if policy is None
             else distinct_kept(df[c].value_counts(name="__n")["__n"].to_numpy(), policy))
        if 2 <= k <= max(2, n // 3):
            out.append(c)
    return out


def _entity_stats(df: pl.DataFrame, time_col: str, entity_col: str) -> dict[str, float]:
    """Within-entity duplicate fraction, mean within-entity regularity and the cadence."""
    sub = df.select(pl.col(entity_col).alias("e"), pl.col(time_col).alias("traw")).drop_nulls()
    d = pl.DataFrame({"e": sub["e"], "t": epoch_us(sub["traw"])}).sort(["e", "t"])
    d = d.with_columns(dt=pl.col("t").diff().over("e"))
    g = d.group_by("e").agg(n=pl.len(), nu=pl.col("t").n_unique(),
                            med=pl.col("dt").filter(pl.col("dt") > 0).median())
    d = d.join(g.select("e", "med"), on="e", how="left").filter(pl.col("dt") > 0)
    d = d.with_columns(on=((pl.col("dt") - pl.col("med")).abs()
                           <= CADENCE_TOL * pl.col("med")).cast(pl.Float64),
                       gap=(pl.col("dt") > 1.5 * pl.col("med")).cast(pl.Int64))
    per = d.group_by("e").agg(reg=pl.col("on").mean(), gaps=pl.col("gap").sum())
    n = float(g["n"].sum())
    dups = float((g["n"] - g["nu"]).sum())
    reg = float(cast(float, per["reg"].mean())) if per.height else 0.0
    med = float(cast(float, g["med"].drop_nulls().median())) if g["med"].drop_nulls().len() else float("nan")
    multi = float(cast(float, (g["n"] >= 3).mean()))
    return {"dup_fraction": dups / n if n else 1.0, "regularity": reg,
            "n_duplicates": dups, "n_gaps": float(per["gaps"].sum()) if per.height else 0.0,
            "step_us": med, "n_entities": float(g.height), "multi_row_fraction": multi,
            "score": (1.0 - dups / n if n else 0.0) * reg * multi}


def detect_temporal_shape(df: pl.DataFrame, time_col: str | None = None,
                          entity_col: str | None = None,
                          policy: DisclosurePolicySpec | None = None) -> TemporalShape:
    """Classify the temporal shape of ``df``; ``time_col`` / ``entity_col`` override detection.
    ``policy`` (ADR-0031): the entity candidates are read with the policy's minimum (see
    ``_entity_candidates``); without it, as before."""
    for name, what in ((time_col, "time"), (entity_col, "entity")):
        if name is not None and name not in df.columns:
            raise ProfilingError(f"{what} column {name!r} not found; columns are "
                                 f"{df.columns[:20]}")
    if time_col is not None and not is_temporal_dtype(df.schema[time_col]):
        raise ProfilingError(f"time column {time_col!r} has dtype {df.schema[time_col]}; "
                             f"cast it to pl.Date or pl.Datetime first")

    cands = [time_col] if time_col is not None else _time_candidates(df)
    if not cands or df.height < 3:
        return TemporalShape("cross_sectional", confidence=1.0 if not cands else 0.5,
                             notes=["no Date/Datetime column" if not cands
                                    else "too few rows for temporal analysis"])

    scored: dict[str, dict[str, float]] = {}
    for c in cands:
        s = df[c].drop_nulls()
        if s.len() < 3:
            scored[c] = {"score": -1.0, "monotonicity": 0.0, "regularity": 0.0}
            continue
        t = epoch_us(s)
        cad = infer_cadence(t)
        mono = _monotonicity(t)
        null_frac = 1.0 - s.len() / df.height
        scored[c] = {"score": mono + cad.regularity - null_frac, "monotonicity": mono,
                     "regularity": cad.regularity}
    tc = max(scored, key=lambda c: (scored[c]["score"], -cands.index(c)))
    notes: list[str] = []
    if len(cands) > 1:
        notes.append(f"time column {tc!r} chosen among {cands} by monotonicity + regularity")

    s = df[tc].drop_nulls()
    if s.len() < 3:
        return TemporalShape("cross_sectional", time_col=tc, confidence=0.5, candidates=scored,
                             notes=[*notes, "time column has fewer than 3 non-null values"])
    t = epoch_us(s)
    cad = infer_cadence(t)
    mono = _monotonicity(t)
    dup_frac = cad.n_duplicates / t.size
    base = dict(time_col=tc, cadence=cad.cadence, regularity=cad.regularity,
                n_gaps=cad.n_gaps, n_duplicate_timestamps=cad.n_duplicates, monotonicity=mono,
                candidates=scored)

    # ---- panel: an entity column whose groups each form a regular series ----------------
    ent_cands = ([entity_col] if entity_col is not None
                 else (_entity_candidates(df, {tc}, policy)
                       if dup_frac > SERIES_MAX_DUP_FRACTION
                       else []))
    best: tuple[str, dict[str, float]] | None = None
    for e in ent_cands:
        st = _entity_stats(df, tc, e)
        scored[f"entity:{e}"] = st
        if best is None or st["score"] > best[1]["score"]:
            best = (e, st)
    # An explicit entity column still needs per-entity regularity (duplicate timestamps
    # within an entity are tolerated: the user chose the grouping); otherwise it is events.
    if best is not None and (best[1]["score"] >= PANEL_MIN_SCORE
                             or (entity_col is not None
                                 and best[1]["regularity"] >= SERIES_REGULARITY)):
        e, st = best
        step = st["step_us"]
        cadence = (_calendar_cadence(step) or format_duration(step)) if np.isfinite(step) \
            else None
        if entity_col is None:
            notes.append(f"entity column {e!r} detected (score {st['score']:.2f})")
        return TemporalShape("panel", time_col=tc, entity_col=e, cadence=cadence,
                             regularity=st["regularity"], n_gaps=int(st["n_gaps"]),
                             n_duplicate_timestamps=int(st["n_duplicates"]),
                             monotonicity=mono, confidence=float(np.clip(st["score"], 0, 1)),
                             n_entities=int(st["n_entities"]), candidates=scored, notes=notes)

    if entity_col is not None and best is not None:
        # An explicit entity column whose groups are not regular series: events per entity.
        st = best[1]
        notes.append(f"entity column {entity_col!r} given but its groups are not regular "
                     f"series (per-entity regularity {st['regularity']:.2f} < "
                     f"{SERIES_REGULARITY}); treated as events with entities")
        return TemporalShape("events", time_col=tc, entity_col=entity_col, cadence=None,
                             regularity=st["regularity"], n_gaps=cad.n_gaps,
                             n_duplicate_timestamps=cad.n_duplicates, monotonicity=mono,
                             confidence=float(np.clip(1.0 - st["score"], 0, 1)),
                             n_entities=int(st["n_entities"]), candidates=scored, notes=notes)

    # ---- single regular series -------------------------------------------------------------
    if dup_frac <= SERIES_MAX_DUP_FRACTION and cad.regularity >= SERIES_REGULARITY:
        conf = float(np.clip(cad.regularity * (1.0 - dup_frac), 0.0, 1.0))
        if mono < 0.99:
            notes.append("rows are not in time order; sort by the time column before modeling")
        return TemporalShape("series", confidence=conf, notes=notes, **base)  # type: ignore[arg-type]

    # ---- irregular: events if ordered, otherwise cross-sectional with dates ------------------
    if mono >= EVENTS_MIN_MONOTONICITY:
        if cad.regularity >= SERIES_REGULARITY:
            notes.append("regular cadence with repeated timestamps and no entity key: treated "
                         "as events (consider aggregating, or pass entity_col)")
        return TemporalShape("events", confidence=float(np.clip(mono, 0, 1)), notes=notes,
                             **base)  # type: ignore[arg-type]
    conf = float(np.clip(1.0 - max(0.0, mono - 0.5) * 2.5, 0.3, 1.0))
    notes.append("timestamps are irregular and rows are not in time order: dates are treated "
                 "as an ordinary column")
    return TemporalShape("cross_sectional", confidence=conf, notes=notes, **base)  # type: ignore[arg-type]
