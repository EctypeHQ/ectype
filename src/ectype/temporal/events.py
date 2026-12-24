"""Irregular event model (M21): timestamps, optional entities, categorical and numeric marks.

* **Calendar modulation**: an hour-of-day (24) and day-of-week (7) intensity profile, each kept
  only when a quasi-Poisson test (dispersion estimated from hourly / daily counts, so clustered
  processes do not trigger it) rejects a flat profile at ``p < 1e-4``. Profiles are shrunk
  towards 1 by ``policy.rare_cell_min`` pseudo-counts and rounded to 3 decimals. Event times are
  mapped to *operational time* ``tau(t) = int c(s) ds`` (``c`` = the profile, mean 1 over a
  week) before the interarrival model is fitted, and mapped back after simulation.
* **Interarrival process** (in operational time, chosen by AIC on the conditional likelihood of
  events 2..n): ``"poisson"`` (exponential gaps), ``"gamma"`` (gamma renewal) or ``"hawkes"``
  (univariate, exponential kernel ``alpha beta exp(-beta s)``: ``alpha`` is the branching
  ratio; MLE with an analytic gradient).
* **Entities** (optional): independent copies of the process; per-entity rate heterogeneity is a
  lognormal multiplier (log-rate SD by method of moments, Poisson noise subtracted); entity
  activity windows are stored as policy-coarsened quantiles (start offset and length fractions).
* **Marks**: every categorical mark gets a first-order transition matrix (categories pooled by
  ``min_category_support``; cells with fewer than ``rare_cell_min`` transitions are backed off
  to the marginal). Numeric marks get a marginal (``profiling.univariate.fit_marginal``) per
  state of the first categorical mark (the event type), pooled for rare states.

Generation (``TemporalRequest``): ``count_policy="natural"`` samples the count from the
intensity; ``"fixed"`` produces exactly ``n_rows`` events: the process is simulated until
``n_rows + 1`` events exist and the first ``n_rows`` are rescaled in time so the ``(n+1)``-th
lands on the window end (time rescaling). Output is deterministic for a given seed.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Any, ClassVar, cast

import numpy as np
import polars as pl
from scipy import optimize, special, stats

from ectype.errors import GenerationError, ProfilingError
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import (
    coarsen,
    coarsen_array,
    count_minimum,
    pool_categories,
    quantile_levels,
    rank_only,
    resolve_policy,
    stored_partition,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, ModelSpec
from ectype.models.base import MarginalModel, marginal_from_spec
from ectype.profiling.univariate import fit_marginal
from ectype.rng import stream
from ectype.temporal._counting import entities_counted
from ectype.temporal.contract import TemporalRequest, TimeUnit, time_index
from ectype.temporal.detect import DAY_US, epoch_us, is_temporal_dtype
from ectype.temporal.panel_parts import counted_sample
from ectype.temporal.regular import _cast_values, _iso, _parse_time
from ectype.types import LogicalType

SECTION_KIND = "events"
SECTION_FORMAT = 1
HOUR_US = 3_600_000_000
MIN_EVENTS = 20
CALENDAR_P = 1e-4
PROCESSES = ("poisson", "gamma", "hawkes")
#: a numeric mark gets its own marginal per event type only with at least this many events
MIN_STATE_EVENTS = 30
MAX_MARK_SAMPLE = 20_000
_EPOCH_MONDAY_OFFSET = 3     # 1970-01-01 was a Thursday (weekday 3 with Monday = 0)


# ---------------------------------------------------------------------------------------------
# Interarrival processes (times in normalised operational units)
# ---------------------------------------------------------------------------------------------


@dataclass
class Process:
    kind: str                      # "poisson" | "gamma" | "hawkes"
    params: dict[str, float]

    @property
    def rate(self) -> float:
        """Stationary event rate (per normalised unit)."""
        p = self.params
        if self.kind == "poisson":
            return p["rate"]
        if self.kind == "gamma":
            return 1.0 / (p["shape"] * p["scale"])
        return p["mu"] / max(1e-9, 1.0 - p["alpha"])

    @property
    def n_params(self) -> int:
        return {"poisson": 1, "gamma": 2, "hawkes": 3}[self.kind]


def _gaps(seqs: list[np.ndarray]) -> np.ndarray:
    g = [np.diff(s) for s in seqs if s.size > 1]
    return np.concatenate(g) if g else np.zeros(0)


def fit_poisson(seqs: list[np.ndarray]) -> tuple[Process, float]:
    g = _gaps(seqs)
    lam = g.size / max(float(g.sum()), 1e-300)
    ll = g.size * math.log(lam) - lam * float(g.sum())
    return Process("poisson", {"rate": lam}), ll


def fit_gamma(seqs: list[np.ndarray]) -> tuple[Process, float]:
    g = _gaps(seqs)
    g = g[g > 0]
    n, mean, mlog = g.size, float(g.mean()), float(np.mean(np.log(g)))

    def nll(lk: float) -> float:
        k = math.exp(lk)
        th = mean / k
        return -n * ((k - 1) * mlog - k * math.log(th) - special.gammaln(k) - k)

    res = optimize.minimize_scalar(nll, bounds=(-6.0, 6.0), method="bounded")
    k = math.exp(float(res.x))
    return Process("gamma", {"shape": k, "scale": mean / k}), -float(res.fun)


def hawkes_loglik(seqs: list[np.ndarray], mu: float, alpha: float, beta: float,
                  grad: bool = False) -> tuple[float, np.ndarray]:
    """Log-likelihood of events 2..n of each sequence given the first, on ``(t_1, t_n]``,
    and its gradient in ``(mu, alpha, beta)``."""
    ll, g_mu, g_a, g_b = 0.0, 0.0, 0.0, 0.0
    ab = alpha * beta
    exp = math.exp
    log = math.log
    for s in seqs:
        if s.size < 2:
            continue
        ts = s.tolist()
        t0, tn = ts[0], ts[-1]
        a_prev, b_prev = 0.0, 0.0     # A_i = sum_j e^{-beta dt}, B_i = sum_j dt e^{-beta dt}
        for i in range(1, len(ts)):
            d = ts[i] - ts[i - 1]
            e = exp(-beta * d)
            a_i = e * (1.0 + a_prev)
            b_i = e * (b_prev + d * (1.0 + a_prev))
            lam = mu + ab * a_i
            ll += log(lam)
            if grad:
                g_mu += 1.0 / lam
                g_a += beta * a_i / lam
                g_b += (alpha * a_i - ab * b_i) / lam
            a_prev, b_prev = a_i, b_i
        # compensator: mu (t_n - t_1) + alpha sum_j (1 - e^{-beta (t_n - t_j)})
        r = tn - s[:-1]
        er = np.exp(-beta * r)
        ll -= mu * (tn - t0) + alpha * float(np.sum(1.0 - er))
        if grad:
            g_mu -= tn - t0
            g_a -= float(np.sum(1.0 - er))
            g_b -= alpha * float(np.sum(r * er))
    return ll, np.array([g_mu, g_a, g_b])


def fit_hawkes(seqs: list[np.ndarray]) -> tuple[Process, float]:
    """MLE over ``(log mu, logit alpha, log beta)`` with L-BFGS-B."""
    g = _gaps(seqs)
    lam = g.size / max(float(g.sum()), 1e-300)

    def unpack(x: np.ndarray) -> tuple[float, float, float]:
        return math.exp(x[0]), 0.98 / (1 + math.exp(-x[1])), math.exp(x[2])

    def f(x: np.ndarray) -> tuple[float, np.ndarray]:
        mu, a, b = unpack(x)
        ll, gr = hawkes_loglik(seqs, mu, a, b, grad=True)
        da = a * (1 - a / 0.98)
        return -ll, -np.array([gr[0] * mu, gr[1] * da, gr[2] * b])

    best = None
    for a0, b0 in ((0.5, 5.0 * lam), (0.2, 1.0 * lam)):
        x0 = np.array([math.log(lam * (1 - a0)), math.log(a0 / (0.98 - a0)), math.log(b0)])
        res = optimize.minimize(f, x0, jac=True, method="L-BFGS-B",
                                bounds=[(math.log(lam) - 12, math.log(lam) + 3), (-9, 9),
                                        (math.log(lam) - 8, math.log(lam) + 9)],
                                options={"maxiter": 200})
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    mu, a, b = unpack(best.x)
    return Process("hawkes", {"mu": mu, "alpha": a, "beta": b}), -float(best.fun)


_FITTERS = {"poisson": fit_poisson, "gamma": fit_gamma, "hawkes": fit_hawkes}


def select_process(seqs: list[np.ndarray], processes: tuple[str, ...] = PROCESSES
                   ) -> tuple[Process, dict[str, float]]:
    """Fit each candidate and keep the lowest AIC."""
    aic: dict[str, float] = {}
    best: tuple[float, Process] | None = None
    for k in processes:
        proc, ll = _FITTERS[k](seqs)
        a = 2 * proc.n_params - 2 * ll
        aic[k] = a
        if best is None or a < best[0]:
            best = (a, proc)
    assert best is not None
    return best[1], aic


def simulate_process(proc: Process, u0: float, u1: float, rng: np.random.Generator) -> np.ndarray:
    """Event times of ``proc`` in ``[u0, u1)``, simulated from a burn-in before ``u0``."""
    p = proc.params
    span = max(0.0, u1 - u0)
    if proc.kind == "hawkes":
        mu, a, b = p["mu"], p["alpha"], p["beta"]
        burn = 20.0 / b / max(1e-3, 1 - a)
        lo = u0 - burn
        n_imm = int(stats.poisson.ppf(rng.random(), mu * (u1 - lo)))
        gen = np.sort(lo + (u1 - lo) * rng.random(n_imm))
        out = [gen]
        while gen.size:
            k = stats.poisson.ppf(rng.random(gen.size), a).astype(np.int64)
            if k.sum() == 0:
                break
            parents = np.repeat(gen, k)
            child = parents - np.log1p(-rng.random(parents.size)) / b
            gen = child[child < u1]
            out.append(gen)
        t = np.sort(np.concatenate(out))
        return t[t >= u0]
    mean = 1.0 / proc.rate
    burn = 20.0 * mean
    chunks: list[np.ndarray] = []
    pos = u0 - burn
    while pos < u1:
        m = int(1.2 * (u1 - pos) / mean) + 16
        uu = rng.random(m)
        if proc.kind == "poisson":
            g = -np.log1p(-uu) / p["rate"]
        else:
            g = stats.gamma.ppf(uu, p["shape"], scale=p["scale"])
        c = pos + np.cumsum(g)
        chunks.append(c)
        pos = float(c[-1])
    allt = np.concatenate(chunks) if chunks else np.zeros(0)
    return allt[(allt >= u0) & (allt < u0 + span)]


def simulate_fixed(proc: Process, u0: float, n: int, rng: np.random.Generator
                   ) -> tuple[np.ndarray, float]:
    """The first ``n`` events after ``u0`` and the time of the ``(n+1)``-th."""
    horizon = (n + 1) / proc.rate * 1.3 + 10.0 / proc.rate
    for _ in range(30):
        t = simulate_process(proc, u0, u0 + horizon, rng)
        if t.size >= n + 1:
            return t[:n], float(t[n])
        horizon *= 2.0
    raise GenerationError(f"could not simulate {n} events")  # pragma: no cover


# ---------------------------------------------------------------------------------------------
# Calendar profiles and operational time
# ---------------------------------------------------------------------------------------------


@dataclass
class Calendar:
    hour: np.ndarray | None = None       # (24,) relative intensity, mean 1
    dow: np.ndarray | None = None        # (7,) relative intensity (Monday = 0), mean 1
    time_zone: str | None = None
    norm: float = 1.0                    # makes the weekly mean of hour x dow equal 1

    @property
    def active(self) -> bool:
        return self.hour is not None or self.dow is not None

    def _hod_dow(self, us: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = pl.Series(us.astype(np.int64)).cast(pl.Datetime("us", "UTC"))
        if self.time_zone:
            s = s.dt.convert_time_zone(self.time_zone)
        return s.dt.hour().to_numpy().astype(np.int64), \
            (s.dt.weekday().to_numpy().astype(np.int64) - 1)

    def factor(self, us: np.ndarray) -> np.ndarray:
        h, d = self._hod_dow(us)
        out = np.ones(us.size)
        if self.hour is not None:
            out = out * self.hour[h]
        if self.dow is not None:
            out = out * self.dow[d]
        return out / self.norm

    def finalize(self) -> None:
        hh = self.hour if self.hour is not None else np.ones(24)
        dd = self.dow if self.dow is not None else np.ones(7)
        self.norm = float(np.mean(np.outer(dd, hh)))


class OpClock:
    """Piecewise-linear map between seconds since ``origin_us`` and operational seconds."""

    def __init__(self, cal: Calendar, origin_us: int, lo_s: float, hi_s: float) -> None:
        self.cal = cal
        self.origin = int(origin_us)
        if not cal.active:
            self.grid = None
            return
        h0 = (self.origin + int(math.floor(lo_s)) * 1_000_000) // HOUR_US - 1
        h1 = (self.origin + int(math.ceil(hi_s)) * 1_000_000) // HOUR_US + 2
        hours = np.arange(h0, h1 + 1, dtype=np.int64) * HOUR_US
        f = cal.factor(hours[:-1])
        self.grid = (hours - self.origin) / 1e6
        self.cum = np.concatenate([[0.0], np.cumsum(f * 3600.0)])
        self.cum -= np.interp(0.0, self.grid, self.cum)

    def to_op(self, s: np.ndarray) -> np.ndarray:
        if self.grid is None:
            return np.asarray(s, dtype=np.float64)
        return _interp_ext(s, self.grid, self.cum)

    def from_op(self, tau: np.ndarray) -> np.ndarray:
        if self.grid is None:
            return np.asarray(tau, dtype=np.float64)
        return _interp_ext(tau, self.cum, self.grid)


def _interp_ext(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """``np.interp`` with slope-1 extrapolation outside ``xp``."""
    x = np.asarray(x, dtype=np.float64)
    y = np.interp(x, xp, fp)
    y = np.where(x < xp[0], fp[0] + (x - xp[0]), y)
    return np.where(x > xp[-1], fp[-1] + (x - xp[-1]), y)


def fit_calendar(t_us: np.ndarray, lo_us: int, hi_us: int, *, hourly: bool,
                 policy: DisclosurePolicySpec, time_zone: str | None = None) -> tuple[
                     Calendar, dict[str, Any]]:
    """Hour-of-day / day-of-week profiles, kept only when significant (quasi-Poisson test)."""
    cal = Calendar(time_zone=time_zone)
    diag: dict[str, Any] = {}
    span_h = (hi_us - lo_us) / HOUR_US
    if t_us.size < 24 * policy.rare_cell_min or span_h < 48:
        cal.finalize()
        return cal, {"reason": "too few events or too short a window"}
    h0, h1 = lo_us // HOUR_US, hi_us // HOUR_US + 1
    slots = np.arange(h0, h1, dtype=np.int64)
    counts = np.bincount((t_us // HOUR_US - h0).astype(np.int64), minlength=slots.size)
    hod, dow = cal._hod_dow(slots * HOUR_US)
    for name, key, k, enabled in (("hour", hod, 24, hourly), ("dow", dow, 7, span_h >= 14 * 24)):
        if not enabled:
            continue
        c = np.bincount(key, weights=counts, minlength=k)
        if count_minimum(policy) > 1:
            # the events per hour (day) as a stored partition (ADR-0031): an hour with fewer
            # events than the minimum counts none, and decides neither profile nor test
            c = stored_partition(c, float(c.sum()), policy)
        e = np.bincount(key, minlength=k).astype(np.float64)       # exposure in slots
        rate = counts.sum() / slots.size
        exp_c = e * rate
        x2 = float(np.sum((c - exp_c) ** 2 / np.maximum(exp_c, 1e-12)))
        # dispersion of slot counts (hourly for the hour profile, daily for the weekday one)
        if name == "hour":
            unit = counts.astype(np.float64)
        else:
            day_idx = (slots - slots[0]) // 24
            unit = np.bincount(day_idx, weights=counts).astype(np.float64)
        prof_raw = np.where(e > 0, c / np.maximum(exp_c, 1e-12), 1.0)
        fitted = prof_raw[key] * rate if name == "hour" else None
        if fitted is not None:
            phi = float(np.sum((unit - fitted) ** 2 / np.maximum(fitted, 1e-12))
                        / max(1, unit.size - k))
        else:
            dw = np.bincount(day_idx, weights=prof_raw[key] * rate)
            phi = float(np.sum((unit - dw) ** 2 / np.maximum(dw, 1e-12))
                        / max(1, unit.size - k))
        phi = max(phi, 1.0)
        thr = float(stats.chi2.ppf(1 - CALENDAR_P, k - 1))
        sig = x2 / phi > thr
        diag[name] = {"chi2": coarsen(x2, policy), "dispersion": coarsen(phi, policy),
                      "threshold": coarsen(thr, policy), "significant": bool(sig)}
        if sig:
            # shrink towards flat with rare_cell_min pseudo-counts per bin
            m = (c + policy.rare_cell_min) / (exp_c + policy.rare_cell_min)
            m = m / (np.sum(m * e) / np.sum(e))
            prof = np.round(np.maximum(m, 1e-3), 3)
            setattr(cal, name, prof)
    cal.finalize()
    return cal, diag


# ---------------------------------------------------------------------------------------------
# Marks
# ---------------------------------------------------------------------------------------------


@dataclass
class CategoricalMark:
    labels: np.ndarray                   # str labels; "__other__" last if pooled
    marginal: np.ndarray                 # (k,)
    transition: np.ndarray               # (k, k) rows sum to 1
    dtype: str = "String"

    def simulate(self, seq_lengths: list[int], rng: np.random.Generator) -> list[np.ndarray]:
        k = self.labels.size
        cm = np.cumsum(self.marginal)
        ct = np.cumsum(self.transition, axis=1)
        n_seq = len(seq_lengths)
        lmax = max(seq_lengths) if seq_lengths else 0
        u = rng.random((n_seq, max(lmax, 1)))
        states = np.zeros((n_seq, max(lmax, 1)), dtype=np.int64)
        if lmax:
            states[:, 0] = np.minimum(np.searchsorted(cm, u[:, 0] * cm[-1], side="right"),
                                      k - 1)
            for j in range(1, lmax):
                rows = ct[states[:, j - 1]]
                states[:, j] = np.minimum((rows < (u[:, j] * rows[:, -1])[:, None]).sum(axis=1),
                                          k - 1)
        return [states[i, :n] for i, n in enumerate(seq_lengths)]


@dataclass
class NumericMark:
    by: str | None                       # categorical mark that selects the marginal
    pooled: MarginalModel
    per_state: dict[int, MarginalModel] = field(default_factory=dict)
    dtype: str = "Float64"


def transition_matrix(seqs: list[np.ndarray], k: int, marginal: np.ndarray,
                      rare_cell_min: int, *, by_sequence: bool = False
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Row-normalised transition probabilities with rare cells backed off to the marginal.

    Cells with fewer than ``rare_cell_min`` transitions keep no own probability: the row mass
    they held, when it is at least ``rare_cell_min`` transitions, is redistributed over them in
    proportion to the marginal; a smaller mass is dropped, so those cells get what they get
    when no transition goes there (ADR-0031). Rows with fewer than ``rare_cell_min``
    transitions in total become the marginal. With ``by_sequence`` (each sequence one privacy
    unit, ADR-0029) a cell also needs ``rare_cell_min`` sequences that make the transition, a
    row as many sequences that leave the state, and the redistributed mass as many sequences
    that make one of its transitions. Returns ``(P, counts)``.
    """
    cnt = np.zeros((k, k))
    seen = np.zeros((k, k))                    # sequences making each transition
    for s in seqs:
        if s.size > 1:
            np.add.at(cnt, (s[:-1], s[1:]), 1.0)
            if by_sequence:
                pairs = np.unique(s[:-1] * k + s[1:])
                seen[pairs // k, pairs % k] += 1.0
    leaving = np.zeros(k)
    if by_sequence:
        for s in seqs:
            if s.size > 1:
                leaving[np.unique(s[:-1])] += 1.0
    p = np.empty((k, k))
    for i in range(k):
        row = cnt[i]
        n = row.sum()
        if n < rare_cell_min or n == 0 or (by_sequence and leaving[i] < rare_cell_min):
            p[i] = marginal
            continue
        keep = row >= rare_cell_min
        if by_sequence:
            keep &= seen[i] >= rare_cell_min
        rest = n - row[keep].sum()
        out = np.where(keep, row, 0.0)
        held = rest >= rare_cell_min
        if held and by_sequence:
            rare = np.flatnonzero(~keep)
            held = sum(bool(np.isin(s[1:][s[:-1] == i], rare).any())
                       for s in seqs if s.size > 1) >= rare_cell_min
        if (~keep).any() and held:
            w = np.where(~keep, marginal, 0.0)
            out = out + (rest * w / w.sum() if w.sum() > 0 else 0.0)
        p[i] = out / out.sum()
    return p, cnt


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------


class EventModel:
    """Irregular events: calendar-modulated point process + entities + marks."""

    kind: ClassVar[str] = SECTION_KIND

    def __init__(self) -> None:
        self.time_col = ""
        self.entity_col: str | None = None
        self.entity_dtype = "String"
        self.mark_cols: list[str] = []
        self.time_kind = "datetime"
        self.time_unit: TimeUnit = "us"
        self.time_zone: str | None = None
        self.start: dt.date | dt.datetime | None = None
        self.end: dt.date | dt.datetime | None = None
        self.start_us = 0
        self.end_us = 0
        self.n_events = 0
        self.n_entities = 1
        self.scale_s = 1.0                   # normalised unit in operational seconds
        self.process = Process("poisson", {"rate": 1.0})
        self.calendar = Calendar()
        self.log_rate_sd = 0.0
        self.lifetime_levels = np.zeros(0)
        self.start_q = np.zeros(0)
        self.length_q = np.zeros(0)
        self.categorical: dict[str, CategoricalMark] = {}
        self.numeric: dict[str, NumericMark] = {}
        self.assumptions: list[str] = []
        self.diagnostics: dict[str, Any] = {}
        self.last_generation: dict[str, Any] = {}

    # -- fit -------------------------------------------------------------------------------
    def fit(self, df: pl.DataFrame, time_col: str, entity_col: str | None = None,
            mark_cols: list[str] | str | None = None,
            policy: DisclosurePolicySpec | str | None = None, seed: int = 0, *,
            processes: tuple[str, ...] = PROCESSES, calendar: str = "auto",
            count_entities: bool = False,
            calendar_policy: DisclosurePolicySpec | None = None) -> EventModel:
        """Fit on ``df``. ``calendar`` is ``"auto"`` (significance-tested profiles) or
        ``"off"``; ``processes`` restricts the interarrival candidates. ``count_entities``
        (ADR-0029, the entity is the privacy unit): the marks count entities, not events (a
        label, a value grid, a transition cell needs the policy's minimum of entities);
        ``calendar_policy`` is the policy of the calendar's shrinkage (a prior, not a
        threshold: the bounded policy then), the fit's policy by default."""
        pol = resolve_policy(policy)
        cal_pol = pol if calendar_policy is None else resolve_policy(calendar_policy)
        marks = [] if mark_cols is None else ([mark_cols] if isinstance(mark_cols, str)
                                              else list(mark_cols))
        if time_col not in df.columns:
            raise ProfilingError(f"time column {time_col!r} not found")
        if not is_temporal_dtype(df.schema[time_col]):
            raise ProfilingError(f"time column {time_col!r} must be pl.Date or pl.Datetime")
        if entity_col is not None and entity_col not in df.columns:
            raise ProfilingError(f"entity column {entity_col!r} not found")
        for c in marks:
            if c not in df.columns or c in (time_col, entity_col):
                raise ProfilingError(f"mark column {c!r} must be an existing non-key column")
        bad = [p for p in processes if p not in _FITTERS]
        if bad or not processes:
            raise ProfilingError(f"unknown interarrival processes {bad}; use {PROCESSES}")
        if calendar not in ("auto", "off"):
            raise ProfilingError(f"unknown calendar option {calendar!r}")
        self.time_col, self.entity_col, self.mark_cols = time_col, entity_col, marks
        tdt = df.schema[time_col]
        self.time_kind = "date" if tdt == pl.Date else "datetime"
        if isinstance(tdt, pl.Datetime):
            self.time_unit, self.time_zone = tdt.time_unit or "us", tdt.time_zone
        if entity_col is not None:
            self.entity_dtype = "Int64" if df.schema[entity_col].is_integer() else "String"

        d = df.filter(pl.col(time_col).is_not_null())
        if entity_col is not None:
            d = d.filter(pl.col(entity_col).is_not_null())
        if d.height < MIN_EVENTS:
            raise ProfilingError(f"too few events ({d.height} < {MIN_EVENTS})")
        t_us = epoch_us(d[time_col]).astype(np.float64)
        rng_j = stream(seed, "temporal", "events", "jitter")
        if self.time_kind == "date":
            t_us = t_us + rng_j.random(t_us.size) * DAY_US      # spread within the day
        ent = (d[entity_col].rank("dense").cast(pl.Int64).to_numpy() - 1
               if entity_col is not None else np.zeros(d.height, dtype=np.int64))
        order = np.lexsort((t_us, ent))
        t_us, ent = t_us[order], ent[order]
        d = d[order]
        # break exact ties (equal timestamps within an entity) inside the time resolution
        same = np.r_[False, (np.diff(t_us) == 0) & (np.diff(ent) == 0)]
        if same.any():
            pos = np.diff(t_us)[np.diff(t_us) > 0]
            # the spread follows the smallest positive gap; with a minimum above 1 that gap is
            # read by rank only (ADR-0031, R5: the m-th smallest), so that fewer close pairs
            # of events than the minimum do not set it
            res = (float(np.min(rank_only(pos, pol) if count_minimum(pol) > 1 else pos))
                   if pos.size else 1e6)
            t_us = t_us + np.where(same, rng_j.random(t_us.size) * min(res, 1e6) * 0.5, 0.0)
            order2 = np.lexsort((t_us, ent))
            t_us, ent, d = t_us[order2], ent[order2], d[order2]
        self.start, self.end = (cast("dt.date | dt.datetime", d[time_col].min()),
                                cast("dt.date | dt.datetime", d[time_col].max()))
        lo_us = int(np.floor(np.min(t_us)))
        hi_us = int(np.ceil(np.max(t_us)))
        m_cnt = count_minimum(pol)
        by_ent = entities_counted()
        if m_cnt > 1:
            # the window (ADR-0031): from the policy's m-th earliest event to its m-th latest
            # (with entities counted: from the time by which at least m entities have started
            # to the time after which at least that many end), so that fewer than the minimum
            # set neither end
            i_lo, i_hi = _window_rows(t_us, ent, m_cnt, entity_col is not None and by_ent)
            self.start = cast("dt.date | dt.datetime", d[time_col][i_lo])
            self.end = cast("dt.date | dt.datetime", d[time_col][i_hi])
            lo_us, hi_us = int(np.floor(t_us[i_lo])), int(np.ceil(t_us[i_hi]))
        if self.time_kind == "date":
            hi_us = int(epoch_us(pl.Series([self.end]))[0]) + DAY_US
        hi_us = max(hi_us, lo_us + 1)
        # the calendar is read from the events inside the window (ADR-0031: events before or
        # after it, of fewer entities than the minimum, set neither its slots nor its test)
        in_win = ((t_us >= lo_us) & (t_us <= hi_us) if m_cnt > 1
                  else np.ones(t_us.size, dtype=bool))
        self.start_us, self.end_us = lo_us, hi_us
        self.n_events = int(t_us.size)

        # ---- calendar ------------------------------------------------------------------
        if calendar == "auto":
            self.calendar, cal_diag = fit_calendar(
                t_us[in_win].astype(np.int64), lo_us, hi_us,
                hourly=self.time_kind == "datetime",
                policy=cal_pol, time_zone=self.time_zone)
        else:
            self.calendar, cal_diag = Calendar(), {"reason": "disabled"}
            self.calendar.finalize()
        clock = OpClock(self.calendar, lo_us, 0.0, (hi_us - lo_us) / 1e6)
        op = clock.to_op((t_us - lo_us) / 1e6)
        window_op = float(clock.to_op(np.array([(hi_us - lo_us) / 1e6]))[0])

        # ---- entities: activity windows and rate heterogeneity ------------------------
        n_ent = int(np.max(ent)) + 1
        self.n_entities = n_ent
        bounds = np.searchsorted(ent, np.arange(n_ent + 1))
        seqs = [op[bounds[i]: bounds[i + 1]] for i in range(n_ent)]
        if m_cnt > 1:
            # the gaps between events enter by rank only (ADR-0031, fourth form)
            seqs = _gaps_by_rank(seqs, pol)
        mult = np.ones(n_ent)
        self.log_rate_sd = 0.0
        if entity_col is not None and n_ent >= 3:
            # (ADR-0031, rows counted: an entity with fewer events than the policy's minimum
            # contributes no rate and no lifetime of its own; its gaps count where pooled)
            own = np.array([s.size >= (m_cnt if m_cnt > 1 and not by_ent else 1)
                            for s in seqs])
            ok = np.array([s.size >= 3 and s[-1] > s[0] for s in seqs]) & own
            if ok.sum() >= 3:
                nn = np.array([s.size - 1 for s in seqs], dtype=np.float64)
                lr = np.array([math.log(s.size - 1) - math.log(s[-1] - s[0]) if o else 0.0
                               for s, o in zip(seqs, ok, strict=True)])
                if m_cnt > 1 and by_ent:
                    # each entity's rate enters by rank only (ADR-0031, over entities)
                    lr[ok] = rank_only(lr[ok], pol)
                c = lr[ok].mean()
                var = float(np.var(lr[ok], ddof=1) - np.mean(1.0 / nn[ok]))
                if var > 0.01:
                    self.log_rate_sd = (coarsen(math.sqrt(var), pol) if m_cnt > 1
                                        else math.sqrt(var))
                    shrink = np.where(ok, var / (var + 1.0 / np.maximum(nn, 1)), 0.0)
                    mult = np.exp(shrink * (lr - c))
            s0 = np.array([s[0] for s in seqs])
            if m_cnt > 1:
                # an entity that starts before the window starts with it (ADR-0031)
                s0 = np.maximum(s0, 0.0)
            firsts = s0 / max(window_op, 1e-12)
            lens = np.array([s[-1] for s in seqs]) - s0
            lens = lens / np.maximum(window_op - s0, 1e-12)
            if m_cnt > 1 and not by_ent:
                # (ADR-0031, rows counted) an entity with the minimum of events counts one by
                # one, the others bin by bin as a stored count (``counted_sample``)
                firsts = counted_sample(np.clip(firsts, 0, 1), own, n_ent, pol)
                lens = counted_sample(np.clip(lens, 0, 1), own, n_ent, pol)
            else:
                firsts, lens = firsts[own], lens[own]
            if not (firsts.size and lens.size):
                firsts, lens = np.zeros(1), np.ones(1)
            lev = quantile_levels(int(min(firsts.size, lens.size)), pol)
            self.lifetime_levels = lev
            self.start_q = coarsen_array(np.quantile(np.clip(firsts, 0, 1), lev), pol)
            self.length_q = coarsen_array(np.quantile(np.clip(lens, 0, 1), lev), pol)
        # normalise: operational seconds per unit = mean gap (after rate multipliers)
        scaled = [s * m for s, m in zip(seqs, mult, strict=True)]
        g = _gaps(scaled)
        if g.size < MIN_EVENTS - 1:
            raise ProfilingError("too few within-entity interarrival gaps")
        self.scale_s = coarsen(float(g.mean()), pol)
        useqs = [s / self.scale_s for s in scaled]
        proc, aic = select_process(useqs, tuple(processes))
        self.process = Process(proc.kind, {k: coarsen(v, pol) for k, v in proc.params.items()})

        # ---- marks -----------------------------------------------------------------------
        self.categorical, self.numeric = {}, {}
        type_col: str | None = None
        type_codes: np.ndarray | None = None
        # (ADR-0029) the entity of every event, as a support: marks count entities
        sup = None
        if count_entities and entity_col is not None:
            from ectype.fingerprint.support import Support
            sup = Support(pol, units=ent)
            sup = sup if sup.counts_units else None
        for c in marks:
            if _is_categorical(d.schema[c]):
                cm, codes = _fit_categorical(d[c], bounds, pol, sup)
                self.categorical[c] = cm
                if type_col is None:
                    type_col, type_codes = c, codes
        for c in marks:
            if c in self.categorical:
                continue
            if not d.schema[c].is_numeric():
                raise ProfilingError(f"mark column {c!r} has unsupported dtype {d.schema[c]}")
            v = d[c].cast(pl.Float64).to_numpy()
            self.numeric[c] = self._fit_numeric(c, v, type_col, type_codes, str(d.schema[c]),
                                                pol, seed, sup)

        lam_s = self.process.rate / self.scale_s
        self.diagnostics = {
            "n_events": self.n_events, "n_entities": n_ent,
            "process_aic": {k: coarsen(v, pol) for k, v in aic.items()},
            "rate_per_second": coarsen(lam_s, pol),
            "calendar": cal_diag,
            "window_seconds": coarsen((hi_us - lo_us) / 1e6, pol),
        }
        self.assumptions = self._assumptions()
        return self

    def _fit_numeric(self, c: str, v: np.ndarray, type_col: str | None,
                     codes: np.ndarray | None, dtype: str, pol: DisclosurePolicySpec,
                     seed: int, sup: Any = None) -> NumericMark:
        schema = ColumnSchema(name=c, logical_type=LogicalType.CONTINUOUS,
                              physical_dtype="Float64")

        def fit(mask: np.ndarray, name: str | int) -> MarginalModel:
            r = stream(seed, "temporal", "events", "mark", c, name)
            x = v[mask]
            s = sup.take(mask) if sup is not None else None
            if x.size > MAX_MARK_SAMPLE:
                pick = np.sort(r.choice(x.size, MAX_MARK_SAMPLE, replace=False))
                x = x[pick]
                s = s.take(pick) if s is not None else None
            # (ADR-0029: with the entities as support, grids, values and bounds count them)
            return fit_marginal(x, schema, pol, r, support=s)[0]

        if not np.isfinite(v).any():
            raise ProfilingError(f"mark column {c!r} has no non-null values")
        pooled = fit(np.isfinite(v), "pooled")
        per: dict[int, MarginalModel] = {}
        if type_col is not None and codes is not None:
            need = max(MIN_STATE_EVENTS, 2 * pol.min_category_support)
            for k in range(self.categorical[type_col].labels.size):
                mask = (codes == k) & np.isfinite(v)
                if int(mask.sum()) >= need and (
                        sup is None or sup.unit_count(mask) >= pol.min_category_support):
                    per[k] = fit(mask, k)
        return NumericMark(type_col if per else None, pooled, per, dtype)

    def _assumptions(self) -> list[str]:
        out = [f"event arrivals follow a stationary {self.process.kind} process in calendar-"
               f"adjusted operational time"]
        if self.calendar.active:
            out.append("hour-of-day / day-of-week intensity profiles are assumed stable")
        if self.categorical:
            out.append("categorical marks follow first-order Markov chains within each "
                       "sequence")
        if self.n_entities > 1:
            out.append("entities are independent copies of the process with lognormal rate "
                       "multipliers; synthetic entities are new, not copies of source entities")
        return out

    # -- generate ----------------------------------------------------------------------------
    def _window(self, request: TemporalRequest) -> tuple[int, int | None]:
        """Window start and (optional) end in epoch microseconds."""
        def us(x: dt.date | dt.datetime) -> int:
            if isinstance(x, dt.datetime):
                s = pl.Series([x])
                if self.time_zone and x.tzinfo is None:
                    s = s.dt.replace_time_zone(self.time_zone)
                return int(epoch_us(s)[0])
            return int(epoch_us(pl.Series([x]))[0])

        def end_of(x: dt.date | dt.datetime) -> int:
            return us(x) + (DAY_US if self.time_kind == "date" or not isinstance(
                x, dt.datetime) else 0)

        if request.mode == "resample":
            s0 = us(request.start) if request.start is not None else self.start_us
        else:
            s0 = us(request.start) if request.start is not None else self.end_us
        if request.end is not None:
            return s0, end_of(request.end)
        if request.periods is not None:
            if request.freq is None:
                if request.mode == "resample":
                    return s0, s0 + (self.end_us - self.start_us)
                raise GenerationError("event generation with 'periods' needs 'freq' (or give "
                                      "'end')")
            base = dt.datetime(1970, 1, 1) + dt.timedelta(microseconds=s0)
            idx = time_index(base, request.freq, periods=request.periods + 1)
            return s0, int(epoch_us(idx)[-1])
        if request.mode == "resample":
            return s0, s0 + (self.end_us - self.start_us)
        if request.n_rows is not None:
            return s0, None
        raise GenerationError("new_period event generation needs 'end', 'periods' with "
                              "'freq', or a fixed 'n_rows'")   # pragma: no cover

    def generate(self, request: TemporalRequest, seed: int) -> pl.DataFrame:
        if self.n_events == 0:
            raise GenerationError("model is not fitted")
        # n_entities=None: as many entities as the source; without an entity column, one stream
        request = request.with_entities(
            self.n_entities if self.entity_col is not None else None,
            model="this event model")
        s0, s1 = self._window(request)
        if s1 is not None and s1 <= s0:
            raise GenerationError("the requested window is empty")
        fixed = request.count_policy == "fixed" and request.n_rows is not None
        if request.count_policy == "fixed" and request.n_rows is None and s1 is None:
            raise GenerationError("fixed event counts need n_rows")  # pragma: no cover
        # Without an entity column the fitted process is the aggregate stream of the whole table
        # (its rate already covers every source entity) and the output has no column to label
        # copies with: simulate that one stream. Superimposing ``n_entities`` copies of it
        # multiplied the natural event count by ``n_entities``.
        n_ent = int(request.n_entities or 1) if self.entity_col is not None else 1
        span_s = None if s1 is None else (s1 - s0) / 1e6
        # operational clock over a generous range around the window
        hi = span_s if span_s is not None else (request.n_rows or 1) * self.scale_s * 4.0 / max(
            self.process.rate, 1e-12) / n_ent + 86400.0
        clock = OpClock(self.calendar, s0, -86400.0 * 8, hi + 86400.0 * 8)
        w_op = None if span_s is None else float(clock.to_op(np.array([span_s]))[0])

        rs = stream(seed, "temporal", "events", "entities")
        z = special.ndtri(np.clip(rs.random(n_ent), 1e-12, 1 - 1e-12))
        sd = self.log_rate_sd
        mult = np.exp(sd * z - 0.5 * sd * sd) if sd > 0 else np.ones(n_ent)
        if not fixed and request.count_policy == "natural" and self.start_q.size \
                and n_ent > 1 and w_op is not None:
            ul = rs.random((n_ent, 2))
            sf = np.interp(ul[:, 0], self.lifetime_levels, self.start_q)
            lf = np.interp(ul[:, 1], self.lifetime_levels, self.length_q)
            a0 = sf * w_op
            a1 = a0 + lf * (w_op - a0)
        else:
            a0 = np.zeros(n_ent)
            a1 = np.full(n_ent, np.nan if w_op is None else w_op)
        # ``fixed`` implies ``request.n_rows is not None``; restated for the type checker
        per_ent = (request.n_rows // n_ent) if fixed and request.n_rows is not None else 0

        times: list[np.ndarray] = []
        for i in range(n_ent):
            rp = stream(seed, "temporal", "events", "process", i)
            m = mult[i]
            if fixed:
                u, u_next = simulate_fixed(self.process, 0.0, per_ent, rp)
                if w_op is not None:
                    u = u * ((w_op * m / self.scale_s) / u_next if u_next > 0 else 1.0)
                op = u * self.scale_s / m
            else:
                u = simulate_process(self.process, a0[i] * m / self.scale_s,
                                     a1[i] * m / self.scale_s, rp)
                op = u * self.scale_s / m
            times.append(clock.from_op(op))
        lengths = [t.size for t in times]
        n_tot = int(sum(lengths))
        sec = np.concatenate(times) if times else np.zeros(0)
        out_us = (s0 + np.round(sec * 1e6)).astype(np.int64)
        if s1 is not None:
            out_us = np.minimum(out_us, s1 - 1)
        cols: dict[str, Any] = {}
        ent_idx = np.repeat(np.arange(n_ent), lengths)
        if self.entity_col is not None:
            width = max(6, len(str(n_ent)))
            cols[self.entity_col] = (pl.Series(self.entity_col, ent_idx + 1, dtype=pl.Int64)
                                     if self.entity_dtype == "Int64" else
                                     pl.Series(self.entity_col,
                                               [f"entity_{k + 1:0{width}d}" for k in ent_idx],
                                               dtype=pl.String))
        ts = pl.Series(self.time_col, out_us).cast(pl.Datetime("us", "UTC" if self.time_zone
                                                               else None))
        if self.time_zone:
            ts = ts.dt.convert_time_zone(self.time_zone)
        if self.time_kind == "date":
            ts = ts.dt.date()
        else:
            ts = ts.dt.cast_time_unit(self.time_unit)
        cols[self.time_col] = ts

        states: dict[str, np.ndarray] = {}
        for c, cm in self.categorical.items():
            seqs = cm.simulate(lengths, stream(seed, "temporal", "events", "mark", c))
            codes = np.concatenate(seqs) if seqs else np.zeros(0, dtype=np.int64)
            states[c] = codes
            cols[c] = _labels_to_series(c, cm.labels[codes] if codes.size else
                                        np.zeros(0, dtype=str), cm.dtype)
        for c, nm in self.numeric.items():
            u = np.clip(stream(seed, "temporal", "events", "mark", c).random(n_tot), 1e-12,
                        1 - 1e-12)
            v = nm.pooled.ppf(u) if n_tot else np.zeros(0)
            if nm.by is not None and n_tot:
                st = states[nm.by]
                for k, mm in nm.per_state.items():
                    sel = st == k
                    if sel.any():
                        v[sel] = mm.ppf(u[sel])
            cols[c] = _cast_values(v, nm.dtype, c)
        order = [c for c in ([self.entity_col] if self.entity_col else []) + [self.time_col]
                 + self.mark_cols if c in cols]
        self.last_generation = {"mode": request.mode, "n_rows": n_tot, "n_entities": n_ent,
                                "requested_entities": request.n_entities,
                                "count_policy": "fixed" if fixed else "natural",
                                "window_seconds": span_s}
        return pl.DataFrame({c: cols[c] for c in order})

    # -- serialisation -----------------------------------------------------------------------
    def to_section(self, store: ArrayStore, prefix: str = "temporal.") -> dict[str, Any]:
        cat = {}
        for c, cm in self.categorical.items():
            cat[c] = {"dtype": cm.dtype,
                      "labels": store.put(f"{prefix}{c}.labels", cm.labels.astype(str)),
                      "marginal": store.put(f"{prefix}{c}.marginal", cm.marginal),
                      "transition": store.put(f"{prefix}{c}.transition", cm.transition)}
        num = {}
        for c, nm in self.numeric.items():
            num[c] = {"dtype": nm.dtype, "by": nm.by,
                      "pooled": nm.pooled.to_spec(store, f"{prefix}{c}.pooled.")
                      .model_dump(mode="json"),
                      "per_state": {str(k): m.to_spec(store, f"{prefix}{c}.state{k}.")
                                    .model_dump(mode="json") for k, m in nm.per_state.items()}}
        cal = self.calendar
        return {
            "kind": SECTION_KIND, "format": SECTION_FORMAT, "enabled": True,
            "time_col": self.time_col, "entity_col": self.entity_col,
            "entity_dtype": self.entity_dtype,
            "time_dtype": {"kind": self.time_kind, "time_unit": self.time_unit,
                           "time_zone": self.time_zone},
            "start": _iso(self.start), "end": _iso(self.end),
            "window_us": [int(self.start_us), int(self.end_us)],
            "n_events": self.n_events, "n_entities": self.n_entities,
            "mark_cols": list(self.mark_cols),
            "process": {"kind": self.process.kind, "params": dict(self.process.params),
                        "unit_seconds": self.scale_s},
            "calendar": {"hour": None if cal.hour is None else [float(x) for x in cal.hour],
                         "dow": None if cal.dow is None else [float(x) for x in cal.dow]},
            "entities": {"log_rate_sd": self.log_rate_sd,
                         "lifetimes": None if not self.start_q.size else {
                             "levels": store.put(f"{prefix}lifetimes.levels",
                                                 self.lifetime_levels),
                             "start_fraction": store.put(f"{prefix}lifetimes.start_fraction",
                                                         self.start_q),
                             "length_fraction": store.put(
                                 f"{prefix}lifetimes.length_fraction", self.length_q)}},
            "marks": {"categorical": cat, "numeric": num},
            "assumptions": list(self.assumptions),
            "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def from_section(cls, section: dict[str, Any], store: ArrayStore) -> EventModel:
        if section.get("kind") != SECTION_KIND:
            raise GenerationError(f"not a {SECTION_KIND} section: kind={section.get('kind')!r}")
        if int(section.get("format", 0)) > SECTION_FORMAT:
            raise GenerationError(f"unsupported {SECTION_KIND} section format "
                                  f"{section.get('format')}")
        m = cls()
        m.time_col = str(section["time_col"])
        m.entity_col = section.get("entity_col")
        m.entity_dtype = str(section.get("entity_dtype", "String"))
        td = section["time_dtype"]
        m.time_kind, m.time_unit, m.time_zone = td["kind"], td["time_unit"], td["time_zone"]
        m.start = _parse_time(section["start"], m.time_kind)
        m.end = _parse_time(section["end"], m.time_kind)
        m.start_us, m.end_us = (int(x) for x in section["window_us"])
        m.n_events, m.n_entities = int(section["n_events"]), int(section["n_entities"])
        m.mark_cols = [str(c) for c in section.get("mark_cols", [])]
        pr = section["process"]
        m.process = Process(str(pr["kind"]), {k: float(v) for k, v in pr["params"].items()})
        m.scale_s = float(pr["unit_seconds"])
        cal = section.get("calendar") or {}
        m.calendar = Calendar(
            hour=None if cal.get("hour") is None else np.asarray(cal["hour"], dtype=float),
            dow=None if cal.get("dow") is None else np.asarray(cal["dow"], dtype=float),
            time_zone=m.time_zone)
        m.calendar.finalize()
        en = section.get("entities") or {}
        m.log_rate_sd = float(en.get("log_rate_sd", 0.0))
        lt = en.get("lifetimes")
        if lt:
            m.lifetime_levels = np.asarray(store.get(lt["levels"]), dtype=np.float64)
            m.start_q = np.asarray(store.get(lt["start_fraction"]), dtype=np.float64)
            m.length_q = np.asarray(store.get(lt["length_fraction"]), dtype=np.float64)
        mk = section.get("marks") or {}
        for c, cs in (mk.get("categorical") or {}).items():
            labels = np.asarray(store.get(cs["labels"])).astype(str)
            m.categorical[c] = CategoricalMark(
                labels, np.asarray(store.get(cs["marginal"]), dtype=np.float64),
                np.asarray(store.get(cs["transition"]), dtype=np.float64).reshape(
                    labels.size, labels.size), str(cs.get("dtype", "String")))
        for c, ns in (mk.get("numeric") or {}).items():
            m.numeric[c] = NumericMark(
                ns.get("by"), marginal_from_spec(ModelSpec.model_validate(ns["pooled"]), store),
                {int(k): marginal_from_spec(ModelSpec.model_validate(v), store)
                 for k, v in (ns.get("per_state") or {}).items()},
                str(ns.get("dtype", "Float64")))
        m.assumptions = [str(a) for a in section.get("assumptions", [])]
        m.diagnostics = dict(section.get("diagnostics", {}))
        return m


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _window_rows(t_us: np.ndarray, ent: np.ndarray, m: int,
                 by_entity: bool) -> tuple[int, int]:
    """Rows of the window's first and last time (ADR-0031): the ``m``-th earliest first event
    of an entity and the ``m``-th latest last event (with ``by_entity``; else the ``m``-th
    earliest and latest event), held within the middle when there are fewer."""
    if by_entity:
        cuts = np.flatnonzero(np.r_[True, np.diff(ent) != 0])
        lasts = np.r_[cuts[1:] - 1, ent.size - 1]
        firsts = cuts
    else:
        firsts = lasts = np.arange(t_us.size)
    fo = firsts[np.argsort(t_us[firsts], kind="stable")]
    lo_ = lasts[np.argsort(t_us[lasts], kind="stable")]
    i = min(m - 1, (fo.size - 1) // 2)
    j = max(lo_.size - m, (lo_.size - 1) // 2)
    a, b = int(fo[i]), int(lo_[j])
    return (a, b) if t_us[a] < t_us[b] else (int(fo[0]), int(lo_[-1]))


def _gaps_by_rank(seqs: list[np.ndarray], policy: DisclosurePolicySpec) -> list[np.ndarray]:
    """The sequences rebuilt with the gaps through ``rank_only``, around their middle event
    (so that a far first or last event is brought in towards the others)."""
    g = [np.diff(s) for s in seqs]
    allg = np.concatenate([x for x in g if x.size]) if any(x.size for x in g) else np.zeros(0)
    if not allg.size:
        return seqs
    ranked = rank_only(allg, policy)
    out, pos = [], 0
    for s, x in zip(seqs, g, strict=True):
        if x.size:
            c = np.r_[0.0, np.cumsum(ranked[pos: pos + x.size])]
            a = (s.size - 1) // 2
            out.append(s[a] + (c - c[a]))
            pos += x.size
        else:
            out.append(s)
    return out


def _is_categorical(dtype: pl.DataType) -> bool:
    return dtype in (pl.String, pl.Categorical, pl.Boolean) or isinstance(dtype, pl.Enum)


def _fit_categorical(s: pl.Series, bounds: np.ndarray, pol: DisclosurePolicySpec,
                     sup: Any = None) -> tuple[CategoricalMark, np.ndarray]:
    dtype = "Boolean" if s.dtype == pl.Boolean else (
        "Categorical" if s.dtype == pl.Categorical or isinstance(s.dtype, pl.Enum)
        else "String")
    lab = s.cast(pl.String).fill_null("__null__")
    vc = lab.value_counts(sort=True, name="__n__")
    if sup is not None:
        # (ADR-0029) a label is kept only when the minimum of entities hold it
        labels, counts, _ = sup.pool_categories(vc[lab.name].to_numpy().astype(str),
                                                vc["__n__"].to_numpy(),
                                                row_labels=lab.to_numpy().astype(str))
    else:
        labels, counts, _ = pool_categories(vc[lab.name].to_numpy().astype(str),
                                            vc["__n__"].to_numpy(), pol)
    index = {str(v): i for i, v in enumerate(labels.tolist())}
    # a pool too small to be stored has no "__other__" (ADR-0031): its events count as the
    # most frequent label (labels are ordered by count)
    other = index.get("__other__", 0)
    codes = np.array([index.get(x, other) for x in lab.to_list()], dtype=np.int64)
    k = labels.size
    raw = np.bincount(codes, minlength=k).astype(np.float64)
    # the label counts as a partition of the events (ADR-0031)
    raw = stored_partition(raw, raw.sum(), pol)
    marginal = raw / raw.sum()
    seqs = [codes[bounds[i]: bounds[i + 1]] for i in range(bounds.size - 1)]
    p, _ = transition_matrix(seqs, k, marginal, pol.rare_cell_min, by_sequence=sup is not None)
    p = coarsen_array(p, pol)
    p = p / p.sum(axis=1, keepdims=True)
    marginal = coarsen_array(marginal, pol)
    return CategoricalMark(labels, marginal / marginal.sum(), p, dtype), codes


def _labels_to_series(name: str, labels: np.ndarray, dtype: str) -> pl.Series:
    s = pl.Series(name, labels.astype(str).tolist(), dtype=pl.String)
    s = s.set(s == "__null__", None) if s.len() else s
    if dtype == "Boolean":
        return (s == "true").alias(name)
    if dtype == "Categorical":
        return s.cast(pl.Categorical)
    return s


__all__ = ["Calendar", "CategoricalMark", "EventModel", "NumericMark", "OpClock", "Process",
           "fit_calendar", "fit_gamma", "fit_hawkes", "fit_poisson", "hawkes_loglik",
           "select_process", "simulate_fixed", "simulate_process", "transition_matrix"]
