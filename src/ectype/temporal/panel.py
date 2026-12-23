"""Regular panel model (M20): many entities, each a regular series.

For value column ``y``, entity ``i`` and cadence step ``t`` (counted from the training start)::

    y_it = G(t) + a_i + b_i (t - m_i) + (s_i - 1) S(t) + r_it
    G(t) = mu + beta t + S(t) + level(regime(t))

* **Global component** ``G``: estimated on the composition-adjusted time effects of a two-way
  fixed-effects decomposition (``y_it = alpha_i + delta_t``), as a linear trend, a Fourier
  seasonal profile ``S`` (periods supplied or detected by FFT) and **regimes**: level shifts at
  changepoints found by greedy binary segmentation of the mean (a step regressor is added while
  its SSE reduction beats a BIC-type penalty inflated for residual autocorrelation).
* **Entity deviations** ``theta_i = (a_i, b_i, s_i)`` per value column (intercept at the
  entity's own mid-life ``m_i``, slope, seasonal amplitude scale) are estimated per entity and
  summarised as a **multivariate normal** (mean + covariance, with the per-entity sampling
  covariance subtracted, method-of-moments style). Per-entity values are never stored.
* **Residual** ``r_it``: pooled AR(p) (``p <= 7`` by AIC) with innovations from a fitted
  marginal; optionally GARCH(1,1) volatility (Gaussian quasi-MLE, kept only when it beats
  constant variance by AIC). Several value columns share a Gaussian innovation copula; lagged
  cross-correlations of the residuals are stored as statistical diagnostics (not causal).
* **Lifetimes**: policy-coarsened quantiles of the start offset (fraction of the window) and the
  length (fraction of the remaining window).

Generation creates ``request.n_entities`` (default ``None``: as many as the source) *new*
entities with regenerated ids, drawing their parameters from the stored distribution. With
``count_policy="fixed"`` every entity spans the whole window (``periods x n_entities`` rows);
with ``"natural"`` lifetimes are sampled.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, cast

import numpy as np
import polars as pl
from scipy import optimize, signal, special

from ectype.errors import GenerationError, ProfilingError
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import (
    clip_bounds,
    coarsen,
    coarsen_array,
    count_minimum,
    few,
    rank_only,
    resolve_policy,
    stored_count,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, ModelSpec
from ectype.models.base import MarginalModel, marginal_from_spec
from ectype.models.copulas import GaussianCopula
from ectype.profiling.univariate import fit_marginal
from ectype.rng import stream
from ectype.temporal._counting import entities_counted
from ectype.temporal.contract import TemporalRequest
from ectype.temporal.detect import (
    KNOWN_PERIODS,
    _calendar_cadence,
    detect_periods,
    duration_us,
    epoch_us,
    format_duration,
    is_calendar,
    is_temporal_dtype,
    whole_fractions,
)
from ectype.temporal.panel_parts import (
    DEVIATION_WIDEN,
    EFFECT_TRUNCATION,
    MAX_NEGATIVE_SHARE,
    MIN_LEVEL_HISTORY,
    MIN_TREND_HISTORY,
    NOISE_SCALE_MIN_SD,
    StateSpec,
    ar_inflation,
    choose_scale,
    counted_entities,
    discrete_state,
    discrete_state_by_rule,
    dl_tau2,
    entity_clip_bounds,
    entity_guard_bounds,
    entity_rank_only,
    exposure_rows,
    few_in_panel,
    guard_bounds,
    hard_bounds,
    is_whole,
    lifetime_summary,
    mean_sampling_var,
    outage_mask,
    panel_window,
    rows_rank_only,
    rows_window,
    safe_log,
    shrunk_effects,
)
from ectype.temporal.regular import (
    MAX_AR_ORDER,
    RegularSeriesModel,
    _cast_values,
    _choose_k,
    _iso,
    _lstsq,
    _parse_time,
    fourier_basis,
)
from ectype.types import LogicalType

SECTION_KIND = "panel"
#: 2: the robust model of ADR-0026 (format 1: engines up to 0.1.1, still read)
SECTION_FORMAT = 2
MIN_STEPS = 12
MIN_ENTITIES = 3
MAX_REGIMES = 6
MAX_INNOVATION_SAMPLE = 20_000
#: a GARCH fit must beat constant variance by this much AIC to be enabled
GARCH_MIN_AIC_GAIN = 2.0
#: GARCH persistence (alpha + beta) is fitted and generated at most at this value
GARCH_MAX_PERSISTENCE = 0.95
#: a whole-number column whose stored upper bound is at most this is a small count, rounded
#: at random (``floor(y + U)``) rather than to the nearest whole number
SMALL_COUNT_MAX = 50.0
#: parts of the robust model switched off, for measurement only (``benchmarks/panels/
#: membership.py``): "log_scale", "level_guard", "hard_bounds", "truncation", "moment_ar"
ABLATIONS: set[str] = set()
#: the AR recursion is kept with every root inside this modulus
AR_MAX_ROOT = 0.98


@dataclass
class Regime:
    start_step: float
    level: float          # added to the global component from ``start_step`` on


@dataclass
class GlobalComponent:
    intercept: float
    slope: float
    seasonal: list[tuple[float, np.ndarray]] = field(default_factory=list)   # (period, Kx2)
    regimes: list[Regime] = field(default_factory=list)

    def seasonal_part(self, t: np.ndarray) -> np.ndarray:
        out = np.zeros(np.shape(t), dtype=np.float64)
        for p, c in self.seasonal:
            out = out + fourier_basis(t, p, c.shape[0]) @ c.reshape(-1)
        return out

    def level(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        out = np.zeros_like(t)
        for r in self.regimes:
            out = np.where(t >= r.start_step - 1e-9, r.level, out)
        return out

    def __call__(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        return self.intercept + self.slope * t + self.seasonal_part(t) + self.level(t)


@dataclass
class Garch:
    omega: float
    alpha: float
    beta: float

    @property
    def unconditional(self) -> float:
        return self.omega / max(1e-12, 1.0 - self.alpha - self.beta)


@dataclass
class ResidualModel:
    phi: np.ndarray
    innovation: MarginalModel
    garch: Garch | None = None
    dtype: str = "Float64"
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------
# Building blocks (public for tests)
# ---------------------------------------------------------------------------------------------


def detect_level_shifts(y: np.ndarray, base: np.ndarray | None = None, *,
                        max_changepoints: int = MAX_REGIMES - 1,
                        min_segment: int | None = None,
                        penalty: float | None = None,
                        weights: np.ndarray | None = None) -> list[int]:
    """Changepoints in the mean of ``y`` (step indices where a new level starts).

    Greedy binary segmentation: on top of the regressors ``base`` (default: intercept + linear
    trend) repeatedly add the step regressor ``1[t >= tau]`` that reduces the SSE most, while
    the reduction exceeds ``penalty * sigma^2``. ``sigma^2`` is the current residual variance
    and the default penalty ``3 log n`` is inflated by ``(1 + rho) / (1 - rho)`` for lag-1
    residual autocorrelation ``rho`` (AR noise otherwise produces spurious shifts).
    ``weights`` (e.g. the number of entities behind each point) give weighted least squares.
    """
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    t = np.arange(n, dtype=np.float64)
    x = np.column_stack([np.ones(n), t]) if base is None else np.asarray(base, dtype=np.float64)
    sw = (np.ones(n) if weights is None
          else np.sqrt(np.asarray(weights, dtype=np.float64) / np.mean(weights)))
    y, x = y * sw, x * sw[:, None]
    seg = max(3, int(0.05 * n)) if min_segment is None else int(min_segment)
    if n < 2 * seg + 2:
        return []
    cps: list[int] = []
    beta, _ = _lstsq(x, y)
    for _ in range(max_changepoints):
        resid = y - x @ beta
        # SSE reduction of every candidate step, from the residualised step regressors
        q, _ = np.linalg.qr(x)
        best: tuple[float, int] | None = None
        for tau in range(seg, n - seg + 1):
            if any(abs(tau - c) < seg for c in cps):
                continue
            z = (t >= tau).astype(np.float64) * sw
            z = z - q @ (q.T @ z)
            zz = float(z @ z)
            if zz <= 1e-9:
                continue
            gain = float(z @ resid) ** 2 / zz
            if best is None or gain > best[0]:
                best = (gain, tau)
        if best is None:
            break
        # noise level and autocorrelation judged on the residual *with* the candidate step
        # (an unmodelled shift would otherwise inflate both)
        x_new = np.column_stack([x, (t >= best[1]).astype(np.float64) * sw])
        b_new, sse_new = _lstsq(x_new, y)
        r_new = y - x_new @ b_new
        sig2 = sse_new / max(1, n - x_new.shape[1])
        rho = _lag1(r_new)
        pen = (3.0 * math.log(n) if penalty is None else penalty) * (1 + rho) / (1 - rho)
        if best[0] < pen * sig2:
            break
        cps.append(best[1])
        x, beta = x_new, b_new
    return sorted(cps)


def _lag1(r: np.ndarray) -> float:
    a, b = r[1:], r[:-1]
    den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    rho = float(np.sum(a * b)) / den if den > 0 else 0.0
    return float(np.clip(rho if math.isfinite(rho) else 0.0, 0.0, 0.95))


def fit_garch(e: np.ndarray, *, max_persistence: float = 0.999,
              holdout: float = 0.0) -> tuple[Garch | None, dict[str, float]]:
    """GARCH(1,1) by Gaussian quasi-MLE on the rows of ``e`` (entities x time, NaN = missing).

    Returns ``(garch or None, {"aic_constant", "aic_garch", ...})``; the GARCH model is
    returned only if it beats constant variance by :data:`GARCH_MIN_AIC_GAIN` AIC points.
    ``max_persistence`` bounds ``alpha + beta``. With ``holdout > 0`` the model is fitted on
    the first ``1 - holdout`` of the periods and must also give the held-out periods a higher
    Gaussian likelihood than constant variance (``nll_holdout_*`` in the diagnostics).
    """
    e = np.atleast_2d(np.asarray(e, dtype=np.float64))
    if holdout > 0:
        cut = int(round(e.shape[1] * (1 - holdout)))
        if cut < 20 or e.shape[1] - cut < 10:
            return None, {}
        g, diag = fit_garch(e[:, :cut], max_persistence=max_persistence)
        if g is None:
            return None, diag
        v = float(np.nanmean(e[:, :cut] ** 2))
        sd = garch_filter(e, g)[:, cut:]
        ho = e[:, cut:]
        ok = np.isfinite(ho)
        nll_g = float(np.sum(np.log(sd[ok] ** 2) + ho[ok] ** 2 / sd[ok] ** 2))
        nll_c = float(np.sum(math.log(v) + ho[ok] ** 2 / v))
        diag = {**diag, "nll_holdout_garch": 0.5 * nll_g, "nll_holdout_constant": 0.5 * nll_c}
        if nll_g >= nll_c:
            return None, diag
        g_full, d_full = fit_garch(e, max_persistence=max_persistence)
        return g_full, {**d_full, "nll_holdout_garch": 0.5 * nll_g,
                        "nll_holdout_constant": 0.5 * nll_c}
    ok = np.isfinite(e)
    n = int(ok.sum())
    if n < 100:
        return None, {}
    v = float(np.mean(e[ok] ** 2))
    if v <= 0:
        return None, {}
    nll_c = 0.5 * n * (math.log(2 * math.pi * v) + 1.0)
    e2 = np.where(ok, e ** 2, np.nan)
    first = np.argmax(ok, axis=1)

    def nll(x: np.ndarray) -> float:
        om = v * math.exp(x[0])
        pers = max_persistence / (1 + math.exp(-x[1]))
        share = 1 / (1 + math.exp(-x[2]))
        a, b = pers * share, pers * (1 - share)
        s2 = np.full(e.shape[0], v)
        tot = 0.0
        for k in range(e.shape[1]):
            col = e2[:, k]
            m = np.isfinite(col)
            if k > 0:
                prev = e2[:, k - 1]
                prev = np.where(np.isfinite(prev), prev, s2)
                s2 = np.where(first < k, om + a * prev + b * s2, v)
            if m.any():
                ss = s2[m]
                tot += float(np.sum(np.log(ss) + col[m] / ss))
        return 0.5 * (tot + n * math.log(2 * math.pi))

    x0 = np.array([math.log(0.05), math.log(0.95 / 0.049), math.log(0.05 / 0.95)])
    res = optimize.minimize(nll, x0, method="L-BFGS-B",
                            bounds=[(-12, 3), (-6, 9), (-8, 6)],
                            options={"maxiter": 200})
    pers = max_persistence / (1 + math.exp(-res.x[1]))
    share = 1 / (1 + math.exp(-res.x[2]))
    g = Garch(v * math.exp(res.x[0]), pers * share, pers * (1 - share))
    aic_c, aic_g = 2 * nll_c + 2, 2 * float(res.fun) + 6
    diag = {"aic_constant": aic_c, "aic_garch": aic_g}
    return (g if aic_g < aic_c - GARCH_MIN_AIC_GAIN else None), diag


def garch_filter(e: np.ndarray, g: Garch) -> np.ndarray:
    """Conditional standard deviations of ``e`` (rows = entities, NaN = missing)."""
    e2 = e ** 2
    s2 = np.full(e.shape[0], g.unconditional)
    first = np.argmax(np.isfinite(e), axis=1)
    out = np.empty_like(e)
    for k in range(e.shape[1]):
        if k > 0:
            prev = np.where(np.isfinite(e2[:, k - 1]), e2[:, k - 1], s2)
            s2 = np.where(first < k, g.omega + g.alpha * prev + g.beta * s2, g.unconditional)
        out[:, k] = np.sqrt(s2)
    return out


def _lagged(r: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(r, np.nan)
    out[:, k:] = r[:, : r.shape[1] - k]
    return out


def fit_pooled_ar(r: np.ndarray, max_order: int = MAX_AR_ORDER) -> tuple[np.ndarray,
                                                                        dict[str, float]]:
    """AR(p) shared by all entities (rows of ``r``), ``p`` by AIC on a common sample."""
    max_order = int(min(max_order, max(0, r.shape[1] // 4)))
    lags = [_lagged(r, k) for k in range(1, max_order + 1)]
    ok = np.isfinite(r)
    for lg in lags:
        ok &= np.isfinite(lg)
    m = int(ok.sum())
    if m < 20:
        return np.zeros(0), {}
    y = r[ok]
    xl = np.column_stack([lg[ok] for lg in lags]) if lags else np.zeros((m, 0))
    best: tuple[float, np.ndarray] | None = None
    aic: dict[str, float] = {}
    for p in range(0, max_order + 1):
        if p == 0:
            phi, sse = np.zeros(0), float(np.sum(y ** 2))
        else:
            phi, sse = _lstsq(xl[:, :p], y)
        a = m * math.log(max(sse, 1e-300) / m) + 2 * p
        aic[str(p)] = a
        if best is None or a < best[0] - 1e-9:
            best = (a, phi)
    assert best is not None
    return _stationary_bound(best[1]), aic


def _ar_innovations(r: np.ndarray, phi: np.ndarray) -> np.ndarray:
    out = r.copy()
    for k, c in enumerate(phi, start=1):
        out = out - c * _lagged(r, k)
    return out


def _psd(c: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    c = 0.5 * (c + c.T)
    w, v = np.linalg.eigh(c)
    w = np.maximum(w, floor * max(1.0, float(np.max(np.abs(w))) if w.size else 1.0))
    return (v * w) @ v.T


def _sqrtm(c: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(0.5 * (c + c.T))
    return v * np.sqrt(np.maximum(w, 0.0))


def _mean(c: str) -> pl.Expr:
    """The mean of column ``c`` over a group's filled cells, as their sum over their count
    (null where none is filled, as polars' mean gives). Not polars' grouped mean: that adds a
    group's rows in an order that changes from call to call, at any thread count, so the
    average of duplicate rows differed in its last bits from fit to fit."""
    x = pl.col(c).cast(pl.Float64)
    return pl.when(x.count() > 0).then(x.sum() / x.count()).alias(c)


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------


@dataclass
class ColumnPlan:
    """How one value column is modelled (ADR-0026): a continuous ``series`` on a ``log`` or
    ``identity`` scale, or a discrete ``state``."""

    name: str
    kind: str = "series"                 # "series" | "state"
    dtype: str = "Float64"
    whole: bool = False
    scale: str = "identity"              # "log" | "identity"
    offset: float = 0.0
    lower: float | None = None           # a bound the output keeps (0 for non-negative)
    state: StateSpec | None = None
    exposure: str | None = None          # state column whose ratio to its dominant scales it
    evidence: dict[str, Any] = field(default_factory=dict)
    bounds: list[float | None] = field(default_factory=lambda: [None, None])   # hard limits

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "dtype": self.dtype, "whole": self.whole,
                "scale": self.scale, "offset": self.offset, "lower": self.lower,
                "state": None if self.state is None else self.state.to_dict(),
                "exposure": self.exposure, "evidence": dict(self.evidence),
                "bounds": list(self.bounds)}

    @classmethod
    def from_dict(cls, name: str, d: dict[str, Any]) -> ColumnPlan:
        st = d.get("state")
        return cls(name, str(d.get("kind", "series")), str(d.get("dtype", "Float64")),
                   bool(d.get("whole", False)), str(d.get("scale", "identity")),
                   float(d.get("offset", 0.0)),
                   None if d.get("lower") is None else float(d["lower"]),
                   None if not st else StateSpec.from_dict(st), d.get("exposure"),
                   dict(d.get("evidence", {})),
                   [None if b is None else float(b) for b in (d.get("bounds") or [None, None])])

    def to_model(self, y: np.ndarray) -> np.ndarray:
        return safe_log(y, self.offset) if self.scale == "log" else y

    def from_model(self, x: np.ndarray) -> np.ndarray:
        return np.exp(np.minimum(x, 700.0)) - self.offset if self.scale == "log" else x


class PanelModel:
    """Hierarchical panel: global trend/seasonality/regimes + entity-level distribution.

    ``section_format`` 2 (this engine) is the robust model of ADR-0026; a section of format 1
    (engines up to 0.1.1) loads and generates with its own model and the generation guards of
    ADR-0026 (stationary AR, bounded GARCH persistence and innovations, whole numbers, stored
    range)."""

    kind: ClassVar[str] = SECTION_KIND

    def __init__(self) -> None:
        self.section_format = SECTION_FORMAT
        self.time_col = ""
        self.entity_col = ""
        self.entity_dtype = "String"
        self.value_cols: list[str] = []
        self.clock = RegularSeriesModel()     # used for its cadence/time-index helpers only
        self.n_steps = 0
        self.n_entities = 0
        self.periods: list[float] = []
        self.global_: dict[str, GlobalComponent] = {}
        self.param_names: list[str] = []
        self.effect_mean = np.zeros(0)
        self.effect_cov = np.zeros((0, 0))
        self.seasonal_scale = False
        self.entity_trend = False
        self.drift_bound: dict[str, float] = {}
        self.residual: dict[str, ResidualModel] = {}
        self.copula: GaussianCopula | None = None
        self.lifetime_levels = np.zeros(0)
        self.start_q = np.zeros(0)
        self.length_q = np.zeros(0)
        self.lifetimes: dict[str, Any] = {}
        self.gap_rate = 0.0
        self.plans: dict[str, ColumnPlan] = {}
        self.innovation_bounds: dict[str, tuple[float, float]] = {}
        self.innovation_scale: dict[str, float] = {}
        self.deviation_bounds: dict[str, tuple[float, float]] = {}
        self.ranges: dict[str, tuple[float | None, float | None]] = {}
        self.lagged_xcorr: dict[str, list[float]] = {}
        self.assumptions: list[str] = []
        self.diagnostics: dict[str, Any] = {}
        self.last_generation: dict[str, Any] = {}
        #: the rows the continuous model was fitted on (outage and partial periods blanked),
        #: for the validation targets of the pipeline; never serialised
        self.fit_frame: pl.DataFrame | None = None
        #: one row per (entity, period) of the window as the model reads it (ADR-0031: rows
        #: off the cadence and outside the window left out, values by rank where the rule
        #: says so), for the temporal targets of the pipeline; never serialised
        self.clean_frame: pl.DataFrame | None = None
        #: the table's row count (treated as known), the total of stored row counts
        self.source_rows = 0

    # convenience accessors ---------------------------------------------------------------
    @property
    def cadence(self) -> str:
        return self.clock.cadence

    @property
    def start(self) -> dt.date | dt.datetime | None:
        return self.clock.start

    @property
    def end(self) -> dt.date | dt.datetime | None:
        return self.clock.end

    @property
    def series_cols(self) -> list[str]:
        return [c for c in self.value_cols
                if c not in self.plans or self.plans[c].kind == "series"]

    # -- fit -------------------------------------------------------------------------------
    def fit(self, df: pl.DataFrame, time_col: str, entity_col: str, value_cols: list[str] | str,
            policy: DisclosurePolicySpec | str | None = None, seed: int = 0, *,
            periods: list[float] | None = None, max_periods: int = 2,
            max_changepoints: int = MAX_REGIMES - 1, volatility: str = "off",
            entity_trend: bool = False,
            schemas: dict[str, ColumnSchema] | None = None) -> PanelModel:
        """Fit on a long panel ``df``.

        ``volatility``: ``"off"`` (default) or ``"auto"`` (GARCH(1,1) with persistence at most
        ``GARCH_MAX_PERSISTENCE``, kept only when it beats constant variance by AIC *and* on
        the last 30% of the periods held out). ``entity_trend``: give every entity a slope of
        its own (shrunk, from entities with a long enough history, its drift bounded by what
        the source's entities show); off by default. ``schemas``: the fingerprint's column
        schemas (whole-number-ness, stored range); inferred from the data when absent."""
        pol = resolve_policy(policy)
        cols = [value_cols] if isinstance(value_cols, str) else list(value_cols)
        for c, what in ((time_col, "time"), (entity_col, "entity")):
            if c not in df.columns:
                raise ProfilingError(f"{what} column {c!r} not found")
        if not is_temporal_dtype(df.schema[time_col]):
            raise ProfilingError(f"time column {time_col!r} must be pl.Date or pl.Datetime")
        if not cols:
            raise ProfilingError("at least one value column is required")
        for c in cols:
            if c not in df.columns or not df.schema[c].is_numeric():
                raise ProfilingError(f"value column {c!r} must be an existing numeric column")
        if volatility not in ("auto", "off"):
            raise ProfilingError(f"unknown volatility option {volatility!r}")
        schemas = dict(schemas or {})
        self.time_col, self.entity_col, self.value_cols = time_col, entity_col, cols
        self.entity_dtype = "Int64" if df.schema[entity_col].is_integer() else "String"
        self.entity_trend = bool(entity_trend)

        # ---- grid ----------------------------------------------------------------------
        d0 = (df.select([entity_col, time_col, *cols])
              .filter(pl.col(time_col).is_not_null() & pl.col(entity_col).is_not_null())
              .group_by([entity_col, time_col])
              .agg([_mean(c) for c in cols])
              .sort([entity_col, time_col]))
        m_cnt = count_minimum(pol)
        #: (ADR-0031) whether entities are counted as well as rows: the internal switch,
        #: off (rows) at every level of this release
        by_ent = entities_counted()
        self.source_rows = int(df.height)
        tus = epoch_us(d0[time_col])
        ent_codes = d0[entity_col].rank("dense").cast(pl.Int64).to_numpy() - 1
        diffs = np.diff(tus)[np.diff(ent_codes) == 0]
        diffs = diffs[diffs > 0]
        if diffs.size < MIN_STEPS:
            raise ProfilingError("too few within-entity time steps for a panel model")
        step = float(np.median(diffs))
        tdt = df.schema[time_col]
        ck = self.clock
        ck.time_kind = "date" if tdt == pl.Date else "datetime"
        if isinstance(tdt, pl.Datetime):
            ck.time_unit, ck.time_zone = tdt.time_unit or "us", tdt.time_zone
        ck.cadence = _calendar_cadence(step) or format_duration(step)
        if m_cnt > 1:
            # rows off the cadence (ADR-0031): fewer than the policy's minimum (with entities
            # counted, or rows of fewer entities) are left out (as missing periods); more stop
            # the fit, as before
            off = _off_cadence(tus, ck.cadence)
            if off.any() and few(int(off.sum()), pol) and (not by_ent or few(
                    int(np.unique(ent_codes[off]).size), pol)):
                d0 = d0.filter(pl.Series(~off))
        ck.start, ck.end = (cast("dt.date | dt.datetime", d0[time_col].min()),
                            cast("dt.date | dt.datetime", d0[time_col].max()))
        steps_f = ck._steps(d0[time_col])
        steps = np.round(steps_f).astype(np.int64)
        if np.max(np.abs(steps_f - steps)) > 0.1:
            raise ProfilingError(f"timestamps are not aligned to the cadence {ck.cadence!r}")
        if m_cnt > 1 and not by_ent:
            # the window (ADR-0031, rows counted): from the period of the m-th earliest row to
            # that of the m-th latest; rows before and after it are left out, so that fewer
            # rows than the minimum set neither its first nor its last period
            win = rows_window(steps, pol)
            if win is None:
                raise ProfilingError(
                    f"fewer than {2 * m_cnt} rows: under the {pol.profile!r} disclosure "
                    f"policy a panel needs at least twice the policy's minimum of rows (its "
                    f"window runs from the period of the {m_cnt}-th earliest row to that of "
                    f"the {m_cnt}-th latest)")
            if win != (0, int(np.max(steps))):
                d0 = d0.filter(pl.Series((steps >= win[0]) & (steps <= win[1])))
                ck.start, ck.end = (cast("dt.date | dt.datetime", d0[time_col].min()),
                                    cast("dt.date | dt.datetime", d0[time_col].max()))
                steps = np.round(ck._steps(d0[time_col])).astype(np.int64)
        if m_cnt > 1 and by_ent:
            # the window (ADR-0031, entities counted): the periods in which at least the
            # policy's minimum of entities are alive; rows before and after it are left out,
            # so that fewer entities than the minimum set neither its first nor its last period
            ec = d0[entity_col].rank("dense").cast(pl.Int64).to_numpy() - 1
            t_all = int(np.max(steps)) + 1
            f0 = np.full(int(ec.max()) + 1, t_all, dtype=np.int64)
            l0 = np.full(int(ec.max()) + 1, -1, dtype=np.int64)
            np.minimum.at(f0, ec, steps)
            np.maximum.at(l0, ec, steps)
            win = panel_window(f0, l0, t_all, pol)
            if win is None:
                raise ProfilingError(
                    f"no period has at least {m_cnt} entities alive at once: under the "
                    f"{pol.profile!r} disclosure policy a panel needs that many (fewer "
                    f"entities than the policy's minimum decide nothing that is stored)")
            if win != (0, t_all - 1):
                d0 = d0.filter(pl.Series((steps >= win[0]) & (steps <= win[1])))
                ck.start, ck.end = (cast("dt.date | dt.datetime", d0[time_col].min()),
                                    cast("dt.date | dt.datetime", d0[time_col].max()))
                steps = np.round(ck._steps(d0[time_col])).astype(np.int64)
        ent_codes = d0[entity_col].rank("dense").cast(pl.Int64).to_numpy() - 1
        n_ent = int(ent_codes.max()) + 1
        T = int(np.max(steps)) + 1
        if T < MIN_STEPS or n_ent < MIN_ENTITIES:
            raise ProfilingError(f"panel too small: {T} steps, {n_ent} entities (need >= "
                                 f"{MIN_STEPS} steps and >= {MIN_ENTITIES} entities)")
        ck.n_steps = T
        self.n_steps, self.n_entities = T, n_ent
        Y = np.full((len(cols), n_ent, T), np.nan)
        for j, c in enumerate(cols):
            Y[j, ent_codes, steps] = d0[c].to_numpy()
        states_pre: dict[str, StateSpec] = {}
        if m_cnt > 1:
            # the fourth form of ADR-0031: the m - 1 most extreme values of a column on each
            # side, over the panel's rows, enter by rank only (with entities counted, first
            # the m - 1 entities of the most extreme level and spread on each side); everything
            # below is fitted on these values. A discrete state is decided first, on its
            # values as they are, and left as it is: it is counted, not measured (its rare
            # values are pooled, not piled on a kept one)
            for j, c in enumerate(cols):
                yj = Y[j]
                ok = np.isfinite(yj)
                sch = schemas.get(c)
                whole_j = bool(df.schema[c].is_integer() or (sch is not None and (
                    sch.integer_valued or sch.logical_type == LogicalType.DISCRETE))
                    or is_whole(yj[ok]))
                st = discrete_state_by_rule(
                    yj[ok], whole_j, pol, np.nonzero(ok)[0] if by_ent else None,
                    stored_count(int(ok.sum()), self.source_rows, pol))
                if st is not None:
                    states_pre[c] = st
                    continue
                if not by_ent:
                    Y[j] = rows_rank_only(yj, pol)
                    continue
                neg = ok & (yj < 0)
                signed = (not few_in_panel(neg, pol)
                          and float(neg.sum()) > MAX_NEGATIVE_SHARE * float(ok.sum()))
                dec = (0 if df.schema[c].is_integer() or (sch is not None and sch.integer_valued)
                       else (sch.decimals if sch is not None else None))
                Y[j] = rows_rank_only(entity_rank_only(yj, signed, pol, dec), pol)
            d0 = d0.with_columns([pl.Series(c, Y[j, ent_codes, steps]).fill_nan(None)
                                  for j, c in enumerate(cols)])
        self.clean_frame = d0
        present = np.isfinite(Y).any(axis=0)
        first = np.argmax(present, axis=1)
        last = T - 1 - np.argmax(present[:, ::-1], axis=1)
        t = np.arange(T, dtype=np.float64)
        m_sup = max(1, pol.min_category_support)
        # (ADR-0031, rows counted) an entity with fewer rows than the policy's minimum
        # contributes no value of its own (level, spread, slope, lag-1) to a statistic over
        # entities; its rows still count where rows are pooled. A count over entities keeps
        # the form 0.3.0 gave it, over the counted entities: an entity with the minimum of
        # rows or more counts one by one, the others as one group by the stored-count rule on
        # their number (``counted_entities``, never one by one); a stored count has the
        # counted entities as its total (``n_counted``), so that short entities fewer than
        # the minimum move nothing but ``n_entities``
        rows_cnt = m_cnt > 1 and not by_ent
        own = (present.sum(axis=1) >= m_cnt if rows_cnt else np.ones(n_ent, dtype=bool))
        n_counted = (counted_entities(np.ones(n_ent, dtype=bool), own, n_ent, pol)
                     if rows_cnt else n_ent)

        def exact(prop: np.ndarray) -> int:
            """A count 0.3.0 stored as it is, over the counted entities."""
            return (min(counted_entities(prop, own, n_ent, pol), n_counted) if rows_cnt
                    else int(np.sum(prop)))

        def counted(prop: np.ndarray) -> int:
            """A count 0.3.0 guarded (``fewer than m``): a stored count."""
            return stored_count(exact(prop), n_counted, pol)

        # ---- what each column is (ADR-0026, sections 1, 2 and 4) -----------------------
        self.plans = {}
        for j, c in enumerate(cols):
            sch = schemas.get(c)
            vals = Y[j][np.isfinite(Y[j])]
            whole = bool(df.schema[c].is_integer() or (sch is not None and (
                sch.integer_valued or sch.logical_type == LogicalType.DISCRETE))
                or is_whole(vals))
            plan = ColumnPlan(c, dtype=str(df.schema[c]), whole=whole)
            # (ADR-0031: decided above on the values as they are, shares over the stored count
            # of the rows, the table's rows treated as known)
            plan.state = (states_pre.get(c) if m_cnt > 1
                          else discrete_state(vals, whole, pol))
            if plan.state is not None:
                plan.kind = "state"
            if sch is not None and m_cnt <= 1:
                self.ranges[c] = (sch.min_value, sch.max_value)
            elif vals.size:
                # (ADR-0031: the bounds of the values the model reads, at least the minimum
                # of rows beyond each, so that no entity of an extreme level sets them)
                lo, hi = (entity_clip_bounds(Y[j], pol) if m_cnt > 1 and by_ent
                          else clip_bounds(vals, pol))
                self.ranges[c] = (lo, hi)
            self.plans[c] = plan
        series = [c for c in cols if self.plans[c].kind == "series"]
        states = [c for c in cols if self.plans[c].kind == "state"]
        if not series:
            raise ProfilingError("no value column varies like a series (every one is a "
                                 "discrete state); nothing for the panel model to fit")
        excluded = np.zeros((n_ent, T), dtype=bool)
        outage_info: dict[str, Any] = {}
        for c in series:
            j = cols.index(c)
            sch = schemas.get(c)
            unit = 1.0 if self.plans[c].whole else (
                10.0 ** -sch.decimals if sch is not None and sch.decimals is not None
                else math.inf)
            mask, info = outage_mask(Y[j], unit)
            if info["periods"] and m_cnt > 1 and few_in_panel(mask, pol):
                # outages of fewer rows or entities than the minimum are none (ADR-0031):
                # their rows are values
                mask, info = np.zeros_like(mask), {"periods": 0, "entities": 0, "runs": 0}
            if info["periods"]:
                if rows_cnt:
                    # numpy 2.4's stub types any(axis=1) as a scalar or an array (2.5's: an
                    # array, where this ignore is unused; warn_unused_ignores is off)
                    info = {**info, "entities": counted(mask.any(axis=1))}  # type: ignore[arg-type]
                outage_info[c] = info
                excluded |= mask
        exposure_info: dict[str, Any] = {}
        for c in series:
            j = cols.index(c)
            for s in states:
                spec = self.plans[s].state
                assert spec is not None
                part = exposure_rows(Y[j], Y[cols.index(s)], spec, excluded,
                                     pol if m_cnt > 1 else None)
                if part is not None:
                    self.plans[c].exposure = s
                    exposure_info[c] = {"column": s, "periods": int(part.sum())}
                    excluded = excluded | part
                    break
        X = np.full((len(series), n_ent, T), np.nan)
        for k, c in enumerate(series):
            y = np.where(excluded, np.nan, Y[cols.index(c)])
            plan = self.plans[c]
            plan.scale, plan.offset, plan.evidence = choose_scale(y, plan.whole, pol)
            if "log_scale" in ABLATIONS:
                plan.scale, plan.offset = "identity", 0.0
            plan.offset = coarsen(plan.offset, pol)
            v = y[np.isfinite(y)]
            if v.size and (float(v.min()) >= 0 or (
                    m_cnt > 1 and few_in_panel(np.isfinite(y) & (y < 0), pol))):
                plan.lower = 0.0
            rlo, rhi = self.ranges.get(c, (None, None))
            hb = (hard_bounds(v, rlo, rhi, pol,
                              np.nonzero(np.isfinite(y))[0] if m_cnt > 1 and by_ent else None)
                  if "hard_bounds" not in ABLATIONS else (None, None))
            plan.bounds = [hb[0], hb[1]]
            X[k] = plan.to_model(y)
        # the frame of fitted rows, for the validation targets
        fit_cols: dict[str, Any] = {entity_col: d0[entity_col], time_col: d0[time_col]}
        ex_rows = excluded[ent_codes, steps]
        for c in cols:
            v = d0[c].to_numpy().astype(np.float64)
            fit_cols[c] = np.where(ex_rows & (self.plans[c].kind == "series"), np.nan, v)
        self.fit_frame = pl.DataFrame(fit_cols).with_columns(
            [pl.col(c).fill_nan(None) for c in cols])

        # ---- global time effects (two-way fixed effects) -------------------------------
        # (ADR-0031, rows counted) a slope of its own in the time effects is a quantity of
        # one entity: an entity with fewer rows than the minimum gets none
        min_slope = max(8, m_cnt) if rows_cnt else 8
        deltas = np.stack([_time_effects(X[k], min_slope_rows=min_slope,
                                         policy=pol if m_cnt > 1 and by_ent else None)
                           for k in range(len(series))])
        if periods is not None:
            per = sorted(float(p) for p in periods)
        else:
            found: set[float] = set()
            for k in range(len(series)):
                found.update(detect_periods(
                    deltas[k], cadence=ck.cadence, max_periods=max_periods, min_rows=m_cnt,
                    without=lambda k=k: _less_rows(  # type: ignore[misc]
                        X[k], deltas[k], min_slope,
                        pol if m_cnt > 1 and by_ent else None)))
            per = []
            for p in sorted(found):
                if not per or p > 1.05 * per[-1]:
                    per.append(p)
            per = whole_fractions(per[:max_periods], T, ck.cadence)
        per = [p for p in per if 2.0 <= p < T / 2.0]
        self.periods = [coarsen(p, pol) for p in per]
        for k, c in enumerate(series):
            w = np.maximum(np.isfinite(X[k]).sum(axis=0), 0.5).astype(np.float64)
            self.global_[c] = self._fit_global(t, deltas[k], self.periods, pol,
                                               max_changepoints, w)

        # ---- entity levels (and slopes): shrunk, short histories down-weighted ----------
        U = np.stack([X[k] - self.global_[c](t)[None, :] for k, c in enumerate(series)])
        n_obs = np.isfinite(U).sum(axis=2)                       # (k, entities)
        n_min = n_obs.min(axis=0)
        level_ok = (n_min >= MIN_LEVEL_HISTORY) & own
        with np.errstate(all="ignore"):
            a = np.nanmean(U, axis=2)                            # (k, entities)
        E = U - a[:, :, None]
        long_ok = n_min >= 8
        if rows_cnt and not exact(long_ok):
            # (ADR-0031, rows counted) whether any entity is long enough for the moment fit
            # of the variance and the simulated length is a count over the counted entities:
            # entities with fewer rows than the minimum count only as a group, so that they
            # neither make a fit exist nor choose the estimate; their rows still pool when an
            # entity with the minimum of rows is long
            long_ok = np.zeros_like(long_ok)
        s2 = np.array([float(np.nanmean(E[k][long_ok] ** 2)) if long_ok.any() else
                       float(np.nanmean(E[k] ** 2)) for k in range(len(series))])
        rho = np.array([_pooled_lag1(E[k][long_ok]) for k in range(len(series))])
        if int(level_ok.sum()) < MIN_ENTITIES:
            raise ProfilingError(f"only {int(level_ok.sum())} entities have "
                                 f">= {MIN_LEVEL_HISTORY} periods to estimate entity levels")
        av = a[:, level_ok].T
        # the sampling variance of an entity mean is that of the noise process generation
        # uses (the AR(1) by moments, section 5), so that the spread of the generated entity
        # means is the source's: the between-entity variance plus that sampling variance,
        # subtracted once here and added once by the simulated noise
        vv = np.column_stack([
            _ar1_mean_var(*_moment_ar1(np.where(long_ok[:, None], E[k], np.nan),
                                       stationary=True), n_obs[k, level_ok])
            if long_ok.any() else mean_sampling_var(s2[k], rho[k], n_obs[k, level_ok])
            for k in range(len(series))])
        names = [f"{c}.level" for c in series]
        # entity noise scale (log within-entity sd): kept for an identity-scale column when it
        # varies across entities by more than NOISE_SCALE_MIN_SD (an additive column whose
        # noise grows with the entity's size, such as profit by branch); estimated on entities with 8 or more
        # periods, with the sampling variance of a log sd of autocorrelated values
        with np.errstate(all="ignore"):
            ls = 0.5 * np.log(np.nanmean(E ** 2, axis=2) * n_obs / np.maximum(n_obs - 1, 1))
        lv = np.stack([np.where(long_ok, (1 + rho[k] ** 2) / (1 - rho[k] ** 2)
                                / (2 * np.maximum(n_obs[k] - 1, 1)), 1e6)
                       for k in range(len(series))])
        ls = np.where(long_ok[None, :] & np.isfinite(ls), ls, np.nan)
        noise_cols: list[int] = []
        for k in range(len(series)):
            if self.plans[series[k]].scale == "log":
                continue          # on a log scale the noise is already relative to the level
            okk = np.isfinite(ls[k]) & level_ok
            if okk.sum() >= max(MIN_ENTITIES, m_sup):
                tau2_k, _ = dl_tau2(ls[k, okk], lv[k, okk])
                if math.sqrt(tau2_k) >= NOISE_SCALE_MIN_SD:
                    noise_cols.append(k)
        if noise_cols:
            fill = np.nanmean(ls, axis=1)
            lsf = np.where(np.isfinite(ls), ls, fill[:, None])
            av = np.column_stack([av, lsf[noise_cols][:, level_ok].T])
            vv = np.column_stack([vv, lv[noise_cols][:, level_ok].T])
            names += [f"{series[k]}.noise" for k in noise_cols]
        mu, cov = shrunk_effects(av, vv)
        # a spread between entities is a statement about the entities: stored only when at
        # least min_category_support of them have levels (ADR-0026, privacy); otherwise every
        # generated entity gets the pooled mean level
        spread_stored = int(level_ok.sum()) >= m_sup
        if not spread_stored:
            cov = np.zeros_like(cov)
        slope_mu = np.zeros(0)
        slope_cov = np.zeros((0, 0))
        min_trend = max(MIN_TREND_HISTORY, T // 4)
        trend_ok = (n_min >= min_trend) & own
        self.drift_bound = {}
        if self.entity_trend and int(trend_ok.sum()) >= 2 * m_sup:
            mids = 0.5 * (first + last)
            bs, bv, drift = [], [], []
            for k in range(len(series)):
                bk, vk, dk = [], [], []
                for i in np.flatnonzero(trend_ok):
                    e = E[k, i]
                    ok = np.isfinite(e)
                    tc = t[ok] - mids[i]
                    stt = float(np.sum(tc ** 2))
                    b = float(np.sum(tc * e[ok]) / stt) if stt > 0 else 0.0
                    bk.append(b)
                    vk.append(s2[k] * ar_inflation(rho[k]) / max(stt, 1e-12))
                    dk.append(abs(b) * 0.5 * (last[i] - first[i]))
                bs.append(bk)
                bv.append(vk)
                drift.append(dk)
            bsa = np.asarray(bs).T
            if m_cnt > 1 and by_ent:
                bsa = np.column_stack([rank_only(bsa[:, q], pol) for q in range(bsa.shape[1])])
            slope_mu, slope_cov = shrunk_effects(bsa, np.asarray(bv).T)
            for k, c in enumerate(series):
                self.drift_bound[c] = coarsen(float(clip_bounds(np.asarray(drift[k]),
                                                                pol)[1]), pol)
                # residuals around each entity's own slope
                for i in np.flatnonzero(trend_ok):
                    E[k, i] = E[k, i] - bs[k][list(np.flatnonzero(trend_ok)).index(i)] * (
                        t - mids[i])
            names += [f"{c}.slope" for c in series]
        elif self.entity_trend:
            self.entity_trend = False
        for pos, k in enumerate(noise_cols):
            centre = mu[len(series) + pos]
            fac = np.where(np.isfinite(ls[k]), np.exp(ls[k] - centre), 1.0)
            E[k] = E[k] / fac[:, None]
            s2[k] = float(np.nanmean(E[k][long_ok] ** 2))
        mean = np.r_[mu, slope_mu]
        full = np.zeros((mean.size, mean.size))
        full[: mu.size, : mu.size] = cov
        if slope_mu.size:
            full[mu.size:, mu.size:] = slope_cov
        self.param_names = names
        self.effect_mean = coarsen_array(mean, pol)
        self.effect_cov = coarsen_array(_psd(full, floor=0.0), pol)
        self.seasonal_scale = False

        # ---- residual process (stationary AR, bounded innovations) --------------------
        innov_std: dict[str, np.ndarray] = {}
        self.residual, self.innovation_bounds, self.deviation_bounds = {}, {}, {}
        for k, c in enumerate(series):
            r = np.where(long_ok[:, None], E[k], np.nan)
            phi_ls, aic = fit_pooled_ar(r)
            # AR(1) by moments of what an entity shows over its own history: its variance
            # around its own mean and the variance of its period-to-period change (ADR-0026,
            # section 5); the AIC orders of the pooled least-squares fit are diagnostics
            phi_m, w_target = _moment_ar1(r)
            phi = np.array([coarsen(phi_m, pol)]) if phi_m > 0 else np.zeros(0)
            if "moment_ar" in ABLATIONS:
                phi = _stationary_bound(coarsen_array(phi_ls, pol)) if phi_ls.size else phi_ls
            e = _ar_innovations(r, phi)
            g, gdiag = fit_garch(e, max_persistence=GARCH_MAX_PERSISTENCE,
                                 holdout=0.3) if volatility == "auto" else (None, {})
            if g is not None:
                g = Garch(coarsen(g.omega, pol), coarsen(g.alpha, pol), coarsen(g.beta, pol))
                z = e / garch_filter(e, g)
            else:
                z = e
            innov_std[c] = z
            vals = z[np.isfinite(z)]
            if m_cnt > 1 and by_ent:
                # (ADR-0031: at least the minimum of rows and of entities beyond each)
                self.innovation_bounds[c] = entity_guard_bounds(z, pol)
                self.deviation_bounds[c] = entity_guard_bounds(E[k], pol, DEVIATION_WIDEN)
            else:
                self.innovation_bounds[c] = guard_bounds(vals, pol)
                self.deviation_bounds[c] = guard_bounds(E[k][np.isfinite(E[k])], pol,
                                                        DEVIATION_WIDEN)
            rng = stream(seed, "temporal", "panel", "innovation", c)
            if vals.size > MAX_INNOVATION_SAMPLE:
                vals = vals[np.sort(rng.choice(vals.size, MAX_INNOVATION_SAMPLE,
                                                replace=False))]
            col_schema = ColumnSchema(name=f"{c}__innovation",
                                      logical_type=LogicalType.CONTINUOUS,
                                      physical_dtype="Float64")
            marg, mdiag = fit_marginal(vals, col_schema, pol, rng)
            # the within-entity variance a generated entity shows over a source-like lifetime
            # matches the source's: innovations are scaled by the ratio, found by simulating
            # 400 entities of the median length (truncation and rounding included)
            n_len = int(np.median(n_obs[k, long_ok])) if long_ok.any() else T
            self.innovation_scale[c] = (1.0 if "moment_ar" in ABLATIONS else coarsen(
                _within_scale(marg, phi, g, self.innovation_bounds[c], w_target, n_len,
                              stream(seed, "temporal", "panel", "within_scale", c)), pol))
            self.residual[c] = ResidualModel(
                phi=phi, innovation=marg, garch=g, dtype=str(df.schema[c]),
                diagnostics={"ar_aic": {kk: coarsen(v, pol) for kk, v in aic.items()},
                             "garch_aic": {kk: coarsen(v, pol) for kk, v in gdiag.items()},
                             "innovation_marginal": mdiag.get("chosen"),
                             "residual_std": coarsen(float(np.nanstd(r)), pol)})

        self.copula = None
        self.lagged_xcorr = {}
        if len(series) > 1:
            stack = np.stack([innov_std[c] for c in series])
            ok = np.isfinite(stack).all(axis=0)
            if ok.sum() > 10 * len(series):
                z = np.column_stack([
                    special.ndtri(np.clip(self.residual[c].innovation.cdf(innov_std[c][ok]),
                                          1e-6, 1 - 1e-6)) for c in series])
                self.copula = GaussianCopula.fit(z, series, policy=pol)
            for ia in range(len(series)):
                for ib in range(len(series)):
                    if ia == ib:
                        continue
                    xs = [_xcorr(E[ia], E[ib], kk) for kk in range(0, 4)]
                    self.lagged_xcorr[f"{series[ia]}|{series[ib]}"] = [coarsen(v, pol)
                                                                       for v in xs]

        # ---- lifetimes and gaps --------------------------------------------------------
        self.lifetimes = lifetime_summary(first, last, T, pol, own if rows_cnt else None)
        span = int((last - first + 1).sum())
        gaps = span - int(present.sum())
        if m_cnt > 1:
            # stored counts (ADR-0031): none below the minimum, a multiple of it otherwise,
            # over the stored count of the observed cells, so that no unstored total (the
            # sum of the lifetimes) is given back
            g_s = stored_count(gaps, span, pol)
            c_s = stored_count(int(present.sum()), self.source_rows, pol)
            self.gap_rate = coarsen(g_s / (g_s + c_s), pol) if g_s else 0.0
        else:
            self.gap_rate = coarsen(gaps / span, pol) if gaps >= m_sup and span else 0.0

        # ---- what was found, for the profile output and the report ---------------------
        cells = int(present.sum())
        late, early = exact(first > 0), exact(last < T - 1)
        self.diagnostics = {
            "n_steps": T, "n_entities": n_ent,
            "n_entities_with_effects": (exact(level_ok) if rows_cnt else counted(level_ok)),
            "residual_lag1_autocorrelation": {c: coarsen(float(rho[k]), pol)
                                              for k, c in enumerate(series)},
            "regimes": {c: len(g.regimes) - 1 for c, g in self.global_.items()},
            "periods_source": "supplied" if periods is not None else "fft",
            # fewer late starters or early enders than the minimum are none (ADR-0031; with
            # rows counted 0.3.0's flag over the counted entities)
            "balanced": bool(late == 0 and early == 0) if rows_cnt else bool(
                few(late, pol) and few(early, pol)),
            "scales": {c: {"scale": self.plans[c].scale, "offset": self.plans[c].offset,
                           **self.plans[c].evidence} for c in series},
            "states": {c: st.to_dict() for c in states
                       if (st := self.plans[c].state) is not None},
            "short_history": {"min_periods_for_trend": min_trend,
                              "entities_below": counted(n_min < MIN_TREND_HISTORY),
                              "entities_without_level": counted(~level_ok)},
            "entity_trend": self.entity_trend,
            "entity_spread_stored": spread_stored,
            "outages": {c: {"periods": stored_count(v["periods"], cells, pol),
                            "entities": (v["entities"] if rows_cnt
                                         else stored_count(v["entities"], n_ent, pol)),
                            "runs": stored_count(v["runs"], cells, pol)}
                        for c, v in outage_info.items()},
            "partial_periods": {c: {"column": v["column"],
                                    "periods": stored_count(v["periods"], cells, pol)}
                                for c, v in exposure_info.items()},
            "seasonality": self._season_note(T),
        }
        self.assumptions = self._assumptions()
        return self

    def _season_note(self, T: int) -> dict[str, Any]:
        known = KNOWN_PERIODS.get(self.cadence, ())
        natural = max(known) if known else None
        out: dict[str, Any] = {"periods": list(self.periods), "natural_period": natural}
        if self.periods:
            out["status"] = "found"
        elif natural is not None and T < 3 * natural:
            out["status"] = "not_assessable"
            out["cycles"] = round(T / natural, 2)
        else:
            out["status"] = "none_found"
        return out

    def _fit_global(self, t: np.ndarray, d: np.ndarray, per: list[float],
                    pol: DisclosurePolicySpec, max_cp: int,
                    w: np.ndarray) -> GlobalComponent:
        n = t.size
        base = np.column_stack([np.ones(n), t])
        four = []
        ks = []
        for j, p in enumerate(per):
            others = [fourier_basis(t, q, 3) for i, q in enumerate(per) if i != j]
            k = _choose_k(t, d, [p], np.column_stack([base, *others]) if others else base, j=0)
            ks.append(k)
            four.append(fourier_basis(t, p, k))
        x = np.column_stack([base, *four]) if four else base
        cps = detect_level_shifts(d, x, max_changepoints=max_cp, weights=w)
        xs = np.column_stack([x, *[(t >= c).astype(np.float64) for c in cps]]) if cps else x
        sw = np.sqrt(w / np.mean(w))
        b, _ = _lstsq(xs * sw[:, None], d * sw)
        seasonal, pos = [], 2
        for p, k in zip(per, ks, strict=True):
            seasonal.append((p, coarsen_array(b[pos: pos + 2 * k].reshape(k, 2), pol)))
            pos += 2 * k
        levels = np.cumsum(b[pos:]) if cps else np.zeros(0)
        regimes = [Regime(0.0, 0.0)] + [Regime(float(c), coarsen(float(lv), pol))
                                        for c, lv in zip(cps, levels, strict=True)]
        return GlobalComponent(coarsen(float(b[0]), pol), coarsen(float(b[1]), pol), seasonal,
                               regimes)

    def _entity_mean(self, c: str, t: np.ndarray, mid: float, theta: np.ndarray) -> np.ndarray:
        """Deterministic part of column ``c`` (format 1) for an entity with effects ``theta``."""
        g = self.global_[c]
        npar = 3 if self.seasonal_scale else 2
        j = self.value_cols.index(c) * npar
        out = g(t) + theta[j] + theta[j + 1] * (t - mid)
        if npar == 3:
            out = out + (theta[j + 2] - 1.0) * g.seasonal_part(t)
        return out

    def _assumptions(self) -> list[str]:
        out = [f"new_period generation extrapolates the global linear trend and continues the "
               f"last regime beyond the training window ({self.start} .. {self.end}); this is a "
               f"modeling assumption, not a verified forecast"]
        if self.section_format >= 2:
            logs = [c for c in self.series_cols if self.plans[c].scale == "log"]
            if logs:
                out.append(f"{', '.join(logs)}: modeled on a log scale (entity levels and "
                           f"noise multiplicative)")
            out.append("entity levels" + (" and slopes" if self.entity_trend else "") +
                       f" are assumed normal across entities (truncated at "
                       f"{EFFECT_TRUNCATION:g} standard deviations); synthetic entities are "
                       "new draws, not copies of source entities")
            if not self.entity_trend:
                out.append("entities have no trend of their own; the global trend and "
                           "level shifts are shared by all")
            if self.diagnostics.get("outages"):
                out.append("outage periods (runs of zeros) were left out of the fit and are "
                           "not generated")
            if self.lifetimes and not (self.lifetimes.get("start_q") is not None):
                if self.lifetimes.get("shares", {}).get("late") or \
                        self.lifetimes.get("shares", {}).get("both"):
                    out.append("start dates of entities that start late are drawn uniformly "
                               "over the window (too few such entities to store more)")
        else:
            out.append("entity effects (intercept, slope" + (", seasonal scale"
                                                            if self.seasonal_scale else "") +
                       ") are assumed multivariate normal across entities; synthetic entities "
                       "are new draws, not copies of source entities")
        out.append("the pooled AR residual process is assumed stationary and shared by all "
                   "entities")
        if any(r.garch is not None for r in self.residual.values()):
            out.append("residual volatility follows a GARCH(1,1) recursion")
        if self.lagged_xcorr:
            out.append("lagged cross-correlations between value columns are statistical "
                       "associations, not causal effects")
        return out

    # -- generate ----------------------------------------------------------------------------
    def _window(self, request: TemporalRequest) -> tuple[pl.Series, np.ndarray]:
        ck = self.clock
        assert self.start is not None and self.end is not None
        if request.mode == "new_period":
            start = request.start or ck._index(self.end, 2, None)[1]
            idx = ck._index(start, None if request.end is not None
                            else request.n_periods(), request.end)
        else:
            start = request.start or self.start
            n = request.n_periods()
            if request.end is not None:
                idx = ck._index(start, None, request.end)
            elif n is not None:
                idx = ck._index(start, n, None)
            else:
                idx = ck._index(start, None, self.end)
        if idx.len() == 0:
            raise GenerationError("the requested window contains no time steps")
        steps = ck._steps(idx)
        if not np.allclose(steps, np.round(steps)):
            raise GenerationError(f"start {start} is not aligned with the fitted cadence "
                                  f"{self.cadence!r} from {self.start}")
        return idx, steps

    def generate(self, request: TemporalRequest, seed: int) -> pl.DataFrame:
        if not self.global_ or self.start is None or self.end is None:
            raise GenerationError("model is not fitted")
        # n_entities=None: as many (new) entities as the source panel had
        request = request.with_entities(self.n_entities, model="this panel model")
        if request.freq is not None and request.freq != self.cadence:
            raise GenerationError(f"this model was fitted at cadence {self.cadence!r}; it cannot "
                                  f"generate at freq {request.freq!r}")
        idx, steps = self._window(request)
        K, n_ent = idx.len(), int(request.n_entities or 1)
        first, length = self._lifetimes(request, K, n_ent, seed)
        last = first + length - 1
        k_idx = np.arange(K)
        alive = (k_idx[None, :] >= first[:, None]) & (k_idx[None, :] <= last[:, None])
        if request.count_policy == "natural" and self.gap_rate > 0:
            rg = stream(seed, "temporal", "panel", "gaps")
            inner = alive & (k_idx[None, :] > first[:, None]) & (k_idx[None, :] < last[:, None])
            alive &= ~(inner & (rg.random(alive.shape) < self.gap_rate))
        if self.section_format >= 2:
            out_vals, touched = self._simulate(steps, first, last, n_ent, request, seed)
        else:
            out_vals, touched = self._simulate_v1(steps, first, last, n_ent, request, seed)

        # long frame within lifetimes: one row per (entity, period), by construction
        ei, ki = np.nonzero(alive)
        width = max(6, len(str(n_ent)))
        if self.entity_dtype == "Int64":
            ids = pl.Series(self.entity_col, ei + 1, dtype=pl.Int64)
        else:
            ids = pl.Series(self.entity_col, [f"entity_{i + 1:0{width}d}" for i in ei])
        cols: dict[str, Any] = {self.entity_col: ids,
                                self.time_col: idx.gather(ki).alias(self.time_col)}
        for c in self.value_cols:
            dtype = (self.plans[c].dtype if c in self.plans else self.residual[c].dtype)
            cols[c] = _cast_values(out_vals[c][ei, ki], dtype, c)
        beyond = request.mode == "new_period" and float(steps.max()) > self.n_steps - 1
        self.last_generation = {"mode": request.mode, "n_rows": int(ei.size),
                                "n_entities": n_ent,
                                "trend_extrapolated": bool(beyond),
                                "rows_touched": {k: int(np.sum(v[ei, ki]))
                                                 for k, v in touched.items()}}
        return pl.DataFrame(cols)

    def _lifetimes(self, request: TemporalRequest, K: int, n_ent: int,
                   seed: int) -> tuple[np.ndarray, np.ndarray]:
        first = np.zeros(n_ent, dtype=np.int64)
        length = np.full(n_ent, K, dtype=np.int64)
        if request.count_policy != "natural":
            return first, length
        rl = stream(seed, "temporal", "panel", "lifetimes")
        if self.section_format < 2:
            if not self.start_q.size:
                return first, length
            u = rl.random((n_ent, 2))
            sf = np.interp(u[:, 0], self.lifetime_levels, self.start_q)
            lf = np.interp(u[:, 1], self.lifetime_levels, self.length_q)
            first = np.clip(np.floor(sf * K), 0, K - 1).astype(np.int64)
            length = np.clip(np.round(lf * (K - first)), 1, K - first).astype(np.int64)
            return first, length
        sh = self.lifetimes.get("shares", {})
        u = rl.random((n_ent, 4))
        late = u[:, 2] < float(sh.get("late", 0.0))
        early = u[:, 3] < float(sh.get("early", 0.0))
        sq, sl = self.lifetimes.get("start_q"), self.lifetimes.get("start_levels")
        sf = (np.interp(u[:, 0], np.asarray(sl), np.asarray(sq)) if sq is not None
              else u[:, 0])
        first = np.where(late, np.clip(np.floor(sf * K), 1, K - 1), 0).astype(np.int64)
        lq, ll = self.lifetimes.get("length_q"), self.lifetimes.get("length_levels")
        lf = (np.interp(u[:, 1], np.asarray(ll), np.asarray(lq)) if lq is not None
              else u[:, 1])
        rem = K - first
        length = np.where(early, np.clip(np.round(lf * rem), 1, np.maximum(rem - 1, 1)),
                          rem).astype(np.int64)
        return first, length

    def _innovations(self, n_ent: int, total: int, seed: int,
                     cols: list[str]) -> np.ndarray:
        ri = stream(seed, "temporal", "panel", "innovations")
        d = len(cols)
        if self.copula is not None and d > 1:
            u = special.ndtr(self.copula.sample(n_ent * total, ri))
        else:
            u = ri.random((n_ent * total, d))
        return np.clip(u, 1e-12, 1 - 1e-12).reshape(n_ent, total, d)

    def _draw_residual(self, c: str, u: np.ndarray) -> np.ndarray:
        """Innovations (truncated to the stored bounds), volatility, AR filter."""
        rm = self.residual[c]
        b = self.innovation_bounds.get(c)
        if b is not None:
            flo, fhi = (float(v) for v in rm.innovation.cdf(np.array([b[0], b[1]])))
            if fhi > flo:
                u = flo + u * (fhi - flo)
        z = rm.innovation.ppf(u.ravel()).reshape(u.shape)
        if b is not None:
            z = np.clip(z, b[0], b[1])
        z = z * self.innovation_scale.get(c, 1.0)
        g = _bounded_garch(rm.garch) if rm.garch is not None else None
        e = _garch_simulate(z, g) if g is not None else z
        phi = _stationary_bound(rm.phi) if rm.phi.size else rm.phi
        return signal.lfilter([1.0], np.r_[1.0, -phi], e, axis=1) if phi.size else e

    def _simulate(self, steps: np.ndarray, first: np.ndarray, last: np.ndarray, n_ent: int,
                  request: TemporalRequest, seed: int
                  ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        series = self.series_cols
        K = steps.size
        # entity effects: normal, truncated at EFFECT_TRUNCATION sd (redrawn coordinates)
        re = stream(seed, "temporal", "panel", "entity_effects")
        zz = special.ndtri(np.clip(re.random((n_ent, self.effect_mean.size)), 1e-12,
                                   1 - 1e-12))
        for _ in range(20 if "truncation" not in ABLATIONS else 0):
            bad = np.abs(zz) > EFFECT_TRUNCATION
            if not bad.any():
                break
            zz[bad] = re.standard_normal(int(bad.sum()))
        if "truncation" not in ABLATIONS:
            zz = np.clip(zz, -EFFECT_TRUNCATION, EFFECT_TRUNCATION)
        # a normal truncated at +-c has variance 1 - 2 c phi(c) / (2 Phi(c) - 1): scaled
        # back, so the drawn effects have the stored standard deviation
        c_ = EFFECT_TRUNCATION
        tv = 1.0 - 2.0 * c_ * math.exp(-0.5 * c_ * c_) / math.sqrt(2 * math.pi) / (
            math.erf(c_ / math.sqrt(2.0)))
        zz = zz / math.sqrt(tv) if "truncation" not in ABLATIONS else zz
        theta = self.effect_mean + zz @ _sqrtm(self.effect_cov).T
        touched: dict[str, np.ndarray] = {}
        for k, c in enumerate(series):
            # an entity's level stays within the column's stored range on the model scale
            # (a normal over levels of a population with two kinds of entities, rates and
            # counts, would otherwise draw levels no source entity has)
            lo, hi = self.ranges.get(c, (None, None))
            g_mean = float(np.mean(self.global_[c](steps)))
            with np.errstate(all="ignore"):
                a = (float(self.plans[c].to_model(np.array([lo]))[0]) - g_mean
                     if lo is not None else -math.inf)
                b = (float(self.plans[c].to_model(np.array([hi]))[0]) - g_mean
                     if hi is not None else math.inf)
            a = a if math.isfinite(a) else -math.inf
            b = b if math.isfinite(b) else math.inf
            if a < b and "level_guard" not in ABLATIONS:
                hit = (theta[:, k] < a) | (theta[:, k] > b)
                theta[:, k] = np.clip(theta[:, k], a, b)
                touched[f"{c}.level_guard"] = np.repeat(hit[:, None], steps.size, axis=1)
        mids = 0.5 * (steps[first] + steps[last])
        max_p = max(self.residual[c].phi.size for c in series)
        burn = int(request.warmup_periods) + 10 * max_p + 50
        total = burn + K
        u = self._innovations(n_ent, total, seed, series)
        out: dict[str, np.ndarray] = {}
        for k, c in enumerate(series):
            plan = self.plans[c]
            r = self._draw_residual(c, u[:, :, k])[:, burn:]
            db = self.deviation_bounds.get(c)
            hit = np.zeros(r.shape, dtype=bool)
            if db is not None:
                hit = (r < db[0]) | (r > db[1])
                r = np.clip(r, db[0], db[1])
            if f"{c}.noise" in self.param_names:
                pos = self.param_names.index(f"{c}.noise")
                r = r * np.exp(theta[:, pos] - self.effect_mean[pos])[:, None]
            x = self.global_[c](steps)[None, :] + theta[:, k][:, None] + r
            if self.entity_trend and f"{c}.slope" in self.param_names:
                b = theta[:, self.param_names.index(f"{c}.slope")]
                half = 0.5 * np.maximum(last - first, 1)
                bound = self.drift_bound.get(c, math.inf) / half
                b = np.clip(b, -bound, bound)
                x = x + b[:, None] * (steps[None, :] - mids[:, None])
            y = plan.from_model(x)
            touched[f"{c}.deviation_guard"] = hit
            out[c] = y
        rs = stream(seed, "temporal", "panel", "states")
        for c in self.value_cols:
            plan = self.plans[c]
            if plan.kind != "state" or plan.state is None:
                continue
            st = plan.state
            vals = np.r_[st.dominant, st.values]
            p = np.r_[max(0.0, 1.0 - sum(st.shares)), st.shares]
            out[c] = rs.choice(vals, size=(n_ent, K), p=p / p.sum())
        for c in series:
            plan = self.plans[c]
            if plan.exposure and plan.exposure in out:
                ex = self.plans[plan.exposure].state
                if ex is not None and ex.dominant > 0:
                    out[c] = out[c] * out[plan.exposure] / ex.dominant
        for c in series:
            plan = self.plans[c]
            y = out[c]
            if plan.lower is not None:
                # values below the bound (on a log scale only those within the offset of
                # it): set to the bound before rounding; counted
                low = y < plan.lower - (0.5 if plan.whole else 0.0)
                touched[f"{c}.lower_bound"] = low
                y = np.maximum(y, plan.lower)
            blo, bhi = plan.bounds
            if blo is not None or bhi is not None:
                # limits of the column (a percentage's 100, an hour's 23): clipped, counted
                lo_, hi_ = (-math.inf if blo is None else blo), (math.inf if bhi is None
                                                                  else bhi)
                touched[f"{c}.hard_bound"] = (y < lo_) | (y > hi_)
                y = np.clip(y, lo_, hi_)
            if plan.whole:
                hi = self.ranges.get(c, (None, None))[1]
                if hi is not None and hi <= SMALL_COUNT_MAX:
                    # small counts: unbiased random rounding, so that consecutive periods
                    # are not tied more often than counts are
                    rr = stream(seed, "temporal", "panel", "rounding", c)
                    y = np.floor(y + rr.random(y.shape))
                else:
                    y = np.round(y)
            out[c] = y
        return out, touched

    def _simulate_v1(self, steps: np.ndarray, first: np.ndarray, last: np.ndarray,
                     n_ent: int, request: TemporalRequest, seed: int
                     ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """A format-1 section: its own model, with the generation guards of ADR-0026."""
        K = steps.size
        mids = 0.5 * (steps[first] + steps[last])
        re = stream(seed, "temporal", "panel", "entity_effects")
        zz = special.ndtri(np.clip(re.random((n_ent, self.effect_mean.size)), 1e-12,
                                   1 - 1e-12))
        theta = self.effect_mean + zz @ _sqrtm(self.effect_cov).T
        max_p = max(r.phi.size for r in self.residual.values())
        burn = int(request.warmup_periods) + 10 * max_p + 50
        total = burn + K
        u = self._innovations(n_ent, total, seed, self.value_cols)
        out: dict[str, np.ndarray] = {}
        touched: dict[str, np.ndarray] = {}
        for j, c in enumerate(self.value_cols):
            r = self._draw_residual(c, u[:, :, j])
            y = np.empty((n_ent, K))
            for i in range(n_ent):
                y[i] = self._entity_mean(c, steps, mids[i], theta[i])
            y = y + r[:, burn:]
            lo, hi = self.ranges.get(c, (None, None))
            if lo is not None and hi is not None and hi > lo:
                a, b = lo - 0.5 * (hi - lo), hi + 0.5 * (hi - lo)
                if lo >= 0:
                    a = 0.0
                hit = (y < a) | (y > b)
                touched[f"{c}.range_guard"] = hit
                y = np.clip(y, a, b)
            out[c] = y
        return out, touched

    # -- serialisation -----------------------------------------------------------------------
    def to_section(self, store: ArrayStore, prefix: str = "temporal.") -> dict[str, Any]:
        glob: dict[str, Any] = {}
        for c, g in self.global_.items():
            seas = []
            for p, coef in g.seasonal:
                ref = store.put(f"{prefix}{c}.global.seasonal.{p:g}", coef)
                seas.append({"period": p, "harmonics": int(coef.shape[0]), "coefficients": ref})
            glob[c] = {"intercept": g.intercept, "slope": g.slope, "seasonal": seas,
                       "regimes": [{"start_step": r.start_step, "level": r.level}
                                   for r in g.regimes]}
        res: dict[str, Any] = {}
        for c, r in self.residual.items():
            res[c] = {"dtype": r.dtype,
                      "ar": {"order": int(r.phi.size), "coef": [float(v) for v in r.phi]},
                      "garch": (None if r.garch is None else
                                {"omega": r.garch.omega, "alpha": r.garch.alpha,
                                 "beta": r.garch.beta}),
                      "innovation": r.innovation.to_spec(store, f"{prefix}{c}.innovation.")
                      .model_dump(mode="json"),
                      "diagnostics": r.diagnostics}
            if c in self.innovation_bounds:
                res[c]["innovation_bounds"] = list(self.innovation_bounds[c])
            if c in self.deviation_bounds:
                res[c]["deviation_bounds"] = list(self.deviation_bounds[c])
            if c in self.innovation_scale:
                res[c]["innovation_scale"] = self.innovation_scale[c]
        ck = self.clock
        lt: dict[str, Any] = {}
        if self.section_format >= 2:
            lt = {"shares": dict(self.lifetimes.get("shares", {}))}
            for key in ("start_levels", "start_q", "length_levels", "length_q"):
                if self.lifetimes.get(key) is not None:
                    lt[key] = store.put(f"{prefix}lifetimes.{key}",
                                        np.asarray(self.lifetimes[key], dtype=np.float64))
        else:
            lt = {"levels": store.put(f"{prefix}lifetimes.levels", self.lifetime_levels),
                  "start_fraction": store.put(f"{prefix}lifetimes.start_fraction",
                                              self.start_q),
                  "length_fraction": store.put(f"{prefix}lifetimes.length_fraction",
                                               self.length_q)}
        sec: dict[str, Any] = {
            "kind": SECTION_KIND, "format": self.section_format, "enabled": True,
            "time_col": self.time_col, "entity_col": self.entity_col,
            "entity_dtype": self.entity_dtype,
            "time_dtype": {"kind": ck.time_kind, "time_unit": ck.time_unit,
                           "time_zone": ck.time_zone},
            "cadence": ck.cadence, "start": _iso(ck.start), "end": _iso(ck.end),
            "n_steps": self.n_steps, "n_entities": self.n_entities,
            "value_cols": list(self.value_cols), "periods": list(self.periods),
            "global": glob,
            "entity_effects": {
                "distribution": ("truncated_normal" if self.section_format >= 2
                                 else "multivariate_normal"),
                "params": list(self.param_names),
                "seasonal_scale": self.seasonal_scale,
                "mean": store.put(f"{prefix}entity_effects.mean", self.effect_mean),
                "covariance": store.put(f"{prefix}entity_effects.covariance",
                                        self.effect_cov)},
            "lifetimes": lt,
            "residual": res,
            "innovation_copula": (self.copula.to_spec(store, f"{prefix}innovation.")
                                  .model_dump(mode="json") if self.copula is not None
                                  else None),
            "lagged_cross_correlation": dict(self.lagged_xcorr),
            "assumptions": list(self.assumptions),
            "diagnostics": dict(self.diagnostics),
        }
        if self.section_format >= 2:
            sec["columns"] = {c: p.to_dict() for c, p in self.plans.items()}
            sec["entity_effects"]["truncation"] = EFFECT_TRUNCATION
            sec["entity_effects"]["method"] = "empirical_bayes"
            sec["entity_effects"]["drift_bound"] = dict(self.drift_bound)
            sec["entity_trend"] = self.entity_trend
            sec["gap_rate"] = self.gap_rate
            sec["ranges"] = {c: list(v) for c, v in self.ranges.items()}
        return sec

    @classmethod
    def from_section(cls, section: dict[str, Any], store: ArrayStore) -> PanelModel:
        if section.get("kind") != SECTION_KIND:
            raise GenerationError(f"not a {SECTION_KIND} section: kind={section.get('kind')!r}")
        if int(section.get("format", 0)) > SECTION_FORMAT:
            raise GenerationError(f"unsupported {SECTION_KIND} section format "
                                  f"{section.get('format')}")
        m = cls()
        m.section_format = int(section.get("format", 1))
        ck = m.clock
        m.time_col, m.entity_col = str(section["time_col"]), str(section["entity_col"])
        m.entity_dtype = str(section.get("entity_dtype", "String"))
        td = section["time_dtype"]
        ck.time_kind, ck.time_unit, ck.time_zone = td["kind"], td["time_unit"], td["time_zone"]
        ck.cadence = str(section["cadence"])
        ck.start = _parse_time(section["start"], ck.time_kind)
        ck.end = _parse_time(section["end"], ck.time_kind)
        m.n_steps = ck.n_steps = int(section["n_steps"])
        m.n_entities = int(section["n_entities"])
        m.value_cols = [str(c) for c in section["value_cols"]]
        m.periods = [float(p) for p in section.get("periods", [])]
        for c, pd in (section.get("columns") or {}).items():
            m.plans[str(c)] = ColumnPlan.from_dict(str(c), pd)
        for c, rg in (section.get("ranges") or {}).items():
            m.ranges[str(c)] = (None if rg[0] is None else float(rg[0]),
                                None if rg[1] is None else float(rg[1]))
        for c in m.value_cols:
            if c not in section["global"]:
                continue
            g = section["global"][c]
            m.global_[c] = GlobalComponent(
                float(g["intercept"]), float(g["slope"]),
                [(float(s["period"]), np.asarray(store.get(s["coefficients"]),
                                                 dtype=np.float64).reshape(-1, 2))
                 for s in g["seasonal"]],
                [Regime(float(r["start_step"]), float(r["level"])) for r in g["regimes"]])
            r = section["residual"][c]
            gs = r.get("garch")
            m.residual[c] = ResidualModel(
                phi=np.asarray(r["ar"]["coef"], dtype=np.float64),
                innovation=marginal_from_spec(ModelSpec.model_validate(r["innovation"]), store),
                garch=None if not gs else Garch(float(gs["omega"]), float(gs["alpha"]),
                                                float(gs["beta"])),
                dtype=str(r.get("dtype", "Float64")),
                diagnostics=dict(r.get("diagnostics", {})))
            if r.get("innovation_bounds") is not None:
                lo, hi = r["innovation_bounds"]
                m.innovation_bounds[c] = (float(lo), float(hi))
            if r.get("deviation_bounds") is not None:
                lo, hi = r["deviation_bounds"]
                m.deviation_bounds[c] = (float(lo), float(hi))
            if r.get("innovation_scale") is not None:
                m.innovation_scale[c] = float(r["innovation_scale"])
        ee = section["entity_effects"]
        m.param_names = [str(p) for p in ee["params"]]
        m.seasonal_scale = bool(ee.get("seasonal_scale", False))
        m.effect_mean = np.asarray(store.get(ee["mean"]), dtype=np.float64)
        m.effect_cov = np.asarray(store.get(ee["covariance"]), dtype=np.float64).reshape(
            m.effect_mean.size, m.effect_mean.size)
        m.drift_bound = {str(k): float(v) for k, v in (ee.get("drift_bound") or {}).items()}
        m.entity_trend = bool(section.get("entity_trend", False))
        m.gap_rate = float(section.get("gap_rate", 0.0))
        lt = section["lifetimes"]
        if m.section_format >= 2:
            m.lifetimes = {"shares": dict(lt.get("shares", {}))}
            for key in ("start_levels", "start_q", "length_levels", "length_q"):
                if lt.get(key) is not None:
                    m.lifetimes[key] = np.asarray(store.get(lt[key]), dtype=np.float64)
        else:
            m.lifetime_levels = np.asarray(store.get(lt["levels"]), dtype=np.float64)
            m.start_q = np.asarray(store.get(lt["start_fraction"]), dtype=np.float64)
            m.length_q = np.asarray(store.get(lt["length_fraction"]), dtype=np.float64)
        cop = section.get("innovation_copula")
        m.copula = GaussianCopula.from_spec(ModelSpec.model_validate(cop), store) if cop else None
        m.lagged_xcorr = {str(k): [float(x) for x in v]
                          for k, v in section.get("lagged_cross_correlation", {}).items()}
        m.assumptions = [str(a) for a in section.get("assumptions", [])]
        m.diagnostics = dict(section.get("diagnostics", {}))
        return m

    def apply_schemas(self, columns: dict[str, ColumnSchema]) -> None:
        """For a format-1 section: take each value column's stored range from the
        fingerprint's schema (the generation guard of ADR-0026)."""
        for c in self.value_cols:
            sch = columns.get(c)
            if sch is not None and c not in self.ranges:
                self.ranges[c] = (sch.min_value, sch.max_value)


def _ar1_mean_var(phi: float, s2: float, n: np.ndarray) -> np.ndarray:
    """Variance of the mean of ``n`` consecutive values of a stationary AR(1) with coefficient
    ``phi`` and variance ``s2``: ``s2 (1 + 2 sum_k (1 - k/n) phi^k) / n``."""
    n = np.maximum(np.asarray(n, dtype=np.float64), 1.0)
    out = np.empty_like(n)
    for i, ni in enumerate(n):
        k = np.arange(1, int(ni))
        out[i] = s2 * (1.0 + 2.0 * float(np.sum((1.0 - k / ni) * phi ** k))) / ni
    return out


def _moment_ar1(r: np.ndarray, stationary: bool = False) -> tuple[float, float]:
    """``(phi, W)``: the AR(1) coefficient whose realised moments over the entities' own
    lengths match the rows of ``r`` (entities x time, NaN = missing): ``W``, the mean
    within-entity variance (each entity's own mean removed, ``ddof=1``; the entities weighted
    by their degrees of freedom, so one short entity cannot set it), and ``D``, the squared
    change between consecutive periods (its largest 1% left out, see below). For AR(1) with
    variance ``s2``,
    ``E[D] = 2 s2 (1 - phi)`` and ``E[W] = s2 c(phi, n)`` with ``c`` the expected share of
    the variance left once an entity's mean of ``n`` values is removed; ``phi`` is searched on
    ``[0, AR_MAX_ROOT]``. Returns ``(0, W)`` when the rows show no persistence. With
    ``stationary``, the second value is the process variance ``s2`` instead of ``W``."""
    ws, ns = [], []
    d2: list[np.ndarray] = []
    for row in r:
        ok = np.isfinite(row)
        if ok.sum() < 8:
            continue
        v = row[ok]
        ws.append(float(np.var(v, ddof=1)))
        ns.append(int(ok.sum()))
        dd = np.diff(row)
        d2.append(dd[np.isfinite(dd)] ** 2)
    if not ws:
        return 0.0, float(np.nanvar(r))
    dof = np.asarray(ns, dtype=np.float64) - 1.0
    w_obs = float(np.sum(np.asarray(ws) * dof) / np.sum(dof))
    # the change from one period to the next, robustly: a few spikes (promotions) would
    # otherwise set the persistence of every week. The largest 1% of the squared changes
    # are left out and the mean of the rest is divided by 0.925, its share for normal
    # changes
    sq = np.sort(np.concatenate(d2)) if d2 else np.zeros(0)
    keep = sq[: max(1, int(math.floor(0.99 * sq.size)))]
    d_obs = float(np.mean(keep) / 0.925) if sq.size else 0.0
    if d_obs <= 0 or w_obs <= 0:
        return 0.0, w_obs
    n = np.asarray(ns, dtype=np.float64)
    best, best_err = 0.0, math.inf
    for phi in np.arange(0.0, AR_MAX_ROOT + 1e-9, 0.002):
        s2 = d_obs / (2.0 * (1.0 - phi))
        c = []
        for ni in np.unique(n):
            k = np.arange(1, int(ni))
            v = (1.0 + 2.0 * np.sum((1.0 - k / ni) * phi ** k)) / ni
            c.append((ni / (ni - 1.0)) * (1.0 - v) * float(np.sum(n == ni)) * (ni - 1.0))
        pred = s2 * float(np.sum(c)) / float(np.sum(n - 1.0))
        err = abs(pred - w_obs)
        if err < best_err:
            best, best_err = float(phi), err
    if stationary:
        return best, d_obs / (2.0 * (1.0 - best))
    return best, w_obs


def _within_scale(marg: MarginalModel, phi: np.ndarray, g: Garch | None,
                  bounds: tuple[float, float], target: float, n_len: int,
                  rng: np.random.Generator, n_sim: int = 400) -> float:
    """Factor on the innovations so that simulated entities of ``n_len`` periods show the
    within-entity variance ``target`` (their own mean removed); within [0.5, 2]."""
    n_len = max(8, int(n_len))
    burn = 10 * phi.size + 50
    u = rng.random((n_sim, burn + n_len))
    z = np.clip(marg.ppf(u.ravel()).reshape(u.shape), bounds[0], bounds[1])
    gb = _bounded_garch(g) if g is not None else None
    e = _garch_simulate(z, gb) if gb is not None else z
    r = signal.lfilter([1.0], np.r_[1.0, -phi], e, axis=1) if phi.size else e
    w = float(np.mean(np.var(r[:, burn:], axis=1, ddof=1)))
    if not (w > 0 and target > 0):
        return 1.0
    return float(np.clip(math.sqrt(target / w), 0.5, 2.0))


def describe_panel(section: dict[str, Any], policy: str | None = None) -> list[str]:
    """What a panel fit found and did, in plain sentences, for the profile output and the
    report (ADR-0026, section 7): the scale of each value column and why, discrete states and
    their pooled values, entities with short histories (a count), outage runs and partial
    periods (counts of periods and entities, never which), seasonality, and the grid.
    ``policy`` names the disclosure profile, for the sentence on pooled values."""
    out: list[str] = []
    if int(section.get("format", 1)) < 2:
        out.append("Panel model of an engine before 0.2 (section format 1): raw scale, "
                   "generated with the generation guards of this engine.")
        return out
    d = section.get("diagnostics") or {}
    # (ADR-0031) a count stored by the stored-count rule as none reads "fewer than m", true
    # whether no entity (row) or up to m - 1 have the property, never "0"
    m = count_minimum(resolve_policy(policy)) if policy else 1

    def n_of(v: Any) -> Any:
        return f"fewer than {m}" if m > 1 and v == 0 else v

    for c, sc in (d.get("scales") or {}).items():
        scale = sc.get("scale")
        what = ("on a log scale" + (f" (log of the value plus {sc.get('offset'):g})"
                                    if sc.get("offset") else "")
                if scale == "log" else "on its own scale")
        out.append(f"{c}: modelled {what}: {sc.get('reason', '')}.")
    for c, st in (d.get("states") or {}).items():
        line = f"{c}: a discrete state, {st.get('dominant'):g} on most rows"
        kept = st.get("values") or []
        if kept:
            line += "; also " + ", ".join(f"{x:g}" for x in kept)
        n_pool = int(st.get("n_pooled_values") or 0)
        rows = st.get("pooled_rows")
        if n_pool or rows is not None:
            # (the counts as stored: ADR-0031 stores no count below the policy's minimum)
            line += ((f"; {n_pool} rarer value(s)" if n_pool else "; rarer values")
                     + (f" on {n_of(rows)} rows" if rows is not None else "")
                     + " held by too few rows each for the disclosure policy"
                     + (f" ({policy})" if policy else "")
                     + " were pooled away and are not generated (Profiler(policy=\"research\")"
                       " keeps every value)")
        out.append(line + ".")
    if d.get("entity_spread_stored") is False:
        out.append("Fewer entities than the disclosure policy's minimum support have a level: "
                   "the spread between entities is not stored, and every generated entity "
                   "gets the pooled mean level.")
    sh = d.get("short_history") or {}
    trend = bool(section.get("entity_trend", False))
    below = n_of(sh.get("entities_below"))
    without = n_of(sh.get("entities_without_level"))
    out.append(("Entity trends: on (shrunk; entities with fewer than "
                f"{sh.get('min_periods_for_trend')} periods contribute no slope: {below})."
                if trend else
                "Entity trends: off (the default): entities share the global trend. "
                f"Entities with fewer than {sh.get('min_periods_for_trend')} periods: "
                f"{below}; their levels are shrunk toward the mean.")
               + (f" Entities with fewer than 3 periods left out of the levels: {without}."
                  if without not in (None, 0) else ""))
    for c, o in (d.get("outages") or {}).items():
        out.append(f"{c}: outage periods (runs of zeros on entities whose values are "
                   f"otherwise far from zero): {n_of(o.get('periods'))} periods on "
                   f"{n_of(o.get('entities'))} entities, left out of the fit; generated "
                   f"panels have none.")
    for c, pp in (d.get("partial_periods") or {}).items():
        out.append(f"{c}: partial periods: {n_of(pp.get('periods'))} rows where "
                   f"{pp.get('column')} "
                   f"is below its usual value and {c} is proportionally lower, left out of "
                   f"the fit of {c}.")
    se = d.get("seasonality") or {}
    status = se.get("status")
    if status == "found":
        out.append("Seasonality: found, period(s) " + ", ".join(f"{p:g}" for p in
                                                                 se.get("periods", []))
                   + " steps.")
    elif status == "not_assessable":
        out.append(f"Seasonality: could not be assessed: the history is {se.get('cycles')} "
                   f"cycles of the natural period ({se.get('natural_period'):g} steps); "
                   f"three are needed to tell. None was fitted.")
    elif status == "none_found":
        out.append("Seasonality: none found.")
    out.append("Generated panels have one row per entity per period; a request with no "
               "window or size reproduces the source's window, cadence, number of "
               "entities and lifetimes.")
    return out


def _off_cadence(tus: np.ndarray, cadence: str) -> np.ndarray:
    """Rows whose time is off the grid of a fixed cadence: more than a tenth of a step from
    the phase most rows share (a calendar cadence counts months and has none)."""
    if is_calendar(cadence):
        return np.zeros(tus.size, dtype=bool)
    su = float(duration_us(cadence))
    ph = np.mod(tus - tus.min(), su)
    vals, cnt = np.unique(ph, return_counts=True)
    d = np.mod(ph - vals[int(np.argmax(cnt))], su) / su
    return np.minimum(d, 1.0 - d) > 0.1


def _stationary_bound(phi: np.ndarray, max_root: float = AR_MAX_ROOT) -> np.ndarray:
    """``phi`` shrunk until every root of the AR polynomial is inside ``max_root``."""
    phi = np.asarray(phi, dtype=np.float64)
    for _ in range(400):
        if phi.size == 0 or np.all(np.abs(np.roots(np.r_[1.0, -phi])) <= max_root):
            return phi
        phi = phi * 0.98
    return np.zeros(0)  # pragma: no cover


def _bounded_garch(g: Garch, max_persistence: float = GARCH_MAX_PERSISTENCE) -> Garch:
    """``g`` with ``alpha + beta`` scaled down to ``max_persistence``, keeping the
    unconditional variance."""
    p = g.alpha + g.beta
    if p <= max_persistence:
        return g
    s = max_persistence / p
    a, b = g.alpha * s, g.beta * s
    return Garch(g.unconditional * (1.0 - a - b), a, b)


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _time_effects(y: np.ndarray, iters: int = 50, min_slope_rows: int = 8,
                  policy: DisclosurePolicySpec | None = None) -> np.ndarray:
    """``delta_t`` of ``y_it = alpha_i + b_i t + delta_t`` (entities x time, NaN = missing).

    Entity intercepts *and* slopes are removed (normalised to mean zero), so ``delta`` is free
    of the composition drift that heterogeneous slopes and staggered lifetimes would cause.
    Only entities with at least ``min_slope_rows`` values get a slope, and the slopes are
    centred on their precision-weighted mean (weights: the spread of the entity's times), so
    a short entity's slope cannot tilt ``delta`` (ADR-0026, section 3).

    With a ``policy`` (ADR-0031, fourth form over entities): a period's effect is the mean of
    its entities' residuals with the ``m - 1`` most extreme on each side brought in to the
    ``m``-th, so that fewer entities than the minimum, however far out at a period, move it no
    more than entities at the most extreme residual the others hold.
    """
    m = np.isfinite(y)
    mf = m.astype(np.float64)
    yz = np.where(m, y, 0.0)
    t = np.arange(y.shape[1], dtype=np.float64)
    cnt_t = m.sum(axis=0)
    cnt_i = np.maximum(m.sum(axis=1), 1)
    tbar = (mf * t).sum(axis=1) / cnt_i
    tc = np.where(m, t[None, :] - tbar[:, None], 0.0)
    stt = (tc ** 2).sum(axis=1)
    slope_ok = (stt > 0) & (m.sum(axis=1) >= min_slope_rows)
    alpha = np.zeros(y.shape[0])
    slope = np.zeros(y.shape[0])
    delta = np.zeros(y.shape[1])
    for _ in range(iters):
        fit = alpha[:, None] + slope[:, None] * tc
        res = yz - fit
        if policy is not None:
            for k in np.flatnonzero(cnt_t > 0):
                col = m[:, k]
                res[col, k] = rank_only(res[col, k], policy)
        delta = np.where(cnt_t > 0, (res * mf).sum(axis=0) / np.maximum(cnt_t, 1), np.nan)
        dz = np.where(np.isfinite(delta), delta, 0.0)
        v = (yz - dz[None, :]) * mf
        a_new = v.sum(axis=1) / cnt_i
        b_new = np.where(slope_ok, (v * tc).sum(axis=1) / np.where(slope_ok, stt, 1.0), 0.0)
        a_new -= a_new.mean()
        if slope_ok.any():
            b_new -= float(np.sum(b_new[slope_ok] * stt[slope_ok]) / np.sum(stt[slope_ok]))
        b_new = np.where(slope_ok, b_new, 0.0)
        done = max(np.max(np.abs(a_new - alpha)), np.max(np.abs(b_new - slope))) < 1e-9
        alpha, slope = a_new, b_new
        if done:
            break
    if not np.all(np.isfinite(delta)):
        idx = np.arange(delta.size)
        ok = np.isfinite(delta)
        delta = np.interp(idx, idx[ok], delta[ok])
    return delta


def _less_rows(y: np.ndarray, delta: np.ndarray, min_slope_rows: int,
               policy: DisclosurePolicySpec | None) -> Callable[[np.ndarray], np.ndarray]:
    """For :func:`detect_periods`: each call takes the weight of every period in a seasonal
    pattern, leaves out the row that adds most to that pattern, and returns the time effects
    of the rows still in."""
    y, delta = y.copy(), delta.copy()

    def step(weight: np.ndarray) -> np.ndarray:
        nonlocal delta
        seen = np.isfinite(y)
        rows = np.maximum(seen.sum(axis=1, keepdims=True), 1)
        res = np.where(seen, y - delta, 0.0)
        res = res - res.sum(axis=1, keepdims=True) / rows
        # what the period's mean loses with the row
        moves = res / np.maximum(seen.sum(axis=0) - 1, 1)
        y.ravel()[int(np.argmax(np.where(seen, moves * weight, -np.inf)))] = np.nan
        delta = _time_effects(y, min_slope_rows=min_slope_rows, policy=policy)
        return delta

    return step


def _block_diag(blocks: list[np.ndarray]) -> np.ndarray:
    n = sum(b.shape[0] for b in blocks)
    out = np.zeros((n, n))
    pos = 0
    for b in blocks:
        k = b.shape[0]
        out[pos: pos + k, pos: pos + k] = b
        pos += k
    return out


def _pooled_lag1(resid: np.ndarray) -> float:
    a, b = resid[..., 1:], resid[..., :-1]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return 0.0
    num = float(np.sum(a[ok] * b[ok]))
    den = float(np.sqrt(np.sum(a[ok] ** 2) * np.sum(b[ok] ** 2)))
    return float(np.clip(num / den if den > 0 else 0.0, 0.0, 0.95))


def _xcorr(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """corr(a_t, b_{t-k}) pooled over entities."""
    bl = _lagged(b, k) if k else b
    ok = np.isfinite(a) & np.isfinite(bl)
    if ok.sum() < 10:
        return 0.0
    x, y = a[ok], bl[ok]
    sx, sy = float(np.std(x)), float(np.std(y))
    if sx <= 0 or sy <= 0:
        return 0.0
    return float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))


def _garch_simulate(z: np.ndarray, g: Garch) -> np.ndarray:
    out = np.empty_like(z)
    s2 = np.full(z.shape[0], g.unconditional)
    prev = np.zeros(z.shape[0])
    for k in range(z.shape[1]):
        if k > 0:
            s2 = g.omega + g.alpha * prev ** 2 + g.beta * s2
        out[:, k] = np.sqrt(s2) * z[:, k]
        prev = out[:, k]
    return out


__all__ = ["ColumnPlan", "describe_panel", "GlobalComponent", "Garch", "PanelModel", "Regime", "detect_level_shifts",
           "fit_garch", "fit_pooled_ar", "garch_filter"]
