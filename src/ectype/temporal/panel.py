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
from dataclasses import dataclass, field
from typing import Any, ClassVar, cast

import numpy as np
import polars as pl
from scipy import optimize, signal, special

from ectype.errors import GenerationError, ProfilingError
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import (
    coarsen,
    coarsen_array,
    quantile_levels,
    resolve_policy,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, ModelSpec
from ectype.models.base import MarginalModel, marginal_from_spec
from ectype.models.copulas import GaussianCopula
from ectype.profiling.univariate import fit_marginal
from ectype.rng import stream
from ectype.temporal.contract import TemporalRequest
from ectype.temporal.detect import (
    _calendar_cadence,
    detect_periods,
    epoch_us,
    format_duration,
    is_temporal_dtype,
)
from ectype.temporal.regular import (
    MAX_AR_ORDER,
    RegularSeriesModel,
    _cast_values,
    _choose_k,
    _iso,
    _lstsq,
    _parse_time,
    _stationary,
    fourier_basis,
)
from ectype.types import LogicalType

SECTION_KIND = "panel"
SECTION_FORMAT = 1
MIN_STEPS = 12
MIN_ENTITIES = 3
MAX_REGIMES = 6
MAX_INNOVATION_SAMPLE = 20_000
#: a GARCH fit must beat constant variance by this much AIC to be enabled
GARCH_MIN_AIC_GAIN = 2.0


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


def fit_garch(e: np.ndarray) -> tuple[Garch | None, dict[str, float]]:
    """GARCH(1,1) by Gaussian quasi-MLE on the rows of ``e`` (entities x time, NaN = missing).

    Returns ``(garch or None, {"aic_constant", "aic_garch"})``; the GARCH model is returned
    only if it beats constant variance by :data:`GARCH_MIN_AIC_GAIN` AIC points.
    """
    e = np.atleast_2d(np.asarray(e, dtype=np.float64))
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
        pers = 0.999 / (1 + math.exp(-x[1]))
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
    pers = 0.999 / (1 + math.exp(-res.x[1]))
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
    return _stationary(best[1]), aic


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


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------


class PanelModel:
    """Hierarchical panel: global trend/seasonality/regimes + entity-effect distribution."""

    kind: ClassVar[str] = SECTION_KIND

    def __init__(self) -> None:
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
        self.residual: dict[str, ResidualModel] = {}
        self.copula: GaussianCopula | None = None
        self.lifetime_levels = np.zeros(0)
        self.start_q = np.zeros(0)
        self.length_q = np.zeros(0)
        self.lagged_xcorr: dict[str, list[float]] = {}
        self.assumptions: list[str] = []
        self.diagnostics: dict[str, Any] = {}
        self.last_generation: dict[str, Any] = {}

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

    # -- fit -------------------------------------------------------------------------------
    def fit(self, df: pl.DataFrame, time_col: str, entity_col: str, value_cols: list[str] | str,
            policy: DisclosurePolicySpec | str | None = None, seed: int = 0, *,
            periods: list[float] | None = None, max_periods: int = 2,
            max_changepoints: int = MAX_REGIMES - 1, volatility: str = "auto") -> PanelModel:
        """Fit on a long panel ``df``. ``volatility`` is ``"auto"`` (GARCH if it wins by AIC)
        or ``"off"``."""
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
        self.time_col, self.entity_col, self.value_cols = time_col, entity_col, cols
        self.entity_dtype = "Int64" if df.schema[entity_col].is_integer() else "String"

        # ---- grid ----------------------------------------------------------------------
        d0 = (df.select([entity_col, time_col, *cols])
              .filter(pl.col(time_col).is_not_null() & pl.col(entity_col).is_not_null())
              .group_by([entity_col, time_col])
              .agg([pl.col(c).cast(pl.Float64).mean() for c in cols])
              .sort([entity_col, time_col]))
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
        ck.start, ck.end = (cast("dt.date | dt.datetime", d0[time_col].min()),
                            cast("dt.date | dt.datetime", d0[time_col].max()))
        steps_f = ck._steps(d0[time_col])
        steps = np.round(steps_f).astype(np.int64)
        if np.max(np.abs(steps_f - steps)) > 0.1:
            raise ProfilingError(f"timestamps are not aligned to the cadence {ck.cadence!r}")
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
        present = np.isfinite(Y).any(axis=0)
        first = np.argmax(present, axis=1)
        last = T - 1 - np.argmax(present[:, ::-1], axis=1)
        t = np.arange(T, dtype=np.float64)

        # ---- global time effects (two-way fixed effects) -------------------------------
        deltas = np.stack([_time_effects(Y[j]) for j in range(len(cols))])
        if periods is not None:
            per = sorted(float(p) for p in periods)
        else:
            found: set[float] = set()
            for j in range(len(cols)):
                found.update(detect_periods(deltas[j], cadence=ck.cadence,
                                            max_periods=max_periods))
            per = []
            for p in sorted(found):
                if not per or p > 1.05 * per[-1]:
                    per.append(p)
            per = per[:max_periods]
        per = [p for p in per if 2.0 <= p < T / 2.0]
        self.periods = [coarsen(p, pol) for p in per]
        for j, c in enumerate(cols):
            w = np.maximum(np.isfinite(Y[j]).sum(axis=0), 0.5).astype(np.float64)
            self.global_[c] = self._fit_global(t, deltas[j], self.periods, pol,
                                               max_changepoints, w)

        # ---- entity effects ------------------------------------------------------------
        lengths = last - first + 1
        self.seasonal_scale = bool(self.periods) and float(
            np.mean(lengths >= max(self.periods))) >= 0.8
        npar = 3 if self.seasonal_scale else 2
        self.param_names = [f"{c}.{k}" for c in cols
                            for k in ("intercept", "slope", "seasonal_scale")[:npar]]
        mids = 0.5 * (first + last)
        thetas: list[np.ndarray] = []
        covs: list[np.ndarray] = []
        used: list[int] = []
        resid = np.full_like(Y, np.nan)
        g_vals = {c: self.global_[c](t) for c in cols}
        s_vals = {c: self.global_[c].seasonal_part(t) for c in cols}
        min_len = npar + 4
        rho = 0.0
        for _pass in range(2):
            # pass 1: OLS; pass 2: prewhitened by the pooled lag-1 residual autocorrelation
            # (Cochrane-Orcutt) so the per-entity sampling covariance is honest
            thetas, covs, used = [], [], []
            for i in range(n_ent):
                th_i, cv_i, ok_i, r_i = [], [], True, []
                for j, c in enumerate(cols):
                    m = np.isfinite(Y[j, i])
                    u = np.where(m, Y[j, i] - g_vals[c], np.nan)
                    x = [np.ones(T), t - mids[i]]
                    if npar == 3:
                        x.append(s_vals[c])
                    xm = np.column_stack(x)
                    if rho > 0:
                        uw = u[1:] - rho * u[:-1]
                        xw = xm[1:] - rho * xm[:-1]
                    else:
                        uw, xw = u, xm
                    ok = np.isfinite(uw)
                    if ok.sum() < min_len or np.linalg.matrix_rank(xw[ok]) < npar:
                        ok_i = False
                        break
                    b, sse = _lstsq(xw[ok], uw[ok])
                    r_i.append((j, m, u[m] - xm[m] @ b))
                    s2 = sse / max(1, ok.sum() - npar)
                    th_i.append(b + (np.array([0, 0, 1.0]) if npar == 3 else 0.0))
                    cv_i.append(s2 * np.linalg.inv(xw[ok].T @ xw[ok]))
                if ok_i:
                    thetas.append(np.concatenate(th_i))
                    covs.append(_block_diag(cv_i))
                    used.append(i)
                    for j, m, r in r_i:
                        resid[j, i, m] = r
            if len(used) < MIN_ENTITIES:
                raise ProfilingError(f"only {len(used)} entities are long enough (>= "
                                     f"{min_len} steps) to estimate entity effects")
            if _pass == 0:
                rho = _pooled_lag1(resid)
                if rho < 0.05:
                    break
        th = np.asarray(thetas)
        samp = np.mean(np.asarray(covs), axis=0)
        emp = np.cov(th, rowvar=False).reshape(th.shape[1], th.shape[1])
        # method of moments: between-entity covariance = empirical - mean sampling covariance
        cov = _psd(emp - samp, floor=0.0)
        self.effect_mean = coarsen_array(th.mean(axis=0), pol)
        self.effect_cov = coarsen_array(cov, pol)
        # entities not used for the effects: residuals around the population-mean effects
        for i in sorted(set(range(n_ent)) - set(used)):
            for j, c in enumerate(cols):
                yy = Y[j, i]
                m = np.isfinite(yy)
                resid[j, i, m] = yy[m] - self._entity_mean(c, t[m], mids[i], self.effect_mean)

        # ---- residual process ----------------------------------------------------------
        innov_std: dict[str, np.ndarray] = {}
        for j, c in enumerate(cols):
            phi, aic = fit_pooled_ar(resid[j])
            phi = _stationary(coarsen_array(phi, pol)) if phi.size else phi
            e = _ar_innovations(resid[j], phi)
            g, gdiag = fit_garch(e) if volatility == "auto" else (None, {})
            if g is not None:
                g = Garch(coarsen(g.omega, pol), coarsen(g.alpha, pol), coarsen(g.beta, pol))
                z = e / garch_filter(e, g)
            else:
                z = e
            innov_std[c] = z
            vals = z[np.isfinite(z)]
            rng = stream(seed, "temporal", "panel", "innovation", c)
            if vals.size > MAX_INNOVATION_SAMPLE:
                vals = vals[np.sort(rng.choice(vals.size, MAX_INNOVATION_SAMPLE,
                                                replace=False))]
            col_schema = ColumnSchema(name=f"{c}__innovation",
                                      logical_type=LogicalType.CONTINUOUS,
                                      physical_dtype="Float64")
            marg, mdiag = fit_marginal(vals, col_schema, pol, rng)
            self.residual[c] = ResidualModel(
                phi=phi, innovation=marg, garch=g, dtype=str(df.schema[c]),
                diagnostics={"ar_aic": {k: coarsen(v, pol) for k, v in aic.items()},
                             "garch_aic": {k: coarsen(v, pol) for k, v in gdiag.items()},
                             "innovation_marginal": mdiag.get("chosen"),
                             "residual_std": coarsen(float(np.nanstd(resid[j])), pol)})

        self.copula = None
        self.lagged_xcorr = {}
        if len(cols) > 1:
            stack = np.stack([innov_std[c] for c in cols])
            ok = np.isfinite(stack).all(axis=0)
            if ok.sum() > 10 * len(cols):
                z = np.column_stack([
                    special.ndtri(np.clip(self.residual[c].innovation.cdf(innov_std[c][ok]),
                                          1e-6, 1 - 1e-6)) for c in cols])
                self.copula = GaussianCopula.fit(z, cols, policy=pol)
            for ia in range(len(cols)):
                for ib in range(len(cols)):
                    if ia == ib:
                        continue
                    xs = [_xcorr(resid[ia], resid[ib], k) for k in range(0, 4)]
                    self.lagged_xcorr[f"{cols[ia]}|{cols[ib]}"] = [coarsen(v, pol) for v in xs]

        # ---- lifetimes -----------------------------------------------------------------
        lev = quantile_levels(n_ent, pol)
        self.lifetime_levels = lev
        start_frac = first / T
        len_frac = lengths / np.maximum(1, T - first)
        self.start_q = coarsen_array(np.quantile(start_frac, lev), pol)
        self.length_q = coarsen_array(np.quantile(len_frac, lev), pol)

        self.diagnostics = {
            "n_steps": T, "n_entities": n_ent, "n_entities_with_effects": len(used),
            "residual_lag1_autocorrelation": coarsen(rho, pol),
            "regimes": {c: len(g.regimes) for c, g in self.global_.items()},
            "periods_source": "supplied" if periods is not None else "fft",
            "balanced": bool(np.all(first == 0) and np.all(last == T - 1)),
        }
        self.assumptions = self._assumptions()
        return self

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
        """Deterministic part of column ``c`` for an entity with effects ``theta``."""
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
               f"modeling assumption, not a verified forecast",
               "entity effects (intercept, slope" + (", seasonal scale" if self.seasonal_scale
                                                     else "") +
               ") are assumed multivariate normal across entities; synthetic entities are new "
               "draws, not copies of source entities",
               "the pooled AR residual process is assumed stationary and shared by all "
               "entities"]
        if any(r.garch is not None for r in self.residual.values()):
            out.append("residual volatility follows a GARCH(1,1) recursion")
        if self.lagged_xcorr:
            out.append("lagged cross-correlations between value columns are statistical "
                       "associations, not causal effects")
        return out

    # -- generate ----------------------------------------------------------------------------
    def generate(self, request: TemporalRequest, seed: int) -> pl.DataFrame:
        if not self.global_ or self.start is None or self.end is None:
            raise GenerationError("model is not fitted")
        # n_entities=None: as many (new) entities as the source panel had
        request = request.with_entities(self.n_entities, model="this panel model")
        if request.freq is not None and request.freq != self.cadence:
            raise GenerationError(f"this model was fitted at cadence {self.cadence!r}; it cannot "
                                  f"generate at freq {request.freq!r}")
        ck = self.clock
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
        K, n_ent = idx.len(), int(request.n_entities or 1)

        # lifetimes
        if request.count_policy == "natural" and self.start_q.size:
            rl = stream(seed, "temporal", "panel", "lifetimes")
            u = rl.random((n_ent, 2))
            sf = np.interp(u[:, 0], self.lifetime_levels, self.start_q)
            lf = np.interp(u[:, 1], self.lifetime_levels, self.length_q)
            first = np.clip(np.floor(sf * K), 0, K - 1).astype(np.int64)
            length = np.clip(np.round(lf * (K - first)), 1, K - first).astype(np.int64)
        else:
            first = np.zeros(n_ent, dtype=np.int64)
            length = np.full(n_ent, K, dtype=np.int64)
        last = first + length - 1
        mids = 0.5 * (steps[first] + steps[last])

        # entity effects
        re = stream(seed, "temporal", "panel", "entity_effects")
        zz = special.ndtri(np.clip(re.random((n_ent, self.effect_mean.size)), 1e-12,
                                   1 - 1e-12))
        theta = self.effect_mean + zz @ _sqrtm(self.effect_cov).T

        # residuals
        max_p = max(r.phi.size for r in self.residual.values())
        burn = int(request.warmup_periods) + 10 * max_p + 50
        total = burn + K
        d = len(self.value_cols)
        ri = stream(seed, "temporal", "panel", "innovations")
        if self.copula is not None:
            u = special.ndtr(self.copula.sample(n_ent * total, ri))
        else:
            u = ri.random((n_ent * total, d))
        u = np.clip(u, 1e-12, 1 - 1e-12).reshape(n_ent, total, d)
        out_vals: dict[str, np.ndarray] = {}
        for j, c in enumerate(self.value_cols):
            rm = self.residual[c]
            z = rm.innovation.ppf(u[:, :, j].ravel()).reshape(n_ent, total)
            e = _garch_simulate(z, rm.garch) if rm.garch is not None else z
            r = signal.lfilter([1.0], np.r_[1.0, -rm.phi], e, axis=1) if rm.phi.size else e
            y = np.empty((n_ent, K))
            for i in range(n_ent):
                y[i] = self._entity_mean(c, steps, mids[i], theta[i])
            out_vals[c] = y + r[:, burn:]

        # long frame within lifetimes
        k_idx = np.arange(K)
        alive = (k_idx[None, :] >= first[:, None]) & (k_idx[None, :] <= last[:, None])
        ei, ki = np.nonzero(alive)
        width = max(6, len(str(n_ent)))
        if self.entity_dtype == "Int64":
            ids = pl.Series(self.entity_col, ei + 1, dtype=pl.Int64)
        else:
            ids = pl.Series(self.entity_col, [f"entity_{i + 1:0{width}d}" for i in ei])
        cols: dict[str, Any] = {self.entity_col: ids,
                                self.time_col: idx.gather(ki).alias(self.time_col)}
        for c in self.value_cols:
            cols[c] = _cast_values(out_vals[c][ei, ki], self.residual[c].dtype, c)
        beyond = request.mode == "new_period" and float(steps.max()) > self.n_steps - 1
        self.last_generation = {"mode": request.mode, "n_rows": int(ei.size),
                                "n_entities": n_ent, "burn_in": burn,
                                "trend_extrapolated": bool(beyond)}
        return pl.DataFrame(cols)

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
        ck = self.clock
        return {
            "kind": SECTION_KIND, "format": SECTION_FORMAT, "enabled": True,
            "time_col": self.time_col, "entity_col": self.entity_col,
            "entity_dtype": self.entity_dtype,
            "time_dtype": {"kind": ck.time_kind, "time_unit": ck.time_unit,
                           "time_zone": ck.time_zone},
            "cadence": ck.cadence, "start": _iso(ck.start), "end": _iso(ck.end),
            "n_steps": self.n_steps, "n_entities": self.n_entities,
            "value_cols": list(self.value_cols), "periods": list(self.periods),
            "global": glob,
            "entity_effects": {
                "distribution": "multivariate_normal",
                "params": list(self.param_names),
                "seasonal_scale": self.seasonal_scale,
                "mean": store.put(f"{prefix}entity_effects.mean", self.effect_mean),
                "covariance": store.put(f"{prefix}entity_effects.covariance",
                                        self.effect_cov)},
            "lifetimes": {
                "levels": store.put(f"{prefix}lifetimes.levels", self.lifetime_levels),
                "start_fraction": store.put(f"{prefix}lifetimes.start_fraction", self.start_q),
                "length_fraction": store.put(f"{prefix}lifetimes.length_fraction",
                                             self.length_q)},
            "residual": res,
            "innovation_copula": (self.copula.to_spec(store, f"{prefix}innovation.")
                                  .model_dump(mode="json") if self.copula is not None
                                  else None),
            "lagged_cross_correlation": dict(self.lagged_xcorr),
            "assumptions": list(self.assumptions),
            "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def from_section(cls, section: dict[str, Any], store: ArrayStore) -> PanelModel:
        if section.get("kind") != SECTION_KIND:
            raise GenerationError(f"not a {SECTION_KIND} section: kind={section.get('kind')!r}")
        if int(section.get("format", 0)) > SECTION_FORMAT:
            raise GenerationError(f"unsupported {SECTION_KIND} section format "
                                  f"{section.get('format')}")
        m = cls()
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
        for c in m.value_cols:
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
        ee = section["entity_effects"]
        m.param_names = [str(p) for p in ee["params"]]
        m.seasonal_scale = bool(ee["seasonal_scale"])
        m.effect_mean = np.asarray(store.get(ee["mean"]), dtype=np.float64)
        m.effect_cov = np.asarray(store.get(ee["covariance"]), dtype=np.float64).reshape(
            m.effect_mean.size, m.effect_mean.size)
        lt = section["lifetimes"]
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


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _time_effects(y: np.ndarray, iters: int = 50) -> np.ndarray:
    """``delta_t`` of ``y_it = alpha_i + b_i t + delta_t`` (entities x time, NaN = missing).

    Entity intercepts *and* slopes are removed (normalised to mean zero), so ``delta`` is free
    of the composition drift that heterogeneous slopes and staggered lifetimes would cause.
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
    slope_ok = stt > 0
    alpha = np.zeros(y.shape[0])
    slope = np.zeros(y.shape[0])
    delta = np.zeros(y.shape[1])
    for _ in range(iters):
        fit = alpha[:, None] + slope[:, None] * tc
        delta = np.where(cnt_t > 0, ((yz - fit) * mf).sum(axis=0) / np.maximum(cnt_t, 1),
                         np.nan)
        dz = np.where(np.isfinite(delta), delta, 0.0)
        v = (yz - dz[None, :]) * mf
        a_new = v.sum(axis=1) / cnt_i
        b_new = np.where(slope_ok, (v * tc).sum(axis=1) / np.where(slope_ok, stt, 1.0), 0.0)
        a_new -= a_new.mean()
        b_new -= b_new[slope_ok].mean() if slope_ok.any() else 0.0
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


__all__ = ["GlobalComponent", "Garch", "PanelModel", "Regime", "detect_level_shifts",
           "fit_garch", "fit_pooled_ar", "garch_filter"]
