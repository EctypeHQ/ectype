"""Regular single-series temporal model (M19): ``y_t = T_t + S_t + R_t``.

* **Trend** ``T_t``: linear, log-linear or piecewise-linear (up to 3 hinge changepoints),
  chosen by held-out extrapolation error on the last 20% of the deseasonalised series.
* **Seasonality** ``S_t``: one Fourier profile per period (supplied, or detected by FFT). The
  components come from statsmodels MSTL when it is installed (``decomposition="auto"`` or
  ``"mstl"``), otherwise from a joint trend + Fourier least-squares fit. Each profile is stored
  as policy-coarsened Fourier coefficients (``K x 2`` array of cosine/sine weights).
* **Residual** ``R_t``: AR(p), ``p <= 7`` chosen by AIC, with innovations drawn from a fitted
  marginal (``profiling.univariate.fit_marginal``). With several value columns the innovations
  are joined by a Gaussian copula (``models.copulas.GaussianCopula``).

The time index ``t`` counts cadence steps from the training start. Generation is deterministic
(``rng.stream`` + inverse-CDF sampling) and starts each AR recursion with a discarded burn-in.
Generating a new period extrapolates the trend: that is a modeling assumption, recorded in the
section's ``"assumptions"`` list, not a verified forecast.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import math
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import polars as pl
from scipy import signal, special

from ectype.errors import GenerationError, ProfilingError
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import (
    coarsen,
    coarsen_array,
    count_minimum,
    rank_only,
    resolve_policy,
    stored_count,
    stored_share,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec, ModelSpec
from ectype.models.base import MarginalModel, marginal_from_spec
from ectype.models.copulas import GaussianCopula
from ectype.profiling.univariate import fit_marginal
from ectype.rng import stream
from ectype.temporal._counting import entities_counted
from ectype.temporal.contract import TemporalRequest, TimeUnit, time_index
from ectype.temporal.detect import (
    CADENCE_TOL,
    DAY_US,
    detect_periods,
    duration_us,
    epoch_us,
    infer_cadence,
    is_calendar,
    is_temporal_dtype,
    months_of,
    whole_fractions,
)
from ectype.types import LogicalType

SECTION_KIND = "regular_series"
SECTION_FORMAT = 1
MAX_AR_ORDER = 7
MAX_CHANGEPOINTS = 3
MAX_HARMONICS = 10
MIN_STEPS = 30
HOLDOUT_FRACTION = 0.2
#: an alternative trend must beat linear's held-out RMSE by this factor to be chosen
TREND_PREFERENCE = 0.95

_INSTALL_HINT = ("statsmodels is required for MSTL decomposition; install it with "
                 "`pip install ectype-data[temporal]` (or use decomposition='fourier')")

_DTYPES: dict[str, pl.DataType] = {
    "Float64": pl.Float64(), "Float32": pl.Float32(), "Int64": pl.Int64(), "Int32": pl.Int32(),
    "Int16": pl.Int16(), "Int8": pl.Int8(), "UInt64": pl.UInt64(), "UInt32": pl.UInt32(),
    "UInt16": pl.UInt16(), "UInt8": pl.UInt8(),
}


def has_statsmodels() -> bool:
    return importlib.util.find_spec("statsmodels") is not None


def _mstl():  # noqa: ANN202 - lazy optional import
    try:
        from statsmodels.tsa.seasonal import MSTL
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError(_INSTALL_HINT) from e
    return MSTL


# ---------------------------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------------------------


def fourier_basis(t: np.ndarray, period: float, k: int) -> np.ndarray:
    """``(n, 2k)`` columns ``cos(2 pi j t / P), sin(2 pi j t / P)`` for ``j = 1..k``."""
    t = np.asarray(t, dtype=np.float64)
    cols = []
    for j in range(1, k + 1):
        w = 2.0 * np.pi * j * t / period
        cols += [np.cos(w), np.sin(w)]
    return np.column_stack(cols) if cols else np.zeros((t.size, 0))


def _max_harmonics(period: float) -> int:
    return int(max(1, min(MAX_HARMONICS, math.floor((period - 1e-9) / 2.0))))


@dataclass
class SeasonalProfile:
    period: float                     # in cadence steps
    coef: np.ndarray                  # (K, 2): cosine and sine weights per harmonic

    def __call__(self, t: np.ndarray) -> np.ndarray:
        k = self.coef.shape[0]
        return fourier_basis(t, self.period, k) @ self.coef.reshape(-1)

    @property
    def amplitude(self) -> float:
        """Amplitude of the first harmonic."""
        return float(np.hypot(*self.coef[0])) if self.coef.size else 0.0

    @property
    def phase(self) -> float:
        """Peak position of the first harmonic, in steps within ``[0, period)``."""
        if not self.coef.size:
            return 0.0
        a, b = self.coef[0]
        return float((math.atan2(b, a) * self.period / (2 * np.pi)) % self.period)


@dataclass
class Trend:
    kind: str                          # "linear" | "log_linear" | "piecewise"
    intercept: float
    slope: float                       # per step (log scale for log_linear)
    changepoints: list[float] = field(default_factory=list)   # in steps
    deltas: list[float] = field(default_factory=list)         # slope changes at changepoints

    def __call__(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        lin = self.intercept + self.slope * t
        for c, d in zip(self.changepoints, self.deltas, strict=True):
            lin = lin + d * np.maximum(0.0, t - c)
        return np.exp(lin) if self.kind == "log_linear" else lin

    def final_slope(self) -> float:
        return self.slope + float(sum(self.deltas))


def _lstsq(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    sse = float(np.sum((y - x @ beta) ** 2))
    return beta, sse


def _bic(sse: float, n: int, k: int) -> float:
    return n * math.log(max(sse, 1e-300) / n) + k * math.log(n)


def _fit_piecewise(t: np.ndarray, d: np.ndarray, max_cp: int) -> Trend:
    """Greedy hinge selection on a candidate grid, keeping changepoints while BIC improves."""
    n = t.size
    lo, hi = t[0] + 0.1 * (t[-1] - t[0]), t[0] + 0.9 * (t[-1] - t[0])
    grid = np.unique(np.round(np.linspace(lo, hi, 25)))
    x = np.column_stack([np.ones(n), t])
    beta, sse = _lstsq(x, d)
    best_bic = _bic(sse, n, 2)
    cps: list[float] = []
    for _ in range(max_cp):
        cand = None
        for g in grid:
            if any(abs(g - c) < 0.05 * (t[-1] - t[0]) for c in cps):
                continue
            xg = np.column_stack([x, np.maximum(0.0, t - g)])
            b, s = _lstsq(xg, d)
            if cand is None or s < cand[1]:
                cand = (g, s, b, xg)
        if cand is None:
            break
        bic = _bic(cand[1], n, x.shape[1] + 2)   # slope change + location
        if bic >= best_bic - 2.0:
            break
        best_bic, x, beta = bic, cand[3], cand[2]
        cps.append(float(cand[0]))
    return Trend("piecewise", float(beta[0]), float(beta[1]), cps,
                 [float(b) for b in beta[2:]])


def _fit_trend_kind(kind: str, t: np.ndarray, d: np.ndarray) -> Trend | None:
    x = np.column_stack([np.ones(t.size), t])
    if kind == "linear":
        b, _ = _lstsq(x, d)
        return Trend("linear", float(b[0]), float(b[1]))
    if kind == "log_linear":
        if np.min(d) <= 0:
            return None
        b, _ = _lstsq(x, np.log(d))
        return Trend("log_linear", float(b[0]), float(b[1]))
    if kind == "piecewise":
        tr = _fit_piecewise(t, d, MAX_CHANGEPOINTS)
        return tr if tr.changepoints else None
    raise ValueError(kind)


def select_trend(t: np.ndarray, d: np.ndarray, kinds: tuple[str, ...] = (
        "linear", "log_linear", "piecewise")) -> tuple[Trend, dict[str, float]]:
    """Pick the trend family by held-out extrapolation RMSE, then refit it on all data."""
    n = t.size
    n_hold = max(5, int(round(HOLDOUT_FRACTION * n)))
    tr_t, tr_d, ho_t, ho_d = t[:-n_hold], d[:-n_hold], t[-n_hold:], d[-n_hold:]
    scores: dict[str, float] = {}
    for k in kinds:
        m = _fit_trend_kind(k, tr_t, tr_d)
        if m is None:
            continue
        with np.errstate(all="ignore"):
            err = float(np.sqrt(np.mean((ho_d - m(ho_t)) ** 2)))
        if math.isfinite(err):
            scores[k] = err
    best = "linear"
    for k, err in scores.items():
        if k != "linear" and err < TREND_PREFERENCE * scores.get("linear", math.inf) \
                and err < scores.get(best, math.inf):
            best = k
    final = _fit_trend_kind(best, t, d) or _fit_trend_kind("linear", t, d)
    assert final is not None
    return final, scores


def fit_ar(r: np.ndarray, max_order: int = MAX_AR_ORDER) -> tuple[np.ndarray, dict[str, float]]:
    """AR(p) by conditional least squares on a common sample; ``p`` minimises AIC."""
    r = np.asarray(r, dtype=np.float64)
    m = r.size - max_order
    if m < 10:
        return np.zeros(0), {}
    y = r[max_order:]
    lags = np.column_stack([r[max_order - i: r.size - i] for i in range(1, max_order + 1)])
    aic: dict[str, float] = {}
    best: tuple[float, np.ndarray] | None = None
    for p in range(0, max_order + 1):
        if p == 0:
            phi, sse = np.zeros(0), float(np.sum(y ** 2))
        else:
            phi, sse = _lstsq(lags[:, :p], y)
        a = m * math.log(max(sse, 1e-300) / m) + 2 * p
        aic[str(p)] = a
        if best is None or a < best[0] - 1e-9:
            best = (a, phi)
    assert best is not None
    return _stationary(best[1]), aic


def _stationary(phi: np.ndarray) -> np.ndarray:
    phi = np.asarray(phi, dtype=np.float64)
    for _ in range(200):
        if phi.size == 0 or np.all(np.abs(np.roots(np.r_[1.0, -phi])) < 0.995):
            return phi
        phi = phi * 0.97
    return np.zeros(0)  # pragma: no cover


def ar_innovations(r: np.ndarray, phi: np.ndarray, start: int) -> np.ndarray:
    out = r[start:].copy()
    for i, c in enumerate(phi, start=1):
        out -= c * r[start - i: r.size - i]
    return out


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------


@dataclass
class SeriesComponents:
    trend: Trend
    seasonal: list[SeasonalProfile]
    phi: np.ndarray
    innovation: MarginalModel
    dtype: str = "Float64"
    residual_std: float = 0.0
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def mean(self, t: np.ndarray) -> np.ndarray:
        out = self.trend(t)
        for s in self.seasonal:
            out = out + s(t)
        return out


class RegularSeriesModel:
    """Trend + Fourier seasonality + AR residual for value columns on a regular cadence."""

    kind: ClassVar[str] = SECTION_KIND

    def __init__(self) -> None:
        self.time_col: str = ""
        self.value_cols: list[str] = []
        self.cadence: str = ""
        self.start: dt.date | dt.datetime | None = None
        self.end: dt.date | dt.datetime | None = None
        self.n_steps: int = 0
        self.time_kind: str = "datetime"     # "date" | "datetime"
        self.time_unit: TimeUnit = "us"
        self.time_zone: str | None = None
        self.periods: list[float] = []
        self.decomposition: str = "fourier"
        self.components: dict[str, SeriesComponents] = {}
        self.copula: GaussianCopula | None = None
        self.assumptions: list[str] = []
        self.diagnostics: dict[str, Any] = {}
        self.last_generation: dict[str, Any] = {}
        #: the series as the model reads it (one row per timestamp; ADR-0031: values by rank
        #: where the rule says so), for the temporal targets of the pipeline; never serialised
        self.clean_frame: pl.DataFrame | None = None

    # -- time helpers --------------------------------------------------------------------------
    def _steps(self, ts: pl.Series) -> np.ndarray:
        """Cadence steps of timestamps ``ts`` since the training start."""
        assert self.start is not None
        if is_calendar(self.cadence):
            k = months_of(self.cadence)
            s0 = pl.Series([self.start])
            m0 = s0.dt.year().item() * 12 + s0.dt.month().item() - 1
            m = (ts.dt.year().cast(pl.Int64) * 12 + ts.dt.month().cast(pl.Int64) - 1).to_numpy()
            return (m - m0) / k
        t0 = epoch_us(pl.Series([self.start]).cast(ts.dtype) if ts.dtype != pl.Date
                      else pl.Series([self.start]))[0]
        return (epoch_us(ts) - t0) / duration_us(self.cadence)

    def _coerce_time(self, x: dt.date | dt.datetime) -> dt.date | dt.datetime:
        if self.time_kind == "date":
            return x.date() if isinstance(x, dt.datetime) else x
        if not isinstance(x, dt.datetime):
            return dt.datetime(x.year, x.month, x.day)
        return x

    def _index(self, start: dt.date | dt.datetime, periods: int | None,
               end: dt.date | dt.datetime | None) -> pl.Series:
        s = time_index(self._coerce_time(start), self.cadence, periods=periods,
                       end=None if end is None else self._coerce_time(end),
                       time_unit=self.time_unit, time_zone=self.time_zone)
        if self.time_kind == "date":
            return s.cast(pl.Date)
        return s.cast(pl.Datetime(self.time_unit, self.time_zone))

    # -- fit -------------------------------------------------------------------------------------
    def fit(self, df: pl.DataFrame, time_col: str, value_cols: list[str] | str,
            policy: DisclosurePolicySpec | str | None = None, seed: int = 0, *,
            periods: list[float] | None = None, decomposition: str = "auto",
            max_periods: int = 3) -> RegularSeriesModel:
        """Fit on ``df``. ``periods`` (in cadence steps) override FFT detection;
        ``decomposition`` is ``"auto"`` (MSTL if statsmodels is installed, else Fourier),
        ``"mstl"`` or ``"fourier"``."""
        pol = resolve_policy(policy)
        cols = [value_cols] if isinstance(value_cols, str) else list(value_cols)
        if time_col not in df.columns:
            raise ProfilingError(f"time column {time_col!r} not found")
        if not is_temporal_dtype(df.schema[time_col]):
            raise ProfilingError(f"time column {time_col!r} must be pl.Date or pl.Datetime, "
                                 f"not {df.schema[time_col]}")
        for c in cols:
            if c not in df.columns or not df.schema[c].is_numeric():
                raise ProfilingError(f"value column {c!r} must be an existing numeric column")
        if not cols:
            raise ProfilingError("at least one value column is required")
        if decomposition not in ("auto", "mstl", "fourier"):
            raise ProfilingError(f"unknown decomposition {decomposition!r}")
        if decomposition == "mstl" and not has_statsmodels():
            raise ImportError(_INSTALL_HINT)
        use_mstl = decomposition == "mstl" or (decomposition == "auto" and has_statsmodels())

        tdt = df.schema[time_col]
        self.time_kind = "date" if tdt == pl.Date else "datetime"
        if isinstance(tdt, pl.Datetime):
            self.time_unit, self.time_zone = tdt.time_unit or "us", tdt.time_zone
        self.time_col, self.value_cols = time_col, cols

        # ---- regular grid ----------------------------------------------------------------
        d0 = df.select([time_col, *cols]).filter(pl.col(time_col).is_not_null())
        n_dup = d0.height - d0[time_col].n_unique()
        d0 = d0.group_by(time_col).agg([pl.col(c).cast(pl.Float64).mean() for c in cols]) \
            .sort(time_col)
        m_cnt = count_minimum(pol)
        if m_cnt > 1:
            # the m - 1 most extreme values on each side enter by rank only (ADR-0031)
            d0 = d0.with_columns([pl.Series(c, _by_rank(d0[c].to_numpy(), pol)).fill_nan(None)
                                  for c in cols])
        cad = infer_cadence(epoch_us(d0[time_col]))
        if m_cnt > 1 and cad.cadence is not None and not entities_counted():
            # the m - 1 earliest and latest rows enter by rank (ADR-0031, rows counted): a row
            # further than one step from its neighbour towards the middle is placed one step
            # from it, so that a row far before (after) the others counts as the row one step
            # out; no row is left out, and a regular series is unchanged. (With entities
            # counted, the first round's series is kept whole: the window as it is.)
            ts = _ends_by_rank(d0[time_col], cad.cadence, m_cnt)
            if ts is not None:
                d0 = d0.with_columns(ts.alias(time_col))
                cad = infer_cadence(epoch_us(d0[time_col]))
        if m_cnt > 1:
            self.clean_frame = d0
        if cad.cadence is None or d0.height < MIN_STEPS:
            raise ProfilingError(f"{time_col!r} is not a regular series with >= {MIN_STEPS} "
                                 f"steps (regularity {cad.regularity:.2f}, {d0.height} "
                                 f"distinct timestamps); use an event or panel model")
        self.cadence = cad.cadence
        self.start, self.end = d0[time_col][0], d0[time_col][-1]
        grid = self._index(self.start, None, self.end).alias(time_col).to_frame()
        full = grid.join(d0, on=time_col, how="left")
        n_filled = {c: int(full[c].null_count()) for c in cols}
        full = full.with_columns([pl.col(c).interpolate().forward_fill().backward_fill()
                                  for c in cols])
        self.n_steps = full.height
        if self.n_steps < MIN_STEPS:
            raise ProfilingError(f"series too short: {self.n_steps} < {MIN_STEPS} steps")
        t = np.arange(self.n_steps, dtype=np.float64)

        # ---- periods ---------------------------------------------------------------------
        if periods is not None:
            per = sorted(float(p) for p in periods)
        else:
            found: set[float] = set()
            for c in cols:
                found.update(detect_periods(full[c].to_numpy(), cadence=self.cadence,
                                            max_periods=max_periods, min_rows=m_cnt))
            per = []
            for p in sorted(found):   # merge near-identical estimates from different columns
                if not per or p > 1.05 * per[-1]:
                    per.append(p)
            per = whole_fractions(per[:max_periods], self.n_steps, self.cadence)
        per = [p for p in per if 2.0 <= p < self.n_steps / 2.0]
        self.periods = [coarsen(p, pol) for p in per]
        self.decomposition = "mstl" if (use_mstl and per) else "fourier"

        # ---- per-column components -------------------------------------------------------
        innov: dict[str, np.ndarray] = {}
        for c in cols:
            y = full[c].to_numpy().astype(np.float64)
            seasonal = self._fit_seasonal(t, y, per, pol)
            s_sum = sum((s(t) for s in seasonal), np.zeros_like(t))
            dseas = y - s_sum
            trend, scores = select_trend(t, dseas)
            trend = _coarsen_trend(trend, pol)
            r = dseas - trend(t)
            phi, aic = fit_ar(r)
            phi = _stationary(coarsen_array(phi, pol)) if phi.size else phi
            e = ar_innovations(r, phi, MAX_AR_ORDER)
            innov[c] = e
            col_schema = ColumnSchema(name=f"{c}__innovation",
                                      logical_type=LogicalType.CONTINUOUS,
                                      physical_dtype="Float64")
            marg, mdiag = fit_marginal(e, col_schema, pol, stream(seed, "temporal", "regular",
                                                                  "innovation", c))
            self.components[c] = SeriesComponents(
                trend=trend, seasonal=seasonal, phi=phi, innovation=marg,
                dtype=str(df.schema[c]), residual_std=coarsen(float(np.std(r)), pol),
                diagnostics={"trend_holdout_rmse": {k: coarsen(v, pol)
                                                    for k, v in scores.items()},
                             "ar_aic": {k: coarsen(v, pol) for k, v in aic.items()},
                             "innovation_marginal": mdiag.get("chosen"),
                             "n_filled": (stored_count(n_filled[c], self.n_steps, pol)
                                          if m_cnt > 1 else n_filled[c])})

        # ---- innovation copula -----------------------------------------------------------
        self.copula = None
        if len(cols) > 1:
            z = np.column_stack([
                special.ndtri(np.clip(self.components[c].innovation.cdf(innov[c]),
                                      1e-6, 1 - 1e-6)) for c in cols])
            self.copula = GaussianCopula.fit(z, cols, policy=pol)

        self.diagnostics = {"n_steps": self.n_steps, "n_duplicate_timestamps": int(n_dup),
                            "regularity": coarsen(cad.regularity, pol),
                            "n_gaps": cad.n_gaps,
                            "periods_source": "supplied" if periods is not None else "fft"}
        if m_cnt > 1:
            # stored counts (ADR-0031): none below the minimum, a multiple of it otherwise
            nd = max(d0.height - 1, 1)
            self.diagnostics.update(
                n_duplicate_timestamps=stored_count(int(n_dup), int(df.height), pol),
                regularity=stored_share(int(round(cad.regularity * nd)), nd, pol),
                n_gaps=stored_count(int(cad.n_gaps), nd, pol))
        self.assumptions = self._assumptions()
        return self

    def _fit_seasonal(self, t: np.ndarray, y: np.ndarray, per: list[float],
                      pol: DisclosurePolicySpec) -> list[SeasonalProfile]:
        if not per:
            return []
        n = t.size
        ones = np.column_stack([np.ones(n), t])
        if self.decomposition == "mstl":
            mstl = _mstl()
            res = mstl(y, periods=[max(2, int(round(p))) for p in per]).fit()
            comps = np.asarray(res.seasonal).reshape(n, -1)
            out = []
            for j, p in enumerate(per):
                k = _choose_k(t, comps[:, j], [p], ones[:, :1], j=0)
                x = fourier_basis(t, p, k)
                b, _ = _lstsq(np.column_stack([np.ones(n), x]), comps[:, j])
                out.append(SeasonalProfile(p, coarsen_array(b[1:].reshape(k, 2), pol)))
            return out
        # joint trend + Fourier least squares
        ks = [_max_harmonics(p) for p in per]
        for j, p in enumerate(per):
            others = [fourier_basis(t, q, ks[i]) for i, q in enumerate(per) if i != j]
            base = np.column_stack([ones, *others]) if others else ones
            ks[j] = _choose_k(t, y, [p], base, j=0)
        x = np.column_stack([ones, *[fourier_basis(t, p, k) for p, k in zip(per, ks,
                                                                             strict=True)]])
        b, _ = _lstsq(x, y)
        out, pos = [], 2
        for p, k in zip(per, ks, strict=True):
            out.append(SeasonalProfile(p, coarsen_array(b[pos: pos + 2 * k].reshape(k, 2), pol)))
            pos += 2 * k
        return out

    def _assumptions(self) -> list[str]:
        out = []
        for c, comp in self.components.items():
            tr = comp.trend
            out.append(f"new_period generation extrapolates the fitted {tr.kind} trend of {c!r} "
                       f"beyond the training window ({self.start} .. {self.end}); this is a "
                       f"modeling assumption, not a verified forecast")
        if self.periods:
            out.append(f"seasonal profiles (periods {self.periods} steps of {self.cadence}) are "
                       f"assumed stable over time")
        out.append("the AR residual process is assumed stationary; innovations are i.i.d. "
                   "draws from the fitted marginal" + (" joined by a Gaussian copula"
                                                       if self.copula is not None else ""))
        return out

    # -- generate ----------------------------------------------------------------------------
    def generate(self, request: TemporalRequest, seed: int) -> pl.DataFrame:
        if not self.components or self.start is None or self.end is None:
            raise GenerationError("model is not fitted")
        if request.freq is not None and request.freq != self.cadence:
            raise GenerationError(f"this model was fitted at cadence {self.cadence!r}; it cannot "
                                  f"generate at freq {request.freq!r} (resampling the cadence "
                                  f"is not supported)")
        if request.n_entities not in (None, 1):
            raise GenerationError("RegularSeriesModel generates a single series; "
                                  f"n_entities={request.n_entities} needs a panel model")
        if request.mode == "new_period":
            start = request.start or self._index(self.end, 2, None)[1]
            idx = self._index(start, None if request.end is not None
                              else request.n_periods(), request.end)
        else:
            start = request.start or self.start
            n = request.n_periods()
            if request.end is not None:
                idx = self._index(start, None, request.end)
            elif n is not None:
                idx = self._index(start, n, None)
            else:
                idx = self._index(start, None, self.end)
        if idx.len() == 0:
            raise GenerationError("the requested window contains no time steps")
        steps = self._steps(idx)
        if not np.allclose(steps, np.round(steps)):
            raise GenerationError(f"start {start} is not aligned with the fitted cadence "
                                  f"{self.cadence!r} from {self.start}")
        n_out = idx.len()
        max_p = max(comp.phi.size for comp in self.components.values())
        burn = int(request.warmup_periods) + (10 * max_p + 50 if max_p else 0)
        total = burn + n_out
        d = len(self.value_cols)
        rng = stream(seed, "temporal", "regular", "innovations")
        if self.copula is not None:
            u = special.ndtr(self.copula.sample(total, rng))
        else:
            u = rng.random((total, d))
        u = np.clip(u, 1e-12, 1 - 1e-12)

        out: dict[str, Any] = {self.time_col: idx.alias(self.time_col)}
        for j, c in enumerate(self.value_cols):
            comp = self.components[c]
            e = comp.innovation.ppf(u[:, j])
            r = signal.lfilter([1.0], np.r_[1.0, -comp.phi], e) if comp.phi.size else e
            y = comp.mean(steps) + r[burn:]
            out[c] = _cast_values(y, comp.dtype, c)
        beyond = request.mode == "new_period" and steps.max() > self.n_steps - 1
        self.last_generation = {"mode": request.mode, "n_rows": n_out, "burn_in": burn,
                                "trend_extrapolated": bool(beyond)}
        return pl.DataFrame(out)

    # -- serialisation -----------------------------------------------------------------------
    def to_section(self, store: ArrayStore, prefix: str = "temporal.") -> dict[str, Any]:
        cols: dict[str, Any] = {}
        for c, comp in self.components.items():
            tr = comp.trend
            seas = []
            for s in comp.seasonal:
                ref = store.put(f"{prefix}{c}.seasonal.{s.period:g}", s.coef)
                seas.append({"period": s.period, "harmonics": int(s.coef.shape[0]),
                             "coefficients": ref, "amplitude": s.amplitude, "phase": s.phase})
            cols[c] = {
                "dtype": comp.dtype,
                "trend": {"kind": tr.kind, "intercept": tr.intercept, "slope": tr.slope,
                          "changepoints": list(tr.changepoints), "deltas": list(tr.deltas)},
                "seasonal": seas,
                "ar": {"order": int(comp.phi.size), "coef": [float(v) for v in comp.phi]},
                "innovation": comp.innovation.to_spec(store, f"{prefix}{c}.innovation.")
                .model_dump(mode="json"),
                "residual_std": comp.residual_std,
                "diagnostics": comp.diagnostics,
            }
        return {
            "kind": SECTION_KIND, "format": SECTION_FORMAT, "enabled": True,
            "time_col": self.time_col,
            "time_dtype": {"kind": self.time_kind, "time_unit": self.time_unit,
                           "time_zone": self.time_zone},
            "cadence": self.cadence, "start": _iso(self.start), "end": _iso(self.end),
            "n_steps": self.n_steps, "value_cols": list(self.value_cols),
            "periods": list(self.periods), "decomposition": self.decomposition,
            "columns": cols,
            "innovation_copula": (self.copula.to_spec(store, f"{prefix}innovation.")
                                  .model_dump(mode="json") if self.copula is not None
                                  else None),
            "assumptions": list(self.assumptions),
            "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def from_section(cls, section: dict[str, Any], store: ArrayStore) -> RegularSeriesModel:
        if section.get("kind") != SECTION_KIND:
            raise GenerationError(f"not a {SECTION_KIND} section: kind={section.get('kind')!r}")
        if int(section.get("format", 0)) > SECTION_FORMAT:
            raise GenerationError(f"unsupported {SECTION_KIND} section format "
                                  f"{section.get('format')}")
        m = cls()
        m.time_col = str(section["time_col"])
        td = section["time_dtype"]
        m.time_kind, m.time_unit, m.time_zone = td["kind"], td["time_unit"], td["time_zone"]
        m.cadence = str(section["cadence"])
        m.start = _parse_time(section["start"], m.time_kind)
        m.end = _parse_time(section["end"], m.time_kind)
        m.n_steps = int(section["n_steps"])
        m.value_cols = [str(c) for c in section["value_cols"]]
        m.periods = [float(p) for p in section.get("periods", [])]
        m.decomposition = str(section.get("decomposition", "fourier"))
        for c in m.value_cols:
            cs = section["columns"][c]
            tr = cs["trend"]
            m.components[c] = SeriesComponents(
                trend=Trend(tr["kind"], float(tr["intercept"]), float(tr["slope"]),
                            [float(v) for v in tr.get("changepoints", [])],
                            [float(v) for v in tr.get("deltas", [])]),
                seasonal=[SeasonalProfile(float(s["period"]),
                                          np.asarray(store.get(s["coefficients"]),
                                                     dtype=np.float64).reshape(-1, 2))
                          for s in cs["seasonal"]],
                phi=np.asarray(cs["ar"]["coef"], dtype=np.float64),
                innovation=marginal_from_spec(ModelSpec.model_validate(cs["innovation"]), store),
                dtype=str(cs.get("dtype", "Float64")),
                residual_std=float(cs.get("residual_std", 0.0)),
                diagnostics=dict(cs.get("diagnostics", {})))
        cop = section.get("innovation_copula")
        m.copula = GaussianCopula.from_spec(ModelSpec.model_validate(cop), store) if cop else None
        m.assumptions = [str(a) for a in section.get("assumptions", [])]
        m.diagnostics = dict(section.get("diagnostics", {}))
        return m


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _choose_k(t: np.ndarray, y: np.ndarray, per: list[float], base: np.ndarray,
              j: int) -> int:
    """Harmonic count for ``per[j]`` by BIC, given the other regressors in ``base``."""
    n = t.size
    best_k, best = 1, math.inf
    for k in range(1, _max_harmonics(per[j]) + 1):
        x = np.column_stack([base, fourier_basis(t, per[j], k)])
        _, sse = _lstsq(x, y)
        b = _bic(sse, n, x.shape[1])
        if b < best - 1e-9:
            best_k, best = k, b
    return best_k


def _coarsen_trend(tr: Trend, pol: DisclosurePolicySpec) -> Trend:
    return Trend(tr.kind, coarsen(tr.intercept, pol), coarsen(tr.slope, pol),
                 [float(round(c)) for c in tr.changepoints],
                 [coarsen(d, pol) for d in tr.deltas])


def _ends_by_rank(ts: pl.Series, cadence: str, m: int) -> pl.Series | None:
    """The sorted distinct timestamps ``ts`` with the ``m - 1`` earliest and the ``m - 1``
    latest entering by rank (ADR-0031): from the middle outwards, a timestamp more than one
    step of ``cadence`` (and a tenth) from its neighbour towards the middle is placed exactly
    one step from it. ``None`` when nothing moves."""
    n = ts.len()
    k = min(m - 1, (n - 1) // 2)
    if k <= 0:
        return None
    tol = CADENCE_TOL * (months_of(cadence) * 28 * DAY_US if is_calendar(cadence)
                         else duration_us(cadence))
    us = epoch_us(ts).astype(np.int64)
    out = ts.clone()
    moved = False

    def step(x: pl.Series, sign: str) -> pl.Series:
        return x.dt.offset_by(sign + cadence)

    for i in range(k - 1, -1, -1):                         # the earliest, inwards first
        lim = step(out.slice(i + 1, 1), "-")
        if us[i] < int(epoch_us(lim)[0]) - tol:
            out = out.scatter(i, lim)
            us[i] = int(epoch_us(lim)[0])
            moved = True
    for i in range(n - k, n):                              # the latest
        lim = step(out.slice(i - 1, 1), "")
        if us[i] > int(epoch_us(lim)[0]) + tol:
            out = out.scatter(i, lim)
            us[i] = int(epoch_us(lim)[0])
            moved = True
    return out if moved else None


def _by_rank(y: np.ndarray, policy: DisclosurePolicySpec) -> np.ndarray:
    """``y`` with its finite values through ``disclosure.rank_only``."""
    out = np.asarray(y, dtype=np.float64).copy()
    ok = np.isfinite(out)
    if ok.any():
        out[ok] = rank_only(out[ok], policy)
    return out


def _cast_values(y: np.ndarray, dtype: str, name: str) -> pl.Series:
    target = _DTYPES.get(dtype, pl.Float64())
    if target.is_integer():
        return pl.Series(name, np.round(y)).cast(target, strict=False)
    return pl.Series(name, y, dtype=pl.Float64).cast(target)


def _iso(x: dt.date | dt.datetime | None) -> str | None:
    return None if x is None else x.isoformat()


def _parse_time(s: str | None, kind: str) -> dt.date | dt.datetime | None:
    if s is None:
        return None
    return dt.date.fromisoformat(s) if kind == "date" else dt.datetime.fromisoformat(s)


__all__ = ["RegularSeriesModel", "SeasonalProfile", "Trend", "fit_ar", "fourier_basis",
           "select_trend", "has_statsmodels"]
