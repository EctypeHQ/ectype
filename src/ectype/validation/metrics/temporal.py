"""Temporal metrics (M19): autocorrelation, seasonal profile, spectrum and trend.

All four are arity-1 metrics on a numeric value column that need the **time ordering**:

* Construct them with ``time_col=...`` (``METRICS.get("temporal.acf")(time_col="date")``). The
  frame passed to ``measure`` must then contain that column; rows are sorted by it and values
  sharing a timestamp are averaged (so a panel collapses to its cross-entity mean series).
* With ``time_col=None`` (the registry's no-argument construction) the metric uses the single
  Date/Datetime column in the frame if there is exactly one, else the row order.
* ``applies_to`` is **False unless ``time_col`` is set**, so the generic target builder (which
  bootstraps rows and would destroy the ordering) skips these metrics. The targets engine must
  build temporal targets explicitly: instantiate with ``time_col``, call ``measure`` on the
  time-ordered table and use :meth:`noise_floor`, which is overridden with a moving-block
  bootstrap that keeps the timestamps in place.

Summaries are JSON-safe and policy-coarsened (significant digits); they hold aggregate
statistics only, never raw points:

* ``temporal.acf``: ``{"acf": [r_1..r_k]}`` of the linearly detrended series;
  distance = L2 norm of the difference over the common lags.
* ``temporal.seasonal_profile``: ``{"scale": sd, "periods": [{"period", "amplitude",
  "phase"}]}``. Periods (in cadence steps) come from the constructor or FFT detection; amplitude
  and phase (peak position in steps, measured from the Unix epoch when a time column is used, so
  different windows are comparable) are of the first harmonic. Distance = mean over reference
  periods of ``0.5 * (relative amplitude error + circular phase error / (P/2))``, both capped at 1;
  an unmatched reference period counts 1.
* ``temporal.spectrum``: ``{"bands": [log10 power share | null] * n_bands}`` over fixed
  log-spaced frequency bands (cycles per step) of the detrended, Hann-windowed periodogram;
  distance = RMS difference over bands present in both.
* ``temporal.trend``: ``{"slope", "unit": "per_day" | "per_step", "span", "scale"}``; distance
  = ``|slope_ref - slope_cand| * span_ref / scale_ref`` (trend difference accumulated over the
  reference window, in units of the reference standard deviation).

Event metrics (M21) are measured on the **time column itself** (``columns = [time column]``),
with an optional ``entity_col`` (gaps and transitions are taken within each entity). They also
apply only when ``time_col`` is set, and their noise floors resample gaps / sequences in blocks
(or whole entities) instead of rows:

* ``temporal.interarrival``: ``{"levels", "quantiles", "mean"}`` of the gaps in seconds at fixed
  levels (5%..95%); distance = mean absolute quantile difference / reference mean gap.
* ``temporal.burstiness``: ``{"B": (sigma - mu) / (sigma + mu)}`` of the gaps; distance =
  ``|B_ref - B_cand|``.
* ``temporal.transition`` (on a categorical column, ordered by ``time_col``):
  ``{"labels", "matrix", "weights"}``, a first-order transition matrix over categories pooled by
  ``min_category_support``, with cells below ``rare_cell_min`` suppressed; distance = mean
  total-variation distance between matching rows, weighted by the reference row shares.
"""

from __future__ import annotations

import copy
import math
from typing import Any, ClassVar, Literal

import numpy as np
import polars as pl

from ectype.fingerprint.disclosure import coarsen, pool_categories
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.temporal.detect import (
    DAY_US,
    detect_periods,
    epoch_us,
    infer_cadence,
    is_temporal_dtype,
)
from ectype.types import LogicalType
from ectype.validation.metrics.base import METRICS, Metric
from ectype.validation.metrics.univariate import (
    is_category,
    is_numeric,
    numeric_values,
)

MIN_POINTS = 16
N_BANDS = 16
F_MIN = 1.0 / 2048.0      # cycles per step; lowest band edge


class _Ordered:
    """Time-ordered values of one column."""

    def __init__(self, y: np.ndarray, t_us: np.ndarray | None) -> None:
        self.y = y
        self.t_us = t_us
        if t_us is not None and t_us.size >= 3:
            cad = infer_cadence(t_us)
            step = float(np.median(np.diff(np.unique(t_us))))
            self.step_us = step if step > 0 else float("nan")
            self.cadence = cad.cadence
        else:
            self.step_us = float("nan")
            self.cadence = None

    @property
    def n(self) -> int:
        return int(self.y.size)

    @property
    def has_time(self) -> bool:
        return self.t_us is not None and math.isfinite(self.step_us)

    def steps(self, absolute: bool = False) -> np.ndarray:
        """Time in cadence steps: from the first point, or from the Unix epoch."""
        if not self.has_time:
            return np.arange(self.n, dtype=np.float64)
        assert self.t_us is not None
        base = 0 if absolute else int(self.t_us[0])
        return (self.t_us - base).astype(np.float64) / self.step_us

    def detrended(self) -> np.ndarray:
        s = self.steps()
        if self.n < 3:
            return self.y - self.y.mean() if self.n else self.y
        return self.y - np.polyval(np.polyfit(s, self.y, 1), s)


class TemporalMetric(Metric):
    arity: ClassVar[Literal[1, 2, "all"]] = 1
    default_tolerance: ClassVar[float] = 0.2

    def __init__(self, time_col: str | None = None) -> None:
        self.time_col = time_col

    def applies_to(self, columns: tuple[ColumnSchema, ...]) -> bool:  # type: ignore[override]
        return (self.time_col is not None and len(columns) == 1 and is_numeric(columns[0])
                and columns[0].name != self.time_col)

    # -- data access -----------------------------------------------------------------------
    def _time_col(self, df: pl.DataFrame, value: str) -> str | None:
        if self.time_col is not None:
            if self.time_col not in df.columns:
                raise ValueError(f"time column {self.time_col!r} not in the frame; pass it "
                                 f"alongside the value column")
            return self.time_col
        cands = [c for c in df.columns if c != value and is_temporal_dtype(df.schema[c])]
        return cands[0] if len(cands) == 1 else None

    def ordered(self, df: pl.DataFrame, columns: list[ColumnSchema]) -> _Ordered:
        col = columns[0]
        tc = self._time_col(df, col.name)
        y = numeric_values(df[col.name], col)
        if tc is None:
            return _Ordered(y[np.isfinite(y)], None)
        d = pl.DataFrame({"t": df[tc], "y": y}).filter(pl.col("t").is_not_null()
                                                       & pl.col("y").is_not_nan())
        d = d.group_by("t").agg(pl.col("y").mean()).sort("t")
        return _Ordered(d["y"].to_numpy().astype(np.float64), epoch_us(d["t"]))

    # -- block bootstrap noise floor ----------------------------------------------------------
    def noise_floor(self, df: pl.DataFrame, columns: list[ColumnSchema],
                    policy: DisclosurePolicySpec, rng: np.random.Generator,
                    n_boot: int = 20, sample_size: int | None = None) -> float:
        """Moving-block bootstrap of the detrended values, timestamps kept in place."""
        ref = self.measure(df, columns, policy)
        o = self.ordered(df, columns)
        if o.n < MIN_POINTS:
            return 0.0
        s = o.steps()
        fit = np.polyval(np.polyfit(s, o.y, 1), s)
        resid = o.y - fit
        blk = int(max(5, round(o.n ** (1 / 3) * 2)))
        name = columns[0].name
        times = (pl.Series("t", o.t_us).cast(pl.Datetime("us")) if o.t_us is not None
                 else None)
        ds = []
        for _ in range(n_boot):
            starts = rng.integers(0, o.n - blk + 1, size=o.n // blk + 1)
            idx = np.concatenate([np.arange(a, a + blk) for a in starts])[: o.n]
            yb = fit + resid[idx]
            frame = pl.DataFrame({name: yb})
            if times is not None:
                frame = frame.with_columns(times.alias(self.time_col or "__time__"))
            m = copy.copy(self)
            m.time_col = (self.time_col or "__time__") if times is not None else None
            ds.append(self.distance(ref, m.measure(frame, [_float_schema(columns[0])], policy)))
        return float(np.quantile(ds, 0.95)) if ds else 0.0


def _float_schema(col: ColumnSchema) -> ColumnSchema:
    return col.model_copy(update={"logical_type": LogicalType.CONTINUOUS,
                                  "physical_dtype": "Float64", "datetime_unit": None})


def _c(x: float, policy: DisclosurePolicySpec) -> float:
    return coarsen(float(x), policy)


# ---------------------------------------------------------------------------------------------


def acf(y: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(y, dtype=np.float64) - np.mean(y)
    den = float(np.dot(x, x))
    if den <= 0:
        return np.zeros(max_lag)
    return np.array([float(np.dot(x[:-k], x[k:])) / den for k in range(1, max_lag + 1)])


@METRICS.register()
class ACFMetric(TemporalMetric):
    kind = "temporal.acf"
    family = "temporal.acf"
    default_tolerance = 0.2

    def __init__(self, time_col: str | None = None, max_lag: int = 10) -> None:
        super().__init__(time_col)
        self.max_lag = int(max_lag)

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        o = self.ordered(df, columns)
        if o.n < MIN_POINTS:
            return {"acf": []}
        k = min(self.max_lag, o.n // 4)
        return {"acf": [_c(v, policy) for v in acf(o.detrended(), k)]}

    def distance(self, reference: Any, candidate: Any) -> float:
        a, b = reference.get("acf", []), candidate.get("acf", [])
        k = min(len(a), len(b))
        if k == 0:
            return 0.0 if len(a) == len(b) else 1.0
        return float(np.linalg.norm(np.asarray(a[:k]) - np.asarray(b[:k])))


def harmonic_fit(y: np.ndarray, tau: np.ndarray, period: float) -> tuple[float, float]:
    """Amplitude and peak phase (steps in ``[0, P)``) of the first harmonic at ``period``."""
    w = 2 * np.pi * tau / period
    x = np.column_stack([np.ones(y.size), np.cos(w), np.sin(w)])
    b, *_ = np.linalg.lstsq(x, y, rcond=None)
    amp = float(np.hypot(b[1], b[2]))
    phase = float((math.atan2(b[2], b[1]) * period / (2 * np.pi)) % period)
    return amp, phase


@METRICS.register()
class SeasonalProfileMetric(TemporalMetric):
    kind = "temporal.seasonal_profile"
    family = "temporal.seasonal_profile"
    default_tolerance = 0.15

    def __init__(self, time_col: str | None = None, periods: list[float] | None = None,
                 max_periods: int = 3) -> None:
        super().__init__(time_col)
        self.periods = None if periods is None else [float(p) for p in periods]
        self.max_periods = int(max_periods)

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        o = self.ordered(df, columns)
        if o.n < MIN_POINTS:
            return {"scale": 0.0, "periods": []}
        y = o.detrended()
        per = self.periods if self.periods is not None else detect_periods(
            y, cadence=o.cadence, max_periods=self.max_periods)
        tau = o.steps(absolute=True)
        out = []
        for p in per:
            if not 2.0 <= p <= o.n / 1.5:
                continue
            amp, ph = harmonic_fit(y, tau, p)
            out.append({"period": _c(p, policy), "amplitude": _c(amp, policy),
                        "phase": _c(ph, policy)})
        return {"scale": _c(float(np.std(y)), policy), "periods": out}

    def distance(self, reference: Any, candidate: Any) -> float:
        ref, cand = reference.get("periods", []), candidate.get("periods", [])
        if not ref:
            return 0.0
        scale = float(reference.get("scale") or 0.0)
        errs = []
        for r in ref:
            p = float(r["period"])
            match = [c for c in cand if abs(float(c["period"]) - p) <= 0.05 * p]
            if not match:
                errs.append(1.0)
                continue
            c = min(match, key=lambda m: abs(float(m["period"]) - p))
            ar, ac = float(r["amplitude"]), float(c["amplitude"])
            amp_err = min(1.0, abs(ar - ac) / max(ar, 1e-3 * scale, 1e-12))
            dph = abs(float(r["phase"]) - float(c["phase"])) % p
            ph_err = min(dph, p - dph) / (p / 2.0)
            errs.append(0.5 * (amp_err + ph_err))
        return float(np.mean(errs))


@METRICS.register()
class SpectrumMetric(TemporalMetric):
    kind = "temporal.spectrum"
    family = "temporal.spectrum"
    default_tolerance = 0.3

    def __init__(self, time_col: str | None = None, n_bands: int = N_BANDS) -> None:
        super().__init__(time_col)
        self.n_bands = int(n_bands)

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        o = self.ordered(df, columns)
        if o.n < MIN_POINTS:
            return {"bands": []}
        y = o.detrended()
        sd = float(np.std(y))
        if sd <= 0:
            return {"bands": [None] * self.n_bands}
        p = np.abs(np.fft.rfft((y / sd) * np.hanning(o.n))) ** 2
        f = np.arange(p.size) / o.n
        p, f = p[1:], f[1:]
        edges = np.logspace(math.log10(F_MIN), math.log10(0.5), self.n_bands + 1)
        edges[-1] = 0.5 + 1e-12
        total = float(p.sum()) or 1.0
        bands: list[float | None] = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            m = (f >= lo) & (f < hi)
            bands.append(_c(math.log10(float(p[m].sum()) / total + 1e-8), policy)
                         if m.any() else None)
        return {"bands": bands}

    def distance(self, reference: Any, candidate: Any) -> float:
        a, b = reference.get("bands", []), candidate.get("bands", [])
        diffs = [float(x) - float(y) for x, y in zip(a, b, strict=False)
                 if x is not None and y is not None]
        if not diffs:
            return 0.0 if not a and not b else 1.0
        return float(np.sqrt(np.mean(np.square(diffs))))


@METRICS.register()
class TrendMetric(TemporalMetric):
    kind = "temporal.trend"
    family = "temporal.trend"
    default_tolerance = 0.25

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        o = self.ordered(df, columns)
        if o.n < 3:
            return {"slope": 0.0, "unit": "per_step", "span": 0.0, "scale": 0.0}
        if o.has_time:
            assert o.t_us is not None
            x = (o.t_us - o.t_us[0]).astype(np.float64) / DAY_US
            unit = "per_day"
        else:
            x = np.arange(o.n, dtype=np.float64)
            unit = "per_step"
        slope = float(np.polyfit(x, o.y, 1)[0])
        return {"slope": _c(slope, policy), "unit": unit, "span": _c(float(x[-1] - x[0]), policy),
                "scale": _c(float(np.std(o.y)), policy)}

    def distance(self, reference: Any, candidate: Any) -> float:
        if reference.get("unit") != candidate.get("unit"):
            return math.inf
        scale = float(reference.get("scale") or 0.0)
        span = float(reference.get("span") or 0.0)
        diff = abs(float(reference["slope"]) - float(candidate["slope"])) * span
        if scale <= 0:
            return 0.0 if diff == 0 else math.inf
        return float(diff / scale)


# ---------------------------------------------------------------------------------------------
# Event metrics (M21)
# ---------------------------------------------------------------------------------------------

GAP_LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


class EventMetric(Metric):
    """Base for metrics on event timestamps, optionally within entities."""

    arity: ClassVar[Literal[1, 2, "all"]] = 1
    default_tolerance: ClassVar[float] = 0.1

    def __init__(self, time_col: str | None = None, entity_col: str | None = None) -> None:
        self.time_col = time_col
        self.entity_col = entity_col

    def applies_to(self, columns: tuple[ColumnSchema, ...]) -> bool:  # type: ignore[override]
        return (self.time_col is not None and len(columns) == 1
                and columns[0].name == self.time_col)

    def _time(self, df: pl.DataFrame, columns: list[ColumnSchema]) -> str:
        tc = self.time_col or columns[0].name
        if tc not in df.columns or not is_temporal_dtype(df.schema[tc]):
            raise ValueError(f"time column {tc!r} must be a Date/Datetime column of the frame")
        return tc

    def sequences(self, df: pl.DataFrame, columns: list[ColumnSchema]) -> list[np.ndarray]:
        """Sorted event times (seconds) per entity."""
        tc = self._time(df, columns)
        ec = self.entity_col if self.entity_col in df.columns else None
        d = df.select([c for c in (ec, tc) if c is not None]).drop_nulls()
        t = epoch_us(d[tc]).astype(np.float64) / 1e6
        if ec is None:
            return [np.sort(t)]
        e = d[ec].rank("dense").cast(pl.Int64).to_numpy()
        o = np.lexsort((t, e))
        t, e = t[o], e[o]
        cuts = np.flatnonzero(np.diff(e)) + 1
        return np.split(t, cuts)

    def gaps(self, df: pl.DataFrame, columns: list[ColumnSchema]) -> np.ndarray:
        g = [np.diff(s) for s in self.sequences(df, columns) if s.size > 1]
        return np.concatenate(g) if g else np.zeros(0)

    def from_gaps(self, g: np.ndarray, policy: DisclosurePolicySpec) -> Any:
        raise NotImplementedError

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        return self.from_gaps(self.gaps(df, columns), policy)

    def noise_floor(self, df: pl.DataFrame, columns: list[ColumnSchema],
                    policy: DisclosurePolicySpec, rng: np.random.Generator,
                    n_boot: int = 20, sample_size: int | None = None) -> float:
        """Moving-block bootstrap of the gap sequence (keeps bursts together)."""
        g = self.gaps(df, columns)
        if g.size < MIN_POINTS:
            return 0.0
        ref = self.from_gaps(g, policy)
        blk = int(max(5, round(g.size ** (1 / 3) * 2)))
        ds = []
        for _ in range(n_boot):
            starts = rng.integers(0, g.size - blk + 1, size=g.size // blk + 1)
            idx = np.concatenate([np.arange(a, a + blk) for a in starts])[: g.size]
            ds.append(self.distance(ref, self.from_gaps(g[idx], policy)))
        return float(np.quantile(ds, 0.95))


@METRICS.register()
class InterarrivalMetric(EventMetric):
    kind = "temporal.interarrival"
    family = "temporal.interarrival"
    default_tolerance = 0.15

    def from_gaps(self, g: np.ndarray, policy: DisclosurePolicySpec) -> Any:
        if g.size < MIN_POINTS:
            return {"levels": list(GAP_LEVELS), "quantiles": [], "mean": 0.0}
        q = np.quantile(g, GAP_LEVELS)
        return {"levels": list(GAP_LEVELS), "quantiles": [_c(v, policy) for v in q],
                "mean": _c(float(g.mean()), policy)}

    def distance(self, reference: Any, candidate: Any) -> float:
        a, b = reference.get("quantiles", []), candidate.get("quantiles", [])
        if not a or not b:
            return 0.0 if not a and not b else 1.0
        scale = float(reference.get("mean") or 0.0)
        diff = float(np.mean(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))
        if scale <= 0:
            return 0.0 if diff == 0 else math.inf
        return diff / scale


def burstiness(g: np.ndarray) -> float:
    """Goh-Barabasi burstiness ``(sigma - mu) / (sigma + mu)`` of the gaps (0 = Poisson)."""
    g = np.asarray(g, dtype=np.float64)
    if g.size < 2:
        return 0.0
    mu, sd = float(g.mean()), float(g.std())
    return (sd - mu) / (sd + mu) if sd + mu > 0 else 0.0


@METRICS.register()
class BurstinessMetric(EventMetric):
    kind = "temporal.burstiness"
    family = "temporal.burstiness"
    default_tolerance = 0.05

    def from_gaps(self, g: np.ndarray, policy: DisclosurePolicySpec) -> Any:
        if g.size < MIN_POINTS:
            return {"B": None}
        return {"B": _c(burstiness(g), policy)}

    def distance(self, reference: Any, candidate: Any) -> float:
        a, b = reference.get("B"), candidate.get("B")
        if a is None or b is None:
            return 0.0 if a is None and b is None else 1.0
        return abs(float(a) - float(b))


@METRICS.register()
class TransitionMetric(Metric):
    """First-order transition matrix of a categorical column ordered by ``time_col``."""

    kind = "temporal.transition"
    family = "temporal.transition"
    arity: ClassVar[Literal[1, 2, "all"]] = 1
    default_tolerance = 0.05

    def __init__(self, time_col: str | None = None, entity_col: str | None = None) -> None:
        self.time_col = time_col
        self.entity_col = entity_col

    def applies_to(self, columns: tuple[ColumnSchema, ...]) -> bool:  # type: ignore[override]
        return (self.time_col is not None and len(columns) == 1 and is_category(columns[0])
                and columns[0].name != self.time_col)

    def sequences(self, df: pl.DataFrame, columns: list[ColumnSchema]) -> list[list[str]]:
        col = columns[0].name
        tc = self.time_col
        if tc is None:
            cands = [c for c in df.columns if c != col and is_temporal_dtype(df.schema[c])]
            tc = cands[0] if len(cands) == 1 else None
        ec = self.entity_col if self.entity_col in df.columns else None
        d = df.select([c for c in (ec, tc) if c is not None]
                      + [pl.col(col).cast(pl.String).alias("__state__")]).drop_nulls()
        keys = [c for c in (ec, tc) if c is not None]
        if keys:
            d = d.sort(keys, maintain_order=True)
        states = d["__state__"].to_list()
        if ec is None:
            return [states]
        e = d[ec].to_list()
        out: list[list[str]] = []
        for i, s in enumerate(states):
            if i == 0 or e[i] != e[i - 1]:
                out.append([])
            out[-1].append(s)
        return out

    def from_sequences(self, seqs: list[list[str]], policy: DisclosurePolicySpec) -> Any:
        flat = [s for q in seqs for s in q]
        if len(flat) < MIN_POINTS:
            return {"labels": [], "matrix": [], "weights": []}
        lab, cnt = np.unique(np.asarray(flat, dtype=str), return_counts=True)
        labels, _, _ = pool_categories(lab, cnt, policy)
        index = {v: i for i, v in enumerate(labels.tolist())}
        other = index.get("__other__", -1)
        k = labels.size
        c = np.zeros((k, k))
        for q in seqs:
            codes = np.array([index.get(s, other) for s in q], dtype=np.int64)
            if codes.size > 1 and (codes >= 0).all():
                np.add.at(c, (codes[:-1], codes[1:]), 1.0)
        c[c < policy.rare_cell_min] = 0.0
        tot = c.sum(axis=1)
        mat = [[_c(v, policy) for v in (c[i] / tot[i])] if tot[i] > 0 else None
               for i in range(k)]
        w = tot / tot.sum() if tot.sum() > 0 else tot
        return {"labels": labels.tolist(), "matrix": mat,
                "weights": [_c(float(v), policy) for v in w]}

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        return self.from_sequences(self.sequences(df, columns), policy)

    def distance(self, reference: Any, candidate: Any) -> float:
        rl, cl = reference.get("labels", []), candidate.get("labels", [])
        if not rl:
            return 0.0 if not cl else 1.0
        cidx = {v: i for i, v in enumerate(cl)}
        labels = list(dict.fromkeys([*rl, *cl]))
        tot, wsum = 0.0, 0.0
        for i, lab in enumerate(rl):
            row = reference["matrix"][i]
            w = float(reference["weights"][i])
            if row is None or w <= 0:
                continue
            p = {rl[j]: float(v) for j, v in enumerate(row)}
            ci = cidx.get(lab)
            crow = candidate["matrix"][ci] if ci is not None else None
            if crow is None:
                tvd = 1.0
            else:
                q = {cl[j]: float(v) for j, v in enumerate(crow)}
                tvd = 0.5 * sum(abs(p.get(x, 0.0) - q.get(x, 0.0)) for x in labels)
            tot += w * tvd
            wsum += w
        return float(tot / wsum) if wsum > 0 else 0.0

    def noise_floor(self, df: pl.DataFrame, columns: list[ColumnSchema],
                    policy: DisclosurePolicySpec, rng: np.random.Generator,
                    n_boot: int = 20, sample_size: int | None = None) -> float:
        """Resample whole entities, or blocks of a single sequence."""
        seqs = self.sequences(df, columns)
        ref = self.from_sequences(seqs, policy)
        ds = []
        for _ in range(n_boot):
            if len(seqs) > 1:
                pick = rng.integers(0, len(seqs), size=len(seqs))
                bs = [seqs[i] for i in pick]
            else:
                s = seqs[0] if seqs else []
                n = len(s)
                if n < MIN_POINTS:
                    return 0.0
                blk = int(max(5, round(n ** (1 / 3) * 2)))
                starts = rng.integers(0, n - blk + 1, size=n // blk + 1)
                bs = [s[a: a + blk] for a in starts]
            ds.append(self.distance(ref, self.from_sequences(bs, policy)))
        return float(np.quantile(ds, 0.95)) if ds else 0.0


__all__ = ["ACFMetric", "BurstinessMetric", "EventMetric", "InterarrivalMetric",
           "SeasonalProfileMetric", "SpectrumMetric", "TemporalMetric", "TransitionMetric",
           "TrendMetric", "acf", "burstiness", "harmonic_fit"]
