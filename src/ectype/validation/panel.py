"""Validation of panel output (ADR-0026, section 6).

A panel fingerprint (temporal section of kind ``panel``) records **panel targets** at fit
time, measured on the rows the continuous model was fitted on (outage periods and partial
periods left out), per value column:

=================  =====================================================================
``panel.spread``   between-entity spread: standard deviation of the log entity means (a
                   column on a log scale or otherwise positive), or of the entity means
                   over the pooled within-entity standard deviation (a signed column)
``panel.within``   within-entity variation: mean coefficient of variation of the entities
                   (signed: mean entity standard deviation over the overall one)
``panel.step``     typical change from one period to the next: median absolute change over
                   the entity's mean absolute value (signed: over the within-entity sd)
``panel.lag1``     pooled within-entity lag-1 autocorrelation (entity means removed)
``panel.peak``     the largest values against the entity's typical level: the policy's
                   upper clip bound (at least ``min_category_support`` rows beyond it) of
                   value over entity median (signed: absolute deviation from the entity
                   median over the within-entity sd)
``panel.range``    share of rows outside the column's stored range (the schema's bounds),
                   its standard deviation from a bootstrap of entities
``panel.state``    for a discrete state column: the share of its dominant value
``panel.season``   likeness to the same time one season earlier: the mean over entities of
                   the entity's own correlation between its values one natural cycle of the
                   cadence apart (52 weeks, 12 months, 7 and 365 days), on the log scale for a
                   positive column. Read at the natural cycle whether or not the model found
                   a season, so a season the fit missed fails here
=================  =====================================================================

``panel.season`` targets are kept in a list of their own (``season_targets``), which engines
before 0.3.3 pass over; a cycle the history is too short for is listed as not assessed.

Entity statistics use entities with at least 3 periods, and are stored only when there are at
least ``min_category_support`` such entities. Every count and share a target stores (its
``n``, the shares of a state and of rows outside the range, ``n_rows``) is a stored count or
share of ADR-0031: none below the policy's minimum, the total when its complement is below
it, a multiple of the minimum otherwise. Each target stores its value and a
sampling standard deviation: a bootstrap over entities (30 resamples, seeded), except for a
state share (binomial over rows). The tolerance is set at validation for
the two sizes involved: ``max(floor, 1.96 * sd * sqrt(1 + n_source / n_validated))`` (``n``:
entities, or rows for a state share), with the stated floors of ``FLOORS``. Distances are
absolute for ``spread``, ``lag1`` and the shares, and absolute log ratios for ``within``,
``step`` and ``peak``.

Nothing is tuned against these targets (the calibrator never adjusts the temporal model), so
they are evidence in the sense of the sealed targets: the verdict is the sealed verdict's rule,
Benjamini-Hochberg over the panel targets at the chosen sensitivity, a failed target getting
``p = 2 (1 - Phi(1.96 d / tol))``. Structural checks are absolute: the panel's columns and
dtypes, one row per (entity, period), whole numbers in whole-number columns, no negative
values in a column whose source has none.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from scipy import special

from ectype.fingerprint.disclosure import (
    clip_bounds,
    coarsen,
    count_minimum,
    stored_count,
)
from ectype.fingerprint.schema import DisclosurePolicySpec
from ectype.rng import stream
from ectype.temporal._counting import entities_counted
from ectype.temporal.detect import epoch_us

#: noise floor per metric (in the metric's distance units)
FLOORS = {"panel.spread": 0.03, "panel.within": 0.05, "panel.step": 0.05, "panel.lag1": 0.02,
          "panel.peak": 0.10, "panel.range": 0.005, "panel.state": 0.005,
          "panel.season": 0.10}
ENTITY_METRICS = ("panel.spread", "panel.within", "panel.step", "panel.lag1", "panel.peak")
LOG_DISTANCE = ("panel.within", "panel.step", "panel.peak")
N_BOOT = 30
#: natural cycles (whole steps) per cadence at which ``panel.season`` is read, and the length of
#: one step in microseconds (a month and a quarter: their mean length)
SEASON_LAGS: dict[str, tuple[int, ...]] = {
    "1d": (7, 365), "1h": (24, 168), "30m": (48, 336), "15m": (96, 672), "1m": (60, 1440),
    "7d": (52,), "1w": (52,), "1mo": (12,), "3mo": (4,)}
_STEP_US = {"1d": 86_400e6, "1h": 3_600e6, "30m": 1_800e6, "15m": 900e6, "1m": 60e6,
            "7d": 604_800e6, "1w": 604_800e6, "1mo": 30.4375 * 86_400e6,
            "3mo": 91.3125 * 86_400e6}
#: an entity's correlation needs this many pairs of values one cycle apart
MIN_SEASON_PAIRS = 8


def _frame(df: pl.DataFrame, entity: str, time: str, col: str) -> pl.DataFrame:
    d = (df.select(entity, time, pl.col(col).cast(pl.Float64).alias("y"))
         .filter(pl.col("y").is_not_null() & pl.col("y").is_not_nan()).sort(entity, time))
    n = d.group_by(entity).agg(n=pl.len())
    return d.join(n.filter(pl.col("n") >= 3).select(entity), on=entity)


def entity_measures(d: pl.DataFrame, entity: str, positive: bool,
                    policy: DisclosurePolicySpec) -> dict[str, float]:
    """The five entity metrics on a frame from :func:`_frame` (columns entity, time, y)."""
    # (means as a sum over the count: polars' grouped mean adds a group's rows in an order
    # that changes from call to call; the frame holds no empty cell, see _frame. The groups
    # sorted on the entity: the spreads below sum over them in their order)
    g = d.group_by(entity).agg(mean=pl.col("y").sum() / pl.col("y").count(),
                               sd=pl.col("y").std(), med=pl.col("y").median(),
                               absmean=pl.col("y").abs().sum() / pl.col("y").count()).sort(entity)
    d = d.join(g, on=entity)
    d = d.with_columns(r=pl.col("y") - pl.col("mean"),
                       dy=(pl.col("y") - pl.col("y").shift(1)).over(entity))
    d = d.with_columns(prev=pl.col("r").shift(1).over(entity))
    r = d["r"].to_numpy()
    within_sd = float(np.sqrt(np.mean(r ** 2))) if r.size else float("nan")
    means = g["mean"].to_numpy()
    out: dict[str, float] = {}
    if positive and np.all(means > 0):
        out["panel.spread"] = float(np.std(np.log(means)))
        out["panel.within"] = float(np.nanmean((g["sd"] / g["mean"]).to_numpy()))
        step = (d["dy"].abs() / d["absmean"]).to_numpy()
        ratio = (d["y"] / d["med"]).to_numpy()
        keep = np.isfinite(ratio) & (d["med"].to_numpy() > 0)
        out["panel.peak"] = (_peak(ratio[keep], d[entity].to_numpy()[keep], policy)
                             if keep.any() else math.nan)
    else:
        sd_all = float(np.std(d["y"].to_numpy()))
        out["panel.spread"] = float(np.std(means) / max(within_sd, 1e-12))
        out["panel.within"] = float(np.nanmean(g["sd"].to_numpy()) / max(sd_all, 1e-12))
        step = (d["dy"].abs() / within_sd).to_numpy()
        dev = np.abs((d["y"] - d["med"]).to_numpy()) / max(within_sd, 1e-12)
        out["panel.peak"] = (_peak(dev, d[entity].to_numpy(), policy) if dev.size
                             else math.nan)
    step = step[np.isfinite(step)]
    out["panel.step"] = float(np.median(step)) if step.size else math.nan
    a, b = d["r"].to_numpy(), d["prev"].to_numpy()
    ok = np.isfinite(a) & np.isfinite(b)
    den = float(np.sqrt(np.sum(a[ok] ** 2) * np.sum(b[ok] ** 2)))
    out["panel.lag1"] = float(np.sum(a[ok] * b[ok]) / den) if den > 0 else math.nan
    return out


def _peak(x: np.ndarray, owners: np.ndarray, policy: DisclosurePolicySpec) -> float:
    """The policy's upper clip bound of ``x`` (at least ``min_category_support`` rows beyond
    it), and with entities counted under a minimum above 1 no higher than the ``m``-th largest
    entity maximum, so that at least the minimum of entities lie at or beyond it too
    (ADR-0031)."""
    hi = float(clip_bounds(x, policy)[1])
    m = count_minimum(policy)
    if m <= 1 or not entities_counted():
        return hi
    mx = np.sort(pl.DataFrame({"e": owners, "x": x}).group_by("e")
                 .agg(pl.col("x").max())["x"].to_numpy())
    return float(coarsen(min(hi, float(mx[mx.size - m])), policy)) if mx.size >= m else hi


def distance(metric: str, ref: float, cand: float) -> float:
    if not (math.isfinite(ref) and math.isfinite(cand)):
        return math.inf
    if metric in LOG_DISTANCE:
        if ref <= 0 or cand <= 0:
            return 0.0 if ref == cand else math.inf
        return abs(math.log(cand / ref))
    return abs(cand - ref)


def _boot_sd(d: pl.DataFrame, entity: str, positive: bool, policy: DisclosurePolicySpec,
             rng: np.random.Generator, ref: dict[str, float]) -> dict[str, float]:
    ents = d[entity].unique().sort()
    n = ents.len()
    vals: dict[str, list[float]] = {k: [] for k in ENTITY_METRICS}
    parts = d.partition_by(entity, as_dict=True)
    keys = list(parts)
    for _ in range(N_BOOT):
        pick = rng.integers(0, n, n)
        frames = []
        for j, i in enumerate(pick):
            f = parts[keys[int(i)]]
            frames.append(f.with_columns(pl.lit(f"b{j}").alias(entity)))
        m = entity_measures(pl.concat(frames), entity, positive, policy)
        for k in ENTITY_METRICS:
            vals[k].append(distance(k, ref[k], m[k]) * (1 if m[k] >= ref[k] else -1)
                           if math.isfinite(m[k]) and math.isfinite(ref[k]) else math.nan)
    return {k: float(np.nanstd(v)) if np.isfinite(v).any() else math.nan
            for k, v in vals.items()}


def season_likeness(d: pl.DataFrame, entity: str, time: str, cadence: str, lag: int,
                    positive: bool) -> np.ndarray:
    """Each entity's correlation between its values ``lag`` steps apart, for the entities with
    enough pairs (at least ``MIN_SEASON_PAIRS`` and half a cycle), in the entities' order.
    ``d``: a frame from :func:`_frame`."""
    if d.height == 0:
        return np.zeros(0)
    t = epoch_us(d[time]).astype(np.float64)
    step = np.rint((t - float(np.min(t))) / _STEP_US[cadence]).astype(np.int64)
    y = d["y"].to_numpy().astype(np.float64)
    if positive:
        y = np.log1p(np.maximum(y, 0.0))
    a = pl.DataFrame({"e": d[entity], "k": step, "a": y})
    b = pl.DataFrame({"e": d[entity], "k": step + lag, "b": y})
    j = a.join(b, on=["e", "k"], how="inner").sort("e", "k")
    out = []
    for _, g in j.group_by("e", maintain_order=True):
        if g.height < max(MIN_SEASON_PAIRS, lag // 2):
            continue
        u = g["a"].to_numpy() - float(np.mean(g["a"].to_numpy()))
        v = g["b"].to_numpy() - float(np.mean(g["b"].to_numpy()))
        den = math.sqrt(float(u @ u) * float(v @ v))
        if den > 1e-12:
            out.append(float(u @ v) / den)
    return np.asarray(out, dtype=np.float64)


def season_targets(model: Any, policy: DisclosurePolicySpec) -> dict[str, Any]:
    """The ``panel.season`` targets of a fitted panel model, and the natural cycles its history
    is too short for. Same rows, same minimum of entities and same coarsening as the other
    statistics over entities (:func:`panel_targets`)."""
    df = model.fit_frame
    e, t = model.entity_col, model.time_col
    cadence = str(model.cadence)
    lags = SEASON_LAGS.get(cadence, ())
    targets: list[dict[str, Any]] = []
    n_ent = int(df[e].n_unique())
    m_sup = max(1, policy.min_category_support)
    rows_counted = count_minimum(policy) > 1 and not entities_counted()
    short = [lag for lag in lags if model.n_steps < 2 * lag]
    for c in model.value_cols:
        plan = model.plans[c]
        if plan.kind == "state":
            continue
        d = _frame(df, e, t, c)
        if rows_counted:
            d = d.filter(pl.len().over(e) >= count_minimum(policy))
        positive = plan.scale == "log" or plan.lower is not None
        for lag in lags:
            if lag in short:
                continue
            r = season_likeness(d, e, t, cadence, lag, positive)
            if r.size < max(m_sup, 2):
                continue
            n = int(r.size) if rows_counted else stored_count(int(r.size), n_ent, policy)
            targets.append({
                "id": f"panel.season:{c}:{lag}", "metric": "panel.season", "column": c,
                "lag": lag, "cadence": cadence, "positive": positive,
                "value": coarsen(float(np.mean(r)), policy), "n": n,
                "sd": coarsen(float(np.std(r, ddof=1)) / math.sqrt(r.size), policy)})
    return {"targets": targets, "not_assessed": short}


def panel_targets(model: Any, schemas: dict[str, Any], policy: DisclosurePolicySpec,
                  seed: int) -> dict[str, Any]:
    """The panel targets of a fitted :class:`~ectype.temporal.panel.PanelModel` (format 2),
    measured on its ``fit_frame``. Every value and standard deviation is coarsened."""
    df = model.fit_frame
    e, t = model.entity_col, model.time_col
    targets: list[dict[str, Any]] = []
    n_ent = int(df[e].n_unique())
    # totals of the stored counts: the entities (stored as they are) and the table's rows
    # (treated as known)
    rows = int(getattr(model, "source_rows", 0) or df.height)
    for c in model.value_cols:
        plan = model.plans[c]
        if plan.kind == "state" and plan.state is not None:
            y = df[c].drop_nulls().to_numpy()
            p = float(np.mean(y == plan.state.dominant)) if y.size else math.nan
            n_y = stored_count(int(y.size), rows, policy)
            if y.size and count_minimum(policy) > 1:
                # a stored count over the stored count of the rows (ADR-0031)
                p = coarsen(stored_count(int(np.sum(y == plan.state.dominant)), int(y.size),
                                         policy) / max(n_y, 1), policy)
            targets.append({"id": f"panel.state:{c}", "metric": "panel.state", "column": c,
                            "value": coarsen(p, policy), "n": n_y,
                            "sd": coarsen(math.sqrt(max(p * (1 - p), 0.0) / max(n_y, 1)),
                                          policy)})
            continue
        positive = plan.scale == "log" or plan.lower is not None
        d = _frame(df, e, t, c)
        if d.height == 0:
            continue
        de = d
        if count_minimum(policy) > 1 and not entities_counted():
            # (ADR-0031, rows counted) an entity with fewer rows than the policy's minimum
            # contributes no value of its own to a statistic over entities; its rows count
            # in the share of rows outside the range below
            de = d.filter(pl.len().over(e) >= count_minimum(policy))
        n_c = int(de[e].n_unique())
        if n_c:
            ref = entity_measures(de, e, positive, policy)
            sd = _boot_sd(de, e, positive, policy, stream(seed, "validate", "panel", c), ref)
        else:
            ref = sd = {k: math.nan for k in ENTITY_METRICS}
        # (ADR-0031) with rows counted every entity behind these statistics has the minimum
        # of rows or more and counts one by one; with entities counted, a stored count
        n_stored = (n_c if count_minimum(policy) > 1 and not entities_counted()
                    else stored_count(n_c, n_ent, policy))
        m_sup = max(1, policy.min_category_support)
        for k in ENTITY_METRICS:
            # statistics over entities are stored only over min_category_support entities
            if not math.isfinite(ref[k]) or n_c < m_sup:
                continue
            targets.append({"id": f"{k}:{c}", "metric": k, "column": c,
                            "value": coarsen(ref[k], policy), "n": n_stored,
                            "sd": coarsen(sd[k], policy) if math.isfinite(sd[k]) else 0.0,
                            "positive": positive})
        lo, hi = model.ranges.get(c, (None, None))
        if lo is not None and hi is not None:
            out = d.with_columns(o=((pl.col("y") < lo) | (pl.col("y") > hi))
                                 .cast(pl.Float64))
            # a stored share of rows (ADR-0031)
            p = float(np.mean(out["o"].to_numpy())) if out.height else 0.0
            if out.height and count_minimum(policy) > 1:
                p = coarsen(stored_count(int(out["o"].sum()), out.height, policy)
                            / max(stored_count(out.height, rows, policy), 1), policy)
            # rows of one entity go together: the spread of the share over a bootstrap of
            # entities, not the binomial one
            per = out.group_by(e, maintain_order=True).agg(s=pl.col("o").sum(), n=pl.len())
            rb = stream(seed, "validate", "panel", "range", c)
            ss = per["s"].to_numpy().astype(np.float64)
            nn = per["n"].to_numpy().astype(np.float64)
            boots = []
            for _ in range(N_BOOT):
                pick = rb.integers(0, ss.size, ss.size)
                boots.append(float(ss[pick].sum()) / max(float(nn[pick].sum()), 1.0))
            targets.append({"id": f"panel.range:{c}", "metric": "panel.range", "column": c,
                            "value": coarsen(p, policy), "n": n_stored,
                            # (no spread of a share stored as none)
                            "sd": coarsen(float(np.std(boots)), policy) if p else 0.0,
                            "range": [lo, hi]})
    return {"n_entities": n_ent, "n_rows": stored_count(int(df.height), rows, policy),
            "targets": targets,
            "floors": dict(FLOORS), "n_boot": N_BOOT}


def measure_target(target: dict[str, Any], df: pl.DataFrame, entity: str, time: str,
                   policy: DisclosurePolicySpec, dominant: float | None = None
                   ) -> tuple[float, int]:
    """The candidate value of ``target`` on ``df`` and its sample size (entities or rows)."""
    c, k = target["column"], target["metric"]
    if k == "panel.state":
        y = df[c].drop_nulls().to_numpy()
        return (float(np.mean(y == dominant)) if y.size else math.nan), int(y.size)
    if k == "panel.range":
        lo, hi = target["range"]
        y = df[c].drop_nulls().to_numpy().astype(np.float64)
        return ((float(np.mean((y < lo) | (y > hi))) if y.size else math.nan),
                int(df[entity].n_unique()))
    d = _frame(df, entity, time, c)
    if k == "panel.season":
        r = season_likeness(d, entity, time, target["cadence"], int(target["lag"]),
                            bool(target.get("positive", True)))
        return (float(np.mean(r)) if r.size else math.nan), int(r.size)
    m = entity_measures(d, entity, bool(target.get("positive", True)), policy)
    return m[k], int(d[entity].n_unique())


def tolerance(target: dict[str, Any], n_cand: int) -> float:
    n_src = float(target.get("n") or 0)
    sd = float(target.get("sd") or 0.0)
    factor = math.sqrt(1.0 + n_src / max(n_cand, 1))
    return float(max(FLOORS.get(target["metric"], 0.02), 1.96 * sd * factor))


def p_value(d: float, tol: float) -> float:
    if not math.isfinite(d):
        return 0.0
    if d <= tol:
        return 1.0
    return float(2.0 * (1.0 - special.ndtr(1.96 * d / max(tol, 1e-12))))


__all__ = ["ENTITY_METRICS", "FLOORS", "distance", "entity_measures", "measure_target", "p_value",
           "panel_targets", "season_likeness", "season_targets", "tolerance"]
