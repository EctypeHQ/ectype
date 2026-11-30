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
=================  =====================================================================

Entity statistics use entities with at least 3 periods, and are stored only when there are at
least ``min_category_support`` such entities. Each target stores its value and a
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

from ectype.fingerprint.disclosure import clip_bounds, coarsen
from ectype.fingerprint.schema import DisclosurePolicySpec
from ectype.rng import stream

#: noise floor per metric (in the metric's distance units)
FLOORS = {"panel.spread": 0.03, "panel.within": 0.05, "panel.step": 0.05, "panel.lag1": 0.02,
          "panel.peak": 0.10, "panel.range": 0.005, "panel.state": 0.005}
ENTITY_METRICS = ("panel.spread", "panel.within", "panel.step", "panel.lag1", "panel.peak")
LOG_DISTANCE = ("panel.within", "panel.step", "panel.peak")
N_BOOT = 30


def _frame(df: pl.DataFrame, entity: str, time: str, col: str) -> pl.DataFrame:
    d = (df.select(entity, time, pl.col(col).cast(pl.Float64).alias("y"))
         .filter(pl.col("y").is_not_null() & pl.col("y").is_not_nan()).sort(entity, time))
    n = d.group_by(entity).agg(n=pl.len())
    return d.join(n.filter(pl.col("n") >= 3).select(entity), on=entity)


def entity_measures(d: pl.DataFrame, entity: str, positive: bool,
                    policy: DisclosurePolicySpec) -> dict[str, float]:
    """The five entity metrics on a frame from :func:`_frame` (columns entity, time, y)."""
    g = d.group_by(entity).agg(mean=pl.col("y").mean(), sd=pl.col("y").std(),
                               med=pl.col("y").median(), absmean=pl.col("y").abs().mean())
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
        ratio = ratio[np.isfinite(ratio) & (d["med"].to_numpy() > 0)]
        out["panel.peak"] = float(clip_bounds(ratio, policy)[1]) if ratio.size else math.nan
    else:
        sd_all = float(np.std(d["y"].to_numpy()))
        out["panel.spread"] = float(np.std(means) / max(within_sd, 1e-12))
        out["panel.within"] = float(np.nanmean(g["sd"].to_numpy()) / max(sd_all, 1e-12))
        step = (d["dy"].abs() / within_sd).to_numpy()
        dev = np.abs((d["y"] - d["med"]).to_numpy()) / max(within_sd, 1e-12)
        out["panel.peak"] = float(clip_bounds(dev, policy)[1]) if dev.size else math.nan
    step = step[np.isfinite(step)]
    out["panel.step"] = float(np.median(step)) if step.size else math.nan
    a, b = d["r"].to_numpy(), d["prev"].to_numpy()
    ok = np.isfinite(a) & np.isfinite(b)
    den = float(np.sqrt(np.sum(a[ok] ** 2) * np.sum(b[ok] ** 2)))
    out["panel.lag1"] = float(np.sum(a[ok] * b[ok]) / den) if den > 0 else math.nan
    return out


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


def panel_targets(model: Any, schemas: dict[str, Any], policy: DisclosurePolicySpec,
                  seed: int) -> dict[str, Any]:
    """The panel targets of a fitted :class:`~ectype.temporal.panel.PanelModel` (format 2),
    measured on its ``fit_frame``. Every value and standard deviation is coarsened."""
    df = model.fit_frame
    e, t = model.entity_col, model.time_col
    targets: list[dict[str, Any]] = []
    n_ent = int(df[e].n_unique())
    for c in model.value_cols:
        plan = model.plans[c]
        if plan.kind == "state" and plan.state is not None:
            y = df[c].drop_nulls().to_numpy()
            p = float(np.mean(y == plan.state.dominant)) if y.size else math.nan
            targets.append({"id": f"panel.state:{c}", "metric": "panel.state", "column": c,
                            "value": coarsen(p, policy), "n": int(y.size),
                            "sd": coarsen(math.sqrt(max(p * (1 - p), 0.0) / max(y.size, 1)),
                                          policy)})
            continue
        positive = plan.scale == "log" or plan.lower is not None
        d = _frame(df, e, t, c)
        if d.height == 0:
            continue
        ref = entity_measures(d, e, positive, policy)
        sd = _boot_sd(d, e, positive, policy, stream(seed, "validate", "panel", c), ref)
        n_c = int(d[e].n_unique())
        m_sup = max(1, policy.min_category_support)
        for k in ENTITY_METRICS:
            # statistics over entities are stored only over min_category_support entities
            if not math.isfinite(ref[k]) or n_c < m_sup:
                continue
            targets.append({"id": f"{k}:{c}", "metric": k, "column": c,
                            "value": coarsen(ref[k], policy), "n": n_c,
                            "sd": coarsen(sd[k], policy) if math.isfinite(sd[k]) else 0.0,
                            "positive": positive})
        lo, hi = model.ranges.get(c, (None, None))
        if lo is not None and hi is not None:
            out = d.with_columns(o=((pl.col("y") < lo) | (pl.col("y") > hi))
                                 .cast(pl.Float64))
            p = float(np.mean(out["o"].to_numpy())) if out.height else 0.0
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
                            "value": coarsen(p, policy), "n": n_c,
                            "sd": coarsen(float(np.std(boots)), policy), "range": [lo, hi]})
    return {"n_entities": n_ent, "n_rows": int(df.height), "targets": targets,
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
           "panel_targets", "tolerance"]
