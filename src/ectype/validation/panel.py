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
                    policy: DisclosurePolicySpec, *,
                    count_entities: bool = False) -> dict[str, float]:
    """The five entity metrics on a frame from :func:`_frame` (columns entity, time, y).
    ``count_entities``: the peak's clip bound counts the entities at or beyond it as well as
    the rows (:func:`_peak`), also outside a fit that counts entities."""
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
        out["panel.peak"] = (_peak(ratio[keep], d[entity].to_numpy()[keep], policy,
                                   count_entities)
                             if keep.any() else math.nan)
    else:
        sd_all = float(np.std(d["y"].to_numpy()))
        out["panel.spread"] = float(np.std(means) / max(within_sd, 1e-12))
        out["panel.within"] = float(np.nanmean(g["sd"].to_numpy()) / max(sd_all, 1e-12))
        step = (d["dy"].abs() / within_sd).to_numpy()
        dev = np.abs((d["y"] - d["med"]).to_numpy()) / max(within_sd, 1e-12)
        out["panel.peak"] = (_peak(dev, d[entity].to_numpy(), policy, count_entities) if dev.size
                             else math.nan)
    step = step[np.isfinite(step)]
    out["panel.step"] = float(np.median(step)) if step.size else math.nan
    a, b = d["r"].to_numpy(), d["prev"].to_numpy()
    ok = np.isfinite(a) & np.isfinite(b)
    den = float(np.sqrt(np.sum(a[ok] ** 2) * np.sum(b[ok] ** 2)))
    out["panel.lag1"] = float(np.sum(a[ok] * b[ok]) / den) if den > 0 else math.nan
    return out


def _peak(x: np.ndarray, owners: np.ndarray, policy: DisclosurePolicySpec,
          count_entities: bool = False) -> float:
    """The policy's upper clip bound of ``x`` (at least ``min_category_support`` rows beyond
    it), and with entities counted (``count_entities``, or a fit that counts them) under a minimum above 1 no higher than the ``m``-th largest
    entity maximum, so that at least the minimum of entities lie at or beyond it too
    (ADR-0031)."""
    hi = float(clip_bounds(x, policy)[1])
    m = count_minimum(policy)
    if m <= 1 or not (count_entities or entities_counted()):
        return hi
    mx = np.sort(pl.DataFrame({"e": owners, "x": x}).group_by("e")
                 .agg(pl.col("x").max())["x"].to_numpy())
    return float(coarsen(min(hi, float(mx[mx.size - m])), policy)) if mx.size >= m else hi


def _entity_index(entities: pl.Series) -> np.ndarray:
    """The panel's entity index of each row (dense, from 0; the codes the fill's grid gives
    the support layer as units, ``skeleton.Grid.entity_codes``)."""
    return entities.cast(pl.String).rank("dense").cast(pl.Int64).to_numpy() - 1


def distance(metric: str, ref: float, cand: float) -> float:
    if not (math.isfinite(ref) and math.isfinite(cand)):
        return math.inf
    if metric in LOG_DISTANCE or metric == "panel.total_step":
        if ref <= 0 or cand <= 0:
            return 0.0 if ref == cand else math.inf
        return abs(math.log(cand / ref))
    return abs(cand - ref)


def _boot_sd(d: pl.DataFrame, entity: str, positive: bool, policy: DisclosurePolicySpec,
             rng: np.random.Generator, ref: dict[str, float], *,
             count_entities: bool = False) -> dict[str, float]:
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
        m = entity_measures(pl.concat(frames), entity, positive, policy,
                            count_entities=count_entities)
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
        by_ent = count_minimum(policy) > 1 and entities_counted()
        for k in ENTITY_METRICS:
            # statistics over entities are stored only over min_category_support entities
            if not math.isfinite(ref[k]) or n_c < m_sup:
                continue
            targets.append({"id": f"{k}:{c}", "metric": k, "column": c,
                            "value": coarsen(ref[k], policy), "n": n_stored,
                            "sd": coarsen(sd[k], policy) if math.isfinite(sd[k]) else 0.0,
                            "positive": positive,
                            # (said only where entities count: the candidate is measured so)
                            **({"counted": "entities"} if by_ent else {})})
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
    m = entity_measures(d, entity, bool(target.get("positive", True)), policy,
                        count_entities=target.get("counted") == "entities")
    return m[k], int(d[entity].n_unique())


def tolerance(target: dict[str, Any], n_cand: int) -> float:
    n_src = float(target.get("n") or 0)
    sd = float(target.get("sd") or 0.0)
    factor = math.sqrt(1.0 + n_src / max(n_cand, 1))
    return float(max(FLOORS_FILL.get(target["metric"], 0.02), 1.96 * sd * factor))


def p_value(d: float, tol: float) -> float:
    if not math.isfinite(d):
        return 0.0
    if d <= tol:
        return 1.0
    return float(2.0 * (1.0 - special.ndtr(1.96 * d / max(tol, 1e-12))))


__all__ = ["ENTITY_METRICS", "FLOORS", "FLOORS_FILL", "distance", "entity_measures",
           "fill_panel_targets", "measure_fill_target", "measure_target", "p_value",
           "panel_targets", "season_likeness", "season_targets", "stored_entity_share", "tolerance"]


# ---------------------------------------------------------------------------------------------
# Format 3: the panel targets of the fill (ADR-0030, section 6; plan step 5)
# ---------------------------------------------------------------------------------------------

#: noise floors of format 3 (in each metric's distance units); the format-2 floors unchanged
FLOORS_FILL = {**FLOORS, "panel.switch": 0.02, "panel.zero_runs": 0.01,
               "panel.zero_after": 0.02, "panel.window": 0.01, "panel.total_step": 0.05,
               "panel.total_lag1": 0.02}
#: the share targets of format 3 (stored by :func:`stored_entity_share`)
SHARE_METRICS = ("panel.range", "panel.state", "panel.switch", "panel.zero_runs",
                 "panel.zero_after", "panel.window")
#: consecutive pairs of kept periods a period total's statistics need: the benchmark's own
#: ``MIN_TOTAL_PAIRS`` (``benchmarks/panels/bench_measures_v2.py``); a lag-1 autocorrelation
#: on fewer pairs is noise
MIN_TOTAL_PAIRS = 10
#: a run of zero periods at least this long counts for ``panel.zero_runs`` (ADR-0030, 6)
ZERO_RUN = 3


def stored_entity_share(num: np.ndarray, den: np.ndarray, units: np.ndarray,
                        policy: DisclosurePolicySpec) -> float | None:
    """The share a format-3 panel target stores for the rows ``num`` among the rows ``den``
    (boolean masks aligned with ``units``, one entity code per row), counted in entities
    through the support layer (ruling of 2026-11-28 on plan step 5), with ``m`` the policy's
    ``min_category_support``:

    * the denominator's rows from fewer than ``m`` entities: ``None`` (no target);
    * the numerator's rows from fewer than ``m`` entities (none included): 0;
    * the rows outside the numerator from fewer than ``m`` entities (none included): 1;
    * otherwise the coarsened share, when the ``m - 1`` entities with the most numerator rows
      hold at most half of them (the local lines' form and constant,
      ``models.chain.LINE_TOP_SHARE``), else ``None``.

    A stopgap of the stored-count form of release 0.3.1 (rules 1 and 2 of its
    ``disclosure.stored_count``, over entities), confined to the panel targets of format 3,
    until that is merged under this branch. Under ``research`` (``m = 1``) the share."""
    from ectype.fingerprint.support import Support
    from ectype.models.chain import LINE_TOP_SHARE, _top_share

    den = np.asarray(den, dtype=bool)
    num = np.asarray(num, dtype=bool) & den
    sup = Support(policy, units=np.asarray(units, dtype=np.int64))
    m = max(1, int(policy.min_category_support))

    def count(mask: np.ndarray) -> int:
        return int(mask.sum()) if sup.units is None else sup.unit_count(mask)

    if not den.any() or count(den) < m:
        return None
    if count(num) < m:
        return 0.0
    if count(den & ~num) < m:
        return 1.0
    if m > 1 and sup.units is not None:
        top = float(_top_share(sup.take(num), np.zeros(int(num.sum()), dtype=np.int64), 1,
                               m - 1)[0])
        if top > LINE_TOP_SHARE:
            return None
    return coarsen(float(num.sum()) / float(den.sum()), policy)


def _entity_count(mask: np.ndarray, units: np.ndarray, policy: DisclosurePolicySpec) -> int:
    """Distinct entities among the rows of ``mask`` (rows under ``research``), through the
    support layer."""
    from ectype.fingerprint.support import Support

    sup = Support(policy, units=np.asarray(units, dtype=np.int64))
    mask = np.asarray(mask, dtype=bool)
    return int(mask.sum()) if sup.units is None else sup.unit_count(mask)


def _share_sd(num: np.ndarray, den: np.ndarray, units: np.ndarray,
              rng: np.random.Generator) -> float:
    """Standard deviation of the share over a bootstrap of entities (rows of one entity go
    together)."""
    u = np.asarray(units, dtype=np.int64)
    k = int(u.max()) + 1 if u.size else 0
    ns = np.bincount(u, weights=(num & den).astype(np.float64), minlength=k)
    nd = np.bincount(u, weights=den.astype(np.float64), minlength=k)
    keep = nd > 0
    ns, nd = ns[keep], nd[keep]
    if nd.size == 0:
        return 0.0
    boots = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, nd.size, nd.size)
        boots.append(float(ns[pick].sum()) / max(float(nd[pick].sum()), 1.0))
    return float(np.std(boots))


def _grid_frame(df: pl.DataFrame, entity: str, time: str, clock: Any) -> pl.DataFrame:
    """``df`` sorted by entity and period, with ``__e`` (entity code) and ``__k`` (the period
    index of the fitted calendar)."""
    d = df.sort(entity, time)
    k = np.round(np.asarray(clock._steps(d.get_column(time)), dtype=np.float64))
    return d.with_columns(pl.Series("__e", _entity_index(d.get_column(entity))),
                          pl.Series("__k", k.astype(np.int64)))


def _prev_mask(d: pl.DataFrame) -> np.ndarray:
    """Rows whose entity has a row for the period just before (the row above, sorted)."""
    e, k = d["__e"].to_numpy(), d["__k"].to_numpy()
    out = np.zeros(d.height, dtype=bool)
    if d.height > 1:
        out[1:] = (e[1:] == e[:-1]) & (k[1:] == k[:-1] + 1)
    return out


def _floats(d: pl.DataFrame, c: str) -> np.ndarray:
    return d.get_column(c).cast(pl.Float64, strict=False).to_numpy()


def _zero_masks(y: np.ndarray, prev: np.ndarray, e: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(in a run, rows with a value, zero after a zero, rows after a zero)`` of ``y``."""
    ok = np.isfinite(y)
    z = ok & (y == 0)
    # runs of consecutive zero periods within an entity
    start = z & ~(prev & np.r_[False, z[:-1]])
    run_id = np.cumsum(start)
    run_id[~z] = 0
    size = np.bincount(run_id)
    in_run = z & (size[run_id] >= ZERO_RUN)
    after = prev & np.r_[False, z[:-1]] & ok
    return in_run, ok, after & z, after


def _switch_masks(d: pl.DataFrame, c: str, prev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(label changed, consecutive pair with both labels)`` per row (the pair's later row)."""
    s = d.get_column(c).cast(pl.String)
    ok = s.is_not_null().to_numpy()
    lab = s.fill_null("").to_numpy()
    den = prev & ok & np.r_[False, ok[:-1]]
    num = den & np.r_[False, lab[1:] != lab[:-1]]
    return num, den


def _window_masks(d: pl.DataFrame, c: str, window: Any) -> dict[str, tuple[np.ndarray,
                                                                           np.ndarray]]:
    """Empty cells of ``c`` inside and outside its stored window: ``{side: (num, den)}``."""
    out_ = np.asarray(window.outside(d["__k"].to_numpy()), dtype=bool)
    empty = d.get_column(c).is_null().to_numpy()
    if d.get_column(c).dtype.is_float():
        empty = empty | d.get_column(c).is_nan().fill_null(False).to_numpy()
    return {"in": (empty & ~out_, ~out_), "out": (empty & out_, out_)}


def period_totals(d: pl.DataFrame, c: str, policy: DisclosurePolicySpec
                  ) -> tuple[np.ndarray, np.ndarray]:
    """The total of ``c`` per period over the periods kept for a stored total: at least ``m``
    entities with a value, and the ``m - 1`` largest of them (by absolute value) holding at
    most half of the absolute total (the local lines' form and constant). ``(periods,
    totals)``, sorted."""
    from ectype.models.chain import LINE_TOP_SHARE

    m = max(1, int(policy.min_category_support))
    y = _floats(d, c)
    ok = np.isfinite(y)
    g = (pl.DataFrame({"k": d["__k"].to_numpy()[ok], "y": y[ok]})
         .group_by("k").agg(tot=pl.col("y").sum(), n=pl.len(),
                            top=pl.col("y").abs().sort(descending=True).head(max(m - 1, 0))
                            .sum(),
                            mass=pl.col("y").abs().sum())
         .sort("k"))
    keep = (g["n"].to_numpy() >= m) & (g["top"].to_numpy()
                                       <= LINE_TOP_SHARE * g["mass"].to_numpy())
    return g["k"].to_numpy()[keep], g["tot"].to_numpy().astype(np.float64)[keep]


def total_measures(k: np.ndarray, tot: np.ndarray) -> tuple[float, float, int]:
    """``(step, lag1, pairs)`` of a period total, as the benchmark's ``period_totals``
    defines them: the median absolute change between consecutive periods over the absolute
    median total, and the lag-1 autocorrelation with a least-squares linear trend removed,
    over pairs exactly one period apart."""
    if tot.size < 3:
        return math.nan, math.nan, 0
    nxt = np.diff(k) == 1
    pairs = int(nxt.sum())
    med = abs(float(np.median(tot)))
    step = float(np.median(np.abs(np.diff(tot)[nxt]))) / med if pairs and med > 0 else math.nan
    r = tot - np.polyval(np.polyfit(k.astype(np.float64), tot, 1), k)
    a, b = r[1:][nxt], r[:-1][nxt]
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    lag1 = float((a * b).sum() / den) if den > 0 else math.nan
    return step, lag1, pairs


def _total_sd(k: np.ndarray, tot: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Standard deviations of step and lag-1 over a moving-block bootstrap of the pairs of
    consecutive periods (blocks of ``n ** (1/3)`` pairs, at least 2)."""
    nxt = np.flatnonzero(np.diff(k) == 1)
    n = nxt.size
    if n < 2:
        return 0.0, 0.0
    med = abs(float(np.median(tot)))
    r = tot - np.polyval(np.polyfit(k.astype(np.float64), tot, 1), k)
    d = np.abs(tot[nxt + 1] - tot[nxt])
    a, b = r[nxt + 1], r[nxt]
    size = max(2, int(round(n ** (1 / 3))))
    starts = n - size + 1
    steps, lags = [], []
    for _ in range(N_BOOT):
        s = rng.integers(0, max(starts, 1), int(math.ceil(n / size)))
        pick = (s[:, None] + np.arange(size)[None, :]).ravel()[:n] % n
        if med > 0:
            steps.append(float(np.median(d[pick])) / med)
        den = math.sqrt(float((a[pick] ** 2).sum()) * float((b[pick] ** 2).sum()))
        if den > 0:
            lags.append(float((a[pick] * b[pick]).sum() / den))
    return (float(np.std(steps)) if steps else 0.0, float(np.std(lags)) if lags else 0.0)


def fill_panel_targets(df: pl.DataFrame, model: Any, schemas: dict[str, Any],
                       policy: DisclosurePolicySpec, seed: int) -> dict[str, Any]:
    """The panel targets of a fitted :class:`~ectype.temporal.fill.FillModel` (format 3),
    measured on the source rows ``df`` (outage periods included: the fill generates them),
    counted in the panel's entities at every level except ``research`` (``policy``: the
    fill's own). Per row column: the entity metrics of format 2 (a discrete state: its
    dominant value's share), the share outside the stored range, a categorical column's
    share of label changes, a column with zeros its two zero-run shares; per stored column
    window the empty shares inside and outside it; the period total of the first numeric row
    column. Every value and standard deviation is coarsened; a share is stored as
    :func:`stored_entity_share` says, a share stored as 0 or 1 with no spread."""
    from ectype.temporal.panel_parts import discrete_state

    e, t = model.entity_col, model.time_col
    d = _grid_frame(df, e, t, model.clock)
    units = d["__e"].to_numpy()
    prev = _prev_mask(d)
    m_sup = max(1, int(policy.min_category_support))
    counted = "rows" if m_sup <= 1 else "entities"
    targets: list[dict[str, Any]] = []

    def share(tid: str, metric: str, c: str, num: np.ndarray, den: np.ndarray,
              **extra: Any) -> None:
        v = stored_entity_share(num, den, units, policy)
        if v is None:
            return
        sd = (0.0 if v in (0.0, 1.0) and m_sup > 1 else
              coarsen(_share_sd(num, den, units, stream(seed, "validate", "panel", tid)),
                      policy))
        n = int(np.unique(units[den]).size)
        targets.append({"id": tid, "metric": metric, "column": c, "value": v, "n": n,
                        "sd": sd, "counted": counted, **extra})

    numeric = model.numeric_row_columns()
    for c in model.row_cols:
        if c in numeric:
            y = _floats(d, c)
            state = discrete_state(y[np.isfinite(y)], c in model.whole, policy)
            if state is not None:
                ok = np.isfinite(y)
                v = stored_entity_share(ok & (y == state.dominant), ok, units, policy)
                if v not in (None, 0.0):      # a stored value needs m entities holding it
                    share(f"panel.state:{c}", "panel.state", c, ok & (y == state.dominant),
                          ok, dominant=float(state.dominant))
            else:
                sch = schemas.get(c)
                positive = bool(sch is not None and sch.min_value is not None
                                and sch.min_value >= 0)
                fr = _frame(df, e, t, c)
                if fr.height and int(fr[e].n_unique()) >= m_sup:
                    ref = entity_measures(fr, e, positive, policy, count_entities=True)
                    sd = _boot_sd(fr, e, positive, policy, stream(seed, "validate", "panel", c),
                                  ref, count_entities=True)
                    n_c = int(fr[e].n_unique())
                    for k in ENTITY_METRICS:
                        if math.isfinite(ref[k]):
                            targets.append({
                                "id": f"{k}:{c}", "metric": k, "column": c,
                                "value": coarsen(ref[k], policy), "n": n_c,
                                "sd": coarsen(sd[k], policy) if math.isfinite(sd[k]) else 0.0,
                                "positive": positive, "counted": counted})
            lo, hi = model.ranges.get(c, (None, None))
            if lo is not None and hi is not None:
                ok = np.isfinite(y)
                share(f"panel.range:{c}", "panel.range", c, ok & ((y < lo) | (y > hi)), ok,
                      range=[lo, hi])
            fin = np.isfinite(y)
            # (a column with zeros: zeros held by m entities, so that a column whose zeros
            # come from fewer has no zero-run target, as a column with none)
            if _entity_count(fin & (y == 0), units, policy) >= m_sup:
                in_run, ok, z_after, after = _zero_masks(y, prev, units)
                share(f"panel.zero_runs:{c}", "panel.zero_runs", c, in_run, ok)
                share(f"panel.zero_after:{c}", "panel.zero_after", c, z_after, after)
        elif c not in model.attributes:
            num, den = _switch_masks(d, c, prev)
            share(f"panel.switch:{c}", "panel.switch", c, num, den)
    for c, w in model.windows.items():
        if c in d.columns:
            for side, (num, den) in _window_masks(d, c, w).items():
                share(f"panel.window:{c}:{side}", "panel.window", c, num, den, side=side)
    first = next((c for c in numeric if c not in model.attributes), None)
    if first is not None:
        at, tot = period_totals(d, first, policy)
        step, lag1, pairs = total_measures(at, tot)
        if pairs >= MIN_TOTAL_PAIRS:
            s_sd, l_sd = _total_sd(at, tot, stream(seed, "validate", "panel", "totals", first))
            n_p = int(at.size)
            for metric, v, sd_t in (("panel.total_step", step, s_sd),
                                  ("panel.total_lag1", lag1, l_sd)):
                if math.isfinite(v):
                    targets.append({"id": f"{metric}:{first}", "metric": metric,
                                    "column": first, "value": coarsen(v, policy), "n": n_p,
                                    "sd": coarsen(sd_t, policy), "counted": counted})
    return {"n_entities": int(np.unique(units).size), "n_rows": int(d.height),
            "targets": targets, "floors": dict(FLOORS_FILL), "n_boot": N_BOOT,
            "counted": counted}


def measure_fill_target(target: dict[str, Any], df: pl.DataFrame, model: Any,
                        policy: DisclosurePolicySpec) -> tuple[float, int]:
    """The candidate value of a format-3 ``target`` on panel output ``df`` (``model``: the
    fingerprint's fill, for the calendar, the windows and the ranges) and its sample size
    (entities, or periods for a total)."""
    c, k = target["column"], target["metric"]
    e, t = model.entity_col, model.time_col
    if k in ENTITY_METRICS:
        fr = _frame(df, e, t, c)
        m = entity_measures(fr, e, bool(target.get("positive", True)), policy,
                            count_entities=target.get("counted") == "entities")
        return m[k], int(fr[e].n_unique())
    d = _grid_frame(df, e, t, model.clock)
    units = d["__e"].to_numpy()
    if k in ("panel.total_step", "panel.total_lag1"):
        kk, tot = period_totals(d, c, policy)
        step, lag1, _ = total_measures(kk, tot)
        return (step if k == "panel.total_step" else lag1), int(kk.size)
    prev = _prev_mask(d)
    if k == "panel.switch":
        num, den = _switch_masks(d, c, prev)
    elif k == "panel.window":
        num, den = _window_masks(d, c, model.windows[c])[target["side"]]
    else:
        y = _floats(d, c)
        ok = np.isfinite(y)
        if k == "panel.state":
            num, den = ok & (y == float(target["dominant"])), ok
        elif k == "panel.range":
            lo, hi = target["range"]
            num, den = ok & ((y < lo) | (y > hi)), ok
        else:
            in_run, ok, z_after, after = _zero_masks(y, prev, units)
            num, den = (in_run, ok) if k == "panel.zero_runs" else (z_after, after)
    n = int(np.unique(units[den]).size) if den.any() else 0
    return (float(num.sum()) / float(den.sum()) if den.any() else math.nan), n
