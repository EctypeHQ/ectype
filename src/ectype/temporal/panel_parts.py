"""Building blocks of the robust panel model (ADR-0026): how each value column is read before
the panel model is fitted, and the robust summaries the model stores.

* :func:`discrete_state`: a whole-number column with few values and one dominant value (days
  open in a week) is a *state*, drawn per row, not a continuous series.
* :func:`outage_mask`: runs of zeros (or values at most 1% of the entity's typical level) in a
  column that is otherwise far from zero are outages or closures, not values; they are left
  out of the fit.
* :func:`exposure_rows`: rows where a state column is below its dominant value and a series
  column is proportionally lower (a partial week) are left out of the series fit.
* :func:`choose_scale`: log or identity, by a stated rule.
* :func:`shrunk_effects`: entity levels (and optionally slopes) summarised by empirical Bayes
  (DerSimonian-Laird), so short histories cannot widen the stored distribution.
* :func:`lifetime_summary`: lifetimes as shares of complete, late-starting and early-ending
  entities, each category stored only when it has ``min_category_support`` entities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ectype.fingerprint.disclosure import clip_bounds, coarsen, coarsen_array, quantile_levels
from ectype.fingerprint.schema import DisclosurePolicySpec

#: a state column: at most this many distinct whole values ...
STATE_MAX_VALUES = 12
#: ... and its most common value on at least this share of the rows
STATE_DOMINANT_SHARE = 0.95
#: an outage value is at most this share of the entity's typical (median positive) level
OUTAGE_LEVEL_SHARE = 0.01
#: entities whose typical level is below this many units cannot tell an outage from a value
OUTAGE_MIN_TYPICAL = 20.0
#: a column with more outage-looking rows than this share has ordinary zeros
OUTAGE_MAX_SHARE = 0.10
#: a column with more than this share of negative values changes sign: identity scale
MAX_NEGATIVE_SHARE = 0.01
#: the log scale needs within-entity spread to grow with the level at least this fast
#: (slope of log sd on log mean across entities; 1 = proportional, 0 = additive)
LOG_MIN_ELASTICITY = 0.5
#: entities with fewer observed periods contribute nothing to the entity-level summary
MIN_LEVEL_HISTORY = 3
#: entities with fewer periods than ``max(MIN_TREND_HISTORY, n_steps // 4)`` contribute no slope
MIN_TREND_HISTORY = 26
#: an entity noise scale is modelled when the log within-entity sd varies across entities by
#: at least this much (its between-entity standard deviation)
NOISE_SCALE_MIN_SD = 0.1
#: the deviation guard (generated value against the entity's level) is wider: the source's
#: deviations are measured from each entity's own mean, a persistent process's from its level
DEVIATION_WIDEN = 2.0
#: generated entity effects are drawn from the stored normal truncated at this many sd
EFFECT_TRUNCATION = 3.0
#: guards on the model scale are the policy clip bounds widened by this factor from the median
GUARD_WIDEN = 1.5


@dataclass
class StateSpec:
    """A discrete state column: the dominant value and the other values with enough rows."""

    dominant: float
    values: list[float] = field(default_factory=list)       # kept other values
    shares: list[float] = field(default_factory=list)       # their shares of the rows
    n_pooled_values: int = 0                                 # values left out (too rare)
    pooled_rows: int | None = None                           # their rows (None: < support)

    def to_dict(self) -> dict[str, Any]:
        return {"dominant": self.dominant, "values": list(self.values),
                "shares": list(self.shares), "n_pooled_values": self.n_pooled_values,
                "pooled_rows": self.pooled_rows}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StateSpec:
        return cls(float(d["dominant"]), [float(v) for v in d.get("values", [])],
                   [float(v) for v in d.get("shares", [])], int(d.get("n_pooled_values", 0)),
                   None if d.get("pooled_rows") is None else int(d["pooled_rows"]))


def is_whole(v: np.ndarray) -> bool:
    v = v[np.isfinite(v)]
    return bool(v.size) and bool(np.all(np.abs(v - np.round(v)) < 1e-9))


def discrete_state(v: np.ndarray, whole: bool,
                   policy: DisclosurePolicySpec) -> StateSpec | None:
    """A :class:`StateSpec` when ``v`` (all observed values) is a whole-number column with at
    most ``STATE_MAX_VALUES`` values, one of them on ``STATE_DOMINANT_SHARE`` of the rows;
    else ``None``. Other values are kept only with ``min_category_support`` rows each (the
    category rule); the rest are pooled away, and their row count is stored only when it
    reaches the support itself."""
    v = v[np.isfinite(v)]
    if not whole or v.size == 0:
        return None
    vals, counts = np.unique(v, return_counts=True)
    if vals.size > STATE_MAX_VALUES or vals.size < 2:
        return None
    top = int(np.argmax(counts))
    if counts[top] / v.size < STATE_DOMINANT_SHARE:
        return None
    m = max(1, policy.min_category_support)
    keep = [(float(x), int(c)) for i, (x, c) in enumerate(zip(vals, counts))
            if i != top and c >= m]
    pooled = [int(c) for i, c in enumerate(counts) if i != top and c < m]
    return StateSpec(float(vals[top]), [x for x, _ in keep],
                     [coarsen(c / v.size, policy) for _, c in keep], len(pooled),
                     sum(pooled) if sum(pooled) >= m else None)


def outage_mask(y: np.ndarray, unit: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Rows of ``y`` (entities x time, NaN = missing) that are outages: values at most
    ``OUTAGE_LEVEL_SHARE`` of the entity's median positive value, on entities whose median is
    at least ``OUTAGE_MIN_TYPICAL`` units (``unit``: 1 for whole numbers). Nothing is flagged
    when the column has negative values or more than ``OUTAGE_MAX_SHARE`` of its rows would be
    (zeros are then ordinary values, as in a count of tickets). Returns the mask and raw
    counts (periods, entities, runs); the caller coarsens what it stores."""
    ok = np.isfinite(y)
    mask = np.zeros(y.shape, dtype=bool)
    info = {"periods": 0, "entities": 0, "runs": 0}
    if not ok.any() or np.nanmin(y) < 0:
        return mask, info
    pos = np.where(ok & (y > 0), y, np.nan)
    with np.errstate(all="ignore"):
        typical = np.nanmedian(pos, axis=1)
    typical = np.where(np.isfinite(typical), typical, 0.0)
    eligible = typical >= OUTAGE_MIN_TYPICAL * unit
    cand = ok & eligible[:, None] & (np.where(ok, y, np.inf)
                                     <= OUTAGE_LEVEL_SHARE * typical[:, None])
    if cand.sum() == 0 or cand.sum() > OUTAGE_MAX_SHARE * ok.sum():
        return mask, info
    mask = cand
    starts = mask & ~np.c_[np.zeros((mask.shape[0], 1), dtype=bool), mask[:, :-1]]
    info = {"periods": int(mask.sum()), "entities": int(mask.any(axis=1).sum()),
            "runs": int(starts.sum())}
    return mask, info


def exposure_rows(y: np.ndarray, state: np.ndarray, spec: StateSpec,
                  excluded: np.ndarray) -> np.ndarray | None:
    """The rows where the state column is below its dominant value, when the series ``y``
    is proportionally lower there (median of ``(y / entity median) / (state / dominant)``
    between 0.75 and 1.33 on at least 5 rows, and the rows at least 10% below their entity's
    median): a partial period. ``None`` when that relationship is not seen."""
    if spec.dominant <= 0:
        return None
    ok = np.isfinite(y) & np.isfinite(state) & ~excluded
    part = ok & (state < spec.dominant) & (state > 0)
    if part.sum() < 5:
        return None
    full = np.where(ok & (state == spec.dominant), y, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(full, axis=1)
    rel = y / med[:, None]
    x = state / spec.dominant
    r = (rel / x)[part & np.isfinite(rel) & (med[:, None] > 0)]
    if r.size < 5:
        return None
    if not (0.75 <= float(np.median(r)) <= 1.33):
        return None
    if float(np.median(rel[part & np.isfinite(rel)])) > 0.9:
        return None
    return part


def _skew(v: np.ndarray) -> float:
    s = float(np.std(v))
    return float(np.mean((v - v.mean()) ** 3) / s ** 3) if s > 0 else 0.0


def choose_scale(x: np.ndarray, whole: bool,
                 policy: DisclosurePolicySpec) -> tuple[str, float, dict[str, Any]]:
    """``(scale, offset, evidence)`` for the cleaned values ``x`` (entities x time).

    The rule (ADR-0026, section 1): a column with more than ``MAX_NEGATIVE_SHARE`` of its
    values below zero changes sign and is **identity**. Otherwise (no negative value, or a few
    slightly negative readings of a non-negative quantity) the column is **log** (``log(y + offset)``) when (a) its within-entity spread grows
    with the entity's level: the slope of log standard deviation on log mean across entities
    with 8 or more values is at least ``LOG_MIN_ELASTICITY`` (when fewer than 5 such entities
    or too little spread of levels leave it undetermined, (a) counts as met), and (b) the log
    makes the values more symmetric: the pooled skewness is above 0.5 and its absolute value
    is smaller on the log scale. Otherwise identity. ``offset`` is 0 when every value is
    positive; with zeros or negatives it is 1 for a whole-number column, else the policy's
    lower clip bound of the positive values; values at or below ``-offset`` are then left out
    of the log-scale fit."""
    v = x[np.isfinite(x)]
    ev: dict[str, Any] = {}
    if v.size < 20:
        return "identity", 0.0, {"reason": "too few values"}
    neg = float(np.mean(v < 0))
    if neg > MAX_NEGATIVE_SHARE:
        return "identity", 0.0, {"reason": "changes sign",
                                 "negative_share": coarsen(neg, policy)}
    pos = v[v > 0]
    if pos.size < 20:
        return "identity", 0.0, {"reason": "too few positive values"}
    offset = 0.0
    if float(v.min()) <= 0:
        offset = 1.0 if whole else float(clip_bounds(pos, policy)[0])
    v = v[v + offset > 0]
    means, sds = [], []
    for row in x:
        r = row[np.isfinite(row)]
        if r.size >= 8 and r.mean() > 0 and r.std() > 0:
            means.append(r.mean())
            sds.append(r.std(ddof=1))
    elasticity: float | None = None
    lm = np.log(np.asarray(means)) if means else np.zeros(0)
    if lm.size >= 5 and float(np.std(lm)) >= 0.1:
        elasticity = float(np.polyfit(lm, np.log(np.asarray(sds)), 1)[0])
    g_raw, g_log = _skew(v), _skew(np.log(v + offset))
    ev = {"elasticity": None if elasticity is None else coarsen(elasticity, policy),
          "skew": coarsen(g_raw, policy), "skew_log": coarsen(g_log, policy)}
    if neg > 0:
        ev["negative_share"] = coarsen(neg, policy)
    a = elasticity is None or elasticity >= LOG_MIN_ELASTICITY
    b = g_raw > 0.5 and abs(g_log) < abs(g_raw)
    if a and b:
        ev["reason"] = ("non-negative and right-skewed; spread grows with the level"
                        if elasticity is not None else
                        "non-negative and right-skewed (spread against level undetermined)")
        return "log", offset, ev
    ev["reason"] = ("spread does not grow with the level" if not a
                    else "not right-skewed, or no more symmetric on a log scale")
    return "identity", 0.0, ev


def dl_tau2(a: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """DerSimonian-Laird between-entity variance and the precision-weighted mean of
    estimates ``a`` with sampling variances ``v``."""
    w = 1.0 / np.maximum(v, 1e-300)
    mu_fe = float(np.sum(w * a) / np.sum(w))
    q = float(np.sum(w * (a - mu_fe) ** 2))
    k = a.size
    den = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (q - (k - 1)) / den) if den > 0 else 0.0
    ws = 1.0 / (v + tau2)
    return tau2, float(np.sum(ws * a) / np.sum(ws))


def shrunk_effects(a: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and between-entity covariance of entity effects ``a`` (entities x k) with
    sampling variances ``v`` (entities x k), robust to short histories and to single
    entities: per component the DerSimonian-Laird variance and precision-weighted mean (an
    entity's weight is at most ``1 / tau^2``); estimates are winsorised at 5 standard
    deviations (``sqrt(tau^2 + v)``) from that mean before the correlations are taken, with
    the same weights, from the components' standardised values."""
    n, k = a.shape
    mu = np.zeros(k)
    tau2 = np.zeros(k)
    for j in range(k):
        tau2[j], mu[j] = dl_tau2(a[:, j], v[:, j])
    sd = np.sqrt(tau2[None, :] + v)
    aw = np.clip(a, mu - 5 * sd, mu + 5 * sd)
    cov = np.diag(tau2)
    if k > 1 and n > 2:
        w = 1.0 / np.prod(tau2[None, :] + v, axis=1) ** (1.0 / k)
        w = w / w.sum()
        z = (aw - mu) / sd
        c = (z * w[:, None]).T @ z
        dd = np.sqrt(np.maximum(np.diag(c), 1e-300))
        corr = np.clip(c / np.outer(dd, dd), -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        s = np.sqrt(tau2)
        cov = corr * np.outer(s, s)
    return mu, cov


def widened(lo: float, hi: float, med: float,
            widen: float = GUARD_WIDEN) -> tuple[float, float]:
    """Guard bounds: ``[lo, hi]`` widened by ``widen`` from the median."""
    return med - widen * (med - lo), med + widen * (hi - med)


def guard_bounds(v: np.ndarray, policy: DisclosurePolicySpec,
                 widen: float = GUARD_WIDEN) -> tuple[float, float]:
    """Policy clip bounds of ``v`` (at least ``min_category_support`` rows beyond each),
    widened by :func:`widened`, coarsened."""
    v = v[np.isfinite(v)]
    lo, hi = clip_bounds(v, policy)
    a, b = widened(lo, hi, float(np.median(v)), widen)
    return coarsen(a, policy), coarsen(b, policy)


def lifetime_summary(first: np.ndarray, last: np.ndarray, n_steps: int,
                     policy: DisclosurePolicySpec) -> dict[str, Any]:
    """Lifetimes as two shares: entities that start after the window's first period
    (``late``) and entities that end before its last (``early``), each stored only when it
    counts at least ``min_category_support`` entities (else 0). Among late starters (early
    enders) the start fraction (the length fraction of the remaining window) is stored as
    quantiles at ``quantile_levels(count, policy)`` when there are at least
    ``3 * min_category_support`` of them; otherwise it is drawn uniformly (an assumption,
    recorded). Generation draws the two flags independently."""
    m = max(1, policy.min_category_support)
    n = first.size
    late = first > 0
    early = last < n_steps - 1
    shares = {}
    for k, sel in (("late", late), ("early", early)):
        c = int(sel.sum())
        shares[k] = coarsen(c / n, policy) if c >= m else 0.0
    out: dict[str, Any] = {"shares": shares}
    starts = first[late] / n_steps
    if starts.size >= 3 * m:
        lev = quantile_levels(int(starts.size), policy)
        out["start_levels"] = lev
        out["start_q"] = coarsen_array(np.quantile(starts, lev), policy)
    lengths = (last - first + 1)[early] / np.maximum(1, n_steps - first[early])
    if lengths.size >= 3 * m:
        lev = quantile_levels(int(lengths.size), policy)
        out["length_levels"] = lev
        out["length_q"] = coarsen_array(np.quantile(lengths, lev), policy)
    return out


def ar_inflation(rho: float) -> float:
    """Variance inflation of a mean of AR(1) values with lag-1 ``rho``."""
    rho = float(np.clip(rho, 0.0, 0.95))
    return (1 + rho) / (1 - rho)


def mean_sampling_var(s2: float, rho: float, n: np.ndarray) -> np.ndarray:
    """Sampling variance of an entity mean of ``n`` consecutive AR(1) values of variance
    ``s2``: ``s2 * min(1, inflation / n)``."""
    return s2 * np.minimum(1.0, ar_inflation(rho) / np.maximum(n, 1))


def safe_log(y: np.ndarray, offset: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(y + offset)
    return np.where(np.isfinite(out), out, np.nan)


def is_finite_number(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


__all__ = ["DEVIATION_WIDEN", "MAX_NEGATIVE_SHARE", "hard_bounds", "EFFECT_TRUNCATION", "MIN_LEVEL_HISTORY", "NOISE_SCALE_MIN_SD", "MIN_TREND_HISTORY", "StateSpec",
           "choose_scale", "discrete_state", "dl_tau2", "exposure_rows", "guard_bounds",
           "is_whole", "lifetime_summary", "mean_sampling_var", "outage_mask", "shrunk_effects"]


def hard_bounds(v: np.ndarray, lo: float | None, hi: float | None,
                policy: DisclosurePolicySpec) -> tuple[float | None, float | None]:
    """The stored bounds that are limits of the column, not tail quantiles: a bound held by
    at least ``min_category_support`` rows with no row beyond it, such as 100 for a
    percentage, 23 for an hour of the day or 24 for an hourly count (the bound is then the
    column's extreme, held by as many rows as a category label needs, ADR-0007). A count
    whose 99.5% point is tied with rows above it is not bounded. Generated values are
    clipped to these bounds."""
    v = v[np.isfinite(v)]
    m = max(1, policy.min_category_support)
    out: list[float | None] = [None, None]
    if not v.size:
        return None, None
    for i, b in enumerate((lo, hi)):
        if b is None:
            continue
        at = np.abs(v - b) <= 1e-9
        beyond = v < b - 1e-9 if i == 0 else v > b + 1e-9
        if int(at.sum()) >= m and not beyond.any():
            out[i] = float(b)
    return out[0], out[1]
