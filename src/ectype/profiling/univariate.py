"""Univariate marginal fitting and model selection (M7).

``fit_marginal`` fits each candidate family on a training split, scores it on a held-out split
(mean log-likelihood minus a BIC-like complexity penalty), and rejects parametric candidates that
fail a Kolmogorov-Smirnov check, a tail-quantile check or one of the two granularity checks
(ADR-0007): the number of distinct values a sample of the model would show against the holdout's,
and the mass the model puts on the holdout's point masses. The best surviving parametric family
wins. When none survives a non-parametric model is used, the simplest one that passes the
granularity checks and covers the holdout's range (``_nonparametric_choice``): the finite
support (``discrete_empirical``) for a discrete column that fits one, otherwise the
spike-and-slab model (``mixed``) when the column has point masses or a granularity of its own,
otherwise the policy-limited quantile model (``empirical``).
The winner is then refitted on all data. On a column with too few rows for a policy-safe quantile
grid the fallback stores a coarse location/scale summary instead
(``models.marginals.SummaryMarginal``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from ectype.fingerprint.disclosure import (
    coarsen,
    pool_categories,
    quantile_levels,
    resolve_policy,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.io.values import category_labels
from ectype.models.base import MARGINALS, MarginalModel
from ectype.models.marginals import (
    ATOM_MIN_COUNT,
    LATTICE_MAX_DECIMALS,
    PARAMETRIC_KINDS,
    CategoricalMarginal,
    DiscreteEmpiricalMarginal,
    is_bounded,
    point_masses,
)
from ectype.types import LogicalType

__all__ = ["fit_marginal", "fit_categorical", "default_candidates",
           "treat_discrete_as_continuous", "discrete_merge_loss", "few_valued_times"]

#: Below this many held-out rows the KS p-value rule applies; above it the KS statistic rule.
KS_LARGE_N = 5000
KS_PVALUE_MIN = 0.01
KS_STAT_MAX = 0.03
#: Tail check at q01/q99: the error |model q - holdout q|, relative to the holdout q99 - q01
#: range, may not exceed TAIL_Z * (sampling s.e. of the holdout quantile), clipped to
#: [TAIL_REL_ERROR_MIN, TAIL_REL_ERROR_MAX] (the cap keeps heavy tails from excusing big errors).
TAIL_LEVELS = (0.01, 0.99)
TAIL_REL_ERROR_MIN = 0.05
TAIL_REL_ERROR_MAX = 0.2
TAIL_Z = 4.0
#: Below this many rows (or held-out rows) selection is skipped and the fallback is used.
MIN_ROWS_FOR_SELECTION = 50
MIN_HOLDOUT = 20

#: A discrete column with at most this many distinct values always keeps a discrete model.
DISCRETE_MAX_LEVELS = 50
#: With more, it is many-valued when a finite support would lose more than this share of its
#: rows (``discrete_merge_loss``); it then gets continuous families and the mixed model.
MERGE_LOSS_MAX = 0.05
#: Distinct-value check: the distinct values expected in a model sample of the holdout's size may
#: differ from the holdout's count by DISTINCT_REL_TOL of that count, DISTINCT_ABS_TOL of the
#: rows, or DISTINCT_Z standard errors of the count, whichever is largest.
DISTINCT_REL_TOL = 0.25
DISTINCT_ABS_TOL = 0.02
DISTINCT_Z = 3.0
#: ... measured on at most this many holdout rows, with this many model quantiles per row
DISTINCT_MAX_ROWS = 25_000
DISTINCT_OVERSAMPLE = 4
#: Point-mass check: on the holdout's point masses (``marginals.point_masses``; the
#: ATOM_CHECK_TOP most frequent) the model's mass may differ from the holdout share by
#: ATOM_ABS_TOL or ATOM_Z standard errors of the share, whichever is larger.
ATOM_CHECK_TOP = 20
ATOM_ABS_TOL = 0.01
ATOM_Z = 4.0
#: Range check: the largest share of the holdout rows that may lie beyond the values the model
#: can generate (a finite support ends at its largest stored value; a quantile model has tails).
RANGE_MAX_OUTSIDE = 0.005


def discrete_merge_loss(x: np.ndarray, min_support: int = 10,
                        max_values: int | None = None) -> float:
    """Share of the rows a finite-support model (``discrete_empirical``) cannot keep at their
    own value: the rows of values seen fewer than ``min_support`` times, plus those of
    well-supported values beyond the ``max_values`` most frequent (the model's cap). These rows
    are merged into a neighbouring value."""
    counts = np.unique(x, return_counts=True)[1]
    kept = np.sort(counts[counts >= min_support])[::-1]
    if max_values is not None:
        kept = kept[:max(int(max_values), 0)]
    return 1.0 - float(kept.sum()) / max(float(counts.sum()), 1.0)


def treat_discrete_as_continuous(x: np.ndarray, min_support: int = 10,
                                 max_values: int | None = None) -> bool:
    """Whether a discrete column is many-valued: modeled with continuous families or the mixed
    spike-and-slab model (both rounded on output) instead of a finite support.

    A finite support can only store values seen at least ``min_support`` times (and at most
    ``max_values`` of them); every other row is merged into a neighbouring value. When that
    moves more than ``MERGE_LOSS_MAX`` of the rows (amounts, weights, counts with a long tail)
    the merge collapses the column onto a few values, so it is not used. A heavy point mass
    does not change this: a zero-inflated or heaped amount is many-valued too, and gets the
    mixed model, which keeps the point masses as atoms. Columns whose rows almost all sit on
    well-supported values (codes, ages, zero-inflated gains with a few recurring amounts) keep
    a discrete model, as does any column with at most ``DISCRETE_MAX_LEVELS`` distinct values.
    """
    if np.unique(x).size <= DISCRETE_MAX_LEVELS:
        return False
    return bool(discrete_merge_loss(x, min_support, max_values) > MERGE_LOSS_MAX)


#: A timestamp or date column is kept as a set of exact values (ADR-0022) when the values held
#: by at least ``max(min_category_support, ATOM_MIN_COUNT)`` rows cover this share of its rows,
#: and there are no more of them than the policy's quantile grid would store
#: (``len(quantile_levels(n, policy))``: 101 values under ``standard``)
FEW_TIMES_MIN_SHARE = 0.98


def few_valued_times(x: np.ndarray, column: ColumnSchema,
                     policy: DisclosurePolicySpec | str | None) -> bool:
    """Whether a timestamp column takes a few values, each held by many rows (the time a batch
    of records was exported or loaded): it is then modeled as that finite set of exact values
    (``DiscreteEmpiricalMarginal.fit_exact``), not as a quantile grid whose interpolated values
    lie between them. Each stored value is held by at least ``min_category_support`` rows (and
    5), the rule of a category label; the rows of rarer values (at most
    ``1 - FEW_TIMES_MIN_SHARE``) are merged into the nearest kept value."""
    if column.logical_type != LogicalType.DATETIME:
        return False
    pol = resolve_policy(policy)
    a = np.asarray(x, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size < MIN_ROWS_FOR_SELECTION:
        return False
    counts = np.unique(a, return_counts=True)[1]
    m = max(int(pol.min_category_support), ATOM_MIN_COUNT)
    kept = counts[counts >= m]
    if kept.size < 2 or kept.size > len(quantile_levels(a.size, pol)):
        return False
    return bool(kept.sum() >= FEW_TIMES_MIN_SHARE * a.size)


#: microseconds in a day
_US_PER_DAY = 86_400_000_000
#: a date column keeps the spike-and-slab model only when its spikes (atoms) hold at least
#: this share of its rows; with fainter spikes its quantile model is kept as before
DATE_SPIKE_MIN_SHARE = 0.05


def is_day_valued(x: np.ndarray, column: ColumnSchema) -> bool:
    """Whether a datetime column holds whole days: a date column, or a timestamp whose every
    value is at midnight (a date stored as a timestamp). Such a column may get the mixed
    spike-and-slab model (ADR-0022): its spikes are whole days, which neither the time of day
    (ADR-0018, a floor to midnight) nor the column's codec moves."""
    if column.logical_type != LogicalType.DATETIME:
        return False
    if column.is_date or column.datetime_unit == "d":
        return True
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a)]
    return bool(a.size) and bool(np.all(np.mod(a, _US_PER_DAY) == 0))


def marginal_note(diag: dict[str, Any], policy: DisclosurePolicySpec) -> str | None:
    """The column note for a single-column decision of ADR-0022 recorded in a marginal's
    diagnostics (few distinct times, dates with spikes, a family refused for a point mass of
    its own), or ``None``."""
    if "n_values" in diag:
        return str(diag["reason"])
    if "date_spikes" in diag:
        m = max(int(policy.min_category_support), ATOM_MIN_COUNT)
        return (f"dates with spikes: {diag['date_spikes']} dates held by at least {m} rows each "
                f"are kept exactly, with {diag['date_spike_share']:.1%} of the rows; the other "
                f"rows follow the quantile model (ADR-0022)")
    if diag.get("spike_refused"):
        names = ", ".join(r["family"] for r in diag["spike_refused"])
        return (f"{names} not used: it would put {diag['spike_refused'][0]['mass']:.1%} of the "
                f"rows on one value that {diag['spike_refused'][0]['rows']} source rows hold "
                f"(ADR-0022)")
    return None


def few_times_reason(n_values: int, policy: DisclosurePolicySpec) -> str:
    """The note of a timestamp kept as a set of exact values."""
    m = max(int(policy.min_category_support), ATOM_MIN_COUNT)
    return (f"few distinct times ({n_values} held by at least {m} rows each, at least "
            f"{FEW_TIMES_MIN_SHARE:.0%} of the rows): generated as that set of exact times, "
            f"as category labels are (ADR-0022)")


def _has_point_mass(x: np.ndarray, min_support: int) -> bool:
    """Whether any value is held by enough rows to be an atom of the mixed model."""
    counts = np.unique(x, return_counts=True)[1]
    return bool(np.max(counts) >= max(int(min_support), ATOM_MIN_COUNT))


def _has_decimal_lattice(column: ColumnSchema) -> bool:
    """Whether the column is recorded to few enough decimals for the mixed model to treat its
    values as a lattice. It can then have a granularity of its own, or rounding levels, without
    any point mass: values recorded to six significant digits have fewer decimals the larger
    they are."""
    if column.integer_valued:
        return True
    return column.decimals is not None and 0 <= int(column.decimals) <= LATTICE_MAX_DECIMALS


def default_candidates(x: np.ndarray, column: ColumnSchema, min_support: int = 10,
                       max_values: int | None = None) -> list[str]:
    lt = column.logical_type
    if lt == LogicalType.DATETIME:
        if is_day_valued(x, column) and _has_point_mass(x, min_support):
            return ["empirical", "mixed"]        # dates with spikes (ADR-0022)
        return ["empirical"]
    if lt in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
        return ["categorical"]
    if lt == LogicalType.DISCRETE and not treat_discrete_as_continuous(x, min_support,
                                                                       max_values):
        cands = ["poisson", "negbinom", "discrete_empirical"]
        if np.unique(x).size > DISCRETE_MAX_LEVELS:
            cands.append("mixed")       # the alternative when the finite support does not fit
        return cands
    cands = ["normal", "lognormal", "gamma"]
    if is_bounded(x, column):
        cands.append("beta")
    if lt != LogicalType.DISCRETE:
        cands.append("uniform")
    cands.append("empirical")
    if (lt == LogicalType.DISCRETE or _has_point_mass(x, min_support)
            or _has_decimal_lattice(column)):
        cands.append("mixed")
    return cands


def _fallback_kind(column: ColumnSchema) -> str:
    lt = column.logical_type
    if lt == LogicalType.DISCRETE:
        return "discrete_empirical"
    if lt in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
        return "categorical"
    return "empirical"


def _output_step(column: ColumnSchema | None) -> float | None:
    """Resolution the column's codec rounds generated values to (``io.values``): 1 for
    integer-valued and datetime columns, ``10^-decimals`` when a rounding precision was
    detected, else ``None``."""
    if column is None:
        return None
    if column.integer_valued or column.logical_type == LogicalType.DATETIME:
        return 1.0
    if column.decimals is not None and 0 <= int(column.decimals) <= 12:
        return 10.0 ** -int(column.decimals)
    return None


def _resolution(model: MarginalModel) -> float:
    """Spacing of a discrete model's values (1 unless the model has its own granularity)."""
    return float(getattr(model, "granularity", 0.0) or 1.0)


def _has_jumps(model: MarginalModel) -> bool:
    return bool(model.discrete or getattr(model, "has_atoms", False))


def _tail_check(model: MarginalModel, holdout: np.ndarray) -> tuple[float, float]:
    """(relative tail error, allowed relative error)."""
    levels = np.asarray(TAIL_LEVELS)
    hq = np.quantile(holdout, levels)
    mq = model.ppf(levels)
    scale = float(hq[1] - hq[0])
    if not scale > 0:
        scale = max(float(np.std(holdout)), 1e-12)
    rel = np.abs(mq - hq) / scale
    # asymptotic s.e. of a sample quantile: sqrt(p(1-p)/n) / f(q), with f from the model
    lp = model.logpdf(mq)
    dens = np.exp(lp) if lp is not None else np.full(levels.size, np.nan)
    if model.discrete:
        dens = dens / _resolution(model)             # a mass per step is a density
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(levels * (1 - levels) / holdout.size) / dens / scale
    se = np.where(np.isfinite(se), se, 0.0)
    allowed = np.clip(TAIL_Z * se, TAIL_REL_ERROR_MIN, TAIL_REL_ERROR_MAX)
    if model.discrete:
        allowed = np.maximum(allowed, _resolution(model) / scale)   # one unit of resolution
    worst = int(np.argmax(rel / allowed))
    return float(rel[worst]), float(allowed[worst])


def _ks(model: MarginalModel, holdout: np.ndarray) -> tuple[float, float]:
    """KS statistic and p-value. For models whose CDF jumps (discrete models, point masses) the
    statistic is evaluated on the support (sup |ECDF - F| at the distinct values, both right
    limits and left limits); the asymptotic p-value is then conservative."""
    if not _has_jumps(model):
        r = stats.kstest(holdout, model.cdf)
        return float(r.statistic), float(r.pvalue)
    v = np.sort(holdout)
    u = np.unique(v)
    n = v.size
    ecdf_r = np.searchsorted(v, u, side="right") / n
    ecdf_l = np.searchsorted(v, u, side="left") / n
    d = max(float(np.max(np.abs(ecdf_r - model.cdf(u)))),
            float(np.max(np.abs(ecdf_l - model.cdf_left(u)))))
    return d, float(stats.kstwo.sf(d, n))


def _distinct_check(model: MarginalModel, holdout: np.ndarray,
                    step: float | None) -> tuple[float, int, float]:
    """(distinct values expected in a model sample of the holdout's size, distinct values in
    the holdout, allowed difference).

    The expectation needs no random draw: the model's quantiles at ``DISTINCT_OVERSAMPLE``
    evenly spaced levels per holdout row, rounded like the column's codec rounds (``step``),
    give each value ``v`` a probability ``p_v`` (its share of the levels), and a sample of
    ``n`` rows shows ``sum_v 1 - (1 - p_v)^n`` distinct values. A value met at a single level
    counts as continuous mass (every draw from it is new).
    """
    h = holdout
    if h.size > DISTINCT_MAX_ROWS:
        h = h[np.linspace(0, h.size - 1, DISTINCT_MAX_ROWS).round().astype(np.int64)]
    n = int(h.size)
    observed = int(np.unique(h).size)
    allowed = max(DISTINCT_ABS_TOL * n, DISTINCT_REL_TOL * observed,
                  DISTINCT_Z * math.sqrt(observed))
    if observed == n and not _has_jumps(model):
        return float(n), observed, allowed           # no ties on either side
    m = DISTINCT_OVERSAMPLE * n
    q = np.asarray(model.ppf((np.arange(m) + 0.5) / m), dtype=np.float64)
    if step:
        q = np.rint(q / step)
    counts = np.unique(q, return_counts=True)[1]
    single = counts == 1
    expected = n * float(single.sum()) / m + float(np.sum(1.0 - (1.0 - counts[~single] / m) ** n))
    return expected, observed, allowed


def _atom_check(model: MarginalModel, holdout: np.ndarray, step: float | None,
                min_support: int) -> tuple[float, float]:
    """(error, allowed error) of the model's mass on the holdout's point masses, for the value
    where error / allowed is largest. The point masses are those of ``marginals.point_masses``
    (a zero, a heaped round number: a count clearly above its neighbours' on the lattice the
    column's codec rounds to, ``step``; an ordinary value of a smooth count distribution is
    not one), at most the ``ATOM_CHECK_TOP`` most frequent. The model's mass is that of the
    cell the codec rounds to the value, or the jump of its CDF."""
    vals, counts = np.unique(holdout, return_counts=True)
    if vals.size == holdout.size:
        return 0.0, ATOM_ABS_TOL
    idx = None
    if step and float(np.max(np.abs(vals))) / step < 1e15:
        idx = np.rint(vals / step).astype(np.int64)
    sel = np.flatnonzero(point_masses(idx, counts, min_support)[0])
    if sel.size == 0:
        return 0.0, ATOM_ABS_TOL
    sel = sel[np.argsort(-counts[sel], kind="stable")[:ATOM_CHECK_TOP]]
    v, share = vals[sel], counts[sel] / holdout.size
    half = 0.5 * step if step else 0.0
    mass = np.asarray(model.cdf(v + half), dtype=np.float64) \
        - np.asarray(model.cdf_left(v - half), dtype=np.float64)
    allowed = np.maximum(ATOM_ABS_TOL, ATOM_Z * np.sqrt(share * (1 - share) / holdout.size))
    err = np.abs(mass - share)
    worst = int(np.argmax(err / allowed))
    return float(err[worst]), float(allowed[worst])


#: model point masses are looked for at this many evenly spaced quantile levels ...
SPIKE_PROBE_LEVELS = 4_000
#: ... and one is refused when the rows found at its value are this unlikely under it (one
#: side of a binomial test on all rows: far fewer rows than the model puts there)
SPIKE_MAX_PVALUE = 1e-3


def _spike_check(model: MarginalModel, x: np.ndarray, step: float | None
                 ) -> tuple[float, float, int, float]:
    """``(value, model mass, rows at the value, p-value)`` of the point mass a continuous
    model makes by itself that the rows ``x`` support least (ADR-0022): a parametric family
    clipped at a bound (a normal fitted to a positive amount puts its mass below zero on
    zero) piles generated rows on one value the data may never hold. Masses are those of the
    model's quantiles at ``SPIKE_PROBE_LEVELS`` levels, rounded like the column's codec
    (``step``); the p-value is ``P(Binomial(n, mass) <= rows)``. ``(nan, 0, 0, 1)`` when the
    model has no point mass of at least ``ATOM_ABS_TOL``."""
    none = (math.nan, 0.0, 0, 1.0)
    if model.discrete:
        return none
    m = SPIKE_PROBE_LEVELS
    q = np.asarray(model.ppf((np.arange(m) + 0.5) / m), dtype=np.float64)
    q = q[np.isfinite(q)]
    h = np.asarray(x, dtype=np.float64)
    if step:
        q, h = np.rint(q / step) * step, np.rint(h / step) * step
    vals, counts = np.unique(q, return_counts=True)
    mass = counts / m
    big = mass >= ATOM_ABS_TOL
    if not big.any():
        return none
    best = none
    for v, p in zip(vals[big], mass[big]):
        k = int(np.sum(np.abs(h - v) <= 1e-9 * max(1.0, abs(float(v)))))
        pv = float(stats.binom.cdf(k, h.size, float(p)))
        if pv < best[3]:
            best = (float(v), float(p), k, pv)
    return best


def _evaluate(model: MarginalModel, kind: str, train_n: int, holdout: np.ndarray,
              column: ColumnSchema | None = None, min_support: int = 10) -> dict[str, Any]:
    n_h = holdout.size
    k = model.n_parameters
    lp = model.logpdf(holdout)
    mean_ll = float(np.mean(lp)) if lp is not None and np.all(np.isfinite(lp)) else -math.inf
    penalty = 0.5 * k * math.log(max(train_n, 2)) / max(train_n, 1)
    ks_stat, ks_p = _ks(model, holdout)
    tail, tail_max = _tail_check(model, holdout)
    parametric = kind in PARAMETRIC_KINDS
    reasons: list[str] = []
    if parametric:
        if not math.isfinite(mean_ll):
            reasons.append("zero likelihood on held-out values (support mismatch)")
        if n_h <= KS_LARGE_N and ks_p < KS_PVALUE_MIN:
            reasons.append(f"KS p-value {ks_p:.3g} < {KS_PVALUE_MIN}")
        if n_h > KS_LARGE_N and ks_stat > KS_STAT_MAX:
            reasons.append(f"KS statistic {ks_stat:.3g} > {KS_STAT_MAX}")
        if tail > tail_max:
            reasons.append(f"tail error {tail:.3g} > {tail_max:.3g}")
    out: dict[str, Any] = {
        "mean_loglik": mean_ll,
        "penalty": penalty,
        "score": mean_ll - penalty,
        "n_parameters": k,
        "ks_statistic": ks_stat,
        "ks_pvalue": ks_p,
        "tail_error": tail,
        "tail_allowed": tail_max,
    }
    if not reasons:
        # the granularity checks (a family already rejected above is not put through them)
        step = _output_step(column)
        d_exp, d_obs, d_allowed = _distinct_check(model, holdout, step)
        atom_err, atom_allowed = _atom_check(model, holdout, step, min_support)
        if parametric and abs(d_exp - d_obs) > d_allowed:
            reasons.append(f"distinct values: {d_exp:.4g} expected in a sample, {d_obs} on "
                           f"the holdout (allowed difference {d_allowed:.4g})")
        if parametric and atom_err > atom_allowed:
            reasons.append(f"point-mass error {atom_err:.3g} > {atom_allowed:.3g}")

        outside = _outside_range(model, holdout)
        out.update(distinct_expected=d_exp, distinct_holdout=d_obs, distinct_allowed=d_allowed,
                   atom_error=atom_err, atom_allowed=atom_allowed, outside_range=outside,
                   # how far the model is from passing these checks (<= 1: it passes them all)
                   violation=max(abs(d_exp - d_obs) / d_allowed, atom_err / atom_allowed,
                                 outside / RANGE_MAX_OUTSIDE))
    out.update(parametric=parametric, passed=not reasons, reject_reasons=reasons)
    return out


def _outside_range(model: MarginalModel, holdout: np.ndarray) -> float:
    """Share of the holdout rows beyond the values the model can generate (its extreme
    quantiles). Zero for a model with tails; a finite support that stops short of a long tail
    leaves the rows of that tail outside."""
    lo, hi = np.asarray(model.ppf(np.array([0.0, 1.0])), dtype=np.float64)
    return float(np.mean((holdout < lo) | (holdout > hi)))


def _mixed_adds_structure(model: MarginalModel, column: ColumnSchema | None) -> bool:
    """Whether a fitted ``mixed`` model says more than the quantile model rounded by the
    column's codec would: it stores atoms, rounds to a coarser step than the codec, or mixes
    rounding levels."""
    if model.kind != "mixed":
        return True
    if np.size(getattr(model, "atoms", ())) > 0:
        return True
    step = _output_step(column)
    g = float(getattr(model, "granularity", 0.0))
    if g > 0 and (step is None or g > step * (1.0 + 1e-9)):
        return True
    return bool(np.size(getattr(model, "level_steps", ())) > 1)


def _nonparametric_choice(cands: list[str], results: dict[str, dict[str, Any]], fallback: str,
                          finite_first: bool) -> tuple[str, str]:
    """The non-parametric model used when no parametric family passes, and why.

    The candidates are taken in order of simplicity (a finite support first for a discrete
    column that is not many-valued, else the mixed model, then the plain quantile model) and
    the first that passes three checks on the holdout is used (``violation <= 1`` in
    ``_evaluate``): the distinct-value check, the point-mass check, and the range check, which
    a finite support fails when the column has a long tail (it cannot reach beyond its largest
    stored value; the mixed model's slab can). When no candidate passes, the one closest to
    passing is used.
    """
    order = (["discrete_empirical", "mixed", "empirical"] if finite_first
             else ["mixed", "empirical", "discrete_empirical"])
    usable = [k for k in order if k in cands and k in results
              and math.isfinite(results[k].get("violation", math.inf))]
    names = {"mixed": "mixed spike-and-slab", "discrete_empirical": "empirical",
             "empirical": "empirical"}
    base = "no parametric family passed the fit checks"
    for k in usable:
        if results[k]["violation"] <= 1.0:
            return k, f"{base}; {names[k]} fallback"
    if usable:
        k = min(usable, key=lambda c: results[c]["violation"])
        return k, (f"{base}; {names[k]} fallback (closest to the granularity and range checks "
                   f"on the holdout, none passes them)")
    nonparam = [k for k in cands if k not in PARAMETRIC_KINDS]
    kind = fallback if fallback in nonparam else (nonparam[0] if nonparam else fallback)
    return kind, f"{base}; empirical fallback"


def fit_marginal(x: np.ndarray, column: ColumnSchema, policy: DisclosurePolicySpec | str | None,
                 rng: np.random.Generator, *, candidates: list[str] | None = None,
                 holdout_fraction: float = 0.2) -> tuple[MarginalModel, dict]:
    """Select and fit a marginal for the non-null values ``x`` of ``column``.

    Returns ``(model, diagnostics)``; diagnostics hold per-candidate scores and checks plus the
    reason the winner was chosen.
    """
    pol = resolve_policy(policy)
    a = np.asarray(x, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        raise ValueError(f"column {column.name!r}: no non-null values to fit")
    k_min = pol.min_category_support
    max_values = len(quantile_levels(a.size, pol))
    if candidates is None and few_valued_times(a, column, pol):
        exact = DiscreteEmpiricalMarginal.fit_exact(a, pol, max(k_min, ATOM_MIN_COUNT),
                                                    max_values)
        return exact, {"column": column.name, "n": int(a.size), "candidates": {},
                       "chosen": exact.kind, "n_values": int(exact.values.size),
                       "reason": few_times_reason(exact.values.size, pol)}
    discrete = column.logical_type == LogicalType.DISCRETE
    many_valued = discrete and treat_discrete_as_continuous(a, k_min, max_values)
    cands = (list(candidates) if candidates is not None
             else default_candidates(a, column, k_min, max_values))
    fallback = _fallback_kind(column)
    if many_valued:
        fallback = "empirical"   # many-level integers: continuous model, rounded on output
    if fallback not in cands and column.logical_type not in (LogicalType.CATEGORICAL,
                                                            LogicalType.BOOLEAN):
        cands.append(fallback)
    diag: dict[str, Any] = {"column": column.name, "n": int(a.size), "candidates": {},
                            "fallback": fallback}

    n_hold = int(round(a.size * holdout_fraction))
    n_unique = np.unique(a).size
    if (a.size < MIN_ROWS_FOR_SELECTION or n_hold < MIN_HOLDOUT or n_unique < 2
            or len(cands) == 1):
        kind = cands[0] if len(cands) == 1 else fallback
        only = MARGINALS.get(kind).fit(a, column=column, policy=pol, rng=rng)
        diag.update(chosen=kind, n_train=int(a.size), n_holdout=0,
                    reason=("only candidate" if len(cands) == 1 else
                            "too few rows or distinct values for selection; fallback used"))
        return only, _note_summary(only, kind, diag)

    perm = rng.permutation(a.size)
    hold, train = a[perm[:n_hold]], a[perm[n_hold:]]
    diag.update(n_train=int(train.size), n_holdout=int(hold.size))

    results: dict[str, dict[str, Any]] = {}
    for kind in cands:
        try:
            m = MARGINALS.get(kind).fit(train, column=column, policy=pol, rng=rng)
            if not _mixed_adds_structure(m, column):
                results[kind] = {"passed": False, "parametric": False, "score": -math.inf,
                                 "reject_reasons": ["no point masses or granularity beyond "
                                                    "the column's rounding: same as empirical"]}
                continue
            with np.errstate(all="ignore"):
                results[kind] = _evaluate(m, kind, train.size, hold, column, k_min)
        except (ValueError, ArithmeticError, FloatingPointError) as exc:
            results[kind] = {"passed": False, "parametric": kind in PARAMETRIC_KINDS,
                             "score": -math.inf, "reject_reasons": [f"fit failed: {exc}"]}
    diag["candidates"] = results

    passing = sorted((k for k, r in results.items()
                      if r["parametric"] and r["passed"] and math.isfinite(r["score"])),
                     key=lambda k: -results[k]["score"])
    # A count family must also fit the held-out values at least as well as the observed shares
    # do, with the parameter penalty counted. The KS test has little power on a handful of
    # integer levels, so a family can pass it and still miss the shares a validator measures
    # (two rates mixed in one column, an excess of zeros). Applies when the finite support is
    # itself usable; a long-tailed count keeps its family.
    if discrete and not many_valued:
        shares = results.get("discrete_empirical", {})
        shares_score = shares.get("score", -math.inf)
        if math.isfinite(shares_score) and shares.get("violation", math.inf) <= 1.0:
            for cand in list(passing):
                if results[cand]["score"] < shares_score:
                    results[cand]["passed"] = False
                    results[cand]["reject_reasons"].append(
                        f"held-out fit {results[cand]['score']:.4g} below the observed "
                        f"shares' {shares_score:.4g} (parameter penalty included)")
                    passing.remove(cand)
    model: MarginalModel | None = None
    kind, reason = fallback, ""
    for rank, cand in enumerate(passing):
        # refit on all data, then re-check the tails in-sample: a heavy-tailed split can let a
        # family pass on the holdout yet miss the full-data q01/q99
        m = MARGINALS.get(cand).fit(a, column=column, policy=pol, rng=rng)
        with np.errstate(all="ignore"):
            tail, allowed = _tail_check(m, a)
        results[cand]["refit_tail_error"] = tail
        if tail > allowed:
            results[cand]["passed"] = False
            results[cand]["reject_reasons"].append(
                f"refit tail error {tail:.3g} > {allowed:.3g} on all data")
            continue
        at, mass, rows, pv = _spike_check(m, a, _output_step(column))
        if pv < SPIKE_MAX_PVALUE:
            diag.setdefault("spike_refused", []).append(
                {"family": cand, "mass": float(coarsen(mass, pol)), "rows": int(rows)})
            results[cand]["passed"] = False
            results[cand]["reject_reasons"].append(
                f"puts {mass:.3g} of its rows on the single value {at:.6g}, which {rows} of "
                f"{a.size} rows hold (binomial p-value {pv:.2g} < {SPIKE_MAX_PVALUE}): a point "
                f"mass the data do not have (ADR-0022)")
            continue
        model, kind = m, cand
        nxt = passing[rank + 1] if rank + 1 < len(passing) else None
        reason = (f"best penalized held-out log-likelihood among parametric candidates passing "
                  f"KS and tail checks ({results[cand]['score']:.4g}"
                  + (f"; next {nxt} {results[nxt]['score']:.4g})" if nxt else ")"))
        break
    if model is None:
        kind, reason = _nonparametric_choice(cands, results, fallback,
                                             discrete and not many_valued)
        model = MARGINALS.get(kind).fit(a, column=column, policy=pol, rng=rng)
        if column.logical_type == LogicalType.DATETIME and kind == "mixed":
            spikes = 1.0 - float(getattr(model, "slab_weight", 1.0))
            diag["date_spike_share"] = float(coarsen(spikes, pol))
            diag["date_spikes"] = int(np.size(getattr(model, "atoms", ())))
            if spikes < DATE_SPIKE_MIN_SHARE:
                diag.pop("date_spikes")
                kind = "empirical"
                reason = (f"{reason}; the dates' spikes hold {spikes:.1%} of the rows, below "
                          f"{DATE_SPIKE_MIN_SHARE:.0%}: the quantile model is kept (ADR-0022)")
                model = MARGINALS.get(kind).fit(a, column=column, policy=pol, rng=rng)
    diag.update(chosen=kind, reason=reason)
    if model.kind == "mixed":
        diag.update(atoms=int(np.size(getattr(model, "atoms", ()))),
                    granularity=float(getattr(model, "granularity", 0.0)))
    return model, _note_summary(model, kind, diag)


def _note_summary(model: MarginalModel, kind: str, diag: dict[str, Any]) -> dict[str, Any]:
    """Record when a grid fallback (``empirical`` / ``discrete_empirical``) stored a coarse
    location/scale summary instead because the column has too few rows for a policy-safe
    quantile grid (``disclosure.needs_coarse_summary``)."""
    if model.kind != kind:
        diag["chosen"] = model.kind
        diag["reason"] = (f"{diag.get('reason', '')}; too few rows for a policy-safe {kind} grid, "
                          f"stored a coarse location/scale summary")
    return diag


def fit_categorical(labels: pl.Series, column: ColumnSchema,
                    policy: DisclosurePolicySpec | str | None) -> MarginalModel:
    """Categorical/boolean marginal over codes, matching ``io.values.category_codes``.

    Booleans use the fixed categories ``["False", "True"]`` (code 0 = False) and are never pooled
    (the labels are the type's domain, not data); a level rarer than ``min_category_support`` is
    stored with that support instead (see ``_boolean_marginal``). Other columns pool labels with support below
    ``min_category_support`` into ``"__other__"`` (last); kept labels are ordered by descending
    count, then label. Labels come from ``io.values.category_labels`` (the canonical rule), so
    stored categories match ``io.values.category_codes``.
    """
    pol = resolve_policy(policy)
    s = labels.drop_nulls()
    if s.dtype.is_float():
        s = s.drop_nans()
    if s.len() == 0:
        raise ValueError(f"column {column.name!r}: no non-null values to fit")
    if s.dtype == pl.Boolean:
        n_true = int(s.sum())
        return _boolean_marginal(np.array(["False", "True"]),
                                 np.array([s.len() - n_true, n_true]), pol)
    vc = category_labels(s).value_counts(sort=False, name="__n__")
    lab = np.asarray(vc[:, 0].to_list(), dtype=str)
    cnt = np.asarray(vc[:, 1].to_list(), dtype=np.int64)
    if column.logical_type == LogicalType.BOOLEAN:
        order = np.argsort(lab, kind="stable")   # e.g. "0" < "1", "false" < "true"
        return _boolean_marginal(lab[order], cnt[order], pol)
    kept, counts, n_pooled = pool_categories(lab, cnt, pol)
    model = CategoricalMarginal.from_counts(kept, counts, pol)
    model.n_pooled = int(n_pooled)
    return model


def _boolean_marginal(labels: np.ndarray, counts: np.ndarray,
                      pol: DisclosurePolicySpec) -> CategoricalMarginal:
    """Boolean levels are never pooled (they are the type's domain), but a level seen fewer than
    ``min_category_support`` times is stored as if it had exactly that support (the rule
    ``pool_categories`` applies to the pooled bucket), so a rare flag's exact count - and with it
    the identity of the few flagged rows - is not stored. ``n_pooled`` counts the raised levels."""
    c = np.asarray(counts, dtype=np.int64).copy()
    rare = (c > 0) & (c < pol.min_category_support)
    c[rare] = pol.min_category_support
    model = CategoricalMarginal.from_counts(labels, c, pol)
    model.n_pooled = int(rare.sum())
    return model
