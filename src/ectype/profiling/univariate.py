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
from typing import Any, cast

import numpy as np
import polars as pl
from scipy import stats

from ectype.fingerprint.disclosure import (
    OTHER,
    coarsen,
    count_minimum,
    few,
    holds_on_all_but_few,
    pool_categories,
    quantile_levels,
    rank_only,
    resolve_policy,
    stored_count,
    stored_partition,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.fingerprint.support import Support
from ectype.io.values import category_labels
from ectype.models.base import MARGINALS, MarginalModel
from ectype.models.marginals import (
    ATOM_MIN_COUNT,
    BOUND_VERDICT,
    LATTICE_MAX_DECIMALS,
    OPEN_BETA_SUPPORT,
    PARAMETRIC_KINDS,
    ROWS_OF_VALUES,
    CategoricalMarginal,
    DiscreteEmpiricalMarginal,
    bound_holds,
    detect_granularity,
    is_bounded,
    lattice_voters,
    natural_bounds,
    point_masses,
    values_counted,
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
#: A count family refitted on all rows whose largest difference of the cumulative shares is not
#: significant at this level has its tails read with a margin of m - 1 rows (ADR-0031).
BODY_CLOSE_PVALUE = 0.2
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
                                 max_values: int | None = None,
                                 n_distinct: int | None = None) -> bool:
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
    ``n_distinct``: the distinct count to use (the selection's, on rank-only values).
    """
    if (np.unique(x).size if n_distinct is None else int(n_distinct)) <= DISCRETE_MAX_LEVELS:
        return False
    return bool(discrete_merge_loss(x, min_support, max_values) > MERGE_LOSS_MAX)


#: A timestamp or date column is kept as a set of exact values (ADR-0022) when the values held
#: by at least ``max(min_category_support, ATOM_MIN_COUNT)`` rows cover this share of its rows,
#: and there are no more of them than the policy's quantile grid would store
#: (``len(quantile_levels(n, policy))``: 101 values under ``standard``)
FEW_TIMES_MIN_SHARE = 0.98


def few_valued_times(x: np.ndarray, column: ColumnSchema,
                     policy: DisclosurePolicySpec | str | None,
                     support: Support | None = None) -> bool:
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
    ok = np.isfinite(a)
    a = a[ok]
    if a.size < MIN_ROWS_FOR_SELECTION:
        return False
    counts = np.unique(a, return_counts=True)[1]
    m = max(int(pol.min_category_support), ATOM_MIN_COUNT)
    held = (support.take(ok).eligible_values(a)[1] if support is not None
            else np.ones(counts.size, dtype=bool))
    kept = counts[(counts >= m) & held]
    if kept.size < 2 or kept.size > len(quantile_levels(a.size, pol)):
        return False
    return bool(kept.sum() >= FEW_TIMES_MIN_SHARE * a.size)


#: microseconds in a day
_US_PER_DAY = 86_400_000_000
#: a date column keeps the spike-and-slab model only when its spikes (atoms) hold at least
#: this share of its rows; with fainter spikes its quantile model is kept as before
DATE_SPIKE_MIN_SHARE = 0.05


def is_day_valued(x: np.ndarray, column: ColumnSchema,
                  policy: DisclosurePolicySpec | None = None,
                  support: Support | None = None) -> bool:
    """Whether a datetime column holds whole days: a date column, or a timestamp whose every
    value is at midnight (a date stored as a timestamp), apart from fewer rows than the
    policy's minimum (ADR-0031; without a policy, every value). Such a column may get the
    mixed spike-and-slab model (ADR-0022): its spikes are whole days, which neither the time
    of day (ADR-0018, a floor to midnight) nor the column's codec moves."""
    if column.logical_type != LogicalType.DATETIME:
        return False
    if column.is_date or column.datetime_unit == "d":
        return True
    a = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(a)
    a = a[ok]
    if support is not None and support.counts_units:
        return bool(a.size) and support.take(ok).few(np.mod(a, _US_PER_DAY) != 0)
    return bool(a.size) and holds_on_all_but_few(np.mod(a, _US_PER_DAY) != 0, policy)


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


#: marginals built from ranks (quantile grids) and counts (atoms, finite supports): fitted on
#: the values themselves; every other family is fitted on ``rank_only`` values (ADR-0031). The
#: summary brings the values in itself and reads the counts at the m-th values (whether an
#: end is a heap), which rank-only values no longer show
BY_RANK_AND_COUNT = frozenset({"empirical", "mixed", "discrete_empirical", "categorical",
                               "summary"})


def default_candidates(x: np.ndarray, column: ColumnSchema, min_support: int = 10,
                       max_values: int | None = None,
                       policy: DisclosurePolicySpec | None = None,
                       n_distinct: int | None = None,
                       support: Support | None = None) -> list[str]:
    """The candidate families of a column. ``n_distinct``: its distinct count, on rank-only
    values in the selection (ADR-0031: m - 1 extreme rows on distinct values or on one decide
    nothing); the counts of rows per value (point masses, the merge loss) are read on the
    values, where fewer than the minimum on a value are none (the third form). ``support``
    (aligned with ``x``) counts privacy units for the bounds and the whole days (ADR-0029)."""
    lt = column.logical_type
    distinct = np.unique(x).size if n_distinct is None else int(n_distinct)
    if lt == LogicalType.DATETIME:
        if is_day_valued(x, column, policy, support) and _has_point_mass(x, min_support):
            return ["empirical", "mixed"]        # dates with spikes (ADR-0022)
        return ["empirical"]
    if lt in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
        return ["categorical"]
    if lt == LogicalType.DISCRETE and not treat_discrete_as_continuous(
            x, min_support, max_values, n_distinct=distinct):
        cands = ["poisson", "negbinom", "discrete_empirical"]
        # the alternative when the finite support does not fit: too many values for it, or
        # too many rows on values it cannot store (fewer than the minimum each). It is left
        # out only where m - 1 rows more on such values would not bring it in (ADR-0031, R1)
        few_more = max(count_minimum(policy), 1) - 1 if policy is not None else 0
        if (distinct > DISCRETE_MAX_LEVELS
                or discrete_merge_loss(x, min_support, max_values)
                + few_more / max(np.size(x), 1) > MERGE_LOSS_MAX):
            cands.append("mixed")
        return cands
    # a column whose natural support is [0, 1] gets no family unbounded above where the
    # minimum is above 1: lognormal and gamma would generate beyond 1 (normal is truncated to
    # the natural support); under research the released candidates
    by_units = support is not None and support.counts_units
    seen = support.rank_only(x) if support is not None and by_units else x
    shares = ((policy is None or count_minimum(policy) > 1)
              and natural_bounds(seen, policy)[1] == 1.0)
    cands = ["normal"] if shares else ["normal", "lognormal", "gamma"]
    if is_bounded(seen, column, policy):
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


def _tail_check(model: MarginalModel, holdout: np.ndarray,
                within: tuple[float, float] | None = None, strays: int = 0
                ) -> tuple[float, float]:
    """(relative tail error, allowed relative error). ``within``: the range the held-out
    values were brought to by rank (ADR-0031). A family is not judged against the piles the
    bringing-in makes at its ends: the levels move to the first ones inside the piles, where
    neither the held-out quantile nor the model's is moved by it, so a family whose tails run
    far beyond the range is still seen; with piles that leave no level between them, the
    model's quantiles are brought to the range instead. ``strays``: the rows that decide
    nothing (``m - 1``; ADR-0031, R1): a model quantile is off only by what it lies outside
    the values ``strays`` ranks below and above the level, where the quantile of the other
    rows can be; with 0, off the quantile itself."""
    levels = np.asarray(TAIL_LEVELS, dtype=np.float64)
    clip = False
    if within is not None:
        n = max(int(holdout.size), 1)
        inside = np.array([
            max(levels[0], np.count_nonzero(holdout <= within[0]) / n + 1.0 / n),
            min(levels[1], 1.0 - np.count_nonzero(holdout >= within[1]) / n - 1.0 / n)])
        if inside[0] < inside[1]:
            levels = inside
        else:
            clip = True
    hq = np.quantile(holdout, levels)
    mq = model.ppf(levels)
    if clip:
        assert within is not None
        mq = np.clip(np.asarray(mq, dtype=np.float64), within[0], within[1])
    scale = float(hq[1] - hq[0])
    if not scale > 0:
        scale = max(float(np.std(holdout)), 1e-12)
    off = np.abs(mq - hq)
    if strays > 0:
        shift = strays / holdout.size
        lo = np.quantile(holdout, np.maximum(levels - shift, 0.0))
        hi = np.quantile(holdout, np.minimum(levels + shift, 1.0))
        off = np.maximum(np.maximum(lo - mq, mq - hi), 0.0)
    rel = off / scale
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


#: the body check of a count family (``_body_check``) pools adjacent lattice cells until each
#: expects at least this many rows (the usual condition of a chi-square approximation)
BODY_MIN_EXPECTED = 5.0
#: count families judged by the body check where the observed shares cannot be compared
COUNT_FAMILIES = frozenset({"poisson", "negbinom"})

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
              column: ColumnSchema | None = None, min_support: int = 10,
              at_values: bool = False,
              within: tuple[float, float] | None = None,
              censored: bool = False, lattice: float | None = None) -> dict[str, Any]:
    """``at_values``: a finite support is scored at each held-out value where it is (none off
    its stored support), not at the value it would merge it into (ADR-0031: under a minimum
    above 1 the support leaves out the values held by fewer rows, and the held-out values
    must not be collapsed by that storage rule before they are scored). ``within``: the range
    the held-out values were brought to by rank, for the tail check (``_tail_check``).
    ``censored`` (a discrete column under a minimum above 1, with ``within``): the held-out
    rows at the two ends of that range are the rows at or beyond them, and are scored as
    ``P(X <= lo)`` and ``P(X >= hi)``, not as point masses (``_censored_ends``).
    ``lattice``: the column's step, off which fewer rows than the minimum lie: the distinct
    count reads the held-out rows on it (ADR-0031, R1)."""
    n_h = holdout.size
    k = model.n_parameters
    problem = _parameter_problem(model)
    if problem is not None:
        # no score and no quantile for parameters that are no model (ADR-0031: a quantile at
        # degenerate parameters can fail to return)
        return {"mean_loglik": -math.inf, "penalty": 0.0, "score": -math.inf,
                "n_parameters": k, "parametric": kind in PARAMETRIC_KINDS, "passed": False,
                "reject_reasons": [problem]}
    lp = model.logpdf(holdout)
    at = getattr(model, "logpdf_at", None) if at_values else None
    if at is not None:
        # held-out values off the stored support are a property of rows: fewer of them than
        # the minimum are none (third form), and are scored where they merge, as before
        lp_at = at(holdout)
        if int(np.count_nonzero(~np.isfinite(lp_at))) >= max(int(min_support), 1):
            lp = lp_at
    if censored and within is not None and lp is not None:
        lp = _censored_ends(model, holdout, np.asarray(lp, dtype=np.float64), within)
    mean_ll = float(np.mean(lp)) if lp is not None and np.all(np.isfinite(lp)) else -math.inf
    penalty = 0.5 * k * math.log(max(train_n, 2)) / max(train_n, 1)
    ks_stat, ks_p = _ks(model, holdout)
    tail, tail_max = _tail_check(model, holdout, within)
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
        on_step = np.rint(holdout / lattice) * lattice if lattice else holdout
        d_exp, d_obs, d_allowed = _distinct_check(model, on_step, step)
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


def _parameter_problem(model: MarginalModel) -> str | None:
    """Why a fitted model's parameters are no model (``_Parametric.parameter_problem``), or
    ``None``; models without named parameters have none."""
    check = getattr(model, "parameter_problem", None)
    return check() if check is not None else None


def _censored_ends(model: MarginalModel, holdout: np.ndarray, lp: np.ndarray,
                   within: tuple[float, float]) -> np.ndarray:
    """``lp`` with the held-out rows at the ends of the range they were brought to by rank
    (ADR-0031) scored as the model's mass at or beyond that end: ``P(X <= lo)`` and
    ``P(X >= hi)``. A family with tails, a shifted one and a finite support (its stored mass
    at or beyond the end) are then scored alike on the rows the bringing-in piled there. A
    finite support that stores nothing at or beyond an end keeps the score of those rows as
    before (where they merge, or none off the support from ``m`` of them on, third form)."""
    lo, hi = float(within[0]), float(within[1])
    out = np.array(lp, dtype=np.float64, copy=True)
    at_lo, at_hi = holdout <= lo, holdout >= hi
    with np.errstate(divide="ignore", invalid="ignore"):
        if at_lo.any():
            p_lo = float(np.asarray(model.cdf(np.array([lo])))[0])
            if p_lo > 0:
                out[at_lo] = math.log(p_lo)
        if hi > lo and at_hi.any():
            sf = 1.0 - float(np.asarray(model.cdf_left(np.array([hi])))[0])
            if sf > 0:
                out[at_hi] = math.log(sf)
    return out


#: the most cells of the body check's dense lattice; a wider range is read on its distinct
#: values and the gaps between them (``_body_check_sparse``)
BODY_LATTICE_MAX = 1 << 22


def _body_check(model: MarginalModel, ranked: np.ndarray) -> tuple[float, float]:
    """``_body_check_dense`` where the lattice of the rank-only range has at most
    ``BODY_LATTICE_MAX`` cells, else ``_body_check_sparse`` (a range of 1e10 integers would
    ask for hundreds of GiB)."""
    v = np.asarray(ranked, dtype=np.float64)
    if v.size and float(v.max()) - float(v.min()) + 1.0 > BODY_LATTICE_MAX:
        return _body_check_sparse(model, v)
    return _body_check_dense(model, v)


def _body_check_dense(model: MarginalModel, ranked: np.ndarray) -> tuple[float, float]:
    """``(p-value, distance)`` of a count family against the rank-only values of all rows
    (ADR-0031), on the integer lattice within their range: a G test of the counts at each
    value against the family's mass there, the two end cells as the mass at or beyond them
    (``P(X <= lo)``, ``P(X >= hi)``), adjacent cells pooled until each expects at least
    ``BODY_MIN_EXPECTED`` rows, with ``cells - 1 - parameters`` degrees of freedom; and the
    largest difference of the cumulative shares (a KS distance on the lattice). The family's
    tail beyond the ``m``-th values is judged by its mass there, not by how far it reaches,
    which the rows do not show."""
    v = np.asarray(ranked, dtype=np.float64)
    lo, hi = float(v.min()), float(v.max())
    if not hi - lo >= 1.0:
        return 1.0, 0.0
    grid = np.arange(lo, hi + 1.0)
    obs = np.bincount(np.clip(np.rint(v - lo), 0, grid.size - 1).astype(np.int64),
                      minlength=grid.size).astype(np.float64)
    c = np.clip(np.asarray(model.cdf(grid[:-1]), dtype=np.float64), 0.0, 1.0)
    p = np.diff(np.concatenate([[0.0], np.maximum.accumulate(c), [1.0]]))
    n = float(v.size)
    dist = float(np.max(np.abs(np.cumsum(obs) / n - np.cumsum(p))))
    return _pooled_g(obs, p * n, int(model.n_parameters)), dist


def _pooled_g(obs, expected, n_parameters: int) -> float:
    """The G test's p-value of observed against expected counts of adjacent cells, pooled
    until each expects at least ``BODY_MIN_EXPECTED`` rows."""
    po, pe, o_acc, e_acc = [], [], 0.0, 0.0
    for o, e in zip(obs, expected):
        o_acc, e_acc = o_acc + o, e_acc + e
        if e_acc >= BODY_MIN_EXPECTED:
            po.append(o_acc)
            pe.append(e_acc)
            o_acc = e_acc = 0.0
    if po:
        po[-1] += o_acc
        pe[-1] += e_acc
    df = len(po) - 1 - n_parameters
    if df < 1:
        return 1.0
    o_arr, e_arr = np.asarray(po), np.asarray(pe)
    if np.any((e_arr <= 0) & (o_arr > 0)):
        return 0.0
    pos = o_arr > 0
    g = 2.0 * float(np.sum(o_arr[pos] * np.log(o_arr[pos] / e_arr[pos])))
    return float(stats.chi2.sf(g, df))


def _body_check_sparse(model: MarginalModel, ranked: np.ndarray) -> tuple[float, float]:
    """``_body_check_dense`` read on the distinct values of a wide range: each value a cell,
    and the integers between two values one cell with no rows (the family's mass there); the
    end cells as in the dense form (``P(X <= lo)``, ``P(X >= hi)``); a gap's mass is split
    into cells of about ``BODY_MIN_EXPECTED`` rows, as the dense pooling splits it. The distance is read
    where it can be largest, at each value and just below it."""
    v = np.asarray(ranked, dtype=np.float64)
    lo, hi = float(v.min()), float(v.max())
    if not hi - lo >= 1.0:
        return 1.0, 0.0
    x, counts = np.unique(np.clip(np.rint(v - lo), 0.0, hi - lo) + lo, return_counts=True)
    below = np.clip(np.asarray(model.cdf(x - 1.0), dtype=np.float64), 0.0, 1.0)
    at = np.clip(np.asarray(model.cdf(x), dtype=np.float64), 0.0, 1.0)
    below[0] = 0.0                                  # the first cell is P(X <= lo)
    at[-1] = 1.0                                    # the last cell is P(X >= hi)
    c = np.maximum.accumulate(np.column_stack([below, at]).ravel())
    below, at = c[0::2], c[1::2]
    n = float(v.size)
    cum = np.cumsum(counts) / n
    prev = np.concatenate([[0.0], cum[:-1]])
    dist = float(max(np.max(np.abs(prev - below)), np.max(np.abs(cum - at))))
    gap = below - np.concatenate([[0.0], at[:-1]])
    has_gap = np.concatenate([[False], np.diff(x) > 1.0])
    obs, exp = [], []
    for g, hg, o, b, a in zip(gap, has_gap, counts, below, at):
        if hg:
            # the gap as the dense lattice pools it: cells of about BODY_MIN_EXPECTED rows each
            k = max(1, int(g * n // BODY_MIN_EXPECTED))
            obs.extend([0.0] * k)
            exp.extend([g * n / k] * k)
        obs.append(float(o))
        exp.append((a - b) * n)
    return _pooled_g(np.asarray(obs), np.asarray(exp), int(model.n_parameters)), dist


def _body_distance_floor(n: int) -> float:
    """The distance the body check needs besides its p-value: the distance a KS test at
    ``KS_PVALUE_MIN`` calls significant on ``n`` rows, and at least ``KS_STAT_MAX``, the
    hold-out KS limit of large tables (the same switch as at ``KS_LARGE_N``)."""
    return max(KS_STAT_MAX, float(stats.kstwo.isf(KS_PVALUE_MIN, max(int(n), 1))))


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
                 holdout_fraction: float = 0.2,
                 filled: np.ndarray | None = None,
                 support: Support | None = None) -> tuple[MarginalModel, dict]:
    """Select and fit a marginal for the non-null values ``x`` of ``column`` (see
    ``_fit_marginal``). Under a minimum of 1 (``research``) the beta is scored on its open
    support, as released (ADR-0031: research as released)."""
    above_one = count_minimum(resolve_policy(policy)) > 1
    token = OPEN_BETA_SUPPORT.set(True) if not above_one else None
    # under a minimum above 1 the fits of the column's filled values size their grids by the
    # stored count of the filled rows (``marginals.counted_rows``; ADR-0031)
    n_values = int(np.count_nonzero(np.isfinite(np.asarray(x, dtype=np.float64).ravel())))
    rows = (ROWS_OF_VALUES.set(values_counted(n_values, int(np.size(filled)),
                                              resolve_policy(policy)))
            if above_one and filled is not None and int(np.count_nonzero(filled)) == n_values
            else None)
    try:
        return _fit_marginal(x, column, policy, rng, candidates=candidates,
                             holdout_fraction=holdout_fraction, filled=filled, support=support)
    finally:
        if rows is not None:
            ROWS_OF_VALUES.reset(rows)
        if token is not None:
            OPEN_BETA_SUPPORT.reset(token)


def _fit_marginal(x: np.ndarray, column: ColumnSchema, policy: DisclosurePolicySpec | str | None,
                  rng: np.random.Generator, *, candidates: list[str] | None = None,
                  holdout_fraction: float = 0.2,
                  filled: np.ndarray | None = None,
                  support: Support | None = None) -> tuple[MarginalModel, dict]:
    """Select and fit a marginal for the non-null values ``x`` of ``column``.

    ``filled``, when given, marks which of the column's rows hold the values ``x`` (in row
    order): the hold-out is then a split of the rows, not of the values, and the counts that
    set sizes in the selection are the stored count of filled rows (ADR-0031: a few empty cells
    are a few rows left out of an otherwise identical split, and move no threshold).

    Returns ``(model, diagnostics)``; diagnostics hold per-candidate scores and checks plus the
    reason the winner was chosen. ``support`` (aligned with ``x``) counts privacy units for
    every stored value, grid and bound (ADR-0029).
    """
    pol = resolve_policy(policy)
    a = np.asarray(x, dtype=np.float64).ravel()
    ok = np.isfinite(a)
    a = a[ok]
    sup = support.take(ok) if support is not None and support.counts_units else None
    # (the record of what units coarsened counts the stored model once: selection fits are
    # silent, and the chosen model is counted at the end)
    record = sup
    sup = sup.silent() if sup is not None else None
    if a.size == 0:
        raise ValueError(f"column {column.name!r}: no non-null values to fit")
    if sup is not None and BOUND_VERDICT.get() is None:
        # every fit below reads the column's own verdict on its stored bounds, in units
        token = BOUND_VERDICT.set(_bound_verdict(a, column, pol, sup))
        try:
            return _fit_marginal(x, column, policy, rng, candidates=candidates,
                                 holdout_fraction=holdout_fraction, filled=filled,
                                 support=support)
        finally:
            BOUND_VERDICT.reset(token)
    rows_mask = (np.asarray(filled, dtype=bool) if filled is not None
                 and int(np.count_nonzero(filled)) == a.size else None)
    n_rows = int(rows_mask.size) if rows_mask is not None else int(a.size)
    n_filled = stored_count(int(a.size), n_rows, pol) if rows_mask is not None else int(a.size)
    k_min = pol.min_category_support
    max_values = len(quantile_levels(n_filled, pol))
    if candidates is None and few_valued_times(a, column, pol, sup):
        exact = DiscreteEmpiricalMarginal.fit_exact(a, pol, max(k_min, ATOM_MIN_COUNT),
                                                    max_values, support=record)
        return exact, {"column": column.name, "n": int(a.size), "candidates": {},
                       "chosen": exact.kind, "n_values": int(exact.values.size),
                       "reason": few_times_reason(exact.values.size, pol)}
    # the fourth form of the rule (ADR-0031): families fitted on magnitudes, and every score,
    # see the m - 1 most extreme values on each side only by their rank; the models built
    # from ranks and counts (quantile grids, atoms, finite supports) see the values
    a_rank = rank_only(a, pol) if sup is None else sup.rank_only(a)

    def values_for(kind: str, v: np.ndarray, ranked: np.ndarray) -> np.ndarray:
        return v if kind in BY_RANK_AND_COUNT else ranked

    discrete = column.logical_type == LogicalType.DISCRETE
    # the distinct count on rank-only values (ADR-0031): the m - 1 most extreme rows on each
    # side add no values of their own; and a limit on it refuses only by m rows (decision R4):
    # the fewest values left when m - 1 rows are taken away, the smallest groups first (the
    # helper ``disclosure.distinct_without`` of the detectors' branch, written here until the
    # merge)
    sizes = np.sort(np.unique(a_rank, return_counts=True)[1])
    budget = max(count_minimum(pol), 1) - 1
    n_distinct = int(sizes.size - np.searchsorted(np.cumsum(sizes), budget, side="right"))
    # the band (the release review's decision after ca66a5b): with the reduced count at or below the
    # limit and the rank-only count above it, m - 1 rows decide neither way; the column is
    # few-valued only if its finite support, fitted as the rule fits it, keeps the rank-only
    # rows within its range (the selection's range check, ``RANGE_MAX_OUTSIDE``)
    if (discrete and n_distinct <= DISCRETE_MAX_LEVELS < sizes.size
            and _outside_range(DiscreteEmpiricalMarginal.fit(a, column=column, policy=pol,
                                                             support=sup),
                               a_rank) > RANGE_MAX_OUTSIDE):
        n_distinct = int(sizes.size)
    many_valued = discrete and treat_discrete_as_continuous(a, k_min, max_values,
                                                            n_distinct=n_distinct)
    cands = (list(candidates) if candidates is not None
             else default_candidates(a, column, k_min, max_values, pol,
                                     n_distinct=n_distinct, support=sup))
    fallback = _fallback_kind(column)
    if many_valued:
        fallback = "empirical"   # many-level integers: continuous model, rounded on output
    # a lower bound above 0 that holds as hard (at least m rows on it, fewer below) is stored
    # as an edge of the column: the Poisson, whose origin is 0, would generate below it, and
    # is no candidate; the negative binomial with its origin at the bound covers the case, the
    # Poisson as its limit (ADR-0031)
    left_out: dict[str, str] = {}
    lower_hard = (count_minimum(pol) > 1 and column.min_value is not None
                  and bound_holds(a, column, upper=False, policy=pol))
    if "poisson" in cands and lower_hard and float(column.min_value) > 0.0:  # type: ignore[arg-type]
        cands.remove("poisson")
        left_out["poisson"] = (f"the lower bound {float(column.min_value):.6g} holds as hard "  # type: ignore[arg-type]
                               f"and the Poisson's origin is 0 (ADR-0031)")
    if fallback not in cands and column.logical_type not in (LogicalType.CATEGORICAL,
                                                            LogicalType.BOOLEAN):
        cands.append(fallback)
    diag: dict[str, Any] = {"column": column.name, "n": int(a.size), "candidates": {},
                            "fallback": fallback}
    if left_out:
        diag["not_candidates"] = left_out

    n_hold = int(round(n_filled * holdout_fraction))
    n_unique = n_distinct
    if (n_filled < MIN_ROWS_FOR_SELECTION or n_hold < MIN_HOLDOUT or n_unique < 2
            or len(cands) == 1):
        kind = cands[0] if len(cands) == 1 else fallback
        only = _fit_kind(kind, values_for(kind, a, a_rank), column, pol, rng, record)
        diag.update(chosen=kind, n_train=int(a.size), n_holdout=0,
                    reason=("only candidate" if len(cands) == 1 else
                            "too few rows or distinct values for selection; fallback used"))
        return only, _note_summary(only, kind, diag)

    train_rows = None
    sup_train = None
    if rows_mask is not None and n_rows > a.size and count_minimum(pol) > 1:
        # a split of the rows: the empty ones are then left out of either side
        perm = rng.permutation(n_rows)
        at = np.cumsum(rows_mask) - 1                     # the value each filled row holds
        cut = int(round(n_rows * holdout_fraction))
        hold = a[at[perm[:cut][rows_mask[perm[:cut]]]]]
        train_at = at[perm[cut:][rows_mask[perm[cut:]]]]
        train = a[train_at]
        # the training split's values fill its ``n_rows - cut`` rows: a candidate's grid
        # follows the stored count of them (ADR-0031)
        train_rows = values_counted(int(train.size), n_rows - cut, pol)
    else:
        perm = rng.permutation(a.size)
        train_at = perm[n_hold:]
        hold, train = a[perm[:n_hold]], a[train_at]
    if sup is not None:
        sup_train = sup.take(train_at)
    # what the scores are computed on (ADR-0031): the training split by rank only (its own
    # m - 1 most extreme values on each side at the level of its m-th), and the hold-out brought
    # to that range, so that every candidate is scored inside the values it was fitted on; a
    # stored bound is hard for a training fit only where it is for the column (the split has
    # fewer rows beyond it, and fewer at it, than the column)
    train_rank = rank_only(train, pol) if sup_train is None else sup_train.rank_only(train)
    if count_minimum(pol) > 1:
        hold = np.clip(hold, float(train_rank.min()), float(train_rank.max()))
    # under a minimum above 1 the candidates are judged as the held-out values are measured:
    # brought in by rank (their tail quantiles) and where they are (a finite support)
    brought_in = count_minimum(pol) > 1
    hold_range = ((float(train_rank.min()), float(train_rank.max())) if brought_in else None)
    col_verdict = _bound_verdict(a, column, pol, None)
    # under a minimum of 1 a split decides its own bounds, as released (research)
    verdict = BOUND_VERDICT.set(col_verdict) if brought_in else None
    if train_rows is not None:
        # the split's filled rows as stored counts against the split's own rows (ADR-0031):
        # fewer than m empty cells on a side leave its size as it is without them
        diag.update(n_train=stored_count(int(train.size), n_rows - cut, pol),
                    n_holdout=stored_count(int(hold.size), cut, pol))
    else:
        diag.update(n_train=int(train.size), n_holdout=int(hold.size))

    # the step of a discrete column (even numbers: 2), as the mixed model decides it: fewer
    # rows than the minimum lie off it, and they add no distinct values of their own
    lattice = (detect_granularity(lattice_voters(a, pol), min_support=k_min,
                                  coarse_minimum=count_minimum(pol))[0]
               if discrete and brought_in else 0.0)
    results: dict[str, dict[str, Any]] = {}
    split_rows = ROWS_OF_VALUES.set(train_rows) if train_rows is not None else None
    try:
        for kind in cands:
            try:
                m = _fit_kind(kind, values_for(kind, train, train_rank), column, pol, rng,
                              sup_train)
                if not _mixed_adds_structure(m, column):
                    if discrete and brought_in and not many_valued:
                        # joined by the merge loss, which fewer rows than the minimum move
                        # by more than their number (a value they leave falls below it): a
                        # candidate that adds nothing leaves no record (ADR-0031)
                        continue
                    results[kind] = {"passed": False, "parametric": False, "score": -math.inf,
                                     "reject_reasons": ["no point masses or granularity beyond "
                                                        "the column's rounding: same as empirical"]}
                    continue
                with np.errstate(all="ignore"):
                    results[kind] = _evaluate(m, kind, train.size, hold, column, k_min,
                                              at_values=brought_in, within=hold_range,
                                              censored=discrete and not many_valued,
                                              lattice=lattice if lattice > 1 else None)
            except (ValueError, ArithmeticError, FloatingPointError) as exc:
                results[kind] = {"passed": False, "parametric": kind in PARAMETRIC_KINDS,
                                 "score": -math.inf, "reject_reasons": [f"fit failed: {exc}"]}
    finally:
        if split_rows is not None:
            ROWS_OF_VALUES.reset(split_rows)
        if verdict is not None:
            BOUND_VERDICT.reset(verdict)
    diag["candidates"] = results

    passing = sorted((k for k, r in results.items()
                      if r["parametric"] and r["passed"] and math.isfinite(r["score"])),
                     key=lambda k: -results[k]["score"])
    # A count family must also fit the held-out values at least as well as the observed shares
    # do, with the parameter penalty counted. The KS test has little power on a handful of
    # integer levels, so a family can pass it and still miss the shares a validator measures
    # (two rates mixed in one column, an excess of zeros). Applies when the finite support is
    # itself usable; a long-tailed count keeps its family.
    body_check = False
    if discrete and not many_valued:
        shares = results.get("discrete_empirical", {})
        shares_score = shares.get("score", -math.inf)
        # where the shares cannot be compared (the finite support is not usable, or scores
        # none: at least m held-out values off it), a count family refitted on all rows must
        # pass a check of its body on all rank-only values instead (ADR-0031)
        body_check = brought_in and not (math.isfinite(shares_score)
                                         and shares.get("violation", math.inf) <= 1.0)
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
        try:
            told = (BOUND_VERDICT.set(col_verdict) if cand in COUNT_FAMILIES
                    and brought_in else None)
            try:
                m = _fit_kind(cand, values_for(cand, a, a_rank), column, pol, rng, sup)
            finally:
                if told is not None:
                    BOUND_VERDICT.reset(told)
        except ValueError as exc:
            # the family fitted the split's rank-only values but none exists for all of them:
            # a value held by fewer than m rows of the split is brought in by rank there, and
            # stays where the table holds m or more (ADR-0031; e.g. exact zeros of a gap)
            results[cand]["passed"] = False
            results[cand]["reject_reasons"].append(f"no fit on all data ({exc})")
            continue
        problem = _parameter_problem(m)
        if problem is not None:
            results[cand]["passed"] = False
            results[cand]["reject_reasons"].append(f"no fit on all data ({problem})")
            continue
        with np.errstate(all="ignore"):
            tail, allowed = _tail_check(
                m, a_rank, (float(a_rank.min()), float(a_rank.max())) if brought_in else None)
            if (tail > allowed and brought_in and cand in COUNT_FAMILIES
                    and _body_check(m, a_rank)[1]
                    <= float(stats.kstwo.isf(BODY_CLOSE_PVALUE, a_rank.size))):
                # m - 1 rows at one end bring as many of the others' extreme values into view
                # and move the 1% quantile; a count family close to all rank-only values is
                # refused only by what those rows cannot have moved (ADR-0031, R1)
                tail, allowed = _tail_check(m, a_rank, (float(a_rank.min()),
                                                        float(a_rank.max())),
                                            strays=count_minimum(pol) - 1)
        results[cand]["refit_tail_error"] = tail
        if tail > allowed:
            results[cand]["passed"] = False
            results[cand]["reject_reasons"].append(
                f"refit tail error {tail:.3g} > {allowed:.3g} on all data")
            continue
        if body_check and cand in COUNT_FAMILIES:
            with np.errstate(all="ignore"):
                body_p, body_d = _body_check(m, a_rank)
            body_floor = _body_distance_floor(a_rank.size)
            results[cand].update(body_pvalue=body_p, body_distance=body_d,
                                 body_distance_floor=body_floor)
            # both needed: the p-value of an in-sample test on all rows (as the spike check's)
            # and a distance above a floor, so that large tables do not reject every family
            if body_p < SPIKE_MAX_PVALUE and body_d > body_floor:
                results[cand]["passed"] = False
                results[cand]["reject_reasons"].append(
                    f"body check on all rank-only values: G-test p-value {body_p:.2g} < "
                    f"{SPIKE_MAX_PVALUE} and distance {body_d:.3g} > {body_floor:.3g} "
                    f"(ADR-0031)")
                continue
        # (on the values the family was fitted on: rank-only, ADR-0031)
        spike_at, mass, rows, pv = _spike_check(m, a_rank, _output_step(column))
        if pv < SPIKE_MAX_PVALUE:
            diag.setdefault("spike_refused", []).append(
                {"family": cand, "mass": float(coarsen(mass, pol)), "rows": int(rows)})
            results[cand]["passed"] = False
            results[cand]["reject_reasons"].append(
                f"puts {mass:.3g} of its rows on the single value {spike_at:.6g}, which {rows} of "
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
        model = _fit_kind(kind, values_for(kind, a, a_rank), column, pol, rng, sup)
        if column.logical_type == LogicalType.DATETIME and kind == "mixed":
            spikes = 1.0 - float(getattr(model, "slab_weight", 1.0))
            diag["date_spike_share"] = float(coarsen(spikes, pol))
            diag["date_spikes"] = int(np.size(getattr(model, "atoms", ())))
            if spikes < DATE_SPIKE_MIN_SHARE:
                diag.pop("date_spikes")
                kind = "empirical"
                reason = (f"{reason}; the dates' spikes hold {spikes:.1%} of the rows, below "
                          f"{DATE_SPIKE_MIN_SHARE:.0%}: the quantile model is kept (ADR-0022)")
                model = _fit_kind(kind, values_for(kind, a, a_rank), column, pol, rng, sup)
    diag.update(chosen=kind, reason=reason)
    if record is not None and record.info is not None:
        _fit_kind(kind, values_for(kind, a, a_rank), column, pol, np.random.default_rng(0), record)   # the record only
    if model.kind == "mixed":
        diag.update(atoms=int(np.size(getattr(model, "atoms", ()))),
                    granularity=float(getattr(model, "granularity", 0.0)))
    return model, _note_summary(model, kind, diag)


def _bound_verdict(a: np.ndarray, column: ColumnSchema, pol: DisclosurePolicySpec,
                   support: Support | None) -> tuple[bool, bool]:
    """Whether the column's stored ``(min_value, max_value)`` are hard edges of its values."""
    return (column.min_value is not None
            and bound_holds(a, column, upper=False, policy=pol, support=support),
            column.max_value is not None
            and bound_holds(a, column, upper=True, policy=pol, support=support))


def _takes_support(cls: Any) -> bool:
    """Whether a marginal class's ``fit`` counts privacy units (takes ``support=``)."""
    import inspect

    if cls not in _TAKES_SUPPORT:
        _TAKES_SUPPORT[cls] = "support" in inspect.signature(cls.fit).parameters
    return _TAKES_SUPPORT[cls]


_TAKES_SUPPORT: dict[type, bool] = {}


def _fit_kind(kind: str, a: np.ndarray, column: ColumnSchema, pol: DisclosurePolicySpec,
              rng: np.random.Generator, sup: Support | None) -> MarginalModel:
    """``MARGINALS.get(kind).fit`` with the support when units count. A family whose ``fit``
    takes no support stores only aggregates over all rows (its parameters)."""
    cls = MARGINALS.get(kind)
    if sup is not None and _takes_support(cls):
        return cast(Any, cls).fit(a, column=column, policy=pol, rng=rng, support=sup)
    return cls.fit(a, column=column, policy=pol, rng=rng)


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
                    policy: DisclosurePolicySpec | str | None,
                    support: Support | None = None) -> MarginalModel:
    """Categorical/boolean marginal over codes, matching ``io.values.category_codes``.

    Booleans use the fixed categories ``["False", "True"]`` (code 0 = False) and are never pooled
    (the labels are the type's domain, not data); a level rarer than the policy's count minimum
    is stored as none (see ``_boolean_marginal``, ADR-0031). Other columns pool labels with support below
    ``min_category_support`` into ``"__other__"`` (last); kept labels are ordered by their stored
    count (the partition below), descending, then label. Labels come from
    ``io.values.category_labels`` (the canonical rule), so
    stored categories match ``io.values.category_codes``.
    """
    pol = resolve_policy(policy)
    present = labels.is_not_null()
    if labels.dtype.is_float():
        present = present & ~labels.is_nan().fill_null(False)
    s = labels.filter(present)
    if s.len() == 0:
        raise ValueError(f"column {column.name!r}: no non-null values to fit")
    sup = (support.take(present.to_numpy()) if support is not None and support.counts_units
           else None)
    if s.dtype == pl.Boolean:
        n_true = int(s.sum())
        return _boolean_marginal(np.array(["False", "True"]),
                                 np.array([s.len() - n_true, n_true]), pol, int(labels.len()),
                                 sup, np.where(s.to_numpy(), "True", "False") if sup else None)
    row_labels = category_labels(s)
    vc = row_labels.value_counts(sort=False, name="__n__")
    lab = np.asarray(vc[:, 0].to_list(), dtype=str)
    cnt = np.asarray(vc[:, 1].to_list(), dtype=np.int64)
    rl = row_labels.cast(pl.String).to_numpy().astype(str) if sup is not None else None
    if column.logical_type == LogicalType.BOOLEAN:
        # the two values the column is a boolean of; a few rows of any other (fewer than the
        # minimum in all, profiling.structural) are none (ADR-0031)
        if lab.size > 2:
            # (in label order first, so that equal counts go by the label: the order of
            # `value_counts` is not a function of the column)
            by_label = np.argsort(lab, kind="stable")
            lab, cnt = lab[by_label], cnt[by_label]
            two = np.sort(np.argsort(-cnt, kind="stable")[:2])
            lab, cnt = lab[two], cnt[two]
        order = np.argsort(lab, kind="stable")   # e.g. "0" < "1", "false" < "true"
        return _boolean_marginal(lab[order], cnt[order], pol, int(labels.len()), sup, rl)
    # the label counts as a partition of the stored count of the column's filled rows, against
    # all its rows (ADR-0031); the labels ordered by that partition, descending, then by the
    # label, ``__other__`` last (a partition does not depend on the order of its input; ties
    # go by position, and ``pool_categories`` passes labels of one count in label order)
    rows = stored_count(int(cnt.sum()), int(labels.len()), pol)
    if sup is not None:
        rows = support.stored_count(present.to_numpy(), int(labels.len()))  # type: ignore[union-attr]
        kept, counts, n_pooled = sup.pool_categories(lab, cnt, row_labels=rl)
    else:
        kept, counts, n_pooled = pool_categories(lab, cnt, pol)
    stored = stored_partition(counts, rows, pol)
    n_named = int(kept.size) - int(kept.size > 0 and kept[-1] == OTHER)
    by_count = sorted(range(n_named), key=lambda i: (-stored[i], kept[i]))
    by_count += list(range(n_named, int(kept.size)))
    model = CategoricalMarginal.from_counts(kept[by_count], stored[by_count], pol)
    model.n_pooled = int(n_pooled)
    return model


def _boolean_marginal(labels: np.ndarray, counts: np.ndarray,
                      pol: DisclosurePolicySpec, rows: int | None = None,
                      support: Support | None = None,
                      row_labels: np.ndarray | None = None) -> CategoricalMarginal:
    """Boolean levels are never pooled (they are the type's domain). Their counts are stored as
    a partition of the column's rows (ADR-0031): a level seen fewer times than the policy's
    count minimum is stored as none (it is not generated), so neither its count nor its
    presence is stored. ``n_pooled`` counts the levels withheld so. Where neither level holds
    the minimum, nothing is decided by the rows (R1 with its support side): equal shares,
    whatever the split, and no level withheld. With a ``support`` (aligned with
    ``row_labels``) a level fewer than the minimum of privacy units hold counts as none too
    (ADR-0029)."""
    c = np.asarray(counts, dtype=np.int64)
    if support is not None and row_labels is not None:
        held = support.per_label(row_labels, labels) >= support.count_minimum
        support.tally("categories", int(((c > 0) & ~held).sum()))
        if not held.any():
            model = CategoricalMarginal.from_counts(labels, np.ones(c.size), pol)
            model.n_pooled = 0
            return model
        if not held.all():
            # the held level is stored as the column's filled rows, the other as none
            model = CategoricalMarginal.from_counts(labels, np.where(held, 1.0, 0.0), pol)
            model.n_pooled = int(((c > 0) & ~held).sum())
            return model
    if count_minimum(pol) > 1 and c.size and few(int(c.max()), pol):
        model = CategoricalMarginal.from_counts(labels, np.ones(c.size), pol)
        model.n_pooled = 0
        return model
    total = stored_count(int(c.sum()), max(int(rows or 0), int(c.sum())), pol)
    stored = stored_partition(c, total if total > 0 else int(c.sum()), pol)
    if stored.sum() <= 0:                  # fewer rows than the minimum: as they are
        stored = c.astype(np.float64)
    model = CategoricalMarginal.from_counts(labels, stored, pol)
    model.n_pooled = int(((c > 0) & (stored == 0)).sum())
    return model
