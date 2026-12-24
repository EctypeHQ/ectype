"""Disclosure policies: what a fingerprint is allowed to store.

These primitives are used by every component that stores data-derived values (marginals,
metrics/targets, structural stats). They reduce disclosure risk; they are NOT differential
privacy and nothing in the artifact claims otherwise.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import polars as pl

from ectype.errors import PolicyError
from ectype.fingerprint.schema import ENTITY_LEVEL, ColumnSchema, DisclosurePolicySpec

OTHER = "__other__"

POLICIES: dict[str, DisclosurePolicySpec] = {
    "strict": DisclosurePolicySpec(profile="strict", min_category_support=20,
                                   quantile_resolution=50, tail_clip=(0.01, 0.99),
                                   rare_cell_min=20, significant_digits=4),
    "standard": DisclosurePolicySpec(profile="standard", min_category_support=10,
                                     quantile_resolution=100, tail_clip=(0.005, 0.995),
                                     rare_cell_min=10, significant_digits=6),
    # (ADR-0029) the minima of standard, counted in units where the entity is known
    ENTITY_LEVEL: DisclosurePolicySpec(profile=ENTITY_LEVEL, min_category_support=10,
                                       quantile_resolution=100, tail_clip=(0.005, 0.995),
                                       rare_cell_min=10, significant_digits=6),
    "research": DisclosurePolicySpec(profile="research", min_category_support=1,
                                     quantile_resolution=1000, tail_clip=(0.0, 1.0),
                                     rare_cell_min=1, significant_digits=10, sensitive=True),
}


def resolve_policy(policy: str | DisclosurePolicySpec | dict | None) -> DisclosurePolicySpec:
    if policy is None:
        return POLICIES["standard"].model_copy()
    if isinstance(policy, DisclosurePolicySpec):
        return policy.model_copy()
    if isinstance(policy, dict):
        base = POLICIES.get(str(policy.get("profile", "standard")), POLICIES["standard"])
        merged = {**base.model_dump(), **policy}
        if merged.get("profile") not in POLICIES:
            merged["profile"] = "custom"
        try:
            return DisclosurePolicySpec.model_validate(merged)
        except Exception as e:  # pydantic ValidationError
            raise PolicyError(f"invalid disclosure policy: {e}") from None
    if not isinstance(policy, str):
        raise PolicyError(f"unknown disclosure policy {policy!r}: must be a name, dict or "
                          f"DisclosurePolicySpec, not {type(policy).__name__}")
    try:
        return POLICIES[policy].model_copy()
    except KeyError:
        raise PolicyError(f"unknown disclosure policy {policy!r}; "
                          f"choose from {sorted(POLICIES)} or pass a DisclosurePolicySpec") from None


def quantile_levels(n_rows: int, policy: DisclosurePolicySpec) -> np.ndarray:
    """Probability levels at which a marginal may store quantiles.

    The count is capped by the policy resolution and by ``n_rows / min_category_support`` so each
    stored quantile summarises at least ``min_category_support`` rows. Levels span the policy
    tail-clip interval; tails beyond it must be modeled parametrically.
    """
    lo, hi = support_clip_levels(n_rows, policy)
    by_support = n_rows // max(1, policy.min_category_support)
    k = int(max(1, min(policy.quantile_resolution, by_support)))   # k intervals, k+1 levels
    return np.linspace(lo, hi, k + 1)


#: smallest gap between the lower and upper clip levels on tiny tables
_MIN_LEVEL_GAP = 1e-6


def support_clip_levels(n_rows: int, policy: DisclosurePolicySpec) -> tuple[float, float]:
    """Tail-clip levels widened on small tables so that at least ``min_category_support`` rows lie
    beyond each clipped end: ``max(tail_clip[0], m / n)`` and ``min(tail_clip[1], 1 - m / n)``.

    On large tables (``n * tail_clip[0] >= m``) these are exactly the policy tail-clip levels. A
    side the policy does not clip (level 0 or 1, the research profile) is left unclipped. When
    the widened levels would cross (fewer than ``2 m`` rows) both collapse towards the median.

    Such a collapsed (or nearly collapsed) grid carries no usable spread, so marginal fitters do
    not store one: when ``needs_coarse_summary`` is true they store a coarse location/scale
    summary instead (``models.marginals.SummaryMarginal``).
    """
    lo, hi = policy.tail_clip
    n = max(int(n_rows), 1)
    frac = max(1, policy.min_category_support) / n
    if lo > 0.0:
        lo = max(lo, frac)
    if hi < 1.0:
        hi = min(hi, 1.0 - frac)
    if lo >= hi:
        lo, hi = min(lo, 0.5 - _MIN_LEVEL_GAP), max(hi, 0.5 + _MIN_LEVEL_GAP)
    return float(lo), float(hi)


#: a quantile grid is replaced by a coarse location/scale summary when its support-widened clip
#: level would exceed this tail probability (``n < m / SUMMARY_CLIP_LEVEL`` rows): the grid then
#: has at most ``1 / SUMMARY_CLIP_LEVEL`` intervals inside a clip interval so narrow that its
#: extrapolated exponential tails overstate (or, below ``2 m`` rows, erase) the spread
SUMMARY_CLIP_LEVEL = 0.1


def needs_coarse_summary(n_rows: int, policy: DisclosurePolicySpec) -> bool:
    """Whether a column with ``n_rows`` values has too few rows to store a quantile grid safely:
    every stored quantile must have ``min_category_support`` rows beyond it, which on small
    tables pushes the clip levels deep into the body (see ``support_clip_levels``). A policy
    that does not clip its tails (research) never needs the summary."""
    lo, hi = policy.tail_clip
    if lo <= 0.0 and hi >= 1.0:
        return False
    frac = max(1, policy.min_category_support) / max(int(n_rows), 1)
    return frac > SUMMARY_CLIP_LEVEL


def coarse_summary(values: np.ndarray, policy: DisclosurePolicySpec, *,
                   log_scale: bool = False) -> tuple[float, float]:
    """Location and scale (mean and standard deviation, of ``log(values)`` when ``log_scale``)
    stored for a marginal with too few rows for a quantile grid. Both are aggregates over every
    row and are rounded to at most 3 significant digits (fewer if the policy says so), with the
    location rounded no finer than a hundredth of the scale; no order statistic is stored."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if log_scale:
        v = np.log(v)
    if v.size == 0:
        return float("nan"), float("nan")
    loc = float(v.mean())
    scale = float(v.std(ddof=1)) if v.size > 1 else 0.0
    pol = policy.model_copy(update={"significant_digits": min(policy.significant_digits, 3)})
    scale = coarsen(scale, pol)
    if scale > 0:
        step = 10.0 ** (math.floor(math.log10(scale)) - 2)
        loc = float(round(loc / step) * step)
    return coarsen(loc, policy), scale


def pool_categories(labels: np.ndarray, counts: np.ndarray,
                    policy: DisclosurePolicySpec, *, total: float | None = None
                    ) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep categories with support >= min_category_support; pool the rest into ``__other__``
    (appended last) when the pool holds at least the policy's count minimum of rows. A smaller
    pool is a count below the minimum and is stored as none (ADR-0031): there is no
    ``__other__``, and the pooled rows are left to the caller (they are counted in the kept
    labels when the counts are stored as a partition of the column's rows). Returns (labels,
    counts, n_pooled); the counts are the exact ones.

    Order (ADR-0031): the kept labels by their stored count, descending, then by the label, so
    that the order is a function of the stored counts and nothing else. The stored counts are
    those :func:`stored_partition` gives the kept labels (and ``__other__``, when it is stored)
    as a partition of ``total`` rows (the stored count of the column's filled rows; by default
    the rows of all ``counts``), computed on the labels in label order. A caller that stores
    the partition passes the same ``total`` and then stores, label by label, the counts this
    order was taken from, provided the partition of a label does not depend on the order of
    its input (ties by label). Under ``research`` (``m = 1``) the stored count is the count
    itself: by count, then label, the order as it was."""
    return pool_categories_where(labels, counts, policy, None, total=total)


def pool_categories_where(labels: np.ndarray, counts: np.ndarray, policy: DisclosurePolicySpec,
                          eligible: np.ndarray | None, *, total: float | None = None,
                          pool_eligible: bool = True) -> tuple[np.ndarray, np.ndarray, int]:
    """``pool_categories`` where a label is kept only when it has the row support and
    ``eligible`` (aligned with ``labels``; ``None``: every label) is true, and a pool is stored
    only when it has the row support and ``pool_eligible`` is true. The support layer
    (``fingerprint.support``, ADR-0029) passes what the minimum of distinct units hold."""
    labels = np.asarray(labels).astype(str)
    counts = np.asarray(counts, dtype=np.int64)
    ok = (np.ones(labels.size, dtype=bool) if eligible is None
          else np.asarray(eligible, dtype=bool))
    # A literal "__other__" label in the source is merged into the pool, never kept twice.
    src_other = int(counts[labels == OTHER].sum())
    labels, counts, ok = labels[labels != OTHER], counts[labels != OTHER], ok[labels != OTHER]
    canon = np.argsort(labels, kind="stable")          # label order, independent of the counts
    labels, counts, ok = labels[canon], counts[canon], ok[canon]
    keep = (counts >= policy.min_category_support) & ok
    n_pooled = int((~keep).sum())
    pooled_mass = int(counts[~keep].sum()) + src_other
    kept_l, kept_c = labels[keep], counts[keep]
    # a pool below the minimum is not stored, not even rounded up: its presence alone would
    # say that a label outside the kept ones is held by someone
    with_other = (n_pooled > 0 or src_other > 0) and not (
        (pooled_mass < count_minimum(policy) or not pool_eligible) and kept_l.size)
    parts = np.append(kept_c, pooled_mass) if with_other else kept_c
    rows = int(counts.sum()) + src_other if total is None else total
    stored = stored_partition(parts, rows, policy)
    order = sorted(range(kept_l.size), key=lambda i: (-stored[i], kept_l[i]))
    kept_l, kept_c = kept_l[order].astype(str), kept_c[order]
    if not with_other:
        return kept_l, kept_c, n_pooled
    return (np.append(kept_l, OTHER).astype(str), np.append(kept_c, pooled_mass), n_pooled)


def count_minimum(policy: DisclosurePolicySpec) -> int:
    """The fewest rows (cells, units) a stored count may describe: the larger of the policy's
    two minimums (10 under ``standard``, 20 under ``strict``, 1 under ``research``)."""
    return max(1, int(policy.min_category_support), int(policy.rare_cell_min))


def stored_count(count: float, total: float, policy: DisclosurePolicySpec) -> int:
    """The number a fingerprint stores for ``count`` rows out of ``total`` (ADR-0031).

    With ``m = count_minimum(policy)``:

    1. a count below ``m`` is stored as none (0);
    2. a count whose complement in ``total`` is below ``m`` is stored as ``total``;
    3. any other count is stored as a multiple of ``m`` (the nearest, halves up), kept between
       ``m`` and the largest multiple of ``m`` that leaves at least ``m`` to the total.

    So every stored count is 0, the total, or a multiple of ``m`` at least ``m`` away from both:
    two such counts differ by, add up to, and fall short of the total by either 0 or at least
    ``m`` (apart from the total's own remainder modulo ``m``), and a share formed from them and
    the total gives back the rounded count only. ``total`` is a number the fingerprint stores as
    it is (the table's row count, which is treated as known) or a count already passed through
    this function. Under ``research`` (``m = 1``) the count is returned as it is.
    """
    m = count_minimum(policy)
    c, t = int(round(float(count))), int(round(float(total)))
    if m <= 1:
        return c
    if c < m:
        return 0
    if t - c < m:
        return t
    q = m * int(math.floor(c / m + 0.5))
    return int(min(max(q, m), m * ((t - m) // m)))


def stored_partition(counts: np.ndarray, total: float,
                     policy: DisclosurePolicySpec) -> np.ndarray:
    """The counts a fingerprint stores for a partition of ``total`` (the labels of a column, the
    cells of a table), rounded as a whole so that they add up to ``total`` (ADR-0031).

    A part below the minimum is stored as none, and a part whose complement is below it as the
    total (rules 1 and 2 of :func:`stored_count`). The kept parts share ``total`` in proportion
    to their counts, so the withheld rows are counted in them and nothing tells how many there
    were; each share is then a multiple of the minimum by the largest-remainder rule, at least
    the minimum, and the total's remainder modulo the minimum goes to the largest part. Returns
    float counts; all zero when every part is withheld.

    The rows the kept parts do not hold (withheld parts, and the rounding of ``total``) are
    given to kept parts one by one by a seeded draw in proportion to their counts
    (``spread_rows``), and the kept counts are not scaled: the partition of a table with a few
    rows of a withheld part is then that of a table whose rows hold kept parts, as a control's
    are, and no part is moved across a multiple of the minimum by a scaling of all of them.

    The count a part gets does not depend on the order of the input (ADR-0031): the partition
    is computed on the parts by count, descending, and the parts of one count by their
    position, which a caller makes the label (it passes the parts in label order): every tie
    (the remainders, the largest part, the draw) goes by that order. The remainders are
    compared as whole numbers of rows."""
    c = np.asarray(counts, dtype=np.float64).ravel()
    t = int(round(float(total)))
    m = count_minimum(policy)
    if m <= 1 or c.size == 0:
        return c.copy()
    canon = _by_count(c)
    out = np.zeros(c.size)
    out[canon] = _partition_in_order(c[canon], t, m)
    return out


def _by_count(c: np.ndarray) -> np.ndarray:
    """The positions of ``c`` by value, descending, and by position where values are equal."""
    return np.lexsort((np.arange(c.size), -np.asarray(c, dtype=np.float64)))


def _partition_in_order(c: np.ndarray, t: int, m: int) -> np.ndarray:
    """``stored_partition`` of the counts ``c`` (by count, descending; ties by position)."""
    out = np.zeros(c.size)
    whole = np.flatnonzero(t - c < m)
    if whole.size:                                   # one part holds all but a few rows
        out[int(whole[np.argmax(c[whole])])] = float(t)
        return out
    kept = np.flatnonzero(c >= m)
    if kept.size == 0 or t < m:
        return out
    x = np.rint(spread_rows(c[kept], t)).astype(np.int64)
    base = x // m
    extra = int(t // m) - int(base.sum())
    if extra > 0:
        rem = x % m                                  # whole rows: a tie is a tie
        order = sorted(range(kept.size), key=lambda i: (-int(rem[i]), i))
        base[order[:extra]] += 1
    out[kept] = m * base.astype(np.float64)
    out[kept[int(np.argmax(c[kept]))]] += t % m
    return out


def spread_rows(counts: np.ndarray, total: float) -> np.ndarray:
    """``counts`` brought to sum ``total``: the rows they lack are given to them one by one by
    a draw in proportion to the counts (rows beyond ``total`` are taken away in the same way),
    seeded by ``total`` and the counts, so the result is the same on every run (ADR-0031). The
    counts of a table whose few rows of a withheld part are given to kept parts.

    Independent of the order of the input: the seed is ``total`` and the counts sorted, the
    draw is made on the counts by count, descending, and among counts that are equal the
    earlier position gets the larger result (a caller passes its parts in label order)."""
    c = np.rint(np.asarray(counts, dtype=np.float64)).astype(np.int64)
    t = int(round(float(total)))
    diff = t - int(c.sum())
    if diff == 0 or c.size == 0 or int(c.sum()) <= 0:
        return c.astype(np.float64)
    canon = _by_count(c)
    cs = c[canon]
    rng = np.random.default_rng([abs(t), *(int(v) for v in cs)])
    if diff > 0:
        res = cs + rng.multinomial(diff, cs / cs.sum())
    else:
        res = cs - rng.multivariate_hypergeometric(cs, min(-diff, int(cs.sum())))
    res = res[np.lexsort((-res, -cs))]               # equal counts: the earlier, the larger
    out = np.empty(c.size, dtype=np.float64)
    out[canon] = res
    return out


def stored_share(count: float, total: float, policy: DisclosurePolicySpec) -> float:
    """``stored_count(count, total) / total``, coarsened (0 for an empty total)."""
    t = float(total)
    if t <= 0:
        return 0.0
    return coarsen(stored_count(count, total, policy) / t, policy)


def stored_rate(rate: float, total: int, policy: DisclosurePolicySpec) -> float:
    """A share of ``total`` rows as the share of its stored count (``stored_count`` of
    ``round(rate * total)``): for a share quoted in a note or a record, so that it gives back
    no count below the minimum (ADR-0031)."""
    t = int(total)
    if t <= 0:
        return float(rate)
    return stored_count(int(round(float(rate) * t)), t, policy) / t


def few(count: int, policy: DisclosurePolicySpec | None) -> bool:
    """Whether ``count`` rows are fewer than the policy's count minimum (ADR-0031, third form of
    the rule): a property that only so few rows break is treated as holding, and those rows
    decide nothing. Without a policy, and under a minimum of 1 (``research``), only 0 is few,
    which is the test as it was before."""
    m = 1 if policy is None else count_minimum(policy)
    return int(count) < max(m, 1)


def holds_on_all_but_few(broken: np.ndarray, policy: DisclosurePolicySpec | None) -> bool:
    """``few`` of the rows where the boolean array ``broken`` is true."""
    return few(int(np.count_nonzero(broken)), policy)


def allowed_strays(n: int, share: float, policy: DisclosurePolicySpec | None) -> int:
    """How many of ``n`` rows may break a test that allows a stray ``share`` of them (ADR-0031,
    reading R1): the larger of ``floor(share * n)`` and ``m - 1``. Under a minimum of 1
    (``research``) and without a policy, ``floor(share * n)``, which is the allowance as it was.
    A caller whose allowance was rounded otherwise keeps its rounding and takes the larger of
    its own number and ``allowed_strays(0, 0.0, policy)``."""
    m = 1 if policy is None else count_minimum(policy)
    return max(int(math.floor(float(share) * int(n))), max(m, 1) - 1)


def count_without(count: int, policy: DisclosurePolicySpec | None) -> int:
    """``count`` rows with ``m - 1`` of them taken away, not below 0 (ADR-0031, reading R3): a
    threshold "at least T rows" holds when ``count_without(count) >= T``. Under a minimum of 1
    and without a policy, ``count`` itself."""
    m = 1 if policy is None else count_minimum(policy)
    return max(int(count) - (max(m, 1) - 1), 0)


def distinct_without(group_sizes: np.ndarray, policy: DisclosurePolicySpec | None) -> int:
    """The fewest distinct things left when ``m - 1`` rows are taken away, the smallest groups
    first (ADR-0031, readings R3 and R4). ``group_sizes`` holds the number of rows of each
    thing (a level, a label, a week, a key); groups of 0 rows are not counted. A thing of one
    row costs one removal, a thing of three rows three. "At least T distinct" holds when the
    result is at least T; "at most L distinct" fails when the result is still above L. Under a
    minimum of 1 and without a policy, the plain number of non-empty groups."""
    m = 1 if policy is None else count_minimum(policy)
    sizes = np.sort(np.asarray(group_sizes, dtype=np.int64).ravel())
    sizes = sizes[sizes > 0]
    budget = max(m, 1) - 1
    if budget <= 0 or sizes.size == 0:
        return int(sizes.size)
    removed = int(np.searchsorted(np.cumsum(sizes), budget, side="right"))
    return int(sizes.size - removed)


def distinct_kept(group_sizes: np.ndarray, policy: DisclosurePolicySpec | None) -> int:
    """``distinct_without`` with the support side of R1 (ADR-0031): the reduced count when the
    things left hold at least ``m`` rows, the plain number of non-empty groups otherwise
    (where the things left are held by fewer than ``m`` rows, nothing is decided by taking
    rows away, and the count is as it was). Under a minimum of 1, the plain count."""
    sizes = np.sort(np.asarray(group_sizes, dtype=np.int64).ravel())
    sizes = sizes[sizes > 0]
    kept = distinct_without(sizes, policy)
    if few(int(sizes[sizes.size - kept:].sum()) if kept else 0, policy):
        return int(sizes.size)
    return kept


def rank_only(a: np.ndarray, policy: DisclosurePolicySpec) -> np.ndarray:
    """``a`` with its ``m - 1`` lowest values brought up to the ``m``-th lowest and its ``m - 1``
    highest brought down to the ``m``-th highest (``m`` the policy's count minimum; ADR-0031,
    fourth form): what a statistic of magnitudes (a moment, a likelihood, a fitted family)
    computed on it depends on the most extreme values only through their rank, never through
    how far out they are. Fewer than ``2 m - 1`` values are all brought to the middle value.
    Under a minimum of 1 the values are returned as they are."""
    m = count_minimum(policy)
    v = np.asarray(a, dtype=np.float64)
    if m <= 1 or v.size == 0:
        return v
    s = np.sort(v)
    if v.size < 2 * m - 1:
        return np.full(v.size, s[(v.size - 1) // 2])
    return np.clip(v, s[m - 1], s[v.size - m])


#: the target parameter that says how a reference was measured (ADR-0031): the number of the
#: most extreme values on each side of a column that entered it by rank only, over the
#: ``params["n"]`` rows it was measured on. A target without it was measured on raw values.
RANK_ONLY_PARAM = "rank_only"


def rank_per_side(per_side: int, reference_rows: int, rows: int) -> int:
    """How many of the most extreme of ``rows`` values on each side count by rank when a
    reference brought ``per_side`` of its ``reference_rows`` in: ``round(per_side * rows /
    reference_rows)`` (``per_side`` itself when ``rows == reference_rows``)."""
    if per_side <= 0 or reference_rows <= 0 or rows <= 0:
        return 0
    if rows == reference_rows:
        return int(per_side)
    return int(round(per_side * rows / reference_rows))


def rank_only_frame(df: pl.DataFrame, columns: Iterable[ColumnSchema], per_side: int
                    ) -> pl.DataFrame:
    """``df`` with the ``per_side`` lowest values of every numeric and date-time column of
    ``columns`` brought up to the next one and the ``per_side`` highest brought down to the
    next one (fewer than ``2 per_side + 1`` values: all to the middle one), so that what is
    computed from it depends on the most extreme values only through their rank (ADR-0031,
    fourth form). The one helper for both sides of a target: the fit measures its references
    on it with ``per_side = m - 1`` (``rank_only`` of every column), and validation and
    calibration measure a candidate of ``N`` rows on it at the reference's level,
    ``rank_per_side(m - 1, n, N)``. ``per_side = 0`` returns ``df`` as it is."""
    from ectype.types import LogicalType

    k = int(per_side)
    if k <= 0:
        return df
    out = []
    for c in columns:
        if c.name not in df.columns or c.logical_type not in (
                LogicalType.CONTINUOUS, LogicalType.DISCRETE, LogicalType.DATETIME):
            continue
        s = df.get_column(c.name)
        if s.dtype == pl.Boolean or not (s.dtype.is_numeric() or s.dtype.is_temporal()):
            continue
        v = s.drop_nulls()
        if s.dtype.is_float():
            v = v.drop_nans()
        n = v.len()
        if n == 0:
            continue
        v = v.sort()
        lo, hi = (v[(n - 1) // 2], v[(n - 1) // 2]) if n < 2 * k + 1 else (v[k], v[n - 1 - k])
        out.append(s.clip(lo, hi))
    return df.with_columns(out) if out else df


def extreme_level(level: float, n: int, policy: DisclosurePolicySpec) -> float:
    """``level`` moved inwards so that at least the policy's count minimum of ``n`` rows lie at
    or beyond the quantile at that level (ADR-0031): ``max(level, m / n)`` for a low level,
    ``min(level, 1 - m / n)`` for a high one, and 0.5 when the two cross. Under a minimum of 1
    the level is returned as it is."""
    m = count_minimum(policy)
    if m <= 1 or n <= 0:
        return float(level)
    frac = m / n
    if frac >= 0.5:
        return 0.5
    return float(max(level, frac) if level < 0.5 else min(level, 1.0 - frac))


def coarsen(x: float, policy: DisclosurePolicySpec) -> float:
    """Round to the policy's significant digits."""
    if x is None or not math.isfinite(x) or x == 0:
        return float(x) if x is not None else x
    digits = policy.significant_digits - int(math.floor(math.log10(abs(x)))) - 1
    return float(round(x, digits))


def coarsen_array(a: np.ndarray, policy: DisclosurePolicySpec) -> np.ndarray:
    return np.array([coarsen(float(v), policy) for v in np.asarray(a, dtype=float).ravel()]
                    ).reshape(np.shape(a))


def clip_bounds(values: np.ndarray, policy: DisclosurePolicySpec) -> tuple[float, float]:
    """Support bounds that do not reveal exact extremes: the tail-clip quantiles, with at least
    ``min_category_support`` rows beyond each bound (see ``_clip_stat``)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (float("nan"), float("nan"))
    return (coarsen(_clip_stat(v, policy, upper=False), policy),
            coarsen(_clip_stat(v, policy, upper=True), policy))


def _clip_stat(v: np.ndarray, policy: DisclosurePolicySpec, *, upper: bool) -> float:
    """One clip bound. When the policy tail-clip level already leaves ``min_category_support``
    rows beyond it (large tables) this is the interpolated tail-clip quantile, as always. On
    smaller tables it is the non-interpolating order statistic with ``min_category_support`` rows
    beyond it (an interpolated quantile would blend in, and so reveal, the extreme rows)."""
    n = v.size
    m = max(1, policy.min_category_support)
    level = policy.tail_clip[1] if upper else policy.tail_clip[0]
    tail = (1.0 - level) if upper else level
    if tail <= 0.0 or tail * n >= m:
        return float(np.quantile(v, level))
    s = np.sort(v)
    i = min(m, (n - 1) // 2)                 # i rows strictly before s[i] (or after, mirrored)
    return float(s[n - 1 - i] if upper else s[i])


def suppress_counts(counts: np.ndarray, policy: DisclosurePolicySpec) -> np.ndarray:
    """Zero out cells below rare_cell_min (used for contingency tables)."""
    c = np.asarray(counts, dtype=np.int64).copy()
    c[c < policy.rare_cell_min] = 0
    return c
