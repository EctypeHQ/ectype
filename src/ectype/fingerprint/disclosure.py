"""Disclosure policies: what a fingerprint is allowed to store.

These primitives are used by every component that stores data-derived values (marginals,
metrics/targets, structural stats). They reduce disclosure risk; they are NOT differential
privacy and nothing in the artifact claims otherwise.
"""

from __future__ import annotations

import math

import numpy as np

from ectype.errors import PolicyError
from ectype.fingerprint.schema import DisclosurePolicySpec

OTHER = "__other__"

POLICIES: dict[str, DisclosurePolicySpec] = {
    "strict": DisclosurePolicySpec(profile="strict", min_category_support=20,
                                   quantile_resolution=50, tail_clip=(0.01, 0.99),
                                   rare_cell_min=20, significant_digits=4),
    "standard": DisclosurePolicySpec(profile="standard", min_category_support=10,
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
                    policy: DisclosurePolicySpec) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep categories with support >= min_category_support; pool the rest into ``__other__``
    (appended last). Returns (labels, counts, n_pooled). Order: by descending count, then label,
    for determinism."""
    labels = np.asarray(labels).astype(str)
    counts = np.asarray(counts, dtype=np.int64)
    # A literal "__other__" label in the source is merged into the pool, never kept twice.
    src_other = int(counts[labels == OTHER].sum())
    labels, counts = labels[labels != OTHER], counts[labels != OTHER]
    order = sorted(range(len(labels)), key=lambda i: (-counts[i], labels[i]))
    labels, counts = labels[order], counts[order]
    keep = counts >= policy.min_category_support
    n_pooled = int((~keep).sum())
    if n_pooled == 0 and src_other == 0:
        return labels, counts, 0
    pooled_mass = int(counts[~keep].sum()) + src_other
    # Never store a below-threshold exact count for the pool (it would reveal a rare
    # category's size when only one is pooled): round it up to the support minimum.
    if 0 < pooled_mass < policy.min_category_support:
        pooled_mass = policy.min_category_support
    kept_l, kept_c = labels[keep], counts[keep]
    return (np.append(kept_l, OTHER).astype(str), np.append(kept_c, pooled_mass), n_pooled)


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
