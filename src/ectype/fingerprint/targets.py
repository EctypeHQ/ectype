"""Target construction, sealing partition and evaluation (M8).

``build_targets`` measures a broad set of properties of the source (one ``Target`` per metric x
column group), attaches a tolerance and a bootstrap CI, and partitions them into calibration and
sealed sets.

Pair selection
    Bivariate targets are built for at most ``max_pairs`` column pairs: half the budget goes to
    the strongest associations found by ``profiling.bivariate.association_matrix``; the rest is a
    deterministic random sample (``rng.stream(seed, "pairs")``) of the other pairs so that
    independence is verified too. ``missingness.co_missing`` targets are built for pairs of
    columns that both contain nulls (same cap).

Partition (deterministic from ``seed``)
    * Family-level seal: every target of ``SEALED_FAMILIES`` (kendall, mutual_info, contingency,
      co_missing, univariate.tail and univariate.granularity) is sealed.
    * Never sealed: the other univariate families (wasserstein, ks, mean_std, frequencies,
      missing_rate) stay in calibration.
    * The remaining pair-level targets are grouped by column pair, and ``sealed_fraction`` of the
      pairs (chosen with ``rng.stream(seed, "seal")``) are sealed as a whole group.

Tolerances
    ``tolerance = max(metric.default_tolerance, noise_floor)`` where the noise floor is the 95%
    quantile of the distance between the full-data summary and ``n_boot <= 10`` bootstrap
    resamples of size ``m = min(n, 10000)`` drawn from a subsample of at most 20000 rows
    (``max(n_boot, metric.n_boot_min)`` resamples: Pearson asks for ``N_BOOT_HEAVY`` because
    under heavy tails a handful of extreme rows dominate it and 10 resamples miss most of that
    variability; the first ``n_boot`` resamples are shared by all metrics), inflated
    by ``sqrt(1 + m / n)`` to account for the reference's own sampling noise (an independent
    sample of size ``m`` compared to a reference of size ``n``). Scalar targets also get a 95%
    bootstrap CI (rescaled to the full sample size).

Few rows (ADR-0031)
    A pair statistic involving a level held by very few rows could reveal those rows' values
    (with a boolean true for one row out of ``n``, ``pearson(flag, x)`` and ``mean_std(x)``
    give that row's ``x``), and which pair targets exist must not tell that such rows exist.
    So a few rows are none for the pair metrics, and every column with two or more stored
    values takes part in pair selection: a label pool below the minimum has no code and its
    rows are left out of the pair statistics, as of the frequencies
    (``category_codes_from_data``); a boolean level below the minimum makes the column the
    constant it is stored as (``profiling.structural``), which has no targets; the ``m - 1``
    most extreme values of a numeric column, a rare code beyond the others among them, enter
    by rank only (``build_targets(rank_only=m - 1)``, as the profiler calls it). A rare value
    inside a column's range moves a statistic as any row does. Fewer empty cells than the
    minimum are none (``missing_rate`` and ``co_missing`` use stored shares).

The candidate side (ADR-0031)
    A target of the fourth form (``Metric.rank_only``: ``mean_std``, ``wasserstein``,
    ``pearson``, ``correlation_ratio``) stores how its reference was measured: the number of
    values brought in by rank on each side (``params["rank_only"]``) over ``params["n"]``
    rows. A candidate of ``N`` rows is measured the same way, at the reference's level: on
    each side its ``round(rank_only * N / n)`` most extreme values count by rank
    (``measured_as_reference``, the same helper as the reference's,
    ``disclosure.rank_only_frame``). Both numbers are read from the target, never from the
    caller's policy. A target without the parameter (files written before 0.3.2,
    ``research``, targets rebuilt on a generated sample by ``scenarios.retarget``) is
    measured raw, as before.

Data-requiring metrics (``requires_data = True``: multivariate energy, c2st) are never stored.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.disclosure import (
    RANK_ONLY_PARAM,
    coarsen,
    count_minimum,
    rank_only_frame,
    rank_per_side,
    resolve_policy,
)
from ectype.fingerprint.schema import (
    ColumnSchema,
    DisclosurePolicySpec,
    Target,
    TargetSet,
)
from ectype.profiling.bivariate import association_matrix
from ectype.rng import stream
from ectype.types import MODELED_ROLES, Role
from ectype.validation.metrics import (  # noqa: F401  (registration side effects)
    bivariate,
    missingness,
    multivariate,
    univariate,
)
from ectype.validation.metrics.base import METRICS, Metric
from ectype.validation.metrics.missingness import null_mask
from ectype.validation.metrics.univariate import (
    is_category,
    is_numeric_like,
    value_cache,
)

SEALED_FAMILIES: tuple[str, ...] = (
    "bivariate.kendall",
    "bivariate.mutual_info",
    "bivariate.contingency",
    "missingness.co_missing",
    "univariate.tail",
    "univariate.granularity",
)
CALIBRATION_FAMILIES: tuple[str, ...] = (
    "univariate.wasserstein",
    "univariate.ks",
    "univariate.mean_std",
    "univariate.frequencies",
    "univariate.missing_rate",
)

N_BOOT = 10
BOOT_SAMPLE_SIZE = 10_000
BOOT_MAX_ROWS = 20_000


def target_id(metric: str, columns: Sequence[str]) -> str:
    return f"{metric}:{'|'.join(columns)}"


def _requires_data(cls: type[Metric]) -> bool:
    return bool(getattr(cls, "requires_data", False))


def _feature_columns(df: pl.DataFrame, columns: list[ColumnSchema],
                     policy: DisclosurePolicySpec | None = None) -> list[ColumnSchema]:
    m = 1 if policy is None else count_minimum(policy)
    out = []
    for c in columns:
        if c.role not in MODELED_ROLES or c.name not in df.columns:
            continue
        if not (is_numeric_like(c) or is_category(c)):
            continue
        s = df[c.name].drop_nulls()
        if s.n_unique() <= 1:
            continue  # constant
        if m > 1:
            # a column whose other values hold fewer than m rows together is its most
            # frequent value (ADR-0031, third form; place 11): a declared role keeps such a
            # column, and its few rows must not make it a target column
            counts = s.unique_counts().to_numpy()
            if int(counts.sum() - counts.max()) < m:
                continue
        out.append(c)
    return out


def _select_pairs(df: pl.DataFrame, feats: list[ColumnSchema], policy: DisclosurePolicySpec,
                  seed: int, max_pairs: int) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    if len(feats) < 2 or max_pairs <= 0:
        return [], {}
    assoc = association_matrix(df, feats, policy, max_pairs=max_pairs, seed=seed)
    order = {c.name: i for i, c in enumerate(feats)}
    all_pairs = [tuple(p["columns"]) for p in assoc["pairs"]]
    if len(all_pairs) <= max_pairs:
        chosen = set(all_pairs)
    else:
        n_strong = max_pairs // 2
        strong = [tuple(p["columns"]) for p in assoc["candidates"][:n_strong]]
        chosen = set(strong)
        rest = sorted((p for p in all_pairs if p not in chosen),
                      key=lambda p: (order[p[0]], order[p[1]]))
        k = max_pairs - len(chosen)
        rng = stream(seed, "pairs")
        pick = rng.choice(len(rest), size=min(k, len(rest)), replace=False)
        chosen.update(rest[i] for i in pick)
    pairs = sorted(chosen, key=lambda p: (order[p[0]], order[p[1]]))
    return [(a, b) for a, b in pairs], assoc["diagnostics"]


def _is_scalar(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def build_targets(df: pl.DataFrame, columns: list[ColumnSchema],
                  policy: DisclosurePolicySpec | str | None, *, seed: int,
                  sealed_fraction: float = 0.3, max_pairs: int = 200,
                  metrics: list[str] | None = None,
                  sealed_families: Sequence[str] | None = None,
                  n_boot: int = N_BOOT, rank_only: int = 0) -> tuple[TargetSet, TargetSet]:
    """Measure targets on ``df`` and partition them into (calibration, sealed).

    ``rank_only``: the number of the most extreme values on each side of every numeric and
    date-time column brought in by rank before anything is measured (the fit passes
    ``m - 1``, ADR-0031); it is written into every target of the fourth form, so that its
    candidate is measured the same way. 0 (the default): measured on the values as given,
    and no target says otherwise."""
    pol = resolve_policy(policy)
    rank_only = max(int(rank_only), 0)
    df = rank_only_frame(df, columns, rank_only)
    seal_fams = set(SEALED_FAMILIES if sealed_families is None else sealed_families)
    kinds = list(METRICS) if metrics is None else list(metrics)
    classes = {k: METRICS.get(k) for k in kinds}
    classes = {k: c for k, c in classes.items() if not _requires_data(c)}
    inst = {k: c() for k, c in classes.items()}
    uni = [k for k in inst if inst[k].arity == 1]
    bi = [k for k in inst if inst[k].arity == 2]

    feats = _feature_columns(df, columns, pol)
    by_name = {c.name: c for c in feats}
    n = df.height

    # ---- target specs (metric, column names) ----------------------------------------------
    specs: list[tuple[str, tuple[str, ...]]] = []
    for c in feats:
        for k in uni:
            # (a missing rate is a stored share: none for fewer empty cells than the minimum,
            # so the target is built for every column, ADR-0031)
            if inst[k].applies_to((c,)):
                specs.append((k, (c.name,)))
    pairs, _ = _select_pairs(df, feats, pol, seed, max_pairs)
    for a, b in pairs:
        for k in bi:
            if k == "missingness.co_missing":
                continue
            if inst[k].applies_to((by_name[a], by_name[b])):
                specs.append((k, (a, b)))
    if "missingness.co_missing" in inst:
        # fewer empty cells than the minimum are none (ADR-0031)
        with_nulls = [c.name for c in feats
                      if int(null_mask(df[c.name]).sum()) >= count_minimum(pol)]
        for a, b in list(combinations(with_nulls, 2))[:max_pairs]:
            specs.append(("missingness.co_missing", (a, b)))

    # ---- shared bootstrap resamples ----------------------------------------------------------
    names = [c.name for c in feats]
    base = df.select(names)
    if base.height > BOOT_MAX_ROWS:
        idx = np.sort(stream(seed, "targets", "subsample").choice(base.height, BOOT_MAX_ROWS,
                                                                  replace=False))
        base_sub = base[idx]
    else:
        base_sub = base
    m = min(n, BOOT_SAMPLE_SIZE)
    boots: list[pl.DataFrame] = []
    extra_idx: list[np.ndarray] = []    # further resamples for metrics with n_boot_min > n_boot
    n_extra = max([int(getattr(inst[k], "n_boot_min", 0)) for k, _ in specs] + [0]) - n_boot
    if m > 1 and n_boot > 0 and base_sub.height > 1:   # a 0/1-row table has no resamples
        brng = stream(seed, "targets", "bootstrap")
        boots = [base_sub[brng.integers(0, base_sub.height, size=m)] for _ in range(n_boot)]
        extra_idx = [brng.integers(0, base_sub.height, size=m) for _ in range(max(n_extra, 0))]
    inflate = math.sqrt(1.0 + m / n) if n > 0 else 1.0
    ci_scale = math.sqrt(m / n) if n > 0 else 1.0
    # A reference column (ADR-0013) holds the size of its group on every row of the group: its
    # rows are not independent draws, and a bootstrap of rows understates the sampling noise
    # of its statistics by the design effect of the groups. For a value that is constant
    # within a group (intraclass correlation 1) that is the row-weighted mean group size
    # (Kish), which is the mean of the column itself.
    design: dict[str, float] = {}
    for c in feats:
        if c.role == Role.REFERENCE:
            sizes = df[c.name].drop_nulls().cast(pl.Float64)
            mean = float(sizes.mean()) if sizes.len() else 1.0  # type: ignore[arg-type]
            design[c.name] = math.sqrt(max(mean, 1.0))

    # ---- measure ----------------------------------------------------------------------------
    # Each column of a frame is converted once for all the metrics and pairs that read it
    # (``value_cache``), and the further resamples a metric asks for (``n_boot_min``) are cut
    # once each, for every metric that needs it, in the order the resamples are drawn. What is
    # measured, and in which order, is the same as one target at a time.
    refs: list[Any] = []
    dists: list[list[float]] = []
    scalars: list[list[float]] = []
    wants: list[int] = []
    with value_cache():
        for k, cols in specs:
            metric = inst[k]
            schemas = [by_name[c] for c in cols]
            ref = metric.measure(base, schemas, pol)
            ds: list[float] = []
            vals: list[float] = []
            for bdf in boots:
                v = metric.measure(bdf, schemas, pol)
                ds.append(metric.distance(ref, v))
                if _is_scalar(v):
                    vals.append(float(v))
            refs.append(ref)
            dists.append(ds)
            scalars.append(vals)
            wants.append(min(max(int(getattr(metric, "n_boot_min", 0)) - len(boots), 0),
                             len(extra_idx)))
        for i in range(max(wants, default=0)):
            need = [j for j, w in enumerate(wants) if w > i]
            names_i = sorted({c for j in need for c in specs[j][1]}, key=names.index)
            bdf = base_sub.select(names_i)[extra_idx[i]]
            for j in need:
                k, cols = specs[j]
                metric = inst[k]
                v = metric.measure(bdf, [by_name[c] for c in cols], pol)
                dists[j].append(metric.distance(refs[j], v))
                if _is_scalar(v):
                    scalars[j].append(float(v))
    targets: list[Target] = []
    for (k, cols), ref, ds, vals in zip(specs, refs, dists, scalars):
        metric = inst[k]
        grouped = max([design.get(c, 1.0) for c in cols] + [1.0])
        nf = float(np.quantile(ds, 0.95)) * inflate * grouped if ds else 0.0
        tol = max(float(metric.default_tolerance), nf)
        ci = None
        if _is_scalar(ref) and vals:
            dev = np.quantile(np.asarray(vals) - np.mean(vals), [0.025, 0.975]) * ci_scale
            dev = dev * grouped
            ci = (coarsen(float(ref) + float(dev[0]), pol), coarsen(float(ref) + float(dev[1]),
                                                                    pol))
        params: dict[str, Any] = {"n": int(n), "sample_size": int(m), "n_boot": len(boots),
                                  "noise_floor": coarsen(nf, pol), "arity": metric.arity}
        if rank_only > 0 and getattr(metric, "rank_only", False):
            params[RANK_ONLY_PARAM] = rank_only
        targets.append(Target(
            id=target_id(k, cols), metric=k, columns=list(cols), value=ref, ci=ci,
            tolerance=coarsen(tol, pol), family=metric.family, params=params,
        ))

    # ---- partition ----------------------------------------------------------------------------
    pair_groups = sorted({tuple(t.columns) for t in targets
                          if t.family not in seal_fams and t.family not in CALIBRATION_FAMILIES
                          and len(t.columns) == 2})
    n_seal = int(round(sealed_fraction * len(pair_groups)))
    perm = stream(seed, "seal").permutation(len(pair_groups))
    sealed_pairs = {pair_groups[i] for i in perm[:n_seal]}
    calib, sealed = [], []
    for t in targets:
        if t.family in seal_fams:
            sealed.append(t)
        elif t.family in CALIBRATION_FAMILIES or len(t.columns) != 2:
            calib.append(t)
        elif tuple(t.columns) in sealed_pairs:
            sealed.append(t)
        else:
            calib.append(t)
    return TargetSet(kind="calibration", targets=calib), TargetSet(kind="sealed", targets=sealed)


def candidate_rank_only(target: Target, rows: int) -> int:
    """How many of the most extreme of a candidate's ``rows`` values count by rank on each
    side when it is measured against ``target`` (0: measured raw). Read from the target
    alone (its ``rank_only`` and ``n``), never from a policy: a file is validated the same
    way whatever the caller's settings."""
    k = target.params.get(RANK_ONLY_PARAM)
    if not isinstance(k, (int, float)) or isinstance(k, bool) or k <= 0:
        return 0
    n = target.params.get("n")
    if not isinstance(n, (int, float)) or isinstance(n, bool) or n <= 0:
        return 0
    return rank_per_side(int(k), int(n), int(rows))


def measured_as_reference(target: Target, df: pl.DataFrame,
                          columns: dict[str, ColumnSchema]) -> pl.DataFrame:
    """``df`` as ``target``'s reference was measured: its columns brought in by rank at the
    reference's level (``candidate_rank_only``), or as it is for a target measured raw."""
    k = candidate_rank_only(target, df.height)
    if k <= 0:
        return df
    return rank_only_frame(df, [columns[c] for c in target.columns if c in columns], k)


class CandidateFrames:
    """``measured_as_reference`` for many targets of one candidate frame: each level of
    bringing in is applied once, to every numeric column of ``columns``."""

    def __init__(self, df: pl.DataFrame, columns: dict[str, ColumnSchema]) -> None:
        self.df = df
        self.columns = columns
        self._frames: dict[int, pl.DataFrame] = {}

    def per_side(self, target: Target) -> int:
        return candidate_rank_only(target, self.df.height)

    def get(self, target: Target) -> pl.DataFrame:
        k = self.per_side(target)
        if k <= 0:
            return self.df
        if k not in self._frames:
            self._frames[k] = rank_only_frame(self.df, list(self.columns.values()), k)
        return self._frames[k]


def evaluate_target(target: Target, df: pl.DataFrame, columns: dict[str, ColumnSchema],
                    policy: DisclosurePolicySpec | str | None) -> tuple[float, bool]:
    """Measure ``df`` like the target and return ``(distance, passed)``.

    A target column missing from ``df`` yields ``(inf, False)``. A target of the fourth form
    measures ``df`` as its reference was measured (``measured_as_reference``).
    """
    pol = resolve_policy(policy)
    metric = METRICS.get(target.metric)()
    if _requires_data(type(metric)):
        raise ValueError(f"{target.metric} requires row-level data; use compare_samples")
    if any(c not in df.columns or c not in columns for c in target.columns):
        return float("inf"), False
    cand = metric.measure(measured_as_reference(target, df, columns),
                          [columns[c] for c in target.columns], pol)
    d = float(metric.distance(target.value, cand))
    tol = target.tolerance if target.tolerance is not None else metric.default_tolerance
    return d, bool(d <= float(tol) + 1e-12)


def compare_values(target_a: Target, target_b: Target) -> float:
    """Distance between two stored targets of the same metric (a = reference)."""
    if target_a.metric != target_b.metric:
        raise ValueError(f"cannot compare {target_a.metric} with {target_b.metric}")
    metric = METRICS.get(target_a.metric)()
    return float(metric.distance(target_a.value, target_b.value))
