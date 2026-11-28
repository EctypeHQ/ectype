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

Rare levels (re-identification guard)
    A pair statistic involving a column with a level held by very few rows reveals those rows'
    values: with a boolean true for one row out of ``n``, ``pearson(flag, x)`` together with the
    stored ``mean_std(x)`` gives that row's exact ``x``. Categorical metrics already pool levels
    below ``min_category_support`` into ``"__other__"``, so a categorical column is safe when
    that pool is empty or itself holds at least ``min_category_support`` rows. A boolean column
    (used as 0/1, never pooled), a categorical column whose pool is smaller than that support,
    or a low-cardinality discrete code (at most ``RARE_DISCRETE_MAX_LEVELS`` values, used as
    numbers, never pooled) with a value held by fewer than that support is *rare-level*: no pairwise target (pearson, spearman, kendall, cramers_v,
    correlation_ratio, mutual_info, contingency) is built for any pair containing it, and the
    column is left out of pair selection. Its univariate targets remain (frequencies pool and
    round rare counts up to the support). Likewise ``univariate.missing_rate`` is not stored for
    a column with between 1 and ``min_category_support - 1`` nulls (it would reveal that a
    handful of rows lack the value); ``co_missing`` suppresses rare counts already.

Data-requiring metrics (``requires_data = True``: multivariate energy, c2st) are never stored.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np
import polars as pl

from ectype.fingerprint.disclosure import OTHER, coarsen, resolve_policy
from ectype.fingerprint.schema import (
    ColumnSchema,
    DisclosurePolicySpec,
    Target,
    TargetSet,
)
from ectype.profiling.bivariate import association_matrix
from ectype.rng import stream
from ectype.types import MODELED_ROLES, LogicalType, Role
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
    label_series,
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


def _feature_columns(df: pl.DataFrame, columns: list[ColumnSchema]) -> list[ColumnSchema]:
    out = []
    for c in columns:
        if c.role not in MODELED_ROLES or c.name not in df.columns:
            continue
        if not (is_numeric_like(c) or is_category(c)):
            continue
        if df[c.name].drop_nulls().n_unique() <= 1:
            continue  # constant
        out.append(c)
    return out


#: discrete columns with at most this many distinct values are checked for rare levels
RARE_DISCRETE_MAX_LEVELS = 20


def rare_level_columns(df: pl.DataFrame, columns: list[ColumnSchema],
                       policy: DisclosurePolicySpec) -> set[str]:
    """Names of category and low-cardinality discrete columns whose pairwise statistics could
    single out a few rows.

    A boolean column is rare-level when either value is held by fewer than
    ``min_category_support`` rows (but at least one). A categorical column is rare-level when the
    levels below that support (pooled into ``"__other__"`` by the metrics) together hold between
    1 and ``min_category_support - 1`` rows. A discrete column with at most
    ``RARE_DISCRETE_MAX_LEVELS`` distinct values (a code such as 0/1/2) is rare-level when any
    value is held by fewer than ``min_category_support`` rows: numeric pair metrics use the raw
    values (nothing is pooled), so e.g. a Pearson correlation with one row coded 2 pins down
    that row's other values. See the module docstring.
    """
    m = int(policy.min_category_support)
    out: set[str] = set()
    if m <= 1:
        return out
    for c in columns:
        if c.name not in df.columns:
            continue
        if c.logical_type == LogicalType.DISCRETE:
            counts = df[c.name].drop_nulls().value_counts(name="__n__").to_series(1).to_numpy()
            if 1 < counts.size <= RARE_DISCRETE_MAX_LEVELS and int(counts.min()) < m:
                out.add(c.name)
            continue
        if not is_category(c):
            continue
        vc = label_series(df[c.name]).drop_nulls().value_counts(name="__n__")
        if vc.height == 0:
            continue
        names = vc[vc.columns[0]].to_numpy().astype(str)
        counts = vc[vc.columns[1]].to_numpy().astype(np.int64)
        if c.logical_type == LogicalType.BOOLEAN:
            rare = int(np.min(counts)) < m if counts.size > 1 else False
        else:
            pooled = int(counts[(counts < m) | (names == OTHER)].sum())
            rare = 0 < pooled < m
        if rare:
            out.add(c.name)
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


def _rare_nulls(s: pl.Series, policy: DisclosurePolicySpec) -> bool:
    k = int(null_mask(s).sum())
    return 0 < k < int(policy.min_category_support)


def _is_scalar(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def build_targets(df: pl.DataFrame, columns: list[ColumnSchema],
                  policy: DisclosurePolicySpec | str | None, *, seed: int,
                  sealed_fraction: float = 0.3, max_pairs: int = 200,
                  metrics: list[str] | None = None,
                  sealed_families: Sequence[str] | None = None,
                  n_boot: int = N_BOOT) -> tuple[TargetSet, TargetSet]:
    """Measure targets on ``df`` and partition them into (calibration, sealed)."""
    pol = resolve_policy(policy)
    seal_fams = set(SEALED_FAMILIES if sealed_families is None else sealed_families)
    kinds = list(METRICS) if metrics is None else list(metrics)
    classes = {k: METRICS.get(k) for k in kinds}
    classes = {k: c for k, c in classes.items() if not _requires_data(c)}
    inst = {k: c() for k, c in classes.items()}
    uni = [k for k in inst if inst[k].arity == 1]
    bi = [k for k in inst if inst[k].arity == 2]

    feats = _feature_columns(df, columns)
    by_name = {c.name: c for c in feats}
    n = df.height
    rare_cols = rare_level_columns(df, feats, pol)
    pair_feats = [c for c in feats if c.name not in rare_cols]

    # ---- target specs (metric, column names) ----------------------------------------------
    specs: list[tuple[str, tuple[str, ...]]] = []
    for c in feats:
        for k in uni:
            if k == "univariate.missing_rate" and _rare_nulls(df[c.name], pol):
                continue
            if inst[k].applies_to((c,)):
                specs.append((k, (c.name,)))
    pairs, _ = _select_pairs(df, pair_feats, pol, seed, max_pairs)
    for a, b in pairs:
        for k in bi:
            if k == "missingness.co_missing":
                continue
            if inst[k].applies_to((by_name[a], by_name[b])):
                specs.append((k, (a, b)))
    if "missingness.co_missing" in inst:
        with_nulls = [c.name for c in feats if null_mask(df[c.name]).any()]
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
        targets.append(Target(
            id=target_id(k, cols), metric=k, columns=list(cols), value=ref, ci=ci,
            tolerance=coarsen(tol, pol), family=metric.family,
            params={"n": int(n), "sample_size": int(m), "n_boot": len(boots),
                    "noise_floor": coarsen(nf, pol), "arity": metric.arity},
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


def evaluate_target(target: Target, df: pl.DataFrame, columns: dict[str, ColumnSchema],
                    policy: DisclosurePolicySpec | str | None) -> tuple[float, bool]:
    """Measure ``df`` like the target and return ``(distance, passed)``.

    A target column missing from ``df`` yields ``(inf, False)``.
    """
    pol = resolve_policy(policy)
    metric = METRICS.get(target.metric)()
    if _requires_data(type(metric)):
        raise ValueError(f"{target.metric} requires row-level data; use compare_samples")
    if any(c not in df.columns or c not in columns for c in target.columns):
        return float("inf"), False
    cand = metric.measure(df, [columns[c] for c in target.columns], pol)
    d = float(metric.distance(target.value, cand))
    tol = target.tolerance if target.tolerance is not None else metric.default_tolerance
    return d, bool(d <= float(tol) + 1e-12)


def compare_values(target_a: Target, target_b: Target) -> float:
    """Distance between two stored targets of the same metric (a = reference)."""
    if target_a.metric != target_b.metric:
        raise ValueError(f"cannot compare {target_a.metric} with {target_b.metric}")
    metric = METRICS.get(target_a.metric)()
    return float(metric.distance(target_a.value, target_b.value))
