"""Univariate metrics plus the value helpers shared by every metric module.

Summary formats (all JSON-safe, policy-coarsened):

* ``univariate.wasserstein`` / ``univariate.ks``: ``{"levels": [...], "quantiles": [...],
  "iqr": float, "std": float}`` - quantiles at ``disclosure.quantile_levels`` (each stored
  quantile summarises at least ``min_category_support`` rows, inside the tail clip).
* ``univariate.mean_std``: ``{"mean": float, "std": float}``.
* ``univariate.tail``: ``{"levels": [lo, hi], "q_lo": float, "q_hi": float, "scale": float}``.
* ``univariate.frequencies``: ``{"labels": [...], "probs": [...]}`` keyed on labels; labels
  with support below ``min_category_support`` are pooled into ``"__other__"``.
* ``univariate.missing_rate``: a float (null fraction).
* ``univariate.granularity``: ``{"sizes": [...], "distinct": [...], "atoms": [...],
  "atom_shares": [...], "atom_mass": float, "exponents": [...], "round": [...]}`` - how the
  values repeat (ADR-0007): the expected share of distinct values among ``sizes[i]`` random
  rows; the most frequent values held by at least ``min_category_support`` rows with their
  shares, and the pooled share of all such values; and the share of non-zero values that are
  multiples of ``10^exponents[i]``.

Categorical summaries key on *labels*, never codes, so datasets with different category sets
compare correctly (labels unseen by the reference count as zero reference mass).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, ClassVar, Literal, cast

import numpy as np
import polars as pl
from scipy import special

from ectype.fingerprint.disclosure import (
    OTHER,
    coarsen,
    count_minimum,
    extreme_level,
    pool_categories,
    quantile_levels,
    stored_count,
    stored_partition,
    stored_share,
)
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.fingerprint.support import Support
from ectype.io.values import category_labels, column_to_values
from ectype.types import LogicalType
from ectype.validation.metrics.base import (
    CATEGORY_TYPES,
    METRICS,
    NUMERIC_TYPES,
    Metric,
)

#: types that have a meaningful numeric value (boolean as 0/1)
NUMERIC_LIKE = (*NUMERIC_TYPES, LogicalType.BOOLEAN)

# ---------------------------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------------------------


def is_numeric(col: ColumnSchema) -> bool:
    return col.logical_type in NUMERIC_TYPES


def is_numeric_like(col: ColumnSchema) -> bool:
    return col.logical_type in NUMERIC_LIKE


def is_category(col: ColumnSchema) -> bool:
    return col.logical_type in CATEGORY_TYPES


def label_series(s: pl.Series) -> pl.Series:
    """Canonical string labels (``io.values.category_labels``)."""
    return category_labels(s)


def numeric_values(s: pl.Series, col: ColumnSchema) -> np.ndarray:
    """float64 values (NaN for null) for numeric-like columns."""
    if col.logical_type == LogicalType.BOOLEAN and s.dtype != pl.Boolean:
        lab = label_series(s)
        cats = np.array(sorted(x for x in lab.unique().to_list() if x is not None))
        decided = col.bool_labels if col.bool_labels is not None else ("0", "1")
        if cats.size > 2 and set(decided) <= set(cats):
            # the two decided labels (a 0/1 flag's "0" and "1") are coded; a stray of fewer than
            # the minimum of rows is none (ADR-0031; the release review's decision, 0.3.2)
            cats = np.array(sorted(decided))
        if cats.size == 2 and set(cats.tolist()) <= {"0", "1", "False", "True", "false",
                                                    "true"}:
            cats = np.array(sorted(cats.tolist(), key=lambda v: v.lower() in ("1", "true")))
        mapping = {c: float(i) for i, c in enumerate(cats.tolist())}
        return lab.replace_strict(mapping, default=None, return_dtype=pl.Float64) \
            .fill_null(np.nan).to_numpy().astype(np.float64)
    v = column_to_values(s, col)
    v = np.array(v, dtype=np.float64, copy=True)
    v[~np.isfinite(v)] = np.nan
    return v


def category_codes_from_data(s: pl.Series, policy: DisclosurePolicySpec,
                             support: Support | None = None
                             ) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Derive categories from the data with policy pooling.

    Returns ``(labels, codes, counts)``: labels kept (support >= ``min_category_support``) plus
    ``"__other__"`` last if anything was pooled; codes as float64 (NaN for null); counts per
    label. With a ``support`` aligned with ``s`` that counts privacy units, a label is kept
    only when the minimum of units hold it (ADR-0029).
    """
    lab = label_series(s)
    vc = lab.drop_nulls().value_counts(name="__n__")
    if vc.height == 0:
        return [], np.full(len(s), np.nan), np.zeros(0, dtype=np.int64)
    names = vc[vc.columns[0]].to_numpy().astype(str)
    cnts = vc[vc.columns[1]].to_numpy().astype(np.int64)
    # ordered by the stored partition of the column's stored filled rows, as the marginal's
    # labels are (``profiling.univariate.fit_categorical``; ADR-0031)
    if support is not None and support.counts_units:
        present = lab.is_not_null().to_numpy()
        rows = support.stored_count(present, len(s))
        labels, counts, _ = support.take(present).pool_categories(
            names, cnts, row_labels=lab.drop_nulls().to_numpy().astype(str), total=rows)
    else:
        rows = stored_count(int(cnts.sum()), len(s), policy)
        labels, counts, _ = pool_categories(names, cnts, policy, total=rows)
    labels_l = [str(x) for x in labels.tolist()]
    mapping = {lb: float(i) for i, lb in enumerate(labels_l)}
    # rows of a pool too small to be stored (no "__other__", ADR-0031) get no code
    other = mapping.get(OTHER, float("nan"))
    codes = lab.replace_strict(mapping, default=other, return_dtype=pl.Float64) \
        .fill_null(np.nan).to_numpy().astype(np.float64)
    return labels_l, codes, counts


#: what :func:`value_cache` may hold, in bytes of arrays (least recently used first out)
VALUE_CACHE_BYTES = 256 * 2**20
_VALUE_CACHE: ContextVar[_ValueCache | None] = ContextVar("ectype_value_cache", default=None)


class _ValueCache:
    """Converted columns of the frames a block of measurements reads, keyed by the frame's
    identity and the column. An entry keeps its frame alive, so an identity is never reused
    while it is in the cache."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = int(max_bytes)
        self.bytes = 0
        self.entries: OrderedDict[tuple[Any, ...], tuple[pl.DataFrame, Any, int]] = \
            OrderedDict()

    def get(self, key: tuple[Any, ...], df: pl.DataFrame, compute: Callable[[], Any]) -> Any:
        hit = self.entries.get(key)
        if hit is not None and hit[0] is df:
            self.entries.move_to_end(key)
            return hit[1]
        out = compute()
        size = 0
        for a in (out if isinstance(out, tuple) else (out,)):
            if isinstance(a, np.ndarray):
                a.flags.writeable = False         # shared between metrics: never changed
                size += a.nbytes
        self.entries[key] = (df, out, size)
        self.bytes += size
        while self.bytes > self.max_bytes and len(self.entries) > 1:
            _, (_, _, freed) = self.entries.popitem(last=False)
            self.bytes -= freed
        return out


@contextmanager
def value_cache(max_bytes: int = VALUE_CACHE_BYTES) -> Iterator[None]:
    """Within the block, :func:`frame_numeric` and :func:`frame_categories` convert a column
    of a frame once and hand every later caller the same (read-only) arrays. Measuring the
    targets of a table reads each column of the same frames for many metrics and pairs;
    the result is identical with or without the cache."""
    token = _VALUE_CACHE.set(_ValueCache(max_bytes))
    try:
        yield
    finally:
        _VALUE_CACHE.reset(token)


def frame_numeric(df: pl.DataFrame, col: ColumnSchema) -> np.ndarray:
    """``numeric_values(df[col.name], col)``, converted once per frame inside
    :func:`value_cache`."""
    cache = _VALUE_CACHE.get()
    if cache is None:
        return numeric_values(df[col.name], col)
    return cast(np.ndarray, cache.get(("num", id(df), col.name, col.logical_type), df,
                                      lambda: numeric_values(df[col.name], col)))


def frame_ranks(df: pl.DataFrame, col: ColumnSchema) -> np.ndarray | None:
    """``scipy.stats.rankdata`` of :func:`frame_numeric` when every value is finite (else
    ``None``), ranked once per frame inside :func:`value_cache`."""
    from scipy import stats

    def compute() -> np.ndarray | None:
        x = frame_numeric(df, col)
        return np.asarray(stats.rankdata(x)) if np.isfinite(x).all() else None

    cache = _VALUE_CACHE.get()
    if cache is None:
        return compute()
    return cast("np.ndarray | None",
                cache.get(("rank", id(df), col.name, col.logical_type), df, compute))


def frame_categories(df: pl.DataFrame, col: ColumnSchema, policy: DisclosurePolicySpec
                     ) -> tuple[list[str], np.ndarray, np.ndarray]:
    """``category_codes_from_data(df[col.name], policy)``, converted once per frame inside
    :func:`value_cache`; with the frame's privacy units when :func:`measured_with` names
    them."""
    sup = frame_support(df)
    cache = _VALUE_CACHE.get()
    if cache is None:
        return category_codes_from_data(df[col.name], policy, sup)
    key = ("cat", id(df), col.name, policy.model_dump_json(), sup is not None)
    return cast(tuple[list[str], np.ndarray, np.ndarray],
                cache.get(key, df, lambda: category_codes_from_data(df[col.name], policy,
                                                                     sup)))


#: the privacy units of the frames a target is measured on (``fingerprint.targets``), by the
#: frame's identity; empty outside :func:`measured_with`, so validation of generated rows
#: counts rows as before
_SUPPORTS: ContextVar[dict[int, Any] | None] = ContextVar("ectype_target_supports",
                                                          default=None)


#: the values of a column that the minimum of rows (of privacy units) hold in the table as it
#: was given, before its extreme values were brought in by rank; no entry: not known
_HELD: ContextVar[dict[str, np.ndarray] | None] = ContextVar("ectype_target_held", default=None)


@contextmanager
def measured_with(supports: dict[int, Any], held: dict[str, np.ndarray] | None = None
                  ) -> Iterator[None]:
    """Inside the block, a metric measured on a frame whose ``id`` is a key of ``supports``
    counts that frame's privacy units (ADR-0029): stored labels, quantile grids, point
    masses, tail quantiles and cells need the minimum of units. ``held``: per column, the
    only values that may be stored as point masses. Bringing in the ``m - 1`` most extreme
    values by rank piles them on the ``m``-th, which one row alone may hold (ADR-0031)."""
    token = _SUPPORTS.set(supports)       # (the caller may add frames inside the block)
    token_held = _HELD.set(held)
    try:
        yield
    finally:
        _HELD.reset(token_held)
        _SUPPORTS.reset(token)


def frame_support(df: pl.DataFrame) -> Support | None:
    """The privacy units of ``df`` (aligned with its rows) when units count, else ``None``."""
    d = _SUPPORTS.get()
    if not d:
        return None
    sup = d.get(id(df))
    return sup if sup is not None and sup.counts_units else None


def safe_float(x: float, policy: DisclosurePolicySpec) -> float:
    x = float(x)
    if not np.isfinite(x):
        return 0.0
    return coarsen(x, policy)


def coarsen_list(a: np.ndarray, policy: DisclosurePolicySpec) -> list[float]:
    return [safe_float(v, policy) for v in np.asarray(a, dtype=float).ravel()]


def aligned_tvd(ref: dict[str, float], cand: dict[str, float], residual: str | None) -> float:
    """Total variation distance between label->prob maps.

    Candidate keys unknown to the reference are moved into the reference's ``residual`` bucket
    (e.g. ``"__other__"``) when the reference has one; otherwise they are compared to zero mass.
    """
    c2: dict[str, float] = {}
    for k, v in cand.items():
        key = k if k in ref else (residual if residual is not None and residual in ref else k)
        c2[key] = c2.get(key, 0.0) + float(v)
    keys = set(ref) | set(c2)
    return 0.5 * float(sum(abs(ref.get(k, 0.0) - c2.get(k, 0.0)) for k in keys))


def rank_profiles(a: Any, b: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Label-free forms of two ``univariate.frequencies`` summaries (ADR-0010).

    Used where the labels of the two sides cannot be matched: a pseudonymised column carries
    tokens in synthetic data and in its fingerprint, source labels in real data, and different
    tokens in every fingerprint. Each side's levels are renamed ``#1``, ``#2``, ... by
    descending frequency, up to the number of levels both sides resolve; everything below that
    rank joins the pooled ``__other__`` bucket. ``Frequencies.distance`` of the two results is
    the total variation distance between the sorted level-frequency profiles: it sees how
    concentrated the column is and how much of it is pooled, but not which level is which.
    """
    def split(v: Any) -> tuple[list[float], float]:
        pairs = list(zip(v.get("labels", []), map(float, v.get("probs", []))))
        other = sum(p for lb, p in pairs if lb == OTHER)
        return sorted((p for lb, p in pairs if lb != OTHER), reverse=True), other

    (pa, oa), (pb, ob) = split(a), split(b)
    r = min(len(pa), len(pb))
    labels = [f"#{i + 1}" for i in range(r)] + [OTHER]

    def profile(p: list[float], other: float) -> dict[str, Any]:
        return {"labels": labels, "probs": [*p[:r], other + sum(p[r:])]}

    return profile(pa, oa), profile(pb, ob)


def _finite(v: np.ndarray) -> np.ndarray:
    return v[np.isfinite(v)]


def _quantile_summary(x: np.ndarray, policy: DisclosurePolicySpec,
                      filled: int | None = None, support: Support | None = None
                      ) -> dict[str, Any]:
    """The quantile grid of the values ``x`` of a column whose stored count of filled rows is
    ``filled`` (:func:`_filled_rows`). The grid's levels, and so its length, follow that count
    (ADR-0031: a length derived from a count of rows is derived from the stored count), which
    under a minimum of 1 is ``x.size`` itself; with a ``support`` aligned with ``x`` they are
    thinned to privacy units (ADR-0029)."""
    if x.size == 0:
        return {"levels": [], "quantiles": [], "iqr": 0.0, "std": 0.0}
    filled = int(x.size) if filled is None else int(filled)
    levels = (support.quantile_levels(x, rows=filled) if support is not None
              else quantile_levels(filled, policy))
    if support is not None and levels.size < 2:
        return {"levels": [], "quantiles": [], "iqr": safe_float(
            float(np.subtract(*np.quantile(x, [0.75, 0.25]))), policy),
            "std": safe_float(float(np.std(x)), policy)}
    q = np.quantile(x, levels)
    iqr = float(np.subtract(*np.quantile(x, [0.75, 0.25])))
    return {"levels": [float(round(v, 10)) for v in levels], "quantiles": coarsen_list(q, policy),
            "iqr": safe_float(iqr, policy), "std": safe_float(float(np.std(x)), policy)}


def _filled_rows(df: pl.DataFrame, col: ColumnSchema, policy: DisclosurePolicySpec) -> int:
    """The stored count of the rows of ``df`` that hold a number in ``col``, against its rows
    (ADR-0031), in privacy units when the frame's count (ADR-0029)."""
    ok = np.isfinite(frame_numeric(df, col))
    sup = frame_support(df)
    return (sup.stored_count(ok, df.height) if sup is not None
            else stored_count(int(np.count_nonzero(ok)), df.height, policy))


def _scale(summary: dict[str, Any]) -> float:
    iqr, std = float(summary.get("iqr") or 0.0), float(summary.get("std") or 0.0)
    if iqr > 0:
        return iqr
    if std > 0:
        return std
    return 1.0


class _Univariate(Metric):
    arity: ClassVar[Literal[1, 2, "all"]] = 1

    @staticmethod
    def _numeric(df: pl.DataFrame, columns: list[ColumnSchema]) -> np.ndarray:
        col = columns[0]
        return _finite(frame_numeric(df, col))

    @staticmethod
    def _numeric_units(df: pl.DataFrame, columns: list[ColumnSchema]
                       ) -> tuple[np.ndarray, Support | None]:
        """The finite values and, when the frame's privacy units count, their support."""
        v = frame_numeric(df, columns[0])
        sup = frame_support(df)
        ok = np.isfinite(v)
        return v[ok], (sup.take(ok) if sup is not None else None)


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------


@METRICS.register()
class Wasserstein(_Univariate):
    """W1 between quantile functions, divided by the reference IQR (std fallback)."""

    kind = "univariate.wasserstein"
    family = "univariate.wasserstein"
    default_tolerance = 0.05
    # the outermost stored quantiles lie among the values brought in by rank (ADR-0031)
    rank_only = True

    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        return len(columns) == 1 and is_numeric(columns[0])

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        x, sup = self._numeric_units(df, columns)
        return _quantile_summary(x, policy, _filled_rows(df, columns[0], policy), sup)

    def distance(self, reference: Any, candidate: Any) -> float:
        la, qa = np.asarray(reference["levels"], float), np.asarray(reference["quantiles"], float)
        lb, qb = np.asarray(candidate["levels"], float), np.asarray(candidate["quantiles"], float)
        if la.size == 0 or lb.size == 0:
            return 0.0 if la.size == lb.size else 1.0
        qb_on_a = np.interp(la, lb, qb)
        diff = np.abs(qa - qb_on_a)
        w1 = float(np.trapezoid(diff, la) / (la[-1] - la[0])) if la[-1] > la[0] else float(
            diff.mean())
        return w1 / _scale(reference)


@METRICS.register()
class KS(_Univariate):
    """Kolmogorov-Smirnov statistic between the stored quantile grids."""

    kind = "univariate.ks"
    family = "univariate.ks"
    default_tolerance = 0.05

    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        return len(columns) == 1 and is_numeric(columns[0])

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        x, sup = self._numeric_units(df, columns)
        return _quantile_summary(x, policy, _filled_rows(df, columns[0], policy), sup)

    @staticmethod
    def _cdf(x: np.ndarray, levels: np.ndarray, q: np.ndarray) -> np.ndarray:
        # right-continuous CDF from a (possibly tied) quantile grid
        idx = np.searchsorted(q, x, side="right")
        out = np.where(idx == 0, 0.0, levels[np.clip(idx - 1, 0, len(levels) - 1)])
        inner = (idx > 0) & (idx < len(q))
        if inner.any():
            lo, hi = q[idx[inner] - 1], q[idx[inner]]
            llo, lhi = levels[idx[inner] - 1], levels[idx[inner]]
            w = np.where(hi > lo, (x[inner] - lo) / np.where(hi > lo, hi - lo, 1.0), 1.0)
            out[inner] = llo + w * (lhi - llo)
        out[idx >= len(q)] = 1.0
        return out

    def distance(self, reference: Any, candidate: Any) -> float:
        la, qa = np.asarray(reference["levels"], float), np.asarray(reference["quantiles"], float)
        lb, qb = np.asarray(candidate["levels"], float), np.asarray(candidate["quantiles"], float)
        if la.size == 0 or lb.size == 0:
            return 0.0 if la.size == lb.size else 1.0
        # evaluate both CDFs on the union grid
        grid = np.union1d(qa, qb)
        fa = self._cdf(grid, la, qa)
        fb = self._cdf(grid, lb, qb)
        return float(np.max(np.abs(fa - fb)))


@METRICS.register()
class MeanStd(_Univariate):
    """max(|d mean| / std_ref, |d std| / std_ref)."""

    kind = "univariate.mean_std"
    family = "univariate.mean_std"
    default_tolerance = 0.05
    rank_only = True

    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        return len(columns) == 1 and is_numeric(columns[0])

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        x = self._numeric(df, columns)
        if x.size == 0:
            return {"mean": 0.0, "std": 0.0}
        return {"mean": safe_float(x.mean(), policy), "std": safe_float(x.std(), policy)}

    def distance(self, reference: Any, candidate: Any) -> float:
        s = float(reference["std"]) or 1.0
        return max(abs(float(reference["mean"]) - float(candidate["mean"])) / s,
                   abs(float(reference["std"]) - float(candidate["std"])) / s)


@METRICS.register()
class Tail(_Univariate):
    """q01/q99 error relative to the reference q01..q99 span (levels clipped to the policy)."""

    kind = "univariate.tail"
    family = "univariate.tail"
    default_tolerance = 0.05

    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        return len(columns) == 1 and is_numeric(columns[0])

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        x, sup = self._numeric_units(df, columns)
        lo, hi = max(0.01, policy.tail_clip[0]), min(0.99, policy.tail_clip[1])
        # at least the policy's count minimum of rows at or beyond each stored quantile, over
        # the stored count of the filled rows (ADR-0031)
        rows = _filled_rows(df, columns[0], policy) if x.size else 0
        lo, hi = extreme_level(lo, rows, policy), extreme_level(hi, rows, policy)
        if x.size == 0:
            return {"levels": [lo, hi], "q_lo": 0.0, "q_hi": 0.0, "scale": 0.0}
        qlo, qhi = np.quantile(x, [lo, hi])
        if sup is not None:
            # (ADR-0029) a stored tail quantile has the minimum of units at or beyond it
            ulo, uhi = sup.clip_bounds(x)
            qlo, qhi = min(max(qlo, ulo), uhi), max(min(qhi, uhi), ulo)
        scale = qhi - qlo
        if scale <= 0:
            scale = float(np.std(x))
        return {"levels": [lo, hi], "q_lo": safe_float(qlo, policy),
                "q_hi": safe_float(qhi, policy), "scale": safe_float(scale, policy)}

    def distance(self, reference: Any, candidate: Any) -> float:
        s = float(reference["scale"]) or 1.0
        return max(abs(float(reference["q_lo"]) - float(candidate["q_lo"])),
                   abs(float(reference["q_hi"]) - float(candidate["q_hi"]))) / s


@METRICS.register()
class Frequencies(_Univariate):
    """Total variation distance between label frequencies (rare labels pooled)."""

    kind = "univariate.frequencies"
    family = "univariate.frequencies"
    default_tolerance = 0.05

    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        return len(columns) == 1 and is_category(columns[0])

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        labels, _, counts = frame_categories(df, columns[0], policy)
        # the label counts as a partition of the column's rows (ADR-0031)
        s = df[columns[0].name]
        # over the stored count of the filled rows, against the table's rows (ADR-0031)
        sup = frame_support(df)
        rows = (sup.stored_count(s.is_not_null().to_numpy(), s.len()) if sup is not None
                else stored_count(int(s.len() - s.null_count()), s.len(), policy))
        counts = stored_partition(counts, rows, policy) if counts.size else counts
        total = float(counts.sum())
        probs = counts / total if total > 0 else counts.astype(float)
        return {"labels": labels, "probs": coarsen_list(probs, policy)}

    def distance(self, reference: Any, candidate: Any) -> float:
        ref = dict(zip(reference["labels"], map(float, reference["probs"])))
        cand = dict(zip(candidate["labels"], map(float, candidate["probs"])))
        return aligned_tvd(ref, cand, OTHER)


@METRICS.register()
class MissingRate(_Univariate):
    """Absolute difference in null fraction."""

    kind = "univariate.missing_rate"
    family = "univariate.missing_rate"
    default_tolerance = 0.02

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        s = df[columns[0].name]
        if len(s) == 0:
            return 0.0
        nulls = s.null_count()
        if s.dtype.is_float():
            nulls = int(s.is_null().sum()) + int(s.is_nan().fill_null(False).sum())
        sup = frame_support(df)
        if sup is not None:
            empty = s.is_null()
            if s.dtype.is_float():
                empty = empty | s.is_nan().fill_null(False)
            return sup.stored_share(empty.to_numpy(), len(s))
        return stored_share(nulls, len(s), policy)

    def distance(self, reference: Any, candidate: Any) -> float:
        return abs(float(reference) - float(candidate))


# ---------------------------------------------------------------------------------------------
# Granularity (ADR-0007)
# ---------------------------------------------------------------------------------------------

#: sample sizes at which the share of distinct values is reported ...
GRANULARITY_SIZES = (10, 100, 1_000, 10_000, 100_000, 1_000_000)
#: ... those of at most this share of the rows (a larger subsample of a bootstrap resample is
#: dominated by the ties the resampling itself creates)
GRANULARITY_SIZE_FRACTION = 0.1
#: point masses compared (the most frequent supported values of either side) and stored
GRANULARITY_TOP_ATOMS = 20
GRANULARITY_STORED_ATOMS = 40
#: powers of ten whose multiples are counted
GRANULARITY_EXPONENTS = tuple(range(-6, 13))
#: largest ``|x| / 10^e`` at which "is a multiple" can still be told in float64
_ROUND_MAX_RATIO = 1e11


def rarefied_distinct(counts: np.ndarray, m: int) -> float:
    """Expected number of distinct values among ``m`` rows drawn without replacement from a
    column whose values occur ``counts`` times (the rarefaction formula:
    ``sum_v 1 - C(n - c_v, m) / C(n, m)``)."""
    c, mult = np.unique(np.asarray(counts, dtype=np.float64), return_counts=True)
    n = float(np.sum(c * mult))
    if m >= n:
        return float(mult.sum())
    lg = special.gammaln
    rest = np.maximum(n - c - m, 0.0)
    log_absent = lg(n - c + 1.0) - lg(rest + 1.0) - lg(n + 1.0) + lg(n - m + 1.0)
    absent = np.where(c > n - m, 0.0, np.exp(np.minimum(log_absent, 0.0)))
    return float(np.sum(mult * (1.0 - absent)))


def merge_nearest(x: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """Each of ``x`` replaced by the nearest of the sorted ``kept`` values, ties to the lower
    one (the merge of the discrete model, ``DiscreteEmpiricalMarginal``)."""
    kv = np.asarray(kept, dtype=np.float64)
    v = np.asarray(x, dtype=np.float64)
    j = np.clip(np.searchsorted(kv, v), 0, kv.size - 1)
    jl = np.maximum(j - 1, 0)
    return kv[np.where(np.abs(v - kv[jl]) <= np.abs(kv[j] - v), jl, j)]


def _merge_shares(shares: dict[float, float], kept: np.ndarray) -> dict[float, float]:
    """Point-mass shares merged into the nearest of the sorted ``kept`` values (ties to the
    lower), largest share first."""
    vals = np.asarray(list(shares), dtype=np.float64)
    into = merge_nearest(vals, kept)
    out: dict[float, float] = {}
    for v, s in zip(into.tolist(), shares.values()):
        out[v] = out.get(v, 0.0) + float(s)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def round_shares(values: np.ndarray, counts: np.ndarray, min_support: int,
                 policy: DisclosurePolicySpec | None = None, rows: int | None = None
                 ) -> tuple[list[int], list[float]]:
    """For each power of ten ``10^e`` in ``GRANULARITY_EXPONENTS``: the share of the non-zero
    rows whose value is a multiple of it (0 is a multiple of everything, so it says nothing
    about rounding). A share standing for fewer than ``min_support`` rows is reported as 0, and
    one that leaves out fewer than ``min_support`` rows as 1, so a handful of exceptional rows
    never shows."""
    nz = values != 0
    v, c = np.abs(values[nz]), counts[nz].astype(np.float64)
    total = float(c.sum())
    shares = []
    for e in GRANULARITY_EXPONENTS:
        if total < max(min_support, 1):
            shares.append(0.0)
            continue
        ratio = v / (10.0 ** e)
        nearest = np.rint(ratio)                     # 0 for a value smaller than the step
        whole = (nearest >= 1) & (ratio <= _ROUND_MAX_RATIO) \
            & (np.abs(ratio - nearest) <= 1e-6 + 1e-12 * ratio)
        hit = float(c[whole].sum())
        if policy is not None and min_support > count_minimum(policy):
            # (the bounded minimum of rows of a fit that counts privacy units, ADR-0029)
            hit = 0.0 if hit < min_support else total if total - hit < min_support else hit
        if policy is not None:
            # a stored count over the stored count of non-zero rows (ADR-0031)
            t = stored_count(int(total), int(rows if rows is not None else total), policy)
            h = stored_count(int(hit), int(total), policy)
            shares.append(1.0 if h >= total else (min(h / t, 1.0) if t > 0 else 0.0))
            continue
        if hit < min_support:
            hit = 0.0
        elif total - hit < min_support:
            hit = total
        shares.append(hit / total)
    return list(GRANULARITY_EXPONENTS), shares


@METRICS.register()
class Granularity(_Univariate):
    """How the values of a numeric column repeat: a marginal can match every quantile and
    still be told from the source at a glance when it has too few distinct values, misses a
    spike or ignores that the source is rounded (ADR-0007). The distance is the largest of

    * the difference in the share of distinct values among ``m`` random rows (``m`` the
      largest reported size both summaries have);
    * the total absolute difference in the shares of the ``GRANULARITY_TOP_ATOMS`` most
      frequent supported values of either summary (a value the other summary does not list
      counts as share 0 there);
    * the largest difference, over the powers of ten, in the share of round values.

    Nothing in the summary is a rare value: values below ``min_category_support`` rows only
    enter through the distinct-value share (rounded to three decimals) and the pooled
    ``atom_mass``.
    """

    kind = "univariate.granularity"
    family = "univariate.granularity"
    default_tolerance = 0.05

    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        return len(columns) == 1 and columns[0].logical_type in (LogicalType.CONTINUOUS,
                                                                 LogicalType.DISCRETE)

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        x, units = self._numeric_units(df, columns)
        given = (_HELD.get() or {}).get(columns[0].name)
        if x.size == 0 or units is None:
            return self._summary(x, policy, df.height,
                                 held=None if given is None else np.isin(np.unique(x), given))
        # (ADR-0029) a value held by fewer than the minimum of units is merged into the
        # nearest value that the minimum holds, as the discrete model merges it, when every
        # such value is listed (at most GRANULARITY_STORED_ATOMS): the summary is that of the
        # merged values, and a candidate is merged into the listed values the same way
        # (measure_under). Otherwise such values are only left out of the point masses.
        vals, counts = np.unique(x, return_counts=True)
        k = max(int(policy.min_category_support), 1)
        held = units.eligible_values(x)[1] & (counts >= k)
        if given is not None:
            held &= np.isin(vals, given)
        # (the round-value shares need the bounded minimum of rows)
        k_round = max(int(units.bounded_policy().min_category_support), 1)
        filled = _filled_rows(df, columns[0], policy)
        if held.any() and int(held.sum()) <= GRANULARITY_STORED_ATOMS:
            return {**self._summary(merge_nearest(x, vals[held]), policy, df.height,
                                    k_round=k_round, filled=filled, support=units),
                    "merged": True}
        return self._summary(x, policy, df.height, held=held, k_round=k_round, filled=filled,
                             support=units)

    @staticmethod
    def _summary(x: np.ndarray, policy: DisclosurePolicySpec, rows: int, *,
                 held: np.ndarray | None = None, k_round: int | None = None,
                 filled: int | None = None, support: Support | None = None) -> dict[str, Any]:
        """The summary of the finite values ``x`` of a column of ``rows`` rows; ``held``: which
        distinct values may be a point mass (all), ``k_round``: the rows a round-value share
        needs (the minimum), ``filled``: the stored count of the filled rows, ``support``
        (aligned with ``x``): the privacy units the point masses' shares count."""
        n = int(x.size)
        if n == 0:
            return {"sizes": [], "distinct": [], "atoms": [], "atom_shares": [],
                    "atom_mass": 0.0, "exponents": [], "round": []}
        filled = stored_count(n, rows, policy) if filled is None else int(filled)
        vals, counts = np.unique(x, return_counts=True)
        # the sizes reported follow the stored count of the filled rows (ADR-0031: a size
        # derived from a count of rows is derived from the stored count; ``n`` under research)
        sizes = [m for m in GRANULARITY_SIZES if m <= GRANULARITY_SIZE_FRACTION * filled]
        distinct = [round(rarefied_distinct(counts, m) / m, 3) for m in sizes]
        k = max(int(policy.min_category_support), 1)
        if held is None:
            held = np.ones(vals.size, dtype=bool)
        sup = np.flatnonzero((counts >= k) & held)
        # the most frequent by the count as it is stored (its share below), ties by value: two
        # values of one stored count are never ordered, nor one of them stored and the other
        # not, by fewer rows than the minimum (ADR-0031); under ``research`` the exact count
        kept = np.array([stored_count(int(c), filled, policy) for c in counts[sup]],
                        dtype=np.int64)
        top = sup[np.lexsort((vals[sup], -kept))[:GRANULARITY_STORED_ATOMS]]
        exponents, shares = round_shares(vals, counts, k if k_round is None else k_round,
                                         policy, rows)
        return {
            "sizes": [int(m) for m in sizes],
            "distinct": [float(d) for d in distinct],
            "atoms": [float(v) for v in vals[top]],
            # stored counts over the stored count of filled rows (ADR-0031)
            "atom_shares": ([stored_share(int(c), filled, policy) for c in counts[top]]
                            if support is None else
                            [support.stored_share(x == v, filled) for v in vals[top]]),
            "atom_mass": (stored_share(int(counts[sup].sum()), filled, policy)
                          if support is None else
                          support.stored_share(np.isin(x, vals[sup]), filled)),
            "exponents": exponents,
            "round": coarsen_list(np.asarray(shares), policy),
        }

    def measure_under(self, reference: Any, df: pl.DataFrame, columns: list[ColumnSchema],
                      policy: DisclosurePolicySpec) -> Any:
        """A reference whose values were merged (``"merged"``): the candidate's values are
        merged into the reference's listed values the same way (the nearest, ties to the
        lower), then summarised; otherwise :meth:`under_rule` on the candidate's summary."""
        atoms = np.sort(np.asarray(reference.get("atoms", []), dtype=np.float64))
        if not reference.get("merged") or atoms.size == 0:
            return self.under_rule(reference, self.measure(df, columns, policy))
        x = self._numeric(df, columns)
        return {**self._summary(merge_nearest(x, atoms), policy, df.height), "merged": True}

    def under_rule(self, reference: Any, candidate: Any) -> Any:
        """Point masses the unit rule did not store in the reference (held by fewer units
        than the minimum) are left out of the candidate's atoms: generated rows have no units,
        so a value can be a point mass by rows there and not by units in the source."""
        keep = {float(v) for v in reference.get("atoms", [])}
        pairs = [(a, s) for a, s in zip(candidate.get("atoms", []),
                                        candidate.get("atom_shares", [])) if float(a) in keep]
        return {**candidate, "atoms": [a for a, _ in pairs], "atom_shares": [s for _, s in pairs]}

    @staticmethod
    def _distinct_distance(reference: Any, candidate: Any) -> float:
        ref = dict(zip(reference.get("sizes", []), reference.get("distinct", [])))
        cand = dict(zip(candidate.get("sizes", []), candidate.get("distinct", [])))
        common = sorted(set(ref) & set(cand))
        if not common:
            return 0.0
        return abs(float(ref[common[-1]]) - float(cand[common[-1]]))

    @staticmethod
    def _atom_distance(reference: Any, candidate: Any) -> float:
        ref = dict(zip(map(float, reference.get("atoms", [])),
                       map(float, reference.get("atom_shares", []))))
        cand = dict(zip(map(float, candidate.get("atoms", [])),
                        map(float, candidate.get("atom_shares", []))))
        if reference.get("merged") or candidate.get("merged"):
            # (ADR-0029) a summary of merged values lists every value it kept with its share:
            # the other side's listed values are merged into them, as its rows would have
            # been; two merged summaries are both merged into the values they share, so two
            # samples whose kept values differ at the minimum compare like with like
            if reference.get("merged") and candidate.get("merged"):
                keys = set(ref) & set(cand)
            else:
                keys = set(ref) if reference.get("merged") else set(cand)
            common = np.asarray(sorted(keys), dtype=np.float64)
            if common.size:
                ref, cand = (_merge_shares(x, common) for x in (ref, cand))
        top = set(list(ref)[:GRANULARITY_TOP_ATOMS]) | set(list(cand)[:GRANULARITY_TOP_ATOMS])
        return float(sum(abs(ref.get(v, 0.0) - cand.get(v, 0.0)) for v in top))

    @staticmethod
    def _round_distance(reference: Any, candidate: Any) -> float:
        ref = dict(zip(reference.get("exponents", []), reference.get("round", [])))
        cand = dict(zip(candidate.get("exponents", []), candidate.get("round", [])))
        common = set(ref) & set(cand)
        return max((abs(float(ref[e]) - float(cand[e])) for e in common), default=0.0)

    def distance(self, reference: Any, candidate: Any) -> float:
        return max(self._distinct_distance(reference, candidate),
                   self._atom_distance(reference, candidate),
                   self._round_distance(reference, candidate))
