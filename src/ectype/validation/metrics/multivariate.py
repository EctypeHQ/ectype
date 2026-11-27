"""Multivariate (data-requiring) metrics.

Design choice: ``multivariate.energy`` and ``multivariate.c2st`` are ``requires_data = True``.
A policy-safe *stored* summary that still supports these tests is not feasible (they need
row-level samples), so they are **excluded from stored targets** (``build_targets`` skips them)
and are used only when the validator has raw reference data (row-level holdout). Use
``compare_samples(ref_df, syn_df, columns, rng) -> float`` instead of ``measure``/``distance``.

* ``multivariate.energy``: energy distance on numeric-like features standardized by the
  reference (nulls -> 0 after standardization, plus missing indicators), each side subsampled
  to at most 2000 rows; reported as the normalized energy coefficient
  ``E / (2 E|X-Y|)`` in [0, 1]. Falls back to one-hot categoricals if there is no numeric column.
* ``multivariate.c2st``: classifier two-sample test. L2 logistic regression (numpy Newton/IRLS)
  on standardized numeric and one-hot categorical features (categories from the reference,
  policy pooled) **plus quadratic terms of the numeric features** (squares and pairwise
  products of the first ``C2ST_MAX_QUADRATIC_BASE`` standardized numerics, clipped and
  re-standardized), so the classifier sees variance and dependence differences and not only
  mean shifts; 2-fold cross-validation, distance = max(0, AUC - 0.5) * 2.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
import polars as pl
from scipy import stats
from scipy.spatial.distance import cdist

from ectype.fingerprint.disclosure import OTHER, POLICIES
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.validation.metrics.base import METRICS, Metric
from ectype.validation.metrics.missingness import null_mask
from ectype.validation.metrics.univariate import (
    category_codes_from_data,
    is_category,
    is_numeric_like,
    label_series,
    numeric_values,
)

ENERGY_MAX_ROWS = 2000
C2ST_MAX_ROWS = 5000
MAX_ONE_HOT = 20
#: numeric base features expanded into squares and pairwise products for the C2ST classifier
C2ST_MAX_QUADRATIC_BASE = 30
#: standardized values are clipped to this before squaring, so outliers cannot dominate
_QUAD_CLIP = 6.0
#: extra L2 weight on the quadratic terms (many weak features: limit overfitting noise)
QUAD_PENALTY = 10.0


class _Featurizer:
    """Reference-fitted feature map: standardized numerics (+ null flags), one-hot categoricals."""

    def __init__(self, ref: pl.DataFrame, columns: list[ColumnSchema], *, numeric: bool,
                 categorical: bool, policy: DisclosurePolicySpec) -> None:
        self.num: list[tuple[ColumnSchema, float, float, bool]] = []
        self.cat: list[tuple[ColumnSchema, list[str], bool]] = []
        for c in columns:
            if numeric and is_numeric_like(c):
                v = numeric_values(ref[c.name], c)
                f = v[np.isfinite(v)]
                mu = float(f.mean()) if f.size else 0.0
                sd = float(f.std()) if f.size else 1.0
                self.num.append((c, mu, sd if sd > 0 else 1.0, bool(np.isnan(v).any())))
            elif categorical and is_category(c):
                labels, _, _ = category_codes_from_data(ref[c.name], policy)
                labels = labels[:MAX_ONE_HOT]
                self.cat.append((c, labels, bool(null_mask(ref[c.name]).any())))

    @property
    def n_features(self) -> int:
        return (sum(1 + int(h) for *_, h in self.num)
                + sum(len(lb) + int(h) for _, lb, h in self.cat))

    def numeric_positions(self) -> list[int]:
        """Column positions of the standardized numeric values in :meth:`transform`."""
        pos, i = [], 0
        for *_, has_null in self.num:
            pos.append(i)
            i += 1 + int(has_null)
        return pos

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        cols: list[np.ndarray] = []
        for c, mu, sd, has_null in self.num:
            v = numeric_values(df[c.name], c)
            nan = ~np.isfinite(v)
            z = np.where(nan, 0.0, (v - mu) / sd)
            cols.append(z)
            if has_null:
                cols.append(nan.astype(float))
        for c, labels, has_null in self.cat:
            lab = label_series(df[c.name]).to_numpy()
            known = set(labels)
            for lb in labels:
                if lb == OTHER:
                    cols.append(np.array([x is not None and x not in known for x in lab],
                                         dtype=float))
                else:
                    cols.append((lab == lb).astype(float))
            if has_null:
                cols.append(np.array([x is None for x in lab], dtype=float))
        if not cols:
            return np.zeros((df.height, 0))
        return np.column_stack(cols)


def _subsample(df: pl.DataFrame, m: int, rng: np.random.Generator) -> pl.DataFrame:
    if df.height <= m:
        return df
    return df[np.sort(rng.choice(df.height, m, replace=False))]


class _DataMetric(Metric):
    arity: ClassVar[Literal[1, 2, "all"]] = "all"
    requires_data: ClassVar[bool] = True

    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        return any(is_numeric_like(c) or is_category(c) for c in columns)

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        raise NotImplementedError(
            f"{self.kind} requires row-level data and has no stored summary; "
            "use compare_samples(ref_df, syn_df, columns, rng)")

    def distance(self, reference: Any, candidate: Any) -> float:
        # values produced by compare_samples are already distances
        return abs(float(candidate) - float(reference))

    def noise_floor(self, df: pl.DataFrame, columns: list[ColumnSchema],
                    policy: DisclosurePolicySpec, rng: np.random.Generator,
                    n_boot: int = 20, sample_size: int | None = None) -> float:
        """Distance between two disjoint random halves of ``df`` (median over a few splits)."""
        ds = []
        for _ in range(max(1, min(n_boot, 5))):
            perm = rng.permutation(df.height)
            h = df.height // 2
            if sample_size is not None:
                h = min(h, sample_size)
            ds.append(self.compare_samples(df[perm[:h]], df[perm[h:2 * h]], columns, rng))
        return float(np.median(ds))

    def compare_samples(self, ref_df: pl.DataFrame, syn_df: pl.DataFrame,
                        columns: list[ColumnSchema], rng: np.random.Generator,
                        policy: DisclosurePolicySpec | None = None) -> float:
        raise NotImplementedError


@METRICS.register()
class Energy(_DataMetric):
    kind = "multivariate.energy"
    family = "multivariate.energy"
    default_tolerance = 0.02

    def compare_samples(self, ref_df: pl.DataFrame, syn_df: pl.DataFrame,
                        columns: list[ColumnSchema], rng: np.random.Generator,
                        policy: DisclosurePolicySpec | None = None) -> float:
        policy = policy or POLICIES["standard"]
        a = _subsample(ref_df, ENERGY_MAX_ROWS, rng)
        b = _subsample(syn_df, ENERGY_MAX_ROWS, rng)
        feat = _Featurizer(a, columns, numeric=True, categorical=False, policy=policy)
        if feat.n_features == 0:
            feat = _Featurizer(a, columns, numeric=False, categorical=True, policy=policy)
        x, y = feat.transform(a), feat.transform(b)
        if x.shape[1] == 0 or x.shape[0] == 0 or y.shape[0] == 0:
            return 0.0
        exy = float(cdist(x, y).mean())
        exx = float(cdist(x, x).mean())
        eyy = float(cdist(y, y).mean())
        if exy <= 0:
            return 0.0
        return float(max(0.0, (2 * exy - exx - eyy) / (2 * exy)))


def _fit_logistic(x: np.ndarray, y: np.ndarray, lam: float = 1e-2, iters: int = 25,
                  penalty: np.ndarray | None = None) -> np.ndarray:
    """L2-penalised logistic regression via Newton's method; intercept in column 0.
    ``penalty`` optionally multiplies the L2 weight per feature column."""
    xb = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(xb.shape[1])
    reg = np.full(xb.shape[1], lam * len(x) / 100.0 + 1e-6)
    if penalty is not None:
        reg[1:] *= penalty
    reg[0] = 1e-8
    for _ in range(iters):
        z = np.clip(xb @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        g = xb.T @ (p - y) + reg * w
        h = (xb * (p * (1 - p))[:, None]).T @ xb + np.diag(reg)
        try:
            step = np.linalg.solve(h, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(h, g, rcond=None)[0]
        w -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    return w


def _quadratic(x: np.ndarray, positions: list[int]) -> np.ndarray:
    """Append squares and pairwise products of the numeric columns at ``positions`` (at most
    ``C2ST_MAX_QUADRATIC_BASE``), each centred and scaled over the pooled sample (label-blind)."""
    pos = positions[:C2ST_MAX_QUADRATIC_BASE]
    if not pos:
        return x
    z = np.clip(x[:, pos], -_QUAD_CLIP, _QUAD_CLIP)
    k = z.shape[1]
    iu, ju = np.triu_indices(k)
    q = z[:, iu] * z[:, ju]
    sd = q.std(axis=0)
    keep = sd > 1e-12
    q = (q[:, keep] - q[:, keep].mean(axis=0)) / sd[keep]
    return np.hstack([x, q])


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    pos = label == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    r = stats.rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@METRICS.register()
class C2ST(_DataMetric):
    kind = "multivariate.c2st"
    family = "multivariate.c2st"
    default_tolerance = 0.05

    def compare_samples(self, ref_df: pl.DataFrame, syn_df: pl.DataFrame,
                        columns: list[ColumnSchema], rng: np.random.Generator,
                        policy: DisclosurePolicySpec | None = None) -> float:
        policy = policy or POLICIES["standard"]
        m = min(ref_df.height, syn_df.height, C2ST_MAX_ROWS)
        if m < 10:
            return 0.0
        a = _subsample(ref_df, m, rng)
        b = _subsample(syn_df, m, rng)
        feat = _Featurizer(a, columns, numeric=True, categorical=True, policy=policy)
        if feat.n_features == 0:
            return 0.0
        x = np.vstack([feat.transform(a), feat.transform(b)])
        n_lin = x.shape[1]
        x = _quadratic(x, feat.numeric_positions())
        penalty = np.ones(x.shape[1])
        penalty[n_lin:] = QUAD_PENALTY
        y = np.concatenate([np.zeros(a.height), np.ones(b.height)])
        fold = np.zeros(len(y), dtype=int)
        # stratified 2-fold split
        for cls in (0, 1):
            idx = np.flatnonzero(y == cls)
            idx = rng.permutation(idx)
            fold[idx[: len(idx) // 2]] = 1
        score = np.zeros(len(y))
        for k in (0, 1):
            tr, te = fold != k, fold == k
            w = _fit_logistic(x[tr], y[tr], penalty=penalty)
            score[te] = np.column_stack([np.ones(int(te.sum())), x[te]]) @ w
        auc = _auc(score, y)
        return float(max(0.0, auc - 0.5) * 2.0)
