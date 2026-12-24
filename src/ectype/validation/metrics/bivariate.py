"""Bivariate metrics.

Applicability (``applies_to``):

* ``spearman``, ``pearson``, ``kendall``: both columns numeric-like (continuous, discrete,
  datetime, boolean as 0/1).
* ``cramers_v``: both columns categorical/boolean, at least one categorical.
* ``correlation_ratio``: one categorical, one numeric (continuous, discrete, datetime).
* ``mutual_info``: any pair of numeric-like/categorical columns (numerics quantile-binned).
* ``contingency``: both columns categorical/boolean.

Summary formats: scalar metrics store a float (coarsened); ``contingency`` stores
``{"cells": [[label_a, label_b, prob], ...], "suppressed": prob}`` where cells whose count is
below ``rare_cell_min`` are folded into ``suppressed`` and labels below
``min_category_support`` are pooled into ``"__other__"``. Rows with a null in either column are
dropped. Correlation distances are absolute differences (default tolerance 0.05).
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
import polars as pl
from scipy import stats

from ectype.fingerprint.disclosure import OTHER, stored_count, stored_partition
from ectype.fingerprint.schema import ColumnSchema, DisclosurePolicySpec
from ectype.rng import stream
from ectype.types import LogicalType
from ectype.validation.metrics.base import METRICS, Metric
from ectype.validation.metrics.univariate import (
    aligned_tvd,
    frame_categories,
    frame_numeric,
    frame_ranks,
    frame_support,
    is_category,
    is_numeric,
    is_numeric_like,
    label_series,
    safe_float,
)

SUPPRESSED = "__suppressed__"
KENDALL_MAX_ROWS = 2000
MI_MAX_BINS = 10
N_BOOT_HEAVY = 60   # bootstrap resamples for the Pearson noise floor (targets.build_targets)


# ---------------------------------------------------------------------------------------------
# Pure statistics on arrays (shared with profiling/bivariate.py)
# ---------------------------------------------------------------------------------------------


def _complete(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x, y = _complete(x, y)
    if x.size < 3:
        return 0.0
    sx, sy = x.std(), y.std()
    if sx <= 0 or sy <= 0:
        return 0.0
    r = float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))
    return float(np.clip(r, -1.0, 1.0))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x, y = _complete(x, y)
    if x.size < 3:
        return 0.0
    return pearson(stats.rankdata(x), stats.rankdata(y))


def kendall(x: np.ndarray, y: np.ndarray, max_rows: int = KENDALL_MAX_ROWS) -> float:
    x, y = _complete(x, y)
    if x.size < 3:
        return 0.0
    if x.size > max_rows:
        idx = np.sort(stream(0, "kendall", int(x.size)).choice(x.size, max_rows, replace=False))
        x, y = x[idx], y[idx]
    if np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0
    t = stats.kendalltau(x, y).statistic
    return 0.0 if not np.isfinite(t) else float(t)


def _table(a: np.ndarray, b: np.ndarray, ka: int, kb: int) -> np.ndarray:
    """Contingency counts from integer codes (no nulls)."""
    return np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(float)


def cramers_v(a: np.ndarray, b: np.ndarray, ka: int, kb: int,
              bias_correct: bool = False) -> float:
    """Cramer's V from integer codes. ``bias_correct`` uses Bergsma's correction."""
    n = a.size
    if n < 2 or ka < 2 or kb < 2:
        return 0.0
    t = _table(a, b, ka, kb)
    t = t[t.sum(1) > 0][:, t.sum(0) > 0]
    r, c = t.shape
    if r < 2 or c < 2:
        return 0.0
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    chi2 = float(((t - e) ** 2 / e).sum())
    phi2 = chi2 / n
    if bias_correct and n > 1:
        phi2 = max(0.0, phi2 - (r - 1) * (c - 1) / (n - 1))
        r = r - (r - 1) ** 2 / (n - 1)
        c = c - (c - 1) ** 2 / (n - 1)
    denom = min(r - 1, c - 1)
    return float(np.sqrt(min(1.0, phi2 / denom))) if denom > 0 else 0.0


def correlation_ratio(codes: np.ndarray, y: np.ndarray, k: int,
                      bias_correct: bool = False) -> float:
    """eta = sqrt(SS_between / SS_total) for integer group codes and numeric y."""
    n = y.size
    if n < 2 or k < 2:
        return 0.0
    sst = float(((y - y.mean()) ** 2).sum())
    if sst <= 0:
        return 0.0
    cnt = np.bincount(codes, minlength=k).astype(float)
    sums = np.bincount(codes, weights=y, minlength=k)
    nz = cnt > 0
    ssb = float((sums[nz] ** 2 / cnt[nz]).sum() - y.sum() ** 2 / n)
    eta2 = min(1.0, max(0.0, ssb / sst))
    if bias_correct:
        g = int(nz.sum())
        if n > g:
            eta2 = max(0.0, eta2 - (g - 1) / (n - g) * (1.0 - eta2))
    return float(np.sqrt(eta2))


def quantile_bins(x: np.ndarray, max_bins: int = MI_MAX_BINS) -> tuple[np.ndarray, int]:
    """Integer bin codes from quantile edges (ties collapse bins)."""
    if x.size == 0:
        return x.astype(np.int64), 0
    edges = np.unique(np.quantile(x, np.linspace(0, 1, max_bins + 1)[1:-1]))
    codes = np.searchsorted(edges, x, side="right")
    return codes.astype(np.int64), int(edges.size + 1)


def normalized_mi(a: np.ndarray, b: np.ndarray, ka: int, kb: int) -> float:
    """MI / sqrt(H(a) H(b)) from integer codes, in [0, 1]."""
    n = a.size
    if n < 2 or ka < 2 or kb < 2:
        return 0.0
    p = _table(a, b, ka, kb) / n
    pa, pb = p.sum(1), p.sum(0)
    nz = p > 0
    mi = float((p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz])).sum())
    ha = float(-(pa[pa > 0] * np.log(pa[pa > 0])).sum())
    hb = float(-(pb[pb > 0] * np.log(pb[pb > 0])).sum())
    if ha <= 0 or hb <= 0:
        return 0.0
    return float(np.clip(mi / np.sqrt(ha * hb), 0.0, 1.0))


# ---------------------------------------------------------------------------------------------
# Metric classes
# ---------------------------------------------------------------------------------------------


def _codes_int(c: np.ndarray) -> np.ndarray:
    return c.astype(np.int64)


class _Pair(Metric):
    arity: ClassVar[Literal[1, 2, "all"]] = 2
    default_tolerance = 0.05

    def distance(self, reference: Any, candidate: Any) -> float:
        return abs(float(reference) - float(candidate))


class _NumericPair(_Pair):
    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        return len(columns) == 2 and all(is_numeric_like(c) for c in columns)

    @staticmethod
    def _stat(x: np.ndarray, y: np.ndarray) -> float:
        raise NotImplementedError

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        a, b = columns
        x = frame_numeric(df, a)
        y = frame_numeric(df, b)
        return safe_float(self._stat(x, y), policy)


@METRICS.register()
class Spearman(_NumericPair):
    kind = "bivariate.spearman"
    family = "bivariate.spearman"
    _stat = staticmethod(spearman)

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        # two columns without a missing value: the ranks of each, computed once per frame
        # (``frame_ranks``), are what ``spearman`` would compute
        rx, ry = frame_ranks(df, columns[0]), frame_ranks(df, columns[1])
        if rx is None or ry is None:
            return super().measure(df, columns, policy)
        return safe_float(0.0 if rx.size < 3 else pearson(rx, ry), policy)


@METRICS.register()
class Pearson(_NumericPair):
    """Pearson's r. Dominated by a few extreme rows under heavy tails, so its tolerance noise
    floor uses ``n_boot_min`` bootstrap resamples (see ``fingerprint.targets``)."""

    kind = "bivariate.pearson"
    family = "bivariate.pearson"
    n_boot_min = N_BOOT_HEAVY
    rank_only = True
    _stat = staticmethod(pearson)


@METRICS.register()
class Kendall(_NumericPair):
    """Kendall's tau-b on a deterministic subsample of at most 2000 complete rows."""

    kind = "bivariate.kendall"
    family = "bivariate.kendall"
    _stat = staticmethod(kendall)


def _pair_mask(df: pl.DataFrame, columns: list[ColumnSchema],
               policy: DisclosurePolicySpec) -> np.ndarray:
    """The rows :func:`_cat_pair_codes` keeps (both labels present)."""
    a, b = columns
    _, ca, _ = frame_categories(df, a, policy)
    _, cb, _ = frame_categories(df, b, policy)
    return np.isfinite(ca) & np.isfinite(cb)


def _cat_pair_codes(df: pl.DataFrame, columns: list[ColumnSchema], policy: DisclosurePolicySpec
                    ) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    a, b = columns
    la, ca, _ = frame_categories(df, a, policy)
    lb, cb, _ = frame_categories(df, b, policy)
    m = np.isfinite(ca) & np.isfinite(cb)
    return la, _codes_int(ca[m]), lb, _codes_int(cb[m])


@METRICS.register()
class CramersV(_Pair):
    kind = "bivariate.cramers_v"
    family = "bivariate.cramers_v"

    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        return (len(columns) == 2 and all(is_category(c) for c in columns)
                and any(c.logical_type == LogicalType.CATEGORICAL for c in columns))

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        la, a, lb, b = _cat_pair_codes(df, columns, policy)
        return safe_float(cramers_v(a, b, len(la), len(lb)), policy)


@METRICS.register()
class CorrelationRatio(_Pair):
    """eta of the numeric column given the categorical column (either order)."""

    kind = "bivariate.correlation_ratio"
    family = "bivariate.correlation_ratio"
    rank_only = True

    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        if len(columns) != 2:
            return False
        a, b = columns
        return ((a.logical_type == LogicalType.CATEGORICAL and is_numeric(b))
                or (b.logical_type == LogicalType.CATEGORICAL and is_numeric(a)))

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        a, b = columns
        cat, num = (a, b) if a.logical_type == LogicalType.CATEGORICAL else (b, a)
        labels, codes, _ = frame_categories(df, cat, policy)
        y = frame_numeric(df, num)
        m = np.isfinite(codes) & np.isfinite(y)
        return safe_float(correlation_ratio(_codes_int(codes[m]), y[m], len(labels)), policy)


def _mi_codes(df: pl.DataFrame, col: ColumnSchema, policy: DisclosurePolicySpec
              ) -> tuple[np.ndarray, str]:
    """Raw codes (float, NaN null) and how to bin: 'cat' (already codes) or 'num'."""
    if col.logical_type == LogicalType.CATEGORICAL or (
            col.logical_type == LogicalType.BOOLEAN):
        _, codes, _ = frame_categories(df, col, policy)
        return codes, "cat"
    return frame_numeric(df, col), "num"


@METRICS.register()
class MutualInfo(_Pair):
    """Normalized mutual information; numerics binned at (up to 10) quantile bins."""

    kind = "bivariate.mutual_info"
    family = "bivariate.mutual_info"

    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        return len(columns) == 2 and all(is_numeric_like(c) or is_category(c) for c in columns)

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        xa, ta = _mi_codes(df, columns[0], policy)
        xb, tb = _mi_codes(df, columns[1], policy)
        m = np.isfinite(xa) & np.isfinite(xb)
        xa, xb = xa[m], xb[m]
        out = []
        for x, t in ((xa, ta), (xb, tb)):
            if t == "num":
                out.append(quantile_bins(x))
            else:
                c = x.astype(np.int64)
                out.append((c, int(np.max(c)) + 1 if c.size else 0))
        (a, ka), (b, kb) = out
        return safe_float(normalized_mi(a, b, ka, kb), policy)


@METRICS.register()
class Contingency(_Pair):
    """Joint label frequencies with rare cells suppressed; distance = TVD."""

    kind = "bivariate.contingency"
    family = "bivariate.contingency"
    default_tolerance = 0.05

    @classmethod
    def applies_to(cls, columns: tuple[ColumnSchema, ...]) -> bool:
        return len(columns) == 2 and all(is_category(c) for c in columns)

    def measure(self, df: pl.DataFrame, columns: list[ColumnSchema],
                policy: DisclosurePolicySpec) -> Any:
        la, a, lb, b = _cat_pair_codes(df, columns, policy)
        n = a.size
        if n == 0 or not la or not lb:
            return {"cells": [], "suppressed": 0.0}
        sup = frame_support(df)
        both = _pair_mask(df, columns, policy) if sup is not None else None
        # over the stored count of the complete rows, against the table's rows
        total = (stored_count(n, df.height, policy) if sup is None or both is None
                 else sup.stored_count(both, df.height))
        out = self._cells(la, a, lb, b, policy, total,
                          None if sup is None else (sup.take(both), len(la), len(lb)))
        if sup is not None:
            # (ADR-0029) the label sets the cells were coded with (each label held by the
            # minimum of units; "__other__" last when the column pooled any), so a candidate
            # without units is coded the same way (measure_under)
            out["labels"] = [list(la), list(lb)]
        return out

    def measure_under(self, reference: Any, df: pl.DataFrame, columns: list[ColumnSchema],
                      policy: DisclosurePolicySpec) -> Any:
        """The candidate coded with the reference's label sets (``"labels"``): a label the
        reference does not list counts in its ``__other__`` cell, and so does an empty label
        (null) when the reference's column has ``__other__`` (the rule by which the reference
        itself was coded, :func:`category_codes_from_data`); without ``__other__`` the row is
        left out, as in the reference. Cells then need ``rare_cell_min`` rows (the candidate
        has no units)."""
        labels = reference.get("labels") if isinstance(reference, dict) else None
        if not labels:
            return self.under_rule(reference, self.measure(df, columns, policy))
        codes = []
        for col, lab in zip(columns, labels):
            mapping = {str(x): float(i) for i, x in enumerate(lab)}
            other = mapping.get(OTHER)
            s = label_series(df[col.name])
            codes.append(s.replace_strict(mapping, default=other, return_dtype=pl.Float64)
                         .fill_null(np.nan).to_numpy().astype(np.float64))
        ok = np.isfinite(codes[0]) & np.isfinite(codes[1])
        a, b = _codes_int(codes[0][ok]), _codes_int(codes[1][ok])
        if a.size == 0:
            return {"cells": [], "suppressed": 0.0}
        return self._cells(list(labels[0]), a, list(labels[1]), b, policy,
                           stored_count(int(a.size), df.height, policy), None)

    @staticmethod
    def _cells(la: list[str], a: np.ndarray, lb: list[str], b: np.ndarray,
               policy: DisclosurePolicySpec, total: int, units: Any) -> dict[str, Any]:
        """The kept cells (``rare_cell_min`` rows; with ``units = (support, na, nb)`` also
        that many units) and the suppressed share, over ``total``, the stored count of the
        complete rows."""
        n = a.size
        t = _table(a, b, len(la), len(lb)).astype(np.int64)
        keep = t >= policy.rare_cell_min
        sup = None
        if units is not None:
            # (ADR-0029) a stored cell needs the minimum of privacy units
            sup, na, nb = units
            keep &= sup.per_cell(a, b, na, nb) >= sup.cell_minimum
        big = list(zip(*np.nonzero(keep)))
        # the kept cells and the suppressed mass as one partition of the rows (ADR-0031): a
        # suppressed mass below the minimum is none, its rows counted in the kept cells
        parts = np.array([float(t[i, j]) for i, j in big] + [float(n - sum(t[i, j]
                                                                       for i, j in big))])
        if sup is not None and sup.few(~keep[a, b]):
            parts[-1] = 0.0           # (in privacy units, ADR-0029)
        stored = stored_partition(parts, total, policy)
        cells = [[la[i], lb[j], safe_float(q / total, policy)]
                 for (i, j), q in zip(big, stored[:-1]) if q > 0]
        cells.sort(key=lambda c: (c[0], c[1]))
        return {"cells": cells, "suppressed": safe_float(stored[-1] / total, policy)}

    @staticmethod
    def _as_map(v: Any) -> dict[str, float]:
        out = {f"{a}\x1f{b}": float(p) for a, b, p in v["cells"]}
        if float(v.get("suppressed", 0.0)) > 0:
            out[SUPPRESSED] = float(v["suppressed"])
        return out

    def distance(self, reference: Any, candidate: Any) -> float:
        ref, cand = self._as_map(reference), self._as_map(candidate)
        # candidate cells absent from the reference fall into the reference's suppressed
        # bucket if it has one (they may be cells the reference suppressed)
        return aligned_tvd(ref, cand, SUPPRESSED)


__all__ = ["OTHER", "SUPPRESSED", "pearson", "spearman", "kendall", "cramers_v",
           "correlation_ratio", "normalized_mi", "quantile_bins"]
