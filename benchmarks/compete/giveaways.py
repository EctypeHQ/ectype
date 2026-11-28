"""What a classifier uses to tell real rows from generated rows.

Given real rows (the holdout) and generated rows, this reports, with counts and scores only
(never a cell value):

* ``columns``: the columns a gradient-boosted classifier gains most from (share of the total
  gain), with each column's own one-feature AUC;
* ``pairs``: the column pairs a two-feature classifier separates better than the better of
  the two columns alone (a candidate set: the columns of most gain, of the highest single
  AUC, and their most correlated partners; never every pair of a wide table);
* ``missingness``: a classifier on the missing-value indicators alone, and blocks of columns
  that are missing together in the real rows but not in the generated ones;
* ``relations``: row-level relations that hold on (nearly) every real row and fail in
  generated rows: one column equals another, is at most another (a difference of two dates
  that is never negative is one), exact linear identities of any number of columns (a total
  that is the sum of its parts), and a ratio of two columns that is constant within the
  groups of a categorical column;
* ``collinear``: column pairs correlated above 0.98 in the real rows, with the spread of what
  one leaves of the other in real and in generated rows.

Every multi-column finding is scored the same way: a one-feature classifier on the derived
quantity (the difference, the residual of the identity, the ratio's distance from its group
value), so its AUC says how much a classifier gains by looking at that relation.

Library use: :func:`diagnose` (real and generated frames) and :func:`render` (Markdown).
Command line (benchmark environment, ``ECTYPE_DEVSET_ROOT`` set)::

    python benchmarks/compete/giveaways.py run --tables <id> --out .work/giveaways
    python benchmarks/compete/giveaways.py diagnose --real hold.parquet --synthetic syn.parquet

``run`` follows the development-set protocol (``devset/README.md``: same split, defaults,
seed) on the fingerprint's feature columns, keeps the holdout and generated rows as Parquet
in the output folder, and writes ``<table>.giveaways.json`` and ``.md``.

The classifier is LightGBM when it is installed (the benchmark environment), otherwise a
cross-fitted likelihood ratio over binned values (NumPy only), which is what the unit tests
use. Both report a two-fold cross-validated ROC AUC.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

COLLINEAR_R = 0.98           # |Pearson r| in the real rows above which a pair is near-collinear
HOLDS = 0.999                # share of real rows a relation must hold on
MIN_ROWS = 50                # rows a relation must be supported by
MAX_ROWS = 20_000            # rows of each side used
MAX_LEVELS = 63              # levels of a categorical column seen by the binned classifier
NUM_BINS = 32                # quantile bins of a numeric column (16 per axis for a pair)


# ------------------------------------------------------------------------------- AUC


def auc_score(y: np.ndarray, score: np.ndarray) -> float:
    """ROC AUC with ties averaged (Mann-Whitney)."""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(score, kind="mergesort")
    s = np.asarray(score)[order]
    ranks = np.empty(len(s), dtype=np.float64)
    # average rank of every run of ties
    edges = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
    for a, b in zip(edges[:-1], edges[1:]):
        ranks[a:b] = (a + b - 1) / 2.0 + 1.0
    r = np.empty_like(ranks)
    r[order] = ranks
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _folds(n_real: int, n_syn: int, seed: int, k: int = 2) -> list[np.ndarray]:
    """Fold index (0..k-1) of every row, stratified by side: real rows first."""
    rng = np.random.default_rng([seed, 7])
    f = np.r_[rng.permutation(np.arange(n_real) % k), rng.permutation(np.arange(n_syn) % k)]
    return [f == i for i in range(k)]


@dataclass
class Features:
    """One side's columns as model inputs: numeric as float64 with NaN, categorical as codes
    into a shared level list (-1 for null)."""

    numeric: dict[str, np.ndarray] = field(default_factory=dict)
    categorical: dict[str, np.ndarray] = field(default_factory=dict)
    levels: dict[str, int] = field(default_factory=dict)


def _bin_numeric(x: np.ndarray, pooled: np.ndarray, bins: int) -> np.ndarray:
    ok = ~np.isnan(pooled)
    if not ok.any():
        return np.zeros(len(x), dtype=np.int64)
    edges = np.unique(np.quantile(pooled[ok], np.linspace(0, 1, bins + 1)[1:-1]))
    out = np.searchsorted(edges, x, side="right").astype(np.int64) + 1
    out[np.isnan(x)] = 0
    return out


class BinnedAUC:
    """Cross-fitted likelihood ratio over the cells of one or two binned features."""

    name = "binned"

    def auc(self, real: list[np.ndarray], syn: list[np.ndarray], kinds: list[str],
            seed: int) -> float:
        bins = NUM_BINS if len(real) == 1 else 16
        cell_r = np.zeros(len(real[0]), dtype=np.int64)
        cell_s = np.zeros(len(syn[0]), dtype=np.int64)
        for xr, xs, kind in zip(real, syn, kinds):
            if kind == "numeric":
                pooled = np.r_[xr, xs]
                br, bs = _bin_numeric(xr, pooled, bins), _bin_numeric(xs, pooled, bins)
                width = bins + 2
            else:
                br, bs = np.minimum(xr + 1, MAX_LEVELS + 1), np.minimum(xs + 1, MAX_LEVELS + 1)
                width = MAX_LEVELS + 2
            cell_r, cell_s = cell_r * width + br, cell_s * width + bs
        cells = np.r_[cell_r, cell_s]
        _, ids = np.unique(cells, return_inverse=True)
        y = np.r_[np.zeros(len(cell_r), dtype=bool), np.ones(len(cell_s), dtype=bool)]
        return _cell_auc(ids, y, seed)


def _cell_auc(ids: np.ndarray, y: np.ndarray, seed: int) -> float:
    m = int(ids.max()) + 1 if len(ids) else 1
    aucs = []
    for test in _folds(int((~y).sum()), int(y.sum()), seed):
        train = ~test
        cr = np.bincount(ids[train & ~y], minlength=m) + 0.5
        cs = np.bincount(ids[train & y], minlength=m) + 0.5
        ratio = (cs / cs.sum()) / (cr / cr.sum())
        aucs.append(auc_score(y[test], ratio[ids[test]]))
    return float(np.mean(aucs))


class LightGBMAUC:
    """LightGBM (the benchmark's detector), two folds, 50 trees for one or two features."""

    name = "lightgbm"

    def __init__(self, threads: int = 2) -> None:
        import lightgbm  # noqa: F401 - fail early when it is not installed

        self.threads = threads

    def _frame(self, cols: list[np.ndarray], kinds: list[str]) -> Any:
        import pandas as pd

        data = {}
        for i, (x, kind) in enumerate(zip(cols, kinds)):
            if kind == "numeric":
                data[f"f{i}"] = x.astype(np.float64)
            else:
                codes = np.where(x < 0, -1, x)
                data[f"f{i}"] = pd.Categorical.from_codes(
                    codes, categories=list(range(int(max(codes.max(), 0)) + 1)))
        return pd.DataFrame(data)

    def fit_predict(self, X: Any, y: np.ndarray, seed: int, n_estimators: int,
                    gain: bool = False) -> tuple[float, np.ndarray | None]:
        from lightgbm import LGBMClassifier

        aucs, gains = [], None
        for test in _folds(int((~y).sum()), int(y.sum()), seed):
            clf = LGBMClassifier(n_estimators=n_estimators, n_jobs=self.threads,
                                 random_state=seed, verbose=-1)
            clf.fit(X[~test], y[~test])
            aucs.append(auc_score(y[test], clf.predict_proba(X[test])[:, 1]))
            if gain:
                g = clf.booster_.feature_importance(importance_type="gain")
                gains = g if gains is None else gains + g
        return float(np.mean(aucs)), gains

    def auc(self, real: list[np.ndarray], syn: list[np.ndarray], kinds: list[str],
            seed: int) -> float:
        X = self._frame([np.r_[a, b] for a, b in zip(real, syn)], kinds)
        y = np.r_[np.zeros(len(real[0]), dtype=bool), np.ones(len(syn[0]), dtype=bool)]
        try:
            return self.fit_predict(X, y, seed, 50)[0]
        except Exception:  # noqa: BLE001 - a constant feature cannot be scored
            return 0.5


def pick_backend(name: str = "auto", threads: int = 2) -> Any:
    if name in ("auto", "lightgbm"):
        try:
            return LightGBMAUC(threads)
        except ImportError:
            if name == "lightgbm":
                raise
    return BinnedAUC()


# ------------------------------------------------------------------------------- inputs


def _sample(df: pl.DataFrame, n: int, seed: int) -> pl.DataFrame:
    return df.sample(n=n, seed=seed, shuffle=True) if df.height > n else df


def encode(real: pl.DataFrame, syn: pl.DataFrame) -> tuple[Features, Features, set[str]]:
    """Both sides as :class:`Features`; dates and times become numbers. Returns the names of
    the temporal columns too."""
    fr, fs = Features(), Features()
    temporal: set[str] = set()
    for c in real.columns:
        a, b = real[c], syn[c]
        dt = a.dtype
        if dt.is_temporal():
            temporal.add(c)
            a, b = a.to_physical(), b.cast(dt, strict=False).to_physical()
        if a.dtype.is_numeric() or a.dtype == pl.Boolean:
            fr.numeric[c] = a.cast(pl.Float64).fill_nan(None).to_numpy().astype(np.float64)
            fs.numeric[c] = (b.cast(pl.Float64, strict=False).fill_nan(None)
                             .to_numpy().astype(np.float64))
            for arr in (fr.numeric[c], fs.numeric[c]):
                arr[~np.isfinite(arr)] = np.nan
            continue
        ta, tb = a.cast(pl.String), b.cast(pl.String, strict=False)
        counts = pl.concat([ta, tb]).drop_nulls().value_counts(sort=True)
        top = counts[counts.columns[0]].head(MAX_LEVELS).to_list()
        index = {v: i for i, v in enumerate(top)}
        other = len(top)

        def codes(s: pl.Series, index: dict[str, int] = index, other: int = other
                  ) -> np.ndarray:
            mapped = s.replace_strict(index, default=other, return_dtype=pl.Int64)
            return mapped.fill_null(-1).to_numpy().astype(np.int64)

        fr.categorical[c], fs.categorical[c] = codes(ta), codes(tb)
        fr.levels[c] = fs.levels[c] = other + 1
    return fr, fs, temporal


def _col(f: Features, c: str) -> tuple[np.ndarray, str]:
    return (f.numeric[c], "numeric") if c in f.numeric else (f.categorical[c], "categorical")


# ------------------------------------------------------------------------------- parts


def column_gain(fr: Features, fs: Features, backend: Any, seed: int) -> tuple[
        float | None, dict[str, float]]:
    """All-column AUC and each column's share of the classifier's gain (LightGBM only)."""
    if not isinstance(backend, LightGBMAUC):
        return None, {}
    cols = list(fr.numeric) + list(fr.categorical)
    data = [np.r_[_col(fr, c)[0], _col(fs, c)[0]] for c in cols]
    X = backend._frame(data, [_col(fr, c)[1] for c in cols])
    n_r = len(_col(fr, cols[0])[0])
    y = np.r_[np.zeros(n_r, dtype=bool), np.ones(len(X) - n_r, dtype=bool)]
    auc, gains = backend.fit_predict(X, y, seed, 200, gain=True)
    g = np.asarray(gains, dtype=np.float64)
    tot = g.sum() or 1.0
    return auc, {c: float(v / tot) for c, v in zip(cols, g)}


def single_aucs(fr: Features, fs: Features, backend: Any, seed: int,
                columns: list[str]) -> dict[str, float]:
    out = {}
    for c in columns:
        (xr, kind), (xs, _) = _col(fr, c), _col(fs, c)
        out[c] = backend.auc([xr], [xs], [kind], seed)
    return out


def _abs_corr(fr: Features) -> tuple[list[str], np.ndarray]:
    """Pairwise-complete |Spearman| of the real numeric columns (ranks on observed rows);
    categorical columns are left out."""
    names = list(fr.numeric)
    if not names:
        return names, np.zeros((0, 0))
    X = np.column_stack([fr.numeric[c] for c in names])
    R = np.full_like(X, np.nan)
    for j in range(X.shape[1]):
        ok = ~np.isnan(X[:, j])
        if ok.sum() > 1:
            R[ok, j] = np.argsort(np.argsort(X[ok, j], kind="stable"), kind="stable")
    return names, np.abs(pairwise_corr(R))


def pairwise_corr(X: np.ndarray) -> np.ndarray:
    """Pearson correlation of the columns of ``X`` on the rows where both are observed."""
    M = (~np.isnan(X)).astype(np.float64)
    Z = np.where(M > 0, X, 0.0)
    n = M.T @ M
    sx = Z.T @ M                      # sum of x over rows where y observed
    sxx = (Z * Z).T @ M
    sxy = Z.T @ Z
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sx.T / n
        vx = sxx - sx * sx / n
        r = cov / np.sqrt(vx * vx.T)
    r[~np.isfinite(r)] = 0.0
    r[n < MIN_ROWS] = 0.0
    np.fill_diagonal(r, 1.0)
    return np.clip(r, -1.0, 1.0)


def pair_candidates(singles: dict[str, float], gain: dict[str, float], fr: Features,
                    max_pairs: int = 200) -> list[tuple[str, str]]:
    by_gain = sorted(gain, key=lambda c: -gain[c])[:15]
    by_auc = sorted(singles, key=lambda c: -singles[c])[:15]
    core = list(dict.fromkeys(by_gain + by_auc))
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(a: str, b: str) -> None:
        key = (a, b) if a < b else (b, a)
        if a != b and key not in seen:
            seen.add(key)
            pairs.append(key)

    for i, a in enumerate(core[:12]):
        for b in core[i + 1:12]:
            add(a, b)
    names, C = _abs_corr(fr)
    pos = {c: i for i, c in enumerate(names)}
    for a in core:
        if a not in pos:
            continue
        row = C[pos[a]].copy()
        row[pos[a]] = -1
        for j in np.argsort(-row)[:5]:
            if row[j] > 0.3:
                add(a, names[j])
    for i, a in enumerate(core):
        for b in core[i + 1:]:
            add(a, b)
    return pairs[:max_pairs]


def pair_aucs(fr: Features, fs: Features, backend: Any, seed: int,
              pairs: list[tuple[str, str]], singles: dict[str, float]) -> list[dict[str, Any]]:
    out = []
    for a, b in pairs:
        (ra, ka), (rb, kb) = _col(fr, a), _col(fr, b)
        auc = backend.auc([ra, rb], [_col(fs, a)[0], _col(fs, b)[0]], [ka, kb], seed)
        best = max(singles.get(a, 0.5), singles.get(b, 0.5))
        out.append({"columns": [a, b], "auc": auc, "best_single": best, "lift": auc - best})
    out.sort(key=lambda d: -d["lift"])
    return out


def missingness(fr: Features, fs: Features, seed: int) -> dict[str, Any]:
    """Classifier on the missing-value pattern alone (the likelihood ratio of whole patterns,
    which is the best classifier on indicators when patterns repeat), and blocks of columns
    whose cells are missing together in the real rows."""
    cols = list(fr.numeric) + list(fr.categorical)

    def ind(f: Features) -> np.ndarray:
        return np.column_stack([np.isnan(f.numeric[c]) if c in f.numeric
                                else f.categorical[c] < 0 for c in cols])

    Ir, Is = ind(fr), ind(fs)
    some = Ir.any(axis=0) | Is.any(axis=0)
    out: dict[str, Any] = {"columns_with_missing": int(some.sum())}
    if not some.any():
        out.update(auc=0.5, patterns_real=1, patterns_synthetic=1, blocks=[])
        return out
    Ir, Is = Ir[:, some], Is[:, some]
    used = [c for c, s in zip(cols, some) if s]
    # a pattern's id: rows hashed over the indicator bits
    w = np.random.default_rng(3).integers(1, 2**61, size=Ir.shape[1], dtype=np.int64)
    hr, hs = (Ir.astype(np.int64) * w).sum(axis=1), (Is.astype(np.int64) * w).sum(axis=1)
    _, ids = np.unique(np.r_[hr, hs], return_inverse=True)
    y = np.r_[np.zeros(len(hr), dtype=bool), np.ones(len(hs), dtype=bool)]
    out["auc"] = _cell_auc(ids, y, seed)
    out["patterns_real"] = int(len(np.unique(hr)))
    out["patterns_synthetic"] = int(len(np.unique(hs)))
    rate_r, rate_s = Ir.mean(axis=0), Is.mean(axis=0)
    diff = np.abs(rate_r - rate_s)
    j = int(np.argmax(diff))
    out["largest_rate_gap"] = {"column": used[j], "real": float(rate_r[j]),
                               "synthetic": float(rate_s[j])}
    # blocks: columns missing in the same real rows (>= 1% of rows missing, agreement HOLDS)
    keep = np.flatnonzero((rate_r >= 0.01) & (rate_r <= 0.99))
    blocks: list[dict[str, Any]] = []
    done: set[int] = set()
    for a in keep:
        if a in done:
            continue
        same = [b for b in keep if b not in done and
                float((Ir[:, a] == Ir[:, b]).mean()) >= HOLDS]
        if len(same) < 2:
            continue
        done.update(same)
        Br, Bs = Ir[:, same], Is[:, same]
        # how often the block is all-or-nothing in each side
        whole_r = float((Br.all(axis=1) | ~Br.any(axis=1)).mean())
        whole_s = float((Bs.all(axis=1) | ~Bs.any(axis=1)).mean())
        blocks.append({"columns": [used[b] for b in same], "size": len(same),
                       "missing_share": float(rate_r[a]),
                       "together_real": whole_r, "together_synthetic": whole_s})
    blocks.sort(key=lambda b: b["together_synthetic"] - b["together_real"])
    out["blocks"] = blocks
    return out


# ------------------------------------------------------------------------------- relations


def _matrix(f: Features, names: list[str]) -> np.ndarray:
    return np.column_stack([f.numeric[c] for c in names]) if names else np.zeros((0, 0))


def _derived_auc(backend: Any, dr: np.ndarray, ds: np.ndarray, seed: int) -> float:
    return backend.auc([dr], [ds], ["numeric"], seed)


def pair_relations(fr: Features, fs: Features, temporal: set[str]) -> list[dict[str, Any]]:
    """``a == b`` and ``a <= b`` that hold on at least :data:`HOLDS` of the real rows where
    both are present (at least :data:`MIN_ROWS`), with the share of generated rows breaking
    them. ``a <= b`` is kept only when it is not trivially true (the ranges overlap) and not
    an equality."""
    names = [c for c in fr.numeric if np.nanstd(fr.numeric[c]) > 0]
    R, S = _matrix(fr, names), _matrix(fs, names)
    out: list[dict[str, Any]] = []
    if R.size == 0:
        return out
    okR, okS = ~np.isnan(R), ~np.isnan(S)
    lo = np.nanmin(R, axis=0)
    hi = np.nanmax(R, axis=0)
    for i in range(len(names)):
        a, oa, sa, osa = R[:, [i]], okR[:, [i]], S[:, [i]], okS[:, [i]]
        both = oa & okR
        n = both.sum(axis=0)
        with np.errstate(invalid="ignore"):
            le = ((a <= R) & both).sum(axis=0)
            eq = ((a == R) & both).sum(axis=0)
            bothS = osa & okS
            nS = bothS.sum(axis=0)
            leS = ((sa <= S) & bothS).sum(axis=0)
            eqS = ((sa == S) & bothS).sum(axis=0)
        for j in np.flatnonzero(n >= MIN_ROWS):
            if j == i or nS[j] < MIN_ROWS:
                continue
            eq_share, le_share = eq[j] / n[j], le[j] / n[j]
            if eq_share >= HOLDS and i < j:
                out.append({"kind": "equal", "columns": [names[i], names[j]],
                            "rows_real": int(n[j]), "holds_real": float(eq_share),
                            "holds_synthetic": float(eqS[j] / nS[j])})
            elif le_share >= HOLDS and eq_share < 0.95 and hi[i] > lo[j]:
                kind = ("date_order" if names[i] in temporal and names[j] in temporal
                        else "at_most")
                out.append({"kind": kind, "columns": [names[i], names[j]],
                            "rows_real": int(n[j]), "holds_real": float(le_share),
                            "holds_synthetic": float(leS[j] / nS[j])})
    out.sort(key=lambda d: d["holds_synthetic"] - d["holds_real"])
    return out


def _rref_rows(V: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Reduced row echelon form of the rows of ``V`` (k x p), so that each relation is
    expressed with as few columns as the basis allows."""
    A = V.copy()
    k, p = A.shape
    r = 0
    for c in range(p):
        if r == k:
            break
        piv = r + int(np.argmax(np.abs(A[r:, c])))
        if abs(A[piv, c]) < tol:
            continue
        A[[r, piv]] = A[[piv, r]]
        A[r] /= A[r, c]
        for i in range(k):
            if i != r:
                A[i] -= A[i, c] * A[r]
        r += 1
    A[np.abs(A) < 1e-7] = 0.0
    return A[:r]


def linear_identities(fr: Features, fs: Features, max_cols: int = 300,
                      exact: float = 1e-7, near: float = 1e-3) -> list[dict[str, Any]]:
    """Exact (and near-exact) linear relations among the numeric columns of the real rows:
    the null space of the standardised complete-row matrix. A total that is the sum of its
    parts is one, so is ``a = 2 b`` or ``a - b = c``. Columns missing in more than 5% of the
    rows are left out (the relation must be seen on complete rows)."""
    names = [c for c in fr.numeric
             if np.isnan(fr.numeric[c]).mean() <= 0.05 and np.nanstd(fr.numeric[c]) > 0]
    # a column equal to an earlier one is a pairwise relation; keep one of them
    kept: list[str] = []
    for c in names:
        x = fr.numeric[c]
        if not any(np.array_equal(x, fr.numeric[k], equal_nan=True) for k in kept):
            kept.append(c)
    names = kept[:max_cols]
    if len(names) < 2:
        return []
    R, S = _matrix(fr, names), _matrix(fs, names)
    rows = ~np.isnan(R).any(axis=1)
    if rows.sum() < max(MIN_ROWS, 2 * len(names)):
        return []
    mu, sd = R[rows].mean(axis=0), R[rows].std(axis=0)
    live = sd > 0             # constant on the complete rows: no relation to find
    if live.sum() < 2:
        return []
    names = [c for c, k in zip(names, live) if k]
    R, S, mu, sd = R[:, live], S[:, live], mu[live], sd[live]
    Z = (R[rows] - mu) / sd
    # the null space from the correlation matrix (eigh does not fail to converge on
    # columns of very different magnitude, as an SVD of the rows can)
    w, V = np.linalg.eigh(Z.T @ Z / len(Z))
    rel_sv = np.sqrt(np.clip(w, 0.0, None))
    small = rel_sv < near
    if not small.any():
        return []
    rels = _rref_rows(V[:, small].T)
    out = []
    rowsS = ~np.isnan(S).any(axis=1)
    for v in rels:
        nz = np.flatnonzero(v)
        if len(nz) < 2:
            continue
        # back to raw units: sum_j v_j (x_j - mu_j) / sd_j = 0
        coef = v / sd
        offset = -float((v * mu / sd).sum())
        scale = float(np.sqrt(((v) ** 2).sum()))
        dr = (R[rows] @ coef + offset) / scale
        ds = (S[rowsS] @ coef + offset) / scale
        spread_r = float(np.std(dr))
        # in standard deviations of the columns: below 1e-6 is floating-point noise, which a
        # classifier must not be handed as a difference between the two sides
        dr, ds = np.round(dr, 6), np.round(ds, 6)
        tol = max(spread_r * 3, 1e-6)
        out.append({
            "kind": "linear_exact" if spread_r < exact else "linear_near",
            "columns": [names[j] for j in nz[np.argsort(-np.abs(v[nz]))]],
            "coefficients": [round(float(v[j] / v[nz].max()), 4) for j in
                             nz[np.argsort(-np.abs(v[nz]))]],
            "rows_real": int(rows.sum()),
            "residual_sd_real": spread_r,
            "residual_sd_synthetic": float(np.std(ds)) if len(ds) else None,
            "holds_real": float((np.abs(dr) <= tol).mean()),
            "holds_synthetic": float((np.abs(ds) <= tol).mean()) if len(ds) else None,
            "_derived": (dr, ds),
        })
    out.sort(key=lambda d: (d["holds_synthetic"] or 0) - d["holds_real"])
    return out


def group_ratios(fr: Features, fs: Features, max_pairs: int = 40,
                 max_groups: int = 15) -> list[dict[str, Any]]:
    """``a / b`` constant within each level of a categorical column (and not overall): the
    share of rows whose ratio equals their group's most common ratio, to 6 significant
    digits."""
    names = [c for c in fr.numeric if np.nanstd(fr.numeric[c]) > 0]
    groups = [c for c in fr.categorical if 2 <= fr.levels[c]]
    if len(names) < 2 or not groups:
        return []
    _, C = _abs_corr(fr) if names else ([], None)
    allnames = list(fr.numeric)
    pos = {c: allnames.index(c) for c in names}
    cand = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            cand.append((float(C[pos[a], pos[b]]), a, b))
    cand.sort(reverse=True)
    out = []
    for r, a, b in cand[:max_pairs]:
        if r < 0.5:
            break
        for g in groups[:max_groups]:
            res = _ratio_in_groups(fr, fs, a, b, g)
            if res is not None:
                out.append(res)
    out.sort(key=lambda d: d["holds_synthetic"] - d["holds_real"])
    return out


def _round6(x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.floor(np.log10(np.abs(x)))
        e[~np.isfinite(e)] = 0
        return np.round(x / 10 ** e, 5) * 10 ** e


def _ratio_in_groups(fr: Features, fs: Features, a: str, b: str,
                     g: str) -> dict[str, Any] | None:
    def ratio(f: Features) -> tuple[np.ndarray, np.ndarray]:
        x, y, k = f.numeric[a], f.numeric[b], f.categorical[g]
        with np.errstate(divide="ignore", invalid="ignore"):
            q = _round6(x / y)
        ok = np.isfinite(q) & (k >= 0) & (y != 0)
        return q[ok], k[ok]

    qr, kr = ratio(fr)
    if len(qr) < MIN_ROWS:
        return None
    vals, counts = np.unique(qr, return_counts=True)
    if counts.max() / len(qr) >= 0.5:      # constant overall: a linear identity, not a group one
        return None
    mode: dict[int, float] = {}
    hits = 0
    for level in np.unique(kr):
        q = qr[kr == level]
        v, c = np.unique(q, return_counts=True)
        mode[int(level)] = float(v[np.argmax(c)])
        hits += int(c.max())
    share = hits / len(qr)
    if share < 0.99 or len(mode) < 2:
        return None
    qs, ks = ratio(fs)
    want = np.array([mode.get(int(k), np.nan) for k in ks])
    hold_s = float(np.mean(np.isclose(qs, want, rtol=1e-5))) if len(qs) else 0.0
    want_r = np.array([mode[int(k)] for k in kr])
    return {"kind": "ratio_in_group", "columns": [a, b], "group": g,
            "groups": len(mode), "rows_real": int(len(qr)), "holds_real": float(share),
            "holds_synthetic": hold_s,
            "_derived": (np.log(np.abs(qr / want_r) + 1e-12),
                         np.log(np.abs(qs / np.where(np.isnan(want), 1, want)) + 1e-12)
                         if len(qs) else np.zeros(0))}


def collinear(fr: Features, fs: Features) -> list[dict[str, Any]]:
    """Pairs with |r| > :data:`COLLINEAR_R` in the real rows (equal columns left out): the
    real and generated correlation, and the spread of the residual of the real least-squares
    line in both (a ratio far above 1 is what a classifier sees)."""
    names = [c for c in fr.numeric if np.nanstd(fr.numeric[c]) > 0]
    R, S = _matrix(fr, names), _matrix(fs, names)
    if R.size == 0:
        return []
    Cr = pairwise_corr(R)
    out = []
    iu = np.argwhere(np.triu(np.abs(Cr) > COLLINEAR_R, 1))
    if len(iu) > 4000:      # very many: keep the strongest
        vals = np.abs(Cr[iu[:, 0], iu[:, 1]])
        iu = iu[np.argsort(-vals)[:4000]]
    for i, j in iu:
        x, y = R[:, i], R[:, j]
        ok = ~np.isnan(x) & ~np.isnan(y)
        if ok.sum() < MIN_ROWS or float(np.mean(x[ok] == y[ok])) >= 0.95:
            continue
        slope, icept = np.polyfit(x[ok], y[ok], 1)
        res_r = y[ok] - (slope * x[ok] + icept)
        xs, ys = S[:, i], S[:, j]
        oks = ~np.isnan(xs) & ~np.isnan(ys)
        res_s = ys[oks] - (slope * xs[oks] + icept)
        rs = float(np.corrcoef(xs[oks], ys[oks])[0, 1]) if oks.sum() > 2 else float("nan")
        sd_r = float(np.std(res_r))
        out.append({"columns": [names[i], names[j]], "r_real": float(Cr[i, j]),
                    "r_synthetic": rs, "residual_sd_ratio":
                    float(np.std(res_s) / sd_r) if sd_r > 0 else float("inf"),
                    "_derived": (res_r / (sd_r or 1), res_s / (sd_r or 1))})
    out.sort(key=lambda d: -d["residual_sd_ratio"])
    return out


def _blocks(pairs: list[list[str]]) -> list[list[str]]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for x in parent:
        groups.setdefault(find(x), []).append(x)
    return sorted(groups.values(), key=len, reverse=True)


# ------------------------------------------------------------------------------- driver


def diagnose(real: pl.DataFrame, synthetic: pl.DataFrame, *, seed: int = 0,
             threads: int = 2, backend: str = "auto", max_rows: int = MAX_ROWS,
             max_pairs: int = 200, score_top: int = 25) -> dict[str, Any]:
    """The giveaway report of ``synthetic`` against ``real`` (same columns; the synthetic
    frame is cast to the real one's types where it can be). Counts, shares and scores only."""
    t0 = time.perf_counter()
    common = [c for c in real.columns if c in synthetic.columns]
    if not common:
        raise ValueError("no column is in both frames")
    real = _sample(real.select(common), max_rows, seed)
    synthetic = _sample(synthetic.select(common), min(max_rows, max(real.height, 1)), seed + 1)
    be = pick_backend(backend, threads)
    fr, fs, temporal = encode(real, synthetic)
    timings: dict[str, float] = {}

    def lap(name: str, t: float) -> float:
        now = time.perf_counter()
        timings[name] = round(now - t, 2)
        return now

    t = time.perf_counter()
    all_auc, gain = column_gain(fr, fs, be, seed)
    t = lap("gain", t)
    singles = single_aucs(fr, fs, be, seed, common)
    t = lap("single", t)
    if not gain:     # without LightGBM, rank by single AUC
        gain = {c: max(a - 0.5, 0.0) for c, a in singles.items()}
    pairs = pair_aucs(fr, fs, be, seed, pair_candidates(singles, gain, fr, max_pairs),
                      singles)
    t = lap("pairs", t)
    miss = missingness(fr, fs, seed)
    t = lap("missingness", t)
    rels = pair_relations(fr, fs, temporal)
    lin = linear_identities(fr, fs)
    ratios = group_ratios(fr, fs)
    col = collinear(fr, fs)
    t = lap("relations", t)

    def score(items: list[dict[str, Any]], n: int) -> None:
        for d in items[:n]:
            if "_derived" in d:
                dr, ds = d.pop("_derived")
            else:
                a, b = d["columns"][:2]
                dr = fr.numeric[b] - fr.numeric[a]
                ds = fs.numeric[b] - fs.numeric[a]
            dr, ds = dr[~np.isnan(dr)], ds[~np.isnan(ds)]
            d["auc"] = (_derived_auc(be, dr, ds, seed)
                        if len(dr) >= MIN_ROWS and len(ds) >= MIN_ROWS else None)
            d["best_single"] = max(singles.get(c, 0.5) for c in d["columns"])
            if d["auc"] is not None:
                d["lift"] = d["auc"] - d["best_single"]
        for d in items[n:]:
            d.pop("_derived", None)

    broken = [d for d in rels if d["holds_synthetic"] < d["holds_real"] - 0.001]
    score(broken, score_top)
    score(lin, score_top)
    score(ratios, score_top)
    score(col, score_top)
    lap("scoring", t)
    report = {
        "rows_real": real.height, "rows_synthetic": synthetic.height,
        "columns": len(common), "numeric_columns": len(fr.numeric),
        "categorical_columns": len(fr.categorical), "temporal_columns": sorted(temporal),
        "backend": be.name, "all_column_auc": all_auc,
        "gain": sorted(({"column": c, "gain_share": g, "auc": singles.get(c)}
                        for c, g in gain.items()), key=lambda d: -d["gain_share"]),
        "single_aucs": dict(sorted(singles.items(), key=lambda kv: -kv[1])),
        "pairs": pairs,
        "missingness": miss,
        "relations": {"pairwise": rels, "pairwise_broken": len(broken),
                      "linear": lin, "ratio_in_group": ratios},
        "collinear": col,
        "collinear_blocks": [{"size": len(b), "columns": b}
                             for b in _blocks([d["columns"] for d in col])],
        "timings_s": timings,
    }
    report["timings_s"]["total"] = round(time.perf_counter() - t0, 2)
    report["strongest"] = strongest(report)
    return report


def strongest(report: dict[str, Any], top: int = 8) -> list[dict[str, Any]]:
    """One ranked list over the kinds: a column by its own AUC above 0.5, a multi-column
    finding by the AUC it adds over its best column (``lift``); missingness by its AUC above
    the best single column that has missing values."""
    items: list[dict[str, Any]] = []
    for d in report["gain"][:10]:
        if d["auc"] is not None:
            items.append({"kind": "column", "columns": [d["column"]], "auc": d["auc"],
                          "effect": d["auc"] - 0.5, "gain_share": d["gain_share"]})
    for d in report["pairs"][:10]:
        items.append({"kind": "pair", "columns": d["columns"], "auc": d["auc"],
                      "effect": d["lift"]})
    rel = report["relations"]
    for d in rel["pairwise"] + rel["linear"] + rel["ratio_in_group"] + report["collinear"]:
        if d.get("lift") is not None and d["lift"] > 0:
            kind = d.get("kind", "collinear")
            items.append({"kind": kind, "columns": d["columns"][:6],
                          "n_columns": len(d["columns"]), "auc": d["auc"],
                          "effect": d["lift"]})
    m = report["missingness"]
    if m.get("columns_with_missing"):
        items.append({"kind": "missingness", "columns": [], "auc": m["auc"],
                      "effect": m["auc"] - 0.5})
    items.sort(key=lambda d: -d["effect"])
    return items[:top]


# ------------------------------------------------------------------------------- output


def _f(x: Any, nd: int = 3) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _names(cols: list[str], k: int = 4) -> str:
    s = ", ".join(cols[:k])
    return s + (f" (+{len(cols) - k})" if len(cols) > k else "")


def render(report: dict[str, Any], title: str = "Giveaways") -> str:
    r = report
    L = [f"# {title}", "",
         f"{r['rows_real']} real and {r['rows_synthetic']} generated rows, {r['columns']} "
         f"columns ({r['numeric_columns']} numeric, {r['categorical_columns']} categorical); "
         f"classifier: {r['backend']}; all-column AUC {_f(r['all_column_auc'])}; "
         f"{r['timings_s']['total']} s.", "", "## Strongest", ""]
    for d in r["strongest"]:
        L.append(f"- {d['kind']}: {_names(d['columns'])}  AUC {_f(d['auc'])}, effect "
                 f"{_f(d['effect'])}")
    L += ["", "## Columns by gain", "", "| column | gain share | single AUC |", "|---|---|---|"]
    for d in r["gain"][:12]:
        L.append(f"| {d['column']} | {_f(d['gain_share'])} | {_f(d['auc'])} |")
    L += ["", "## Pairs", "", "| pair | AUC | best single | lift |", "|---|---|---|---|"]
    for d in r["pairs"][:10]:
        L.append(f"| {' + '.join(d['columns'])} | {_f(d['auc'])} | {_f(d['best_single'])} "
                 f"| {_f(d['lift'])} |")
    m = r["missingness"]
    L += ["", "## Missingness", "",
          f"{m['columns_with_missing']} columns have missing values; pattern classifier AUC "
          f"{_f(m.get('auc'))}; {m.get('patterns_real')} patterns real, "
          f"{m.get('patterns_synthetic')} generated."]
    if m.get("largest_rate_gap"):
        g = m["largest_rate_gap"]
        L.append(f"Largest rate gap: {g['column']} {_f(g['real'])} real, "
                 f"{_f(g['synthetic'])} generated.")
    for b in m.get("blocks", [])[:6]:
        L.append(f"- block of {b['size']} ({_names(b['columns'])}): missing "
                 f"{_f(b['missing_share'])}, all-or-none {_f(b['together_real'])} real, "
                 f"{_f(b['together_synthetic'])} generated")
    rel = r["relations"]
    L += ["", "## Relations", "",
          f"{len(rel['pairwise'])} pairwise relations hold in the real rows, "
          f"{rel['pairwise_broken']} broken in generated rows; {len(rel['linear'])} linear "
          f"identities; {len(rel['ratio_in_group'])} ratios constant within groups.", "",
          "| kind | columns | holds real | holds generated | AUC | lift |",
          "|---|---|---|---|---|---|"]
    every = rel["pairwise"] + rel["linear"] + rel["ratio_in_group"]
    every = [d for d in every if d.get("auc") is not None]
    every.sort(key=lambda d: -(d.get("lift") or -1))
    for d in every[:15]:
        cols = _names(d["columns"]) + (f" by {d['group']}" if d.get("group") else "")
        L.append(f"| {d['kind']} | {cols} | {_f(d['holds_real'])} | "
                 f"{_f(d['holds_synthetic'])} | {_f(d.get('auc'))} | {_f(d.get('lift'))} |")
    L += ["", "## Near-collinear (|r| > 0.98 in real rows)", "",
          f"{len(r['collinear'])} pairs in {len(r['collinear_blocks'])} blocks "
          f"(largest {r['collinear_blocks'][0]['size'] if r['collinear_blocks'] else 0}).", "",
          "| pair | r real | r generated | residual spread ratio | AUC |", "|---|---|---|---|---|"]
    for d in r["collinear"][:10]:
        L.append(f"| {' + '.join(d['columns'])} | {_f(d['r_real'], 4)} | "
                 f"{_f(d['r_synthetic'], 4)} | {_f(d['residual_sd_ratio'], 2)} | "
                 f"{_f(d.get('auc'))} |")
    L += ["", "Timings (s): " + ", ".join(f"{k} {v}" for k, v in r["timings_s"].items()), ""]
    return "\n".join(L)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


# ------------------------------------------------------------------------------- CLI


def _safe(table_id: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9._-]+", "_", table_id)[-120:]


def _harness_scores(train: pl.DataFrame, hold: pl.DataFrame, syn: pl.DataFrame,
                    feat: list[str], threads: int) -> dict[str, Any]:
    """The development set's headline numbers for this fit, computed as ``harness.devset``
    does (same columns, conformance, classifier and seeds): the feature-column AUC and the
    privacy suite. With the same engine and seeds they equal the harness's."""
    from harness import devset
    from harness import metrics as M

    common = [c for c in train.columns if c in syn.columns]
    tr, ho = train.select(common), hold.select(common)
    sy, _ = M.conform(syn.select(common), tr)
    tr_n, ho_n, sy_n = (devset._times_as_numbers(x) for x in (tr, ho, sy))
    kinds = {c: ("numerical" if dt.is_numeric() else "categorical")
             for c, dt in tr_n.schema.items()}
    ho_pd, sy_pd = (M.to_eval_pandas(x, kinds) for x in (ho_n, sy_n))
    out: dict[str, Any] = {}
    if feat:
        fk = {c: kinds[c] for c in feat}
        det = M.detection(ho_pd[feat], sy_pd[feat], fk, devset.METRIC_SEED, threads,
                          score_columns=False)
        out["feature_detection_auc"] = det["detection_auc"]
    out.update(M.privacy_suite(sy, tr, ho, devset.METRIC_SEED))
    return out


def cmd_run(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from harness import devset
    from harness import metrics as M
    from harness.methods import ectype_fit_facts

    import ectype

    print(f"engine: {Path(ectype.__file__).parent}", flush=True)
    root = devset.data_root(args.root)
    tables = devset.select(devset.load_registry(), args.tables)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for t in tables:
        stem = out / _safe(t.id)
        hold_p, syn_p = stem.with_suffix(".holdout.parquet"), stem.with_suffix(".syn.parquet")
        info: dict[str, Any] = {"table": t.id}
        if args.reuse and hold_p.exists() and syn_p.exists():
            ho, sy = pl.read_parquet(hold_p), pl.read_parquet(syn_p)
            info.update(json.loads(stem.with_suffix(".fit.json").read_text("utf-8")))
        else:
            train, hold, _ = devset.split(root / t.path, devset.SPLIT_SEED, t.comment_prefix)
            t0 = time.perf_counter()
            fp = ectype.Profiler(**json.loads(args.profiler)).fit(train)
            info["fit_s"] = round(time.perf_counter() - t0, 2)
            info["joint_facts"] = ectype_fit_facts(fp)
            syn = ectype.Generator(fp).generate(train.height, seed=devset.GENERATE_SEED)
            roles = {c.name: str(getattr(c.role, "value", c.role)) for c in fp.manifest.columns}
            feat = [c for c in train.columns if c in syn.columns and roles.get(c) == "feature"]
            info["feature_columns"] = feat
            if args.score:
                info.update(_harness_scores(train, hold, syn, feat, args.threads))
            sy, _ = M.conform(syn.select(feat), train.select(feat))
            ho = hold.select(feat)
            ho.write_parquet(hold_p)
            sy.write_parquet(syn_p)
            if args.save_fingerprint:
                fp.save(str(stem.with_suffix(".dfp")))
            try:
                md = dict(getattr(fp.manifest, "diagnostics", None) or {})
                md.update(fp.diagnostics or {})
                info["diagnostics"] = _jsonable({k: md.get(k) for k in
                                                 ("joint", "sums", "functions", "structure")})
            except Exception:  # noqa: BLE001
                pass
            stem.with_suffix(".fit.json").write_text(json.dumps(_jsonable(info), default=str),
                                                     "utf-8")
        if not ho.columns:          # no feature column (an identifier table): nothing to read
            stem.with_suffix(".fit.json").write_text(json.dumps(_jsonable(info), default=str),
                                                     "utf-8")
            print(f"{t.id}: no feature column, fit {info.get('fit_s')} s", flush=True)
            continue
        rep = diagnose(ho, sy, seed=0, threads=args.threads)
        rep["table"] = t.id
        rep["fit_s"] = info.get("fit_s")
        stem.with_suffix(".giveaways.json").write_text(
            json.dumps(_jsonable(rep), indent=1, default=str), "utf-8")
        stem.with_suffix(".giveaways.md").write_text(render(rep, t.id), "utf-8")
        top = "; ".join(f"{d['kind']} {_names(d['columns'], 2)} {d['effect']:.3f}"
                        for d in rep["strongest"][:3])
        if info.get("feature_detection_auc") is not None:
            print(f"{t.id}: feature-column AUC {info['feature_detection_auc']:.3f}, membership "
                  f"AUC {_f(info.get('mia_auc'))}, exact matches "
                  f"{_f(info.get('exact_match_rate'), 4)}", flush=True)
        print(f"{t.id}: fit {info.get('fit_s')} s, all-column AUC "
              f"{_f(rep['all_column_auc'])}, diagnosis {rep['timings_s']['total']} s; {top}",
              flush=True)
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    real, syn = pl.read_parquet(args.real), pl.read_parquet(args.synthetic)
    rep = diagnose(real, syn, seed=args.seed, threads=args.threads, backend=args.backend)
    text = render(rep, Path(args.real).stem)
    if args.out:
        Path(args.out).write_text(json.dumps(_jsonable(rep), indent=1, default=str), "utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="development-set protocol, then the diagnosis")
    r.add_argument("--tables", nargs="+", required=True)
    r.add_argument("--out", required=True, help="output folder")
    r.add_argument("--root", default=None)
    r.add_argument("--threads", type=int, default=2)
    r.add_argument("--reuse", action="store_true", help="reuse saved holdout and rows")
    r.add_argument("--save-fingerprint", action="store_true")
    r.add_argument("--profiler", default="{}", help="Profiler keyword arguments as JSON")
    r.add_argument("--score", action="store_true",
                   help="also the harness's feature-column AUC and privacy suite")
    d = sub.add_parser("diagnose", help="diagnose two Parquet files")
    d.add_argument("--real", required=True)
    d.add_argument("--synthetic", required=True)
    d.add_argument("--out", default=None, help="JSON report")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--threads", type=int, default=2)
    d.add_argument("--backend", default="auto", choices=["auto", "lightgbm", "binned"])
    args = p.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_diagnose(args)


if __name__ == "__main__":
    raise SystemExit(main())
