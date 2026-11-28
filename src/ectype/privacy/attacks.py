"""Empirical privacy attacks on synthetic tables (M29).

All attacks take Polars frames with mixed column types and share one preprocessing step
(:class:`RowEncoder`), fitted on the **train** frame only:

* numeric, boolean and temporal columns are standardized with train mean / std;
* other columns are one-hot encoded for the top-``k`` train levels that occur at least twice
  (singleton levels such as identifiers are not encoded, so they cannot act as row keys);
  one-hot entries are scaled by ``1/sqrt(2)`` so a category mismatch costs distance 1;
* nulls (and NaN) get an indicator column and the numeric value is imputed at the train mean.

Distances are Euclidean in that space, computed by chunked brute force in numpy. Every side
is subsampled to at most ``max_rows`` (default 5000) rows with a seeded stream.

The attacks are:

* :func:`nn_distance_ratio`: distance to closest record (DCR) of each synthetic row to train
  versus to an equally sized holdout sample, plus exact-match rates.
* :func:`membership_inference`: members (train) and non-members (holdout) are scored by their
  negative DCR to the synthetic sample; AUC, attacker advantage and a bootstrap CI.
* :func:`attribute_inference`: a kNN model fitted on synthetic data predicts sensitive columns
  of members and non-members from quasi-identifiers; leakage is the accuracy gap.

These are empirical attack results, not formal privacy guarantees (see :mod:`.report`).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.special import gammaln
from scipy.stats import rankdata

from ectype.privacy.report import (
    EXACT_MATCH_POWER_Z,
    EXACT_MATCH_Z,
    NULL_QUANTILE,
    AttributeInferenceResult,
    AttributeResult,
    DCRResult,
    MIAResult,
    PrivacyReport,
)
from ectype.rng import stream

MAX_ROWS = 5000
TOP_K = 20
CHUNK = 512
_ZERO = 1e-9
_EXACT_REPEATS = 20
_ONEHOT_SCALE = 1.0 / np.sqrt(2.0)

__all__ = [
    "RowEncoder",
    "attribute_inference",
    "exact_match_test",
    "membership_inference",
    "nn_distance_ratio",
    "run_privacy_suite",
]


# ---------------------------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------------------------


def _is_numeric(dtype: pl.DataType) -> bool:
    return dtype.is_numeric() or dtype == pl.Boolean or dtype.is_temporal()


def _as_float(s: pl.Series) -> np.ndarray:
    if s.dtype.is_temporal():
        s = s.to_physical()
    x = s.cast(pl.Float64).to_numpy().astype(np.float64, copy=False)
    return np.where(np.isfinite(x), x, np.nan)


def _as_str(s: pl.Series) -> np.ndarray:
    try:
        s = s.cast(pl.Utf8)
    except Exception:  # nested or exotic types
        s = pl.Series(s.name, [None if v is None else str(v) for v in s.to_list()],
                      dtype=pl.Utf8)
    return s.to_numpy()


class RowEncoder:
    """Mixed-type rows -> float matrix, fitted on train statistics (see module docstring)."""

    def __init__(self, columns: Sequence[str], top_k: int = TOP_K) -> None:
        self.columns = list(columns)
        self.top_k = int(top_k)
        self.kinds: dict[str, str] = {}
        self.stats: dict[str, tuple[float, float]] = {}
        self.levels: dict[str, np.ndarray] = {}
        self.null_indicator: dict[str, bool] = {}

    def fit(self, train: pl.DataFrame, others: Sequence[pl.DataFrame] = ()) -> RowEncoder:
        for c in self.columns:
            s = train[c]
            has_null = any(_null_mask(f[c]).any() for f in (train, *others) if c in f.columns)
            self.null_indicator[c] = bool(has_null)
            if _is_numeric(s.dtype):
                self.kinds[c] = "numeric"
                x = _as_float(s)
                x = x[~np.isnan(x)]
                mu = float(x.mean()) if x.size else 0.0
                sd = float(x.std()) if x.size > 1 else 0.0
                self.stats[c] = (mu, sd if sd > 0 else 1.0)
            else:
                self.kinds[c] = "categorical"
                v = _as_str(s)
                v = v[v != None]  # noqa: E711 (object array comparison)
                if v.size:
                    labels, counts = np.unique(v.astype(str), return_counts=True)
                    order = np.lexsort((labels, -counts))
                    keep = order[counts[order] >= 2][: self.top_k]
                    self.levels[c] = labels[keep]
                else:
                    self.levels[c] = np.array([], dtype=str)
        return self

    @property
    def width(self) -> int:
        w = 0
        for c in self.columns:
            w += 1 if self.kinds[c] == "numeric" else len(self.levels[c])
            w += int(self.null_indicator[c])
        return w

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        n = df.height
        blocks: list[np.ndarray] = []
        for c in self.columns:
            s = df[c]
            null = _null_mask(s)
            if self.kinds[c] == "numeric":
                mu, sd = self.stats[c]
                x = (_as_float(s) - mu) / sd
                x = np.where(np.isnan(x), 0.0, x)
                blocks.append(x[:, None])
            else:
                lv = self.levels[c]
                if lv.size:
                    v = _as_str(s)
                    v = np.where(null, "", v).astype(str)
                    blocks.append((v[:, None] == lv[None, :]).astype(np.float64)
                                  * _ONEHOT_SCALE)
            if self.null_indicator[c]:
                blocks.append(null.astype(np.float64)[:, None])
        if not blocks:
            return np.zeros((n, 0))
        return np.hstack(blocks)


def _null_mask(s: pl.Series) -> np.ndarray:
    m = s.is_null().to_numpy()
    if s.dtype.is_float():
        m = m | s.is_nan().fill_null(False).to_numpy()
    return np.asarray(m, dtype=bool)


def _common_columns(train: pl.DataFrame, *others: pl.DataFrame,
                    exclude: Sequence[str] = ()) -> list[str]:
    cols = [c for c in train.columns if all(c in o.columns for o in others)
            and c not in set(exclude)]
    if not cols:
        raise ValueError("train, holdout and synthetic share no columns to attack")
    return cols


def _check_nonempty(**frames: pl.DataFrame) -> None:
    for name, f in frames.items():
        if not isinstance(f, pl.DataFrame):
            raise TypeError(f"{name} must be a polars DataFrame, not {type(f).__name__}")
        if f.height == 0:
            raise ValueError(f"{name} has no rows")


def _subsample(df: pl.DataFrame, m: int, rng: np.random.Generator) -> pl.DataFrame:
    if df.height <= m:
        return df
    idx = np.sort(rng.choice(df.height, size=m, replace=False))
    return df[idx]


# ---------------------------------------------------------------------------------------------
# Nearest neighbours (chunked brute force)
# ---------------------------------------------------------------------------------------------


def _knn(a: np.ndarray, b: np.ndarray, k: int = 1, chunk: int = CHUNK
         ) -> tuple[np.ndarray, np.ndarray]:
    """k nearest rows of ``b`` for each row of ``a``: (distances, indices), sorted ascending.

    Ties are broken by the lower index in ``b`` (stable), so results are deterministic.
    """
    k = min(int(k), b.shape[0])
    na = a.shape[0]
    dist = np.empty((na, k))
    idx = np.empty((na, k), dtype=np.int64)
    if b.shape[1] == 0:
        dist[:] = 0.0
        idx[:] = np.arange(k)[None, :]
        return dist, idx
    bn = np.einsum("ij,ij->i", b, b)
    for i in range(0, na, chunk):
        x = a[i:i + chunk]
        d2 = np.einsum("ij,ij->i", x, x)[:, None] + bn[None, :] - 2.0 * (x @ b.T)
        np.maximum(d2, 0.0, out=d2)
        if k == 1:
            j = np.argmin(d2, axis=1)[:, None]
        else:
            j = np.argsort(d2, axis=1, kind="stable")[:, :k]
        dd = np.sqrt(np.take_along_axis(d2, j, axis=1))
        dd[dd < 1e-6] = 0.0          # float cancellation on exact duplicates
        dist[i:i + chunk], idx[i:i + chunk] = dd, j
    return dist, idx


def _min_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _knn(a, b, 1)[0][:, 0]


def _row_hashes(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    """One 64-bit hash per row of the raw values of ``cols``.

    Numbers (not booleans) are cast to Float64 first, so a value stored as an integer on one
    side and as a float on the other (``3`` and ``3.0``) still counts as equal; no rounding is
    applied. Everything is then cast to text, with a sentinel for nulls.
    """
    exprs = []
    for c in cols:
        e = pl.col(c)
        dt = df.schema[c]
        if dt.is_numeric() and dt != pl.Boolean:
            e = e.cast(pl.Float64, strict=False)
        exprs.append(e.cast(pl.Utf8, strict=False).fill_null("\x00<null>"))
    return df.select(exprs).hash_rows(seed=0).to_numpy()


# ---------------------------------------------------------------------------------------------
# Attacks
# ---------------------------------------------------------------------------------------------


def nn_distance_ratio(train: pl.DataFrame, holdout: pl.DataFrame, synthetic: pl.DataFrame,
                      seed: int = 0, *, max_rows: int = MAX_ROWS,
                      exclude: Sequence[str] = (), n_permutations: int = 200) -> DCRResult:
    """Distance to closest record of synthetic rows: train versus holdout.

    Train and holdout are subsampled to the same size so their DCRs are comparable. For a
    generator that does not memorize, a synthetic row is as close to holdout as to train:
    the median ratio ``DCR_train / DCR_holdout`` is about 1 and the closer-to-train share is
    about 0.5 (ties count one half). The exact-match rate compares raw values (all shared
    columns, cast to strings) of the full synthetic frame against size-matched train and
    holdout references of ``min(len(train), len(holdout))`` rows each (no ``max_rows`` cap; the
    larger side is averaged over repeated subsamples); the holdout rate is the natural
    baseline, and ``exact_match_noise`` is the one-sided 95% spread of their difference under
    no memorization. Because the size-matched train reference is a subsample when train is the
    larger side, a copied training row is found there only with probability
    ``len(holdout) / len(train)``; :func:`exact_match_test` therefore also compares the full
    frames against a permutation null (``train_match_count`` and the fields after it).

    The closer-to-train share and the median ratio also get a permutation null
    (``n_permutations`` random re-splits of the pooled train + holdout reference rows into
    two halves; see ``_dcr_null``): on small tables both drift far from 0.5 / 1 by chance, and
    the report only counts them when they are beyond the null's ``NULL_QUANTILE``.
    """
    _check_nonempty(train=train, holdout=holdout, synthetic=synthetic)
    cols = _common_columns(train, holdout, synthetic, exclude=exclude)
    m = min(train.height, holdout.height, max_rows)
    tr = _subsample(train, m, stream(seed, "privacy", "dcr", "train"))
    ho = _subsample(holdout, m, stream(seed, "privacy", "dcr", "holdout"))
    sy = _subsample(synthetic, max_rows, stream(seed, "privacy", "dcr", "synthetic"))
    enc = RowEncoder(cols).fit(train, (holdout, synthetic))
    xs = enc.transform(sy)
    x_tr, x_ho = enc.transform(tr), enc.transform(ho)
    d_tr = _min_dist(xs, x_tr)
    d_ho = _min_dist(xs, x_ho)
    closer_share, med_ratio = _dcr_stats(d_tr, d_ho)
    null_share, null_ratio = _dcr_null(xs, x_tr, x_ho, n_permutations,
                                       stream(seed, "privacy", "dcr", "perm"))

    # exact matches: train and holdout reference sets of the SAME size, so the holdout rate
    # is a fair baseline (a larger reference set covers more of a discrete domain by chance)
    m_exact = min(train.height, holdout.height)
    h_syn, h_tr, h_ho = (_row_hashes(f, cols) for f in (synthetic, train, holdout))
    exact, sd_tr = _exact_match_rate(h_syn, h_tr, m_exact,
                                     stream(seed, "privacy", "exact", "train"))
    exact_ho, sd_ho = _exact_match_rate(h_syn, h_ho, m_exact,
                                        stream(seed, "privacy", "exact", "holdout"))
    # one size-m reference draw varies by about sd; the averaged side by sd / sqrt(R)
    sd = max(sd_tr, sd_ho)
    noise = 1.645 * sd * float(np.sqrt(1.0 + 1.0 / _EXACT_REPEATS)) if sd > 0 else 0.0
    full = exact_match_test(h_syn, h_tr, h_ho)
    return DCRResult(
        median_ratio=med_ratio,
        closer_to_train_share=closer_share,
        exact_match_rate=exact,
        holdout_exact_match_rate=exact_ho,
        exact_match_noise=noise,
        median_dcr_train=float(np.median(d_tr)),
        median_dcr_holdout=float(np.median(d_ho)),
        n_reference=m,
        n_synthetic=sy.height,
        closer_share_null=null_share,
        median_ratio_null=null_ratio,
        **full,
    )


def _dcr_stats(d_tr: np.ndarray, d_ho: np.ndarray) -> tuple[float, float]:
    """(closer-to-train share with ties as one half, median of DCR_train / DCR_holdout)."""
    both_zero = (d_tr == 0) & (d_ho == 0)
    ratio = np.where(both_zero, 1.0, d_tr / np.maximum(d_ho, _ZERO))
    closer = np.where(d_tr < d_ho, 1.0, np.where(d_tr == d_ho, 0.5, 0.0))
    return float(closer.mean()), float(np.median(np.minimum(ratio, 1e6)))


#: nearest pooled reference rows kept per synthetic row for the DCR permutation null
_NULL_K = 32


def _dcr_null(xs: np.ndarray, x_tr: np.ndarray, x_ho: np.ndarray, n_perm: int,
              rng: np.random.Generator) -> tuple[float | None, float | None]:
    """Null quantiles of the DCR indicators: ``(q of closer share, 1 - q of median ratio)`` at
    ``q = NULL_QUANTILE``.

    Without memorization train and holdout rows are exchangeable, so the indicators'
    distribution is obtained by re-splitting the pooled reference rows at random into two
    halves of the original sizes. Each synthetic row keeps its ``_NULL_K`` nearest pooled rows;
    its DCR to a half is the first of those in that half (the farthest kept distance when none
    is, which only happens with probability about ``2**-_NULL_K``).
    """
    if n_perm <= 0 or len(x_tr) == 0 or len(x_ho) == 0 or len(xs) == 0:
        return None, None
    pooled = np.vstack([x_tr, x_ho])
    dist, idx = _knn(xs, pooled, _NULL_K)
    n_tr = len(x_tr)
    base = np.r_[np.ones(n_tr, dtype=bool), np.zeros(len(x_ho), dtype=bool)]
    rows = np.arange(len(xs))
    shares, ratios = np.empty(n_perm), np.empty(n_perm)
    for b in range(n_perm):
        lab = rng.permutation(base)[idx]            # True: neighbour falls in the "train" half
        has_t, has_h = lab.any(axis=1), (~lab).any(axis=1)
        d_t = np.where(has_t, dist[rows, np.argmax(lab, axis=1)], dist[:, -1])
        d_h = np.where(has_h, dist[rows, np.argmax(~lab, axis=1)], dist[:, -1])
        shares[b], ratios[b] = _dcr_stats(d_t, d_h)
    return (float(np.quantile(shares, NULL_QUANTILE)),
            float(np.quantile(ratios, 1.0 - NULL_QUANTILE)))


def _exact_match_rate(h_syn: np.ndarray, h_ref: np.ndarray, m: int,
                      rng: np.random.Generator) -> tuple[float, float]:
    """Share of synthetic row hashes found among ``m`` reference rows: (mean, sd).

    A reference set larger than ``m`` is subsampled ``_EXACT_REPEATS`` times without
    replacement; the mean rate and its spread across subsamples are returned. A reference
    set of exactly ``m`` rows is used whole (sd 0).
    """
    if len(h_ref) <= m:
        return float(np.isin(h_syn, h_ref).mean()), 0.0
    rates = np.array([np.isin(h_syn, h_ref[rng.choice(len(h_ref), size=m, replace=False)]).mean()
                      for _ in range(_EXACT_REPEATS)])
    return float(rates.mean()), float(rates.std(ddof=1))


def exact_match_test(h_syn: np.ndarray, h_tr: np.ndarray, h_ho: np.ndarray
                     ) -> dict[str, Any]:
    """Exact copies of training rows on the full frames, against what chance explains.

    ``h_*`` are row hashes (see ``_row_hashes``). Every synthetic row is compared with every
    train row and every holdout row (no subsampling, so rare copies are not diluted). The
    reference for chance is a permutation null: if the generator does not copy, the synthetic
    rows do not depend on which of the pooled real rows (train plus holdout) went to train, so a
    synthetic row whose value occurs ``k`` times among the ``N`` pooled rows matches a train row
    with probability ``1 - C(n_holdout, k) / C(N, k)``. Summing over synthetic rows gives the
    expected number of train matches; its variance is bounded by the sum of the per-value
    Bernoulli variances (the indicators of disjoint label sets are negatively associated under a
    fixed-size split), so the z score is conservative.

    Also returns the smallest copy rate detected with about 90% probability at this sample
    size (one-sided test at ``EXACT_MATCH_P``), for copies of rows that occur once among the
    real rows.
    """
    n_tr, n_ho = len(h_tr), len(h_ho)
    n_pool = n_tr + n_ho
    n_syn = len(h_syn)
    out: dict[str, Any] = {"n_synthetic_exact": n_syn, "n_train_exact": n_tr,
                           "n_holdout_exact": n_ho, "train_match_count": 0,
                           "holdout_match_count": 0, "train_match_expected": 0.0,
                           "train_match_sd": 0.0, "exact_match_detectable_rate": None}
    if n_syn == 0 or n_tr == 0 or n_ho == 0:
        return out
    pool_vals, pool_counts = np.unique(np.concatenate([h_tr, h_ho]), return_counts=True)
    syn_vals, syn_counts = np.unique(h_syn, return_counts=True)
    pos = np.clip(np.searchsorted(pool_vals, syn_vals), 0, len(pool_vals) - 1)
    k = np.where(pool_vals[pos] == syn_vals, pool_counts[pos], 0).astype(np.float64)
    # P(none of the k pooled copies is in train) = C(n_ho, k) / C(N, k)
    with np.errstate(invalid="ignore"):
        log_none = (gammaln(n_ho + 1) - gammaln(np.maximum(n_ho - k, 0) + 1)
                    - gammaln(n_pool + 1) + gammaln(n_pool - k + 1))
    p_none = np.where(k > n_ho, 0.0, np.exp(log_none))
    p = np.where(k > 0, 1.0 - p_none, 0.0)
    w = syn_counts.astype(np.float64)
    in_tr = np.isin(syn_vals, h_tr)
    in_ho = np.isin(syn_vals, h_ho)
    out["train_match_count"] = int(w[in_tr].sum())
    out["holdout_match_count"] = int(w[in_ho].sum())
    out["train_match_expected"] = float((w * p).sum())
    var0 = float((w * w * p * (1.0 - p)).sum())
    out["train_match_sd"] = float(np.sqrt(var0))
    # copies of rows unique among the pooled rows: each adds q = n_ho / N to the expected
    # excess and q (1 - q) to its variance; solve c q = (z_test + z_power) sqrt(var0 + c q (1-q))
    q = n_ho / n_pool
    b = (EXACT_MATCH_Z + EXACT_MATCH_POWER_Z) ** 2
    c = (b * q * (1 - q) + np.sqrt((b * q * (1 - q)) ** 2 + 4 * q * q * b * var0)) / (2 * q * q)
    out["exact_match_detectable_rate"] = float(min(1.0, c / n_syn))
    return out


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC = P(score_pos > score_neg) + 1/2 P(tie)."""
    r = rankdata(np.concatenate([pos, neg]))
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _advantage(pos: np.ndarray, neg: np.ndarray) -> float:
    """max over thresholds of TPR - FPR (the attacker's membership advantage)."""
    s = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    last = np.r_[np.diff(s) != 0, True]           # cut only between distinct scores
    tpr = np.cumsum(y)[last] / len(pos)
    fpr = np.cumsum(1.0 - y)[last] / len(neg)
    return float(max(0.0, np.max(tpr - fpr)))


def membership_inference(train: pl.DataFrame, holdout: pl.DataFrame, synthetic: pl.DataFrame,
                         seed: int = 0, *, max_rows: int = MAX_ROWS, n_bootstrap: int = 200,
                         exclude: Sequence[str] = ()) -> MIAResult:
    """Distance-based membership inference.

    Candidates are an equal number of train records (members) and holdout records
    (non-members); each is scored by ``-DCR`` to the synthetic sample (closer = more likely a
    member). Reports the ROC AUC (0.5 = no better than chance), the advantage
    ``max(TPR - FPR)``, a stratified bootstrap 95% CI of the AUC and the 95th percentile of
    the advantage under a label-permutation null (``n_bootstrap`` permutations).
    """
    _check_nonempty(train=train, holdout=holdout, synthetic=synthetic)
    cols = _common_columns(train, holdout, synthetic, exclude=exclude)
    m = min(train.height, holdout.height, max_rows)
    tr = _subsample(train, m, stream(seed, "privacy", "mia", "train"))
    ho = _subsample(holdout, m, stream(seed, "privacy", "mia", "holdout"))
    sy = _subsample(synthetic, max_rows, stream(seed, "privacy", "mia", "synthetic"))
    enc = RowEncoder(cols).fit(train, (holdout, synthetic))
    xs = enc.transform(sy)
    pos = -_min_dist(enc.transform(tr), xs)
    neg = -_min_dist(enc.transform(ho), xs)
    auc = _auc(pos, neg)
    rng = stream(seed, "privacy", "mia", "bootstrap")
    boots = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        ip = rng.integers(0, len(pos), len(pos))
        ineg = rng.integers(0, len(neg), len(neg))
        boots[b] = _auc(pos[ip], neg[ineg])
    ci = ((float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))
          if n_bootstrap > 0 else (auc, auc))
    null = _mia_null(pos, neg, n_bootstrap, stream(seed, "privacy", "mia", "perm"))
    return MIAResult(auc=auc, advantage=_advantage(pos, neg), auc_ci=ci, n_members=len(pos),
                     n_nonmembers=len(neg), n_bootstrap=int(n_bootstrap),
                     advantage_null_q95=null[0], advantage_null=null[1], auc_null=null[2])


def _mia_null(pos: np.ndarray, neg: np.ndarray, n_perm: int, rng: np.random.Generator
              ) -> tuple[float | None, float | None, float | None]:
    """Label-permutation null of the MIA indicators (member labels shuffled):
    ``(advantage q95, advantage q, AUC q)`` at ``q = NULL_QUANTILE``.

    The maximum of ``TPR - FPR`` over thresholds is biased upward on small samples (about
    ``1.36 / sqrt(n/2)`` for two samples of ``n/2`` even without any leakage), so the advantage
    indicator is only meaningful when it exceeds its null quantile; likewise the AUC.
    """
    if n_perm <= 0 or len(pos) == 0 or len(neg) == 0:
        return None, None, None
    s = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(-s, kind="stable")
    last = np.r_[np.diff(s[order]) != 0, True]
    r = rankdata(s)
    n1, n0 = len(pos), len(neg)
    adv, auc = np.empty(n_perm), np.empty(n_perm)
    for b in range(n_perm):
        yp = rng.permutation(y)
        ys = yp[order]
        tpr = np.cumsum(ys)[last] / n1
        fpr = np.cumsum(1.0 - ys)[last] / n0
        adv[b] = max(0.0, float(np.max(tpr - fpr)))
        auc[b] = (r[yp == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return (float(np.quantile(adv, 0.95)), float(np.quantile(adv, NULL_QUANTILE)),
            float(np.quantile(auc, NULL_QUANTILE)))


def _attribute_one(train: pl.DataFrame, tr: pl.DataFrame, ho: pl.DataFrame, sy: pl.DataFrame,
                   target: str, qids: list[str], k: int) -> AttributeResult | str:
    sy = sy.filter(~pl.Series(_null_mask(sy[target])))
    tr = tr.filter(~pl.Series(_null_mask(tr[target])))
    ho = ho.filter(~pl.Series(_null_mask(ho[target])))
    if sy.height == 0 or tr.height == 0 or ho.height == 0:
        return "no non-null values"
    enc = RowEncoder(qids).fit(train, (sy, ho))
    xs = enc.transform(sy)
    _, i_tr = _knn(enc.transform(tr), xs, k)
    _, i_ho = _knn(enc.transform(ho), xs, k)
    numeric = _is_numeric(train[target].dtype) and train[target].dtype != pl.Boolean
    if numeric:
        y_sy, y_tr, y_ho = (_as_float(f[target]) for f in (sy, tr, ho))
        ref = _as_float(train[target])
        sd = float(np.nanstd(ref)) if np.isfinite(ref).sum() > 1 else 0.0
        tol = 0.1 * sd if sd > 0 else _ZERO

        def hits(idx: np.ndarray, y: np.ndarray) -> float:
            return float((np.abs(y_sy[idx].mean(axis=1) - y) <= tol).mean())

        base = float((np.abs(np.nanmean(y_sy) - y_ho) <= tol).mean())
        return AttributeResult(target, "numeric", qids, hits(i_tr, y_tr), hits(i_ho, y_ho),
                               base, tr.height, ho.height, tolerance=tol)
    y_sy, y_tr, y_ho = (_as_str(f[target]).astype(str) for f in (sy, tr, ho))

    def vote(idx: np.ndarray) -> np.ndarray:
        if idx.shape[1] == 1:
            return y_sy[idx[:, 0]]
        out = np.empty(idx.shape[0], dtype=object)
        for r, row in enumerate(idx):
            labels = y_sy[row]
            uniq, first, cnt = np.unique(labels, return_index=True, return_counts=True)
            best = np.lexsort((first, -cnt))[0]       # most votes, then nearest
            out[r] = uniq[best]
        return out.astype(str)

    lab, cnt = np.unique(y_sy, return_counts=True)
    majority = lab[np.lexsort((lab, -cnt))[0]]
    return AttributeResult(target, "categorical", qids, float((vote(i_tr) == y_tr).mean()),
                           float((vote(i_ho) == y_ho).mean()), float((y_ho == majority).mean()),
                           tr.height, ho.height)


def attribute_inference(train: pl.DataFrame, holdout: pl.DataFrame, synthetic: pl.DataFrame,
                        sensitive: list[str], quasi_ids: list[str] | None = None,
                        seed: int = 0, *, k: int = 1, max_rows: int = MAX_ROWS,
                        exclude: Sequence[str] = ()) -> AttributeInferenceResult:
    """Nearest-neighbour attribute inference of each ``sensitive`` column.

    The attacker fits a kNN classifier (categorical/boolean target, majority vote) or regressor
    (numeric/temporal target, neighbour mean) on the synthetic rows, mapping quasi-identifiers
    (default: every other shared column) to the sensitive column, and predicts it for train
    members and holdout non-members. Numeric "accuracy" is the share of predictions within
    ``0.1 x train std`` of the truth. Leakage is ``member - non-member`` accuracy; the
    baseline is the synthetic majority class / mean evaluated on non-members.
    """
    _check_nonempty(train=train, holdout=holdout, synthetic=synthetic)
    cols = _common_columns(train, holdout, synthetic, exclude=exclude)
    m = min(train.height, holdout.height, max_rows)
    tr = _subsample(train, m, stream(seed, "privacy", "attr", "train"))
    ho = _subsample(holdout, m, stream(seed, "privacy", "attr", "holdout"))
    sy = _subsample(synthetic, max_rows, stream(seed, "privacy", "attr", "synthetic"))
    out = AttributeInferenceResult()
    for target in sensitive:
        if target not in cols:
            out.skipped[target] = "column not present in all frames"
            continue
        qids = ([q for q in quasi_ids if q in cols and q != target] if quasi_ids is not None
                else [c for c in cols if c != target])
        if not qids:
            out.skipped[target] = "no quasi-identifiers"
            continue
        r = _attribute_one(train, tr, ho, sy, target, qids, k)
        if isinstance(r, str):
            out.skipped[target] = r
        else:
            out.results.append(r)
    return out


# ---------------------------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------------------------


def _resolve_synthetic(src: Any, n: int, seed: int
                       ) -> tuple[pl.DataFrame, list[str], list[str], list[str]]:
    """(synthetic frame, columns to exclude, notes, pseudonymised columns among the excluded)
    from a frame, Generator or fingerprint."""
    if isinstance(src, pl.DataFrame):
        return src, [], ["synthetic data supplied directly"], []
    from ectype.fingerprint.core import Fingerprint
    from ectype.generation.generator import Generator
    from ectype.types import Role

    if isinstance(src, Generator):
        gen = src
    elif isinstance(src, Fingerprint | str | Path):
        gen = Generator.from_fingerprint(src)
    else:
        raise TypeError("run_privacy_suite needs a Fingerprint, Generator, path or a polars "
                        f"DataFrame of synthetic rows, not {type(src).__name__}")
    syn = gen.generate(n, seed=seed)
    cols = gen.fingerprint.manifest.columns
    exclude = [c.name for c in cols
               if c.role in (Role.IDENTIFIER, Role.EXCLUDED, Role.REFERENCE)]
    notes = [f"generated {n} synthetic rows with seed {seed}"]
    if exclude:
        notes.append(f"identifier, reference-key and excluded columns not attacked "
                     f"(regenerated): {exclude}")
    pseudonyms = [c.name for c in cols if c.role == Role.PSEUDONYM]
    if pseudonyms:
        # tokens never equal a source label: leaving the column in would add the same
        # mismatch to every train and holdout distance and dilute the other columns' signal
        notes.append(f"pseudonymised columns not attacked (synthetic rows carry stand-in "
                     f"tokens, never source values): {pseudonyms}")
    return syn, exclude + pseudonyms, notes, pseudonyms


def run_privacy_suite(fp_or_generator: Any, train: pl.DataFrame, holdout: pl.DataFrame, *,
                      sensitive: list[str] | None = None, quasi_ids: list[str] | None = None,
                      n_synthetic: int | None = None, seed: int = 0,
                      max_rows: int = MAX_ROWS, n_bootstrap: int = 200,
                      exclude: Sequence[str] = ()) -> PrivacyReport:
    """Run every attack and return a :class:`PrivacyReport`.

    ``fp_or_generator`` is a Fingerprint, a path to a ``.dfp``, a Generator, or an already
    generated synthetic DataFrame. When synthetic data has to be generated, ``n_synthetic``
    defaults to ``train.height``. Attribute inference runs only when ``sensitive`` is given.
    ``train`` must be the data the fingerprint was fitted on and ``holdout`` rows drawn from
    the same population but never seen by the fit.

    Identifier and excluded columns are left out (they are regenerated or absent), and so are
    pseudonymised columns: their synthetic values are stand-in tokens that never equal a source
    value, so they cannot match a real row and would only dilute the distances. The report's
    notes list the columns left out. When synthetic rows are passed directly, name such columns
    in ``exclude``.
    """
    _check_nonempty(train=train, holdout=holdout)
    n = int(n_synthetic) if n_synthetic is not None else train.height
    syn, auto_excl, notes, pseudonyms = _resolve_synthetic(fp_or_generator, n, seed)
    excl = [*exclude, *auto_excl]
    cols = _common_columns(train, holdout, syn, exclude=excl)
    dcr = nn_distance_ratio(train, holdout, syn, seed, max_rows=max_rows, exclude=excl,
                            n_permutations=n_bootstrap)
    mia = membership_inference(train, holdout, syn, seed, max_rows=max_rows,
                               n_bootstrap=n_bootstrap, exclude=excl)
    attr = None
    if sensitive:
        attr = attribute_inference(train, holdout, syn, list(sensitive), quasi_ids, seed,
                                   max_rows=max_rows, exclude=excl)
        for col in pseudonyms:
            if col in attr.skipped:
                attr.skipped[col] = ("pseudonymised column: synthetic rows carry stand-in "
                                     "tokens, so no source value can be inferred from them")
    else:
        notes.append("attribute inference not run: no sensitive columns given")
    if train.height > max_rows or holdout.height > max_rows or syn.height > max_rows:
        notes.append(f"frames subsampled to at most {max_rows} rows per side")
    return PrivacyReport(dcr=dcr, mia=mia, attribute=attr, seed=seed, n_train=train.height,
                         n_holdout=holdout.height, n_synthetic=syn.height, columns=cols,
                         notes=notes)
