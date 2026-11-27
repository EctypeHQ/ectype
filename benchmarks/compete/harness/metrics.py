"""Neutral evaluation metrics (main venv). Ectype's own validator is never used here.

* fidelity: SDMetrics single-table QualityReport, synthetic vs the real HOLDOUT;
* detection: LightGBM real-holdout vs equal-size synthetic subsample, 5-fold CV ROC AUC;
* utility: train-on-synthetic / test-on-holdout (TSTR) vs train-on-real-train (TRTR);
* privacy: ``ectype.privacy.run_privacy_suite`` (an attack, not a validator) plus a plain
  distance-to-closest-record comparison: synthetic->train vs holdout->train.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from harness.specs import DatasetSpec

NA = "__NA__"
DETECTION_FOLDS = 5
DCR_QUERIES = 3000
DCR_TOP_LEVELS = 50


# ----------------------------------------------------------------------------- conformance


def conform(syn: pl.DataFrame, ref: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """Give the synthetic frame the real frame's columns and dtypes without changing values.

    Integral floats in an integer column become integers; non-integral values stay floats
    (a fidelity flaw the metrics should see). Strings in numeric columns are parsed; values
    that do not parse become null. Numbers in a string column become their text form.
    """
    notes: list[str] = []
    missing = [c for c in ref.columns if c not in syn.columns]
    if missing:
        raise ValueError(f"synthetic data lacks columns {missing}")
    out = []
    for c, dt in ref.schema.items():
        s = syn[c]
        if s.dtype == pl.Null:
            s = s.cast(dt)
        if dt.is_numeric():
            if s.dtype in (pl.String, pl.Categorical, pl.Enum):
                parsed = s.cast(pl.String).str.strip_chars().cast(pl.Float64, strict=False)
                bad = parsed.null_count() - s.null_count()
                if bad > 0:
                    notes.append(f"{c}: {bad} unparseable value(s) became null")
                s = parsed
            elif s.dtype == pl.Boolean:
                s = s.cast(pl.Int64)
            if s.dtype.is_float():
                s = s.fill_nan(None)
            if dt.is_integer() and s.dtype.is_float():
                nn = s.drop_nulls()
                integral = nn.len() == 0 or bool(((nn - nn.round(0)).abs() < 1e-9).all())
                fits = nn.len() == 0 or bool(nn.abs().max() < 2**62)
                if integral and fits:
                    s = s.round(0).cast(pl.Int64)
                else:
                    notes.append(f"{c}: non-integer values in an integer column kept as float")
            elif dt.is_integer():
                s = s.cast(pl.Int64)
            elif dt.is_float():
                s = s.cast(pl.Float64)
        elif dt == pl.Boolean:
            if s.dtype != pl.Boolean:
                txt = s.cast(pl.String).str.strip_chars().str.to_lowercase()
                s = (pl.when(txt.is_in(["true", "1", "1.0"])).then(True)
                     .when(txt.is_in(["false", "0", "0.0"])).then(False)
                     .otherwise(None)).alias(c)
                s = pl.select(s).to_series()
        elif dt == pl.String:
            if s.dtype.is_float():
                nn = s.drop_nulls()
                if nn.len() and bool(((nn - nn.round(0)).abs() < 1e-9).all()):
                    s = s.round(0).cast(pl.Int64)
            if s.dtype != pl.String:
                s = s.cast(pl.String)
        else:
            try:
                s = s.cast(dt)
            except Exception:  # noqa: BLE001
                notes.append(f"{c}: could not cast to {dt}")
        out.append(s.alias(c))
    return pl.DataFrame(out), notes


def eval_kinds(ref: pl.DataFrame, spec: DatasetSpec) -> dict[str, str]:
    """``categorical`` for string/boolean columns and the spec's integer-coded categories."""
    kinds = {}
    for c, dt in ref.schema.items():
        if c in spec.categorical or not dt.is_numeric():
            kinds[c] = "categorical"
        else:
            kinds[c] = "numerical"
    return kinds


def _cat_text(s: pl.Series) -> pl.Series:
    if s.dtype.is_float():
        nn = s.drop_nulls()
        if nn.len() and bool(((nn - nn.round(0)).abs() < 1e-9).all()):
            s = s.round(0).cast(pl.Int64)
    return s.cast(pl.String).fill_null(NA)


def to_eval_pandas(df: pl.DataFrame, kinds: dict[str, str]) -> pd.DataFrame:
    """Categorical columns as text (nulls -> "__NA__"), numerical as float64 with NaN."""
    cols = {}
    for c in df.columns:
        if kinds[c] == "categorical":
            cols[c] = pd.Series(_cat_text(df[c]).to_list(), dtype=object)
        else:
            cols[c] = pd.Series(df[c].cast(pl.Float64).to_numpy(), dtype="float64")
    return pd.DataFrame(cols)


def lgbm_frames(frames: list[pd.DataFrame], kinds: dict[str, str],
                columns: list[str]) -> list[pd.DataFrame]:
    """Shared encoding for LightGBM: categoricals as pandas Categorical over the union of all
    frames' levels; features renamed f0..fK (LightGBM rejects some characters in names)."""
    out = [pd.DataFrame(index=f.index) for f in frames]
    for i, c in enumerate(columns):
        name = f"f{i}"
        if kinds[c] == "categorical":
            levels = sorted(set().union(*(set(f[c].astype(str)) for f in frames)))
            dtype = pd.CategoricalDtype(levels)
            for o, f in zip(out, frames):
                o[name] = f[c].astype(str).astype(dtype)
        else:
            for o, f in zip(out, frames):
                o[name] = f[c].astype("float64")
    return out


# --------------------------------------------------------------------------------- fidelity


def quality(real: pd.DataFrame, syn: pd.DataFrame, kinds: dict[str, str]) -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from sdmetrics.reports.single_table import QualityReport

        metadata = {"columns": {c: {"sdtype": k} for c, k in kinds.items()}}
        rep = QualityReport()                      # library defaults (the ranked score)
        rep.generate(real, syn, metadata, verbose=False)
        props = rep.get_properties().set_index("Property")["Score"].to_dict()
        pairs = rep.get_details("Column Pair Trends")
        shapes = rep.get_details("Column Shapes")
        # SDMetrics >= 0.2x scores only pairs whose real association passes its thresholds
        # (the others get NaN); a second pass with thresholds 0 gives the classic all-pairs mean
        rep_all = QualityReport()
        rep_all.real_correlation_threshold = 0
        rep_all.real_association_threshold = 0
        rep_all.generate(real, syn, metadata, verbose=False)
        props_all = rep_all.get_properties().set_index("Property")["Score"].to_dict()
    n_meet = int(pd.to_numeric(pairs["Score"], errors="coerce").notna().sum())
    return {
        "quality_score": _f(rep.get_score()),
        "column_shapes": _f(props.get("Column Shapes")),
        "column_pair_trends": _f(props.get("Column Pair Trends")),
        "pair_trends_all": _f(props_all.get("Column Pair Trends")),
        "pairs_scored": n_meet,
        "pairs_total": int(len(pairs)),
        "worst_shape_column": (str(shapes.sort_values("Score").iloc[0]["Column"])
                               if len(shapes) else None),
    }


# -------------------------------------------------------------------------------- detection


def detection(real: pd.DataFrame, syn: pd.DataFrame, kinds: dict[str, str], seed: int,
              threads: int, *, all_columns: bool = False,
              score_columns: bool = True) -> dict[str, Any]:
    """Classifier AUC (mean and spread over the folds) and the columns a one-feature
    classifier separates best. ``all_columns=True`` adds ``column_aucs``: every scored column
    as ``[name, auc]``, best separated first (the development set records the whole list).
    ``score_columns=False`` skips the one-feature classifiers (no column fields)."""
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    n = min(len(real), len(syn))
    rng = np.random.default_rng([seed, 31])
    real_s = real.iloc[rng.choice(len(real), n, replace=False)] if len(real) > n else real
    syn_s = syn.iloc[rng.choice(len(syn), n, replace=False)] if len(syn) > n else syn
    cols = list(kinds)
    Xr, Xs = lgbm_frames([real_s.reset_index(drop=True), syn_s.reset_index(drop=True)],
                         kinds, cols)
    X = pd.concat([Xr, Xs], ignore_index=True)
    y = np.r_[np.zeros(len(Xr), dtype=int), np.ones(len(Xs), dtype=int)]
    aucs = []
    folds = StratifiedKFold(DETECTION_FOLDS, shuffle=True, random_state=seed)
    for tr, te in folds.split(X, y):
        clf = LGBMClassifier(n_jobs=threads if threads > 0 else -1, random_state=seed,
                             verbose=-1)
        clf.fit(X.iloc[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X.iloc[te])[:, 1]))
    out: dict[str, Any] = {
        "detection_auc": float(np.mean(aucs)), "detection_auc_sd": float(np.std(aucs)),
        "detection_n": int(n)}
    if not score_columns:
        return out
    scores = _column_scores(Xr, Xs, cols, seed, threads)
    out["detectable_columns"] = _column_text(scores)
    if all_columns:
        out["column_aucs"] = [[c, a] for a, c in scores]
    return out


def _column_text(scores: list[tuple[float, str]], top: int = 3) -> str:
    """Diagnostic only (not ranked): the ``top`` columns a one-feature LightGBM separates
    best (3-fold CV ROC AUC), e.g. ``"PAY_AMT2 0.78; PAY_AMT1 0.78; PAY_AMT3 0.77"``."""
    return "; ".join(f"{c} {a:.2f}" for a, c in scores[:top])


def _column_scores(Xr: pd.DataFrame, Xs: pd.DataFrame, cols: list[str], seed: int,
                   threads: int) -> list[tuple[float, str]]:
    """``(auc, column)`` for every column a one-feature LightGBM can be scored on (3-fold CV
    ROC AUC), best separated first."""
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import cross_val_score

    y = np.r_[np.zeros(len(Xr), dtype=int), np.ones(len(Xs), dtype=int)]
    scores = []
    for i, c in enumerate(cols):
        x = pd.concat([Xr[[f"f{i}"]], Xs[[f"f{i}"]]], ignore_index=True)
        clf = LGBMClassifier(n_estimators=50, n_jobs=threads if threads > 0 else -1,
                             random_state=seed, verbose=-1)
        try:
            auc = float(np.mean(cross_val_score(clf, x, y, cv=3, scoring="roc_auc")))
        except Exception:  # noqa: BLE001 - a constant column cannot be scored
            continue
        scores.append((auc, c))
    scores.sort(reverse=True)
    return scores


# ---------------------------------------------------------------------------------- utility


def _target_values(df: pd.DataFrame, spec: DatasetSpec, kinds: dict[str, str]
                   ) -> tuple[pd.DataFrame, np.ndarray]:
    y_raw = df[spec.target]
    if spec.task == "regression":
        y = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        keep = np.isfinite(y)
        if spec.target_transform == "log1p":
            y = np.log1p(np.clip(y, 0, None))
        return df.loc[keep].reset_index(drop=True), y[keep]
    y = y_raw.astype(str).to_numpy()
    keep = y != NA
    return df.loc[keep].reset_index(drop=True), y[keep]


def utility(fit_df: pd.DataFrame, test_df: pd.DataFrame, spec: DatasetSpec,
            kinds: dict[str, str], seed: int, threads: int) -> dict[str, Any]:
    """Train LightGBM on ``fit_df`` (synthetic or real train), score on ``test_df`` (holdout).

    Binary: ROC AUC of the positive class; multiclass: macro F1; regression: R² (on log1p
    for ``target_transform="log1p"``). Accuracy / macro F1 are also returned for classifiers.
    """
    from lightgbm import LGBMClassifier, LGBMRegressor
    from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score

    fit_df, y_fit = _target_values(fit_df, spec, kinds)
    test_df, y_test = _target_values(test_df, spec, kinds)
    feats = [c for c in kinds if c != spec.target]
    jobs = threads if threads > 0 else -1
    out: dict[str, Any] = {"n_fit": int(len(fit_df))}
    if len(fit_df) < 10:
        return {**out, "score": float("nan"), "note": "too few usable training rows"}
    Xf, Xt = lgbm_frames([fit_df, test_df], kinds, feats)
    if spec.task == "regression":
        model = LGBMRegressor(n_jobs=jobs, random_state=seed, verbose=-1)
        model.fit(Xf, y_fit)
        out["score"] = float(r2_score(y_test, model.predict(Xt)))
        out["metric"] = "R2" + (" (log1p)" if spec.target_transform == "log1p" else "")
        return out
    pos = _cat_text(pl.Series([spec.positive])).item() if spec.positive is not None else None
    classes = sorted(set(y_test))
    if spec.task == "binary":
        yf = (y_fit == pos).astype(int)
        yt = (y_test == pos).astype(int)
        out["metric"] = "ROC AUC"
        if yf.min() == yf.max():
            pred = np.full(len(yt), yf[0])
            out.update(score=0.5, f1_macro=float(f1_score(yt, pred, average="macro",
                                                          zero_division=0)),
                       accuracy=float(accuracy_score(yt, pred)),
                       note="synthetic target has a single class")
            return out
        model = LGBMClassifier(n_jobs=jobs, random_state=seed, verbose=-1)
        model.fit(Xf, yf)
        p = model.predict_proba(Xt)[:, list(model.classes_).index(1)]
        pred = (p >= 0.5).astype(int)
        out.update(score=float(roc_auc_score(yt, p)),
                   f1_macro=float(f1_score(yt, pred, average="macro", zero_division=0)),
                   accuracy=float(accuracy_score(yt, pred)))
        return out
    # multiclass: labels outside the real label set cannot be scored; drop them for training
    valid = np.isin(y_fit, classes)
    out["metric"] = "macro F1"
    if (~valid).any():
        out["note"] = f"{int((~valid).sum())} rows with labels unseen in real data dropped"
    Xf, y_fit = Xf.loc[valid].reset_index(drop=True), y_fit[valid]
    if len(set(y_fit)) < 2:
        pred = np.full(len(y_test), y_fit[0] if len(y_fit) else classes[0])
    else:
        model = LGBMClassifier(n_jobs=jobs, random_state=seed, verbose=-1)
        model.fit(Xf, y_fit)
        pred = model.predict(Xt)
    out.update(score=float(f1_score(y_test, pred, labels=classes, average="macro",
                                    zero_division=0)),
               f1_macro=float(f1_score(y_test, pred, labels=classes, average="macro",
                                       zero_division=0)),
               accuracy=float(accuracy_score(y_test, pred)))
    return out


# ---------------------------------------------------------------------------------- privacy


def privacy_suite(syn: pl.DataFrame, train: pl.DataFrame, holdout: pl.DataFrame,
                  seed: int) -> dict[str, Any]:
    from ectype.privacy import run_privacy_suite

    rep = run_privacy_suite(syn, train, holdout, seed=seed)
    d, m = rep.dcr, rep.mia
    return {
        "mia_auc": _f(m.auc), "mia_auc_lo": _f(m.auc_ci[0]), "mia_auc_hi": _f(m.auc_ci[1]),
        "mia_advantage": _f(m.advantage), "dcr_median_ratio": _f(d.median_ratio),
        "dcr_closer_share": _f(d.closer_to_train_share),
        "exact_match_rate": _f(d.exact_match_rate),
        "holdout_exact_match_rate": _f(d.holdout_exact_match_rate),
        "exact_match_excess": _f(d.excess_exact_match_rate),
        "privacy_risk": str(rep.risk_level),
    }


def _dcr_encode(frames: list[pd.DataFrame], train: pd.DataFrame,
                kinds: dict[str, str]) -> list[np.ndarray]:
    blocks: list[list[np.ndarray]] = [[] for _ in frames]
    for c, k in kinds.items():
        if k == "numerical":
            x = train[c].to_numpy(dtype=float)
            mu = float(np.nanmean(x)) if np.isfinite(x).any() else 0.0
            sd = float(np.nanstd(x)) if np.isfinite(x).any() else 1.0
            sd = sd if sd > 0 else 1.0
            has_nan = bool(any(np.isnan(f[c].to_numpy(dtype=float)).any() for f in frames))
            for b, f in zip(blocks, frames):
                v = (f[c].to_numpy(dtype=float) - mu) / sd
                nan = np.isnan(v)
                b.append(np.where(nan, 0.0, v)[:, None])
                if has_nan:
                    b.append(nan.astype(float)[:, None])
        else:
            vc = train[c].astype(str).value_counts()
            levels = list(vc.index[:DCR_TOP_LEVELS])
            for b, f in zip(blocks, frames):
                vals = f[c].astype(str).to_numpy()
                onehot = (vals[:, None] == np.array(levels, dtype=object)[None, :])
                b.append(onehot.astype(float) / math.sqrt(2.0))
    return [np.hstack(b) if b else np.zeros((len(f), 0)) for b, f in zip(blocks, frames)]


def plain_dcr(train: pd.DataFrame, holdout: pd.DataFrame, syn: pd.DataFrame,
              kinds: dict[str, str], seed: int, threads: int) -> dict[str, Any]:
    """Median Euclidean distance to the closest TRAIN row, for synthetic rows and for real
    holdout rows (standardized numerics, one-hot categories scaled so a mismatch costs 1).
    A synthetic/holdout ratio well below 1 means synthetic rows sit closer to the training
    rows than fresh real rows do (copying)."""
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng([seed, 97])
    syn_q = syn.iloc[rng.choice(len(syn), min(DCR_QUERIES, len(syn)), replace=False)]
    hold_q = holdout.iloc[rng.choice(len(holdout), min(DCR_QUERIES, len(holdout)),
                                     replace=False)]
    E_tr, E_syn, E_hold = _dcr_encode([train, syn_q, hold_q], train, kinds)
    nn = NearestNeighbors(n_neighbors=1, algorithm="brute",
                          n_jobs=threads if threads > 0 else -1).fit(E_tr)
    d_syn = nn.kneighbors(E_syn, return_distance=True)[0][:, 0]
    d_hold = nn.kneighbors(E_hold, return_distance=True)[0][:, 0]
    ms, mh = float(np.median(d_syn)), float(np.median(d_hold))
    return {"dcr_syn_train_median": ms, "dcr_hold_train_median": mh,
            "dcr_plain_ratio": (ms / mh) if mh > 0 else float("nan"),
            "dcr_syn_exact_share": float(np.mean(d_syn < 1e-9))}


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None
