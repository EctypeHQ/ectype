"""The measures of the panel benchmark (``PROTOCOL.md``, section *Measures*).

Every function takes long panels with the columns ``entity`` (text), ``period`` (``pl.Date``)
and numeric measure columns, and returns numbers only (no cell value, no entity key).
:func:`real_stats` and :func:`distances` give the statistics of a panel and their distance
to the training panel's; the detectors (:func:`row_detector`, :func:`window_detector`,
:func:`entity_detector`) import LightGBM and scikit-learn lazily, so the statistics run in
the package's own environment and the detectors in the benchmark environment.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl


@dataclass(frozen=True)
class Cadence:
    window: int  # periods in a window of the sequence-aware detector
    season: str  # the season index: weekday, week, month, quarter
    seasonal_lag: int  # the autocorrelation lag of one seasonal cycle


CADENCES = {
    "daily": Cadence(14, "weekday", 7),
    "weekly": Cadence(8, "week", 52),
    "monthly": Cadence(6, "month", 12),
    "quarterly": Cadence(4, "quarter", 4),
}
#: autocorrelation lags besides the seasonal one
LAGS = (1, 2, 3)
#: a zero run counts as an outage from this many consecutive periods
OUTAGE_RUN = 3
#: entities with fewer observed periods than this are left out of entity statistics
MIN_ENTITY_ROWS = 3
#: windows per entity at most (the sequence-aware detector)
MAX_WINDOWS_PER_ENTITY = 20
#: fewer windows (or entities) than this in a class: the detector is not scored
MIN_SAMPLES = 20
FOLDS = 5
THREADS = 3


# ------------------------------------------------------------------------------- calendar


def _f(x: Any) -> float:
    """A polars scalar (a mean, a variance) as a float; an empty result as 0."""
    return 0.0 if x is None else float(x)


def calendar(periods: pl.Series, cadence: str) -> pl.Series:
    """The possible periods of a table: every day between the first and last for a daily
    table, otherwise the distinct periods of the real table (all of them on the cadence)."""
    p = periods.drop_nulls().unique().sort()
    if cadence == "daily":
        out: pl.Series = pl.date_range(p.min(), p.max(), "1d",  # type: ignore[arg-type,assignment]
                                       eager=True)
        return out.alias("period")
    return p.alias("period")


def season_of(period: pl.Expr, season: str) -> pl.Expr:
    if season == "weekday":
        return period.dt.weekday()
    if season == "week":
        return period.dt.week().clip(1, 52)
    if season == "month":
        return period.dt.month()
    return period.dt.quarter()


def scales(train: pl.DataFrame, measures: Sequence[str]) -> dict[str, float]:
    """The scale ``s`` of the transform ``asinh(y / s)``: the median absolute non-zero value
    of the training column (1 when there is none)."""
    out = {}
    for c in measures:
        y = train[c].cast(pl.Float64).drop_nulls().to_numpy()
        y = np.abs(y[y != 0])
        out[c] = float(np.median(y)) if y.size else 1.0
    return out


def grid(df: pl.DataFrame, cal: pl.Series) -> dict[str, float]:
    """Shares of rows that repeat an (entity, period) cell and of rows whose period is not a
    possible period of the table; the entity count."""
    n = df.height
    if n == 0:
        return {"rows": 0.0, "entities": 0.0, "dup_share": math.nan,
                "impossible_share": math.nan}
    dup = df.select(pl.struct("entity", "period").is_duplicated()).to_series()
    bad = ~df["period"].is_in(cal.implode()) if df["period"].dtype == pl.Date else None
    return {"rows": float(n), "entities": float(df["entity"].n_unique()),
            "dup_share": _f(dup.mean()),
            "impossible_share": _f(bad.mean()) if bad is not None else 1.0}


def prepare(df: pl.DataFrame, cal: pl.Series, cadence: str, measures: Sequence[str],
            scale: dict[str, float]) -> pl.DataFrame:
    """One row per (entity, period) on the calendar: rows whose period is not a possible
    period are dropped, a repeated cell keeps its first row. Adds ``idx`` (the period's
    position in the calendar), ``season`` and ``u_<measure>`` = asinh(y / s)."""
    cad = CADENCES[cadence]
    idx = pl.DataFrame({"period": cal, "idx": np.arange(cal.len(), dtype=np.int64)})
    cols = [c for c in measures if c in df.columns]
    d = df.select("entity", "period", *cols).with_row_index("_r")
    if d["period"].dtype != pl.Date:
        d = d.with_columns(pl.col("period").cast(pl.Date, strict=False))
    d = d.join(idx, on="period", how="inner").sort("_r")
    d = d.unique(subset=["entity", "period"], keep="first", maintain_order=True).drop("_r")
    d = d.with_columns(season=season_of(pl.col("period"), cad.season).cast(pl.Int32),
                       **{c: pl.col(c).cast(pl.Float64) for c in cols})
    d = d.with_columns(**{f"u_{c}": (pl.col(c) / scale.get(c, 1.0)).arcsinh() for c in cols})
    return d.sort("entity", "idx")


# ---------------------------------------------------------------------------- statistics


def _entity_ok(d: pl.DataFrame) -> pl.DataFrame:
    counts = d.group_by("entity").len()
    keep = counts.filter(pl.col("len") >= MIN_ENTITY_ROWS)["entity"]
    return d.filter(pl.col("entity").is_in(keep.implode()))


def _resid(d: pl.DataFrame, c: str) -> pl.DataFrame:
    u = f"u_{c}"
    x = _entity_ok(d.select("entity", "idx", "season", u).drop_nulls(u))
    return x.with_columns(r=pl.col(u) - pl.col(u).mean().over("entity"))


def acf(d: pl.DataFrame, c: str, lag: int) -> float:
    """Pooled within-entity autocorrelation at ``lag`` periods of the transformed measure,
    entity means removed; pairs are rows exactly ``lag`` calendar periods apart."""
    x = _resid(d, c).select("entity", "idx", "r")
    pairs = x.join(x.with_columns(pl.col("idx") - lag), on=["entity", "idx"], suffix="_l")
    if pairs.height < 10:
        return math.nan
    a, b = pairs["r"].to_numpy(), pairs["r_l"].to_numpy()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else math.nan


def changes(d: pl.DataFrame, c: str) -> np.ndarray:
    """Period-over-period changes of the transformed measure within an entity (consecutive
    calendar periods only)."""
    u = f"u_{c}"
    x = d.select("entity", "idx", u).drop_nulls(u)
    pairs = x.join(x.with_columns(pl.col("idx") - 1), on=["entity", "idx"], suffix="_n")
    return (pairs[f"{u}_n"] - pairs[u]).to_numpy()


def spread(d: pl.DataFrame, c: str) -> dict[str, float]:
    """Between-entity share of variance of the transformed measure (``icc``: the variance
    of entity means over itself plus the mean within-entity variance)."""
    u = f"u_{c}"
    x = _entity_ok(d.select("entity", u).drop_nulls(u))
    g = x.group_by("entity").agg(m=pl.col(u).mean(), v=pl.col(u).var())
    if g.height < 2:
        return {"icc": math.nan, "between_sd": math.nan, "within_sd": math.nan}
    b = _f(g["m"].var())
    w = _f(g["v"].mean())
    return {"icc": b / (b + w) if b + w > 0 else math.nan, "between_sd": math.sqrt(b),
            "within_sd": math.sqrt(w)}


def entity_means(d: pl.DataFrame, c: str) -> np.ndarray:
    u = f"u_{c}"
    x = _entity_ok(d.select("entity", u).drop_nulls(u))
    return x.group_by("entity").agg(pl.col(u).mean())[u].to_numpy()


def season_profile(d: pl.DataFrame, c: str) -> tuple[dict[int, float], float]:
    """Mean residual (transformed measure minus its entity mean) by season index, centred,
    and the standard deviation of the residuals."""
    x = _resid(d, c)
    if x.height < 10:
        return {}, math.nan
    p = x.group_by("season").agg(pl.col("r").mean()).sort("season")
    vals = p["r"].to_numpy()
    vals = vals - vals.mean()
    return dict(zip(p["season"].to_list(), vals.tolist())), _f(x["r"].std())


def zero_runs(d: pl.DataFrame, c: str) -> dict[str, float]:
    """Outages: runs of at least ``OUTAGE_RUN`` consecutive periods at exactly zero. Share of
    entities with at least one, and share of rows inside one."""
    x = d.select("entity", "idx", pl.col(c)).drop_nulls(c)
    if x.height == 0:
        return {"entities": math.nan, "rows": math.nan}
    x = x.with_columns(z=pl.col(c) == 0)
    # a new run starts where the zero flag changes or the period is not the next one
    x = x.with_columns(brk=((pl.col("z") != pl.col("z").shift(1).over("entity"))
                            | (pl.col("idx").diff().over("entity") != 1)).fill_null(True))
    x = x.with_columns(run=pl.col("brk").cast(pl.Int64).cum_sum())
    runs = x.group_by("entity", "run").agg(z=pl.col("z").first(), n=pl.len())
    out = runs.filter(pl.col("z") & (pl.col("n") >= OUTAGE_RUN))
    n_ent = x["entity"].n_unique()
    return {"entities": out["entity"].n_unique() / n_ent if n_ent else math.nan,
            "rows": float(out["n"].sum()) / x.height}


def lifetimes(d: pl.DataFrame, n_cal: int) -> dict[str, Any]:
    """Per entity: lifetime (last minus first period plus one, in calendar periods), share of
    missing periods inside the lifetime; shares of entities that enter after the first
    possible period, leave before the last, or have a missing period inside."""
    g = d.group_by("entity").agg(first=pl.col("idx").min(), last=pl.col("idx").max(),
                                 n=pl.len())
    if g.height == 0:
        return {"lifetime": np.array([]), "entry": math.nan, "exit": math.nan,
                "gap_entities": math.nan, "gap_share": math.nan}
    life = (g["last"] - g["first"] + 1).to_numpy().astype(float)
    n = g["n"].to_numpy().astype(float)
    return {"lifetime": life,
            "entry": _f((g["first"] > 0).mean()),
            "exit": _f((g["last"] < n_cal - 1).mean()),
            "gap_entities": float(np.mean(n < life)),
            "gap_share": 1.0 - float(n.sum()) / float(life.sum())}


def rule_violations(df: pl.DataFrame, rules: Sequence[Any]) -> dict[str, float]:
    """Share of rows (with every column of the rule present) that break each rule."""
    out = {}
    for r in rules:
        cols = [r.lhs, *r.rhs]
        if any(c not in df.columns for c in cols):
            out[r.name] = math.nan
            continue
        x = df.select(list(dict.fromkeys(cols))).drop_nulls()
        if x.height == 0:
            out[r.name] = math.nan
            continue
        rhs = pl.sum_horizontal([pl.col(c).cast(pl.Float64) for c in r.rhs])
        lhs = pl.col(r.lhs).cast(pl.Float64)
        ok = (lhs <= rhs + 1e-9) if r.op == "<=" else ((lhs - rhs).abs() <= 1e-9)
        out[r.name] = 1.0 - _f(x.select(ok).to_series().mean())
    return out


def domain(train: pl.DataFrame, df: pl.DataFrame, measures: Sequence[str]
           ) -> dict[str, float]:
    """Broken values, as shares of rows, pooled over the measures: below zero in a column
    with no negative training value; not whole in a column of whole training values;
    outside the training column's range."""
    neg = nonwhole = outside = 0.0
    n = 0
    for c in measures:
        if c not in df.columns:
            continue
        t = train[c].cast(pl.Float64).drop_nulls().to_numpy()
        y = df[c].cast(pl.Float64).drop_nulls().to_numpy()
        if not t.size or not y.size:
            continue
        n += y.size
        if t.min() >= 0:
            neg += float((y < 0).sum())
        if np.all(np.abs(t - np.round(t)) < 1e-9):
            nonwhole += float((np.abs(y - np.round(y)) > 1e-9).sum())
        outside += float(((y < t.min()) | (y > t.max())).sum())
    if n == 0:
        return {"negative": math.nan, "nonwhole": math.nan, "outside": math.nan}
    return {"negative": neg / n, "nonwhole": nonwhole / n, "outside": outside / n}


def ks(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a[np.isfinite(a)]), np.sort(b[np.isfinite(b)])
    if not a.size or not b.size:
        return math.nan
    g = np.union1d(a, b)
    fa = np.searchsorted(a, g, side="right") / a.size
    fb = np.searchsorted(b, g, side="right") / b.size
    return float(np.max(np.abs(fa - fb)))


def real_stats(d: pl.DataFrame, measures: Sequence[str], cadence: str, n_cal: int
               ) -> dict[str, Any]:
    """Every statistic of one prepared panel (the inputs of :func:`distances`)."""
    cad = CADENCES[cadence]
    cols = [c for c in measures if f"u_{c}" in d.columns]
    lags = (*LAGS, cad.seasonal_lag)
    return {
        "measures": cols,
        "acf": {c: {lag: acf(d, c, lag) for lag in lags} for c in cols},
        "changes": {c: changes(d, c) for c in cols},
        "spread": {c: spread(d, c) for c in cols},
        "means": {c: entity_means(d, c) for c in cols},
        "season": {c: season_profile(d, c) for c in cols},
        "zeros": {c: zero_runs(d, c) for c in cols},
        "life": lifetimes(d, n_cal),
    }


def _nanmean(xs: Sequence[float]) -> float:
    a = np.asarray([x for x in xs if x is not None and np.isfinite(x)], dtype=float)
    return float(a.mean()) if a.size else math.nan


def distances(ref: dict[str, Any], other: dict[str, Any]) -> dict[str, float]:
    """Distance of each statistic of ``other`` to the training panel's (``ref``), averaged
    over the measures both have. A measure missing from ``other`` is left out here and
    counted by the column coverage."""
    cols = [c for c in ref["measures"] if c in other["measures"]]
    out: dict[str, float] = {}
    out["acf_lag1"] = _nanmean([abs(other["acf"][c][1] - ref["acf"][c][1]) for c in cols])
    out["acf_lags"] = _nanmean([abs(other["acf"][c][k] - ref["acf"][c][k])
                                for c in cols for k in ref["acf"][c]])
    out["change_ks"] = _nanmean([ks(ref["changes"][c], other["changes"][c]) for c in cols])
    med = []
    for c in cols:
        a, b = np.abs(ref["changes"][c]), np.abs(other["changes"][c])
        if a.size and b.size and np.median(a) > 0 and np.median(b) > 0:
            med.append(abs(math.log(float(np.median(b)) / float(np.median(a)))))
    out["change_size_logratio"] = _nanmean(med)
    out["icc"] = _nanmean([abs(other["spread"][c]["icc"] - ref["spread"][c]["icc"])
                           for c in cols])
    out["level_ks"] = _nanmean([ks(ref["means"][c], other["means"][c]) for c in cols])
    rms = []
    for c in cols:
        pr, sd = ref["season"][c]
        po, _ = other["season"][c]
        keys = [k for k in pr if k in po]
        if keys and sd and sd > 0:
            rms.append(math.sqrt(float(np.mean([(po[k] - pr[k]) ** 2 for k in keys]))) / sd)
        elif pr and sd and sd > 0:
            rms.append(math.sqrt(float(np.mean([v * v for v in pr.values()]))) / sd)
    out["season_rms"] = _nanmean(rms)
    out["outage_entities"] = _nanmean([abs(other["zeros"][c]["entities"]
                                           - ref["zeros"][c]["entities"]) for c in cols])
    out["outage_rows"] = _nanmean([abs(other["zeros"][c]["rows"] - ref["zeros"][c]["rows"])
                                   for c in cols])
    lr, lo = ref["life"], other["life"]
    out["lifetime_ks"] = ks(lr["lifetime"], lo["lifetime"])
    out["entry"] = abs(lo["entry"] - lr["entry"])
    out["exit"] = abs(lo["exit"] - lr["exit"])
    out["gap_share"] = abs(lo["gap_share"] - lr["gap_share"])
    return out


def summary(stats: dict[str, Any]) -> dict[str, Any]:
    """The plain values behind the distances (for the report: what the panel looks like)."""
    cols = stats["measures"]
    return {
        "acf1": {c: stats["acf"][c][1] for c in cols},
        "icc": {c: stats["spread"][c]["icc"] for c in cols},
        "change_abs_median": {c: (float(np.median(np.abs(stats["changes"][c])))
                                  if stats["changes"][c].size else math.nan) for c in cols},
        "season_strength": {c: (float(np.var(list(stats["season"][c][0].values())))
                                / stats["season"][c][1] ** 2
                                if stats["season"][c][0] and stats["season"][c][1] else
                                math.nan) for c in cols},
        "outage_entities": {c: stats["zeros"][c]["entities"] for c in cols},
        "lifetime_median": (float(np.median(stats["life"]["lifetime"]))
                            if stats["life"]["lifetime"].size else math.nan),
        "entry": stats["life"]["entry"], "exit": stats["life"]["exit"],
        "gap_share": stats["life"]["gap_share"],
    }


# ----------------------------------------------------------------------------- detectors


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC AUC by ranks (ties get their mean rank)."""
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(p.size, dtype=float)
    sp = p[order]
    i = 0
    while i < sp.size:
        j = i
        while j + 1 < sp.size and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n1 = float(y.sum())
    n0 = float(y.size - n1)
    if n0 == 0 or n1 == 0:
        return math.nan
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def _classify(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None, seed: int,
              model: str, categorical: Sequence[int] = ()) -> float:
    """Mean out-of-fold AUC over ``FOLDS`` folds (grouped when ``groups`` is given)."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    if groups is not None:
        k = int(min(FOLDS, *[len(set(groups[y == v].tolist())) for v in (0, 1)]))
        if k < 2:
            return math.nan
        splits = StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, groups)
    else:
        splits = StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(X, y)
    aucs = []
    for tr, te in splits:
        clf = _model(model, seed, categorical)
        clf.fit(X[tr], y[tr])
        aucs.append(_auc(y[te], clf.predict_proba(X[te])[:, 1]))
    return float(np.nanmean(aucs))


def _model(model: str, seed: int, categorical: Sequence[int]) -> Any:
    if model == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_jobs=THREADS, random_state=seed, verbose=-1)
    from sklearn.ensemble import HistGradientBoostingClassifier

    # the stricter detector: more trees, slower learning, larger trees, early stopping on an
    # inner validation share
    return HistGradientBoostingClassifier(
        max_iter=500, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=10,
        l2_regularization=0.0, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=30, categorical_features=list(categorical) or None,
        random_state=seed)


def encode(frames: Sequence[pl.DataFrame], cols: Sequence[str], categorical: Sequence[str]
           ) -> tuple[list[np.ndarray], list[int]]:
    """Numeric matrices for the detectors: dates as day numbers, numbers as floats (nulls as
    NaN), categories as codes over the union of levels in the frames' sorted order (a
    category with more than 250 levels is passed as a number)."""
    mats: list[list[np.ndarray]] = [[] for _ in frames]
    cat_idx: list[int] = []
    for j, c in enumerate(cols):
        if c in categorical:
            levels = sorted(set().union(*[set(f[c].cast(pl.String).fill_null("__NA__")
                                              .to_list()) for f in frames]))
            code = {v: i for i, v in enumerate(levels)}
            for m, f in zip(mats, frames):
                m.append(np.asarray([code[v] for v in f[c].cast(pl.String)
                                     .fill_null("__NA__").to_list()], dtype=float))
            if len(levels) <= 250:
                cat_idx.append(j)
        else:
            for m, f in zip(mats, frames):
                s = f[c]
                if s.dtype == pl.Date or isinstance(s.dtype, pl.Datetime):
                    s = s.cast(pl.Date).cast(pl.Int32)
                m.append(s.cast(pl.Float64).fill_nan(None).to_numpy().astype(float))
    return [np.column_stack(m) if m else np.zeros((f.height, 0))
            for m, f in zip(mats, frames)], cat_idx


def _balanced(a: np.ndarray, b: np.ndarray, n: int, seed: int
              ) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng([seed, 7])
    ia = rng.choice(a.shape[0], n, replace=False) if a.shape[0] > n else np.arange(a.shape[0])
    ib = rng.choice(b.shape[0], n, replace=False) if b.shape[0] > n else np.arange(b.shape[0])
    return ia, ib


def row_detector(train: pl.DataFrame, other: pl.DataFrame, cols: Sequence[str],
                 categorical: Sequence[str], n: int, seed: int, model: str
                 ) -> dict[str, Any]:
    """AUC of telling ``other`` rows from training rows, ``n`` rows of each (5-fold
    stratified over rows). ``model``: ``lgbm`` (LightGBM with default settings, the current
    classifier) or ``hgb`` (the stricter scikit-learn detector)."""
    n = min(n, train.height, other.height)
    if n < MIN_SAMPLES:
        return {"auc": math.nan, "n": n}
    (xt, xo), cat = encode([train, other], cols, categorical)
    it, io = _balanced(xt, xo, n, seed)
    X = np.vstack([xt[it], xo[io]])
    y = np.r_[np.zeros(it.size, dtype=int), np.ones(io.size, dtype=int)]
    return {"auc": _classify(X, y, None, seed, model, cat), "n": int(n)}


def windows(d: pl.DataFrame, measures: Sequence[str], k: int
            ) -> tuple[np.ndarray, np.ndarray]:
    """Windows of ``k`` consecutive calendar periods of one entity: non-overlapping, from the
    start of each run of consecutive periods, at most ``MAX_WINDOWS_PER_ENTITY`` per entity
    (evenly spaced over its windows). Features per measure: the ``k`` transformed values minus
    the window mean, the window mean and standard deviation; then the season and calendar
    position of the first period. Returns the features and the entity of each window (as an
    integer group)."""
    cols = [f"u_{c}" for c in measures]
    x = d.with_columns(brk=(pl.col("idx").diff().over("entity") != 1).fill_null(True))
    x = x.with_columns(run=pl.col("brk").cast(pl.Int64).cum_sum())
    x = x.with_columns(pos=pl.int_range(pl.len()).over("run"))
    x = x.with_columns(win=pl.col("pos") // k, n_run=pl.len().over("run"))
    x = x.filter((pl.col("win") + 1) * k <= pl.col("n_run"))
    if x.height == 0:
        return np.zeros((0, len(cols) * (k + 2) + 2)), np.zeros(0, dtype=int)
    x = x.with_columns(wid=pl.col("run") * 1_000_000 + pl.col("win"))
    ids = x.group_by("wid", maintain_order=True).agg(pl.col("entity").first())
    ents = ids["entity"].to_numpy()
    wids = ids["wid"].to_numpy()
    keep: list[int] = []
    for e in np.unique(ents):
        w = wids[ents == e]
        if w.size > MAX_WINDOWS_PER_ENTITY:
            w = w[np.linspace(0, w.size - 1, MAX_WINDOWS_PER_ENTITY).round().astype(int)]
        keep.extend(w.tolist())
    x = x.filter(pl.col("wid").is_in(sorted(keep))).sort("wid", "pos")
    nw = x["wid"].n_unique()
    feats = []
    for c in cols:
        v = x[c].to_numpy().reshape(nw, k)
        mean = np.nanmean(v, axis=1, keepdims=True) if v.size else v
        sd = np.nanstd(v, axis=1, keepdims=True)
        feats += [v - mean, mean, sd]
    first = x.filter(pl.col("pos") % k == 0)
    feats += [first["season"].to_numpy().astype(float)[:, None],
              first["idx"].to_numpy().astype(float)[:, None]]
    groups = first["entity"].rank("dense").to_numpy().astype(int)
    return np.hstack(feats), groups


def window_detector(train: pl.DataFrame, other: pl.DataFrame, measures: Sequence[str],
                    k: int, n: int, seed: int) -> dict[str, Any]:
    """AUC of telling ``other`` windows from training windows (LightGBM, 5 folds grouped by
    entity, so that no entity is on both sides of a fold), ``n`` windows of each at most.
    ``other`` with fewer than ``MIN_SAMPLES`` windows scores 1.0: a real panel of this
    cadence always has them."""
    xt, gt = windows(train, measures, k)
    xo, go = windows(other, measures, k)
    if xo.shape[0] < MIN_SAMPLES:
        return {"auc": 1.0, "n": int(xo.shape[0]), "note": "fewer than 20 windows"}
    n = min(n, xt.shape[0], xo.shape[0])
    it, io = _balanced(xt, xo, n, seed)
    X = np.vstack([xt[it], xo[io]])
    y = np.r_[np.zeros(it.size, dtype=int), np.ones(io.size, dtype=int)]
    g = np.r_[gt[it], go[io] + int(gt.max(initial=0)) + 1]
    return {"auc": _classify(X, y, g, seed, "lgbm"), "n": int(n)}


def entity_table(d: pl.DataFrame, measures: Sequence[str]) -> np.ndarray:
    """Per entity: observed periods, lifetime, first period, share missing inside the
    lifetime; per measure the mean and standard deviation of the transformed value, the
    lag-1 autocorrelation and mean absolute change between consecutive periods, the share of
    zeros and of empty cells."""
    aggs: list[pl.Expr] = [pl.len().cast(pl.Float64).alias("n"),
                           (pl.col("idx").max() - pl.col("idx").min() + 1)
                           .cast(pl.Float64).alias("life"),
                           pl.col("idx").min().cast(pl.Float64).alias("first")]
    x = d.with_columns(step1=(pl.col("idx").diff().over("entity") == 1))
    for c in measures:
        u = pl.col(f"u_{c}")
        du = pl.when(pl.col("step1")).then(u.diff()).otherwise(None)
        x = x.with_columns(du.over("entity").alias(f"du_{c}"),
                           (u - u.mean().over("entity")).alias(f"r_{c}"))
        r = pl.col(f"r_{c}")
        rp = pl.when(pl.col("step1")).then(r.shift(1)).otherwise(None)
        x = x.with_columns(rp.over("entity").alias(f"rp_{c}"))
        aggs += [u.mean().alias(f"m_{c}"), u.std().alias(f"s_{c}"),
                 ((r * pl.col(f"rp_{c}")).sum()
                  / ((r * r).sum() + 1e-12)).alias(f"a_{c}"),
                 pl.col(f"du_{c}").abs().mean().alias(f"d_{c}"),
                 (pl.col(c) == 0).mean().alias(f"z_{c}"),
                 pl.col(c).is_null().mean().alias(f"e_{c}")]
    g = x.group_by("entity").agg(aggs).drop("entity")
    g = g.with_columns(gap=1.0 - pl.col("n") / pl.col("life"))
    return g.cast(pl.Float64).fill_nan(None).to_numpy().astype(float)


def entity_detector(train: pl.DataFrame, other: pl.DataFrame, measures: Sequence[str],
                    seed: int) -> dict[str, Any]:
    """AUC of telling ``other`` entities from training entities by their summary features
    (LightGBM, 5-fold stratified), as many of each as the smaller side has; not scored with
    fewer than ``MIN_SAMPLES`` entities on a side."""
    xt, xo = entity_table(train, measures), entity_table(other, measures)
    n = min(xt.shape[0], xo.shape[0])
    if n < MIN_SAMPLES:
        return {"auc": math.nan, "n": int(n)}
    it, io = _balanced(xt, xo, n, seed)
    X = np.vstack([xt[it], xo[io]])
    y = np.r_[np.zeros(it.size, dtype=int), np.ones(io.size, dtype=int)]
    return {"auc": _classify(X, y, None, seed, "lgbm"), "n": int(n)}


# ------------------------------------------------------------------------------- privacy


def entity_membership(train_f: pl.DataFrame, hold_f: pl.DataFrame, syn_f: pl.DataFrame,
                      seed: int, n_perm: int = 200) -> dict[str, float]:
    """The entity membership measure of ``measure.entity_membership`` (AUC of 'closer to a
    synthetic entity means a training entity'; same standardisation and distance), with
    its null band: the 97.5% quantile of |AUC - 0.5| over ``n_perm`` permutations of the
    member labels."""
    cols = [c for c in train_f.columns if c in syn_f.columns]
    if not cols or syn_f.height == 0 or hold_f.height == 0:
        return {"auc": math.nan, "null_halfwidth": math.nan}
    allf = pl.concat([train_f.select(cols), hold_f.select(cols)])
    mu = np.asarray(allf.mean().row(0), dtype=np.float64)
    sd = np.asarray([v if v and v > 0 else 1.0 for v in allf.std().row(0)], dtype=np.float64)

    def z(df: pl.DataFrame) -> np.ndarray:
        x = df.select(cols).to_numpy().astype(np.float64)
        return np.nan_to_num((x - mu) / sd, nan=0.0)

    s = z(syn_f)

    def nearest(x: np.ndarray) -> np.ndarray:
        return np.array([float(np.min(np.sqrt(((s - row) ** 2).sum(axis=1)))) for row in x])

    dt_, dh = nearest(z(train_f)), nearest(z(hold_f))
    score = -np.r_[dt_, dh]
    y = np.r_[np.ones(dt_.size, dtype=int), np.zeros(dh.size, dtype=int)]
    auc = _auc(y, score)
    rng = np.random.default_rng([seed, 13])
    null = np.array([abs(_auc(rng.permutation(y), score) - 0.5) for _ in range(n_perm)])
    return {"auc": auc, "null_halfwidth": float(np.quantile(null, 0.975))}
