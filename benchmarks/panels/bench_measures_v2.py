"""The measures that version 2 of the panel benchmark protocol adds to version 1
(``PROTOCOL-v2.md``, section 5.6; ADR-0030 sections 5 and 16): trajectory exposure,
n-gram exposure and the total per period.

They take the prepared frames of version 1 (``bench_measures.prepare``: one row per entity and
calendar period, ``idx`` the calendar position, ``u_<measure>`` = asinh(y / s)) and return
numbers only. Nothing here draws a random number except :func:`entity_subsample` (its own
generator, seeds 0 to 4), and nothing here is called before every version-1 measure of a line
is computed, so version-1 scores do not depend on this module.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

#: trajectory exposure: two entities are compared over at least this many common periods
MIN_COMMON = 20
#: n-gram exposure: periods in a k-gram, and the bins (deciles) of each measure
NGRAM_K = 3
NGRAM_QUANTILES = tuple(q / 10 for q in range(1, 10))
#: fewer k-grams (or total pairs) than this: not scored
MIN_GRAMS = 20
MIN_TOTAL_PAIRS = 10
#: the output's totals are computed on as many entities as the holdout has, in these draws
TOTAL_DRAWS = (0, 1, 2, 3, 4)


def _nanmean(xs: Sequence[float]) -> float:
    a = np.asarray([x for x in xs if x is not None and np.isfinite(x)], dtype=float)
    return float(a.mean()) if a.size else math.nan


# --------------------------------------------------------------------- trajectory exposure


def courses(d: pl.DataFrame, measures: Sequence[str], n_cal: int) -> np.ndarray:
    """Every entity's course: an array (entities, calendar periods, measures) of the
    transformed values, NaN where the entity has no value."""
    ents = d["entity"].unique().sort()
    out = np.full((ents.len(), n_cal, len(measures)), np.nan)
    if d.height == 0:
        return out
    code = d.select(pl.col("entity").replace_strict(ents, pl.int_range(ents.len(), eager=True),
                                                    return_dtype=pl.Int64))
    e = code.to_series().to_numpy()
    t = d["idx"].to_numpy().astype(np.int64)
    for j, c in enumerate(measures):
        u = f"u_{c}"
        if u in d.columns:
            out[e, t, j] = d[u].cast(pl.Float64).fill_nan(None).to_numpy().astype(float)
    return out


def nearest_two(a: np.ndarray, b: np.ndarray, exclude_self: bool = False
                ) -> tuple[np.ndarray, np.ndarray]:
    """For every course of ``a``: the smallest and second smallest RMS difference to a course
    of ``b``, over the cells both have, counting only pairs with at least ``MIN_COMMON``
    common periods (a period is common when both have a value of at least one measure).
    ``inf`` where no (or only one) course of ``b`` qualifies. ``exclude_self``: ``a`` and
    ``b`` are the same courses, and a course is not compared with itself."""
    d1 = np.full(a.shape[0], np.inf)
    d2 = np.full(a.shape[0], np.inf)
    fa = np.isfinite(a)
    a0 = np.where(fa, a, 0.0)
    for j in range(b.shape[0]):
        fb = np.isfinite(b[j])
        both = fa & fb[None, :, :]
        periods = both.any(axis=2).sum(axis=1)
        cells = both.sum(axis=(1, 2))
        diff = np.where(both, a0 - np.where(fb, b[j], 0.0)[None, :, :], 0.0)
        r = np.sqrt((diff * diff).sum(axis=(1, 2)) / np.maximum(cells, 1))
        r[periods < MIN_COMMON] = np.inf
        if exclude_self:
            r[j] = np.inf
        d2 = np.minimum(d2, np.maximum(d1, r))
        d1 = np.minimum(d1, r)
    return d1, d2


def _closer(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """1 where ``x < y``, 1/2 where they are equal, 0 otherwise."""
    return np.where(x < y, 1.0, np.where(x == y, 0.5, 0.0))


def closer_share(d_train: np.ndarray, d_h1: np.ndarray, d_h2: np.ndarray, n_hold: int
                 ) -> float:
    """Share of generated entities closer to a training entity than to any holdout entity,
    averaged over the ``n_hold`` holdout pools that leave one holdout entity out (each of
    size ``n_hold - 1``, the size of a holdout entity's own pool): the nearest holdout entity
    is left out in one pool of ``n_hold``, and the second nearest decides there."""
    if d_train.size == 0:
        return math.nan
    w = 1.0 / n_hold if n_hold > 0 else 0.0
    return float(np.mean((1.0 - w) * _closer(d_train, d_h1) + w * _closer(d_train, d_h2)))


def trajectory(train_d: pl.DataFrame, hold_d: pl.DataFrame, other_d: pl.DataFrame | None,
               measures: Sequence[str], n_cal: int) -> dict[str, Any]:
    """Trajectory exposure. With ``other_d``: for every generated entity, the RMS distance of
    its course to the nearest training entity against the nearest holdout entity (pools of
    ``n_h - 1`` holdout entities, :func:`closer_share`); ``share`` is the share closer to
    training (``share_all_holdout``: against all ``n_h`` holdout entities). Without it (the
    reference): every holdout entity against the training entities and the other holdout
    entities. An entity is scored when it has a qualifying training and a qualifying holdout
    entity; ``n`` scored of ``n_entities``."""
    ms = list(measures)
    ct, ch = courses(train_d, ms, n_cal), courses(hold_d, ms, n_cal)
    n_h = ch.shape[0]
    if other_d is None:
        a = ch
        dt_, _ = nearest_two(a, ct)
        dh1, _ = nearest_two(a, ch, exclude_self=True)
        ok = np.isfinite(dt_) & np.isfinite(dh1)
        share = float(np.mean(_closer(dt_[ok], dh1[ok]))) if ok.any() else math.nan
        literal = share
    else:
        a = courses(other_d, ms, n_cal)
        dt_, _ = nearest_two(a, ct)
        dh1, dh2 = nearest_two(a, ch)
        ok = np.isfinite(dt_) & np.isfinite(dh1)
        share = closer_share(dt_[ok], dh1[ok], dh2[ok], n_h) if ok.any() else math.nan
        literal = float(np.mean(_closer(dt_[ok], dh1[ok]))) if ok.any() else math.nan
    ratio = dt_[ok] / np.where(dh1[ok] > 0, dh1[ok], np.nan)
    ratio = np.where((dt_[ok] == 0) & (dh1[ok] == 0), 1.0, ratio)
    ratio = np.where((dt_[ok] == 0) & (dh1[ok] > 0), 0.0, ratio)
    return {"share": share, "share_all_holdout": literal, "n": int(ok.sum()),
            "n_entities": int(a.shape[0]), "holdout_pool": int(n_h - 1),
            "median_ratio": float(np.nanmedian(ratio)) if ratio.size else math.nan,
            "median_d_train": float(np.median(dt_[ok])) if ok.any() else math.nan,
            "median_d_hold": float(np.median(dh1[ok])) if ok.any() else math.nan}


# ----------------------------------------------------------------------- n-gram exposure


def ngram_cuts(train_d: pl.DataFrame, measures: Sequence[str]) -> dict[str, list[float]]:
    """The deciles of each training measure (its non-empty values): nine cut points."""
    out = {}
    for c in measures:
        y = train_d[c].cast(pl.Float64).fill_nan(None).drop_nulls().to_numpy()
        out[c] = (np.quantile(y, NGRAM_QUANTILES).tolist() if y.size
                  else [math.nan] * len(NGRAM_QUANTILES))
    return out


def grams(d: pl.DataFrame, measures: Sequence[str], cuts: dict[str, list[float]]
          ) -> pl.DataFrame:
    """Every k-gram of ``NGRAM_K`` consecutive calendar periods of one entity (overlapping),
    as ``NGRAM_K`` x measures small integer columns: the bin of each measure (0 to 9, the
    deciles of the training values) and 10 for an empty cell."""
    k = NGRAM_K
    x = d.select("entity", "idx", *measures).sort("entity", "idx")
    bins = {}
    for c in measures:
        y = x[c].cast(pl.Float64).fill_nan(None).to_numpy().astype(float)
        b = np.searchsorted(np.asarray(cuts[c], dtype=float), y, side="right").astype(np.int64)
        b[~np.isfinite(y)] = len(NGRAM_QUANTILES) + 1
        bins[f"b_{c}"] = b
    x = x.select("entity", "idx").with_columns(**{n: pl.Series(v) for n, v in bins.items()})
    cols = list(bins)
    shifted = [pl.col("idx").shift(-j).over("entity").alias(f"idx_{j}") for j in range(1, k)]
    shifted += [pl.col(c).shift(-j).over("entity").alias(f"{c}_{j}")
                for j in range(1, k) for c in cols]
    x = x.with_columns(shifted)
    ok = pl.lit(True)
    for j in range(1, k):
        ok = ok & (pl.col(f"idx_{j}") == pl.col("idx") + j)
    keep = cols + [f"{c}_{j}" for j in range(1, k) for c in cols]
    return x.filter(ok.fill_null(False)).select(keep)


def _found(train_g: pl.DataFrame, other_g: pl.DataFrame) -> tuple[float, int]:
    n = other_g.height
    if n < MIN_GRAMS:
        return math.nan, n
    hit = other_g.join(train_g.unique(), on=train_g.columns, how="semi").height
    return hit / n, n


def ngram(train_d: pl.DataFrame, other_d: pl.DataFrame, measures: Sequence[str],
          cuts: dict[str, list[float]]) -> dict[str, Any]:
    """n-gram exposure: the share of ``other``'s k-grams (joint over the measures: a period's
    symbol is the tuple of every measure's bin) found anywhere in the training panel;
    ``per_measure``: the same for each measure alone, averaged over the measures. Fewer than
    ``MIN_GRAMS`` k-grams: not scored (NaN)."""
    ms = list(measures)
    share, n = _found(grams(train_d, ms, cuts), grams(other_d, ms, cuts))
    per = [_found(grams(train_d, [c], cuts), grams(other_d, [c], cuts))[0] for c in ms]
    return {"share": share, "n": int(n), "per_measure": _nanmean(per)}


# ---------------------------------------------------------------------- period totals


def period_totals(d: pl.DataFrame, measures: Sequence[str]) -> dict[str, dict[str, float]]:
    """Per measure, the total over the panel's entities of each calendar period (a period
    where every value is empty has no total): ``step``, the median absolute change between
    consecutive calendar periods over the absolute median total, and ``acf1``, the lag-1
    autocorrelation of the total with a least-squares linear trend removed (pairs exactly one
    period apart; fewer than ``MIN_TOTAL_PAIRS``: NaN). ``n``: periods with a total."""
    out: dict[str, dict[str, float]] = {}
    for c in measures:
        if c not in d.columns:
            continue
        g = (d.select("idx", pl.col(c).cast(pl.Float64).fill_nan(None))
             .group_by("idx").agg(tot=pl.col(c).sum(), n=pl.col(c).count())
             .filter(pl.col("n") > 0).sort("idx"))
        idx = g["idx"].to_numpy().astype(float)
        tot = g["tot"].to_numpy().astype(float)
        rec = {"step": math.nan, "acf1": math.nan, "n": float(tot.size)}
        if tot.size >= 2:
            nxt = np.diff(idx) == 1
            med = abs(float(np.median(tot)))
            if nxt.any() and med > 0:
                rec["step"] = float(np.median(np.abs(np.diff(tot)[nxt]))) / med
        if tot.size >= 3:
            r = tot - np.polyval(np.polyfit(idx, tot, 1), idx)
            nxt = np.diff(idx) == 1
            a, b = r[1:][nxt], r[:-1][nxt]
            den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
            if a.size >= MIN_TOTAL_PAIRS and den > 0:
                rec["acf1"] = float((a * b).sum() / den)
        out[c] = rec
    return out


def total_distances(ref: dict[str, dict[str, float]], other: dict[str, dict[str, float]]
                    ) -> dict[str, float]:
    """Distance of ``other``'s totals to the training panel's (``ref``), averaged over the
    measures both have: ``total_change_logratio`` = |log(step / training step)| (a zero step
    on either side is left out, as version 1 leaves out a zero change size),
    ``total_acf1`` = |acf1 - training acf1|; ``total_change_absdiff`` = |step - training
    step| (recorded, not scored)."""
    cols = [c for c in ref if c in other]
    lr, ac, ad = [], [], []
    for c in cols:
        sr, so = ref[c]["step"], other[c]["step"]
        if np.isfinite(sr) and np.isfinite(so):
            ad.append(abs(so - sr))
            if sr > 0 and so > 0:
                lr.append(abs(math.log(so / sr)))
        ac.append(abs(other[c]["acf1"] - ref[c]["acf1"]))
    return {"total_change_logratio": _nanmean(lr), "total_acf1": _nanmean(ac),
            "total_change_absdiff": _nanmean(ad)}


def entity_subsample(d: pl.DataFrame, n: int, seed: int) -> pl.DataFrame:
    """``n`` of the panel's entities (sorted keys, ``numpy.random.default_rng(seed)``, without
    replacement); a panel with ``n`` entities or fewer is used whole."""
    ents = d["entity"].unique().sort()
    if ents.len() <= n:
        return d
    pick = np.random.default_rng(seed).choice(ents.len(), n, replace=False)
    return d.filter(pl.col("entity").is_in(ents.gather(np.sort(pick)).implode()))


# --------------------------------------------------------------------------- wiring


def reference_v2(train_d: pl.DataFrame, hold_d: pl.DataFrame, measures: Sequence[str],
                 n_cal: int) -> dict[str, Any]:
    """The version-2 scores of the real holdout entities against the training entities, and
    what every method is compared with."""
    ms = list(measures)
    cuts = ngram_cuts(train_d, ms)
    tt, th = period_totals(train_d, ms), period_totals(hold_d, ms)
    out = {"trajectory": trajectory(train_d, hold_d, None, ms, n_cal),
           "ngram": ngram(train_d, hold_d, ms, cuts),
           "totals_train": tt, "totals": th, "dist": total_distances(tt, th),
           "n_entities_totals": int(hold_d["entity"].n_unique())}
    return {"out": out, "train_prep": train_d, "hold_prep": hold_d, "cuts": cuts,
            "totals_train": tt, "n_hold": int(hold_d["entity"].n_unique()), "n_cal": n_cal}


def measure_v2(ref: dict[str, Any], other_d: pl.DataFrame, present: Sequence[str]
               ) -> dict[str, Any]:
    """The version-2 scores of one method's prepared output. The totals' distance is the mean
    over ``TOTAL_DRAWS`` draws of ``n_h`` of the output's entities (``dist``); on the whole
    output it is ``dist_full``."""
    ms = list(present)
    tr = trajectory(ref["train_prep"], ref["hold_prep"], other_d, ms, ref["n_cal"])
    tr["ref_share"] = ref["out"]["trajectory"]["share"]
    ng = ngram(ref["train_prep"], other_d, ms, ref["cuts"])
    ng["ref_share"] = ref["out"]["ngram"]["share"]
    ng["ref_per_measure"] = ref["out"]["ngram"]["per_measure"]
    tt = ref["totals_train"]
    draws = [total_distances(tt, period_totals(entity_subsample(other_d, ref["n_hold"], s), ms))
             for s in TOTAL_DRAWS]
    dist = {k: _nanmean([d[k] for d in draws]) for k in draws[0]}
    return {"trajectory": tr, "ngram": ng, "totals": period_totals(other_d, ms),
            "dist": dist, "dist_full": total_distances(tt, period_totals(other_d, ms)),
            "n_entities_totals": int(min(other_d["entity"].n_unique(), ref["n_hold"]))}
