"""What a flat fit loses on a panel, and what the panel path keeps (ADR-0020).

Run with the benchmark environment (``benchmarks/compete``, which has LightGBM and SDMetrics)
and this repository's ``src`` and ``benchmarks/compete`` on ``PYTHONPATH``::

    python benchmarks/panels/measure.py --data <public-data folder> --table epa-pm25 \
        --mode flat --out results.jsonl

``--mode flat`` fits ``Profiler(seed=1)`` and generates as many rows as the training table
(``Generator.generate``). ``--mode panel`` fits the suggestion the profiler makes for the
table, confirmed (``Profiler(seed=1, temporal=fp.temporal_suggestions[0])``), and generates
with ``generate_temporal(mode="resample", count_policy="natural")``: as many new entities as
the training table, with lifetimes drawn from the model.

Measures (the holdout is whole entities never seen by the fit):

* rows per entity: quantiles and the Kolmogorov-Smirnov distance;
* within-entity change from one row to the next: the pooled lag-1 autocorrelation of each
  value column (entity means removed), and the median absolute step over the column's
  standard deviation;
* attributes that stay constant within an entity: for every column that is constant on at
  least half of the real entities, the share of synthetic entities on which it is constant;
* classifier AUC (``harness.metrics.detection``) on the row columns both tables have, the
  entity key left out, against the training table and against the holdout (whose entities,
  and so many of whose labels, the model never saw); and on per-entity features (rows, and per value column the mean, the
  within-entity standard deviation and the mean absolute lag-1 difference);
* membership: ``harness.metrics.privacy_suite`` on the same row columns, and an entity-level
  distance test (the AUC of telling training entities from holdout entities by the distance
  of their features to the nearest synthetic entity; 0.5 is no signal);
* fit seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tables import TABLES, split_entities  # noqa: E402

SEED_SPLIT, SEED_FIT, SEED_GEN = 0, 1, 3
MAX_ROWS = 30_000


def _numeric_cols(df: pl.DataFrame, skip: set[str]) -> list[str]:
    return [c for c, dt in df.schema.items() if c not in skip and dt.is_numeric()
            and df[c].drop_nulls().n_unique() > 1]


def _as_eval(df: pl.DataFrame) -> pl.DataFrame:
    """Dates as day numbers, so the classifier sees them as numbers."""
    return df.with_columns([pl.col(c).cast(pl.Date).cast(pl.Int32).cast(pl.Float64)
                            for c, dt in df.schema.items()
                            if dt == pl.Date or isinstance(dt, pl.Datetime)])


def entity_features(df: pl.DataFrame, entity: str, time: str, values: list[str]
                    ) -> pl.DataFrame:
    d = df.sort([entity, time])
    aggs: list[pl.Expr] = [pl.len().cast(pl.Float64).alias("rows")]
    for c in values:
        x = pl.col(c).cast(pl.Float64)
        aggs += [x.mean().alias(f"{c}.mean"), x.std().alias(f"{c}.std"),
                 x.diff().abs().mean().alias(f"{c}.lag1")]
    return d.group_by(entity).agg(aggs).drop(entity)


def lag1(df: pl.DataFrame, entity: str, time: str, col: str) -> dict[str, float | None]:
    d = df.select(entity, time, pl.col(col).cast(pl.Float64).alias("y")).drop_nulls()
    d = d.sort([entity, time]).with_columns(
        r=pl.col("y") - pl.col("y").mean().over(entity))
    d = d.with_columns(prev=pl.col("r").shift(1).over(entity),
                       step=pl.col("y").diff().over(entity))
    pairs = d.drop_nulls(["prev"])
    if pairs.height < 10:
        return {"acf1": None, "step": None}
    r, p = pairs["r"].to_numpy(), pairs["prev"].to_numpy()
    den = float(np.sqrt((r * r).sum() * (p * p).sum()))
    sd = float(d["y"].std() or 0.0)
    return {"acf1": float((r * p).sum() / den) if den > 0 else None,
            "step": float(pairs["step"].abs().median() / sd) if sd > 0 else None}


def constant_shares(real: pl.DataFrame, syn: pl.DataFrame, entity: str, time: str
                    ) -> dict[str, Any]:
    cols = [c for c in real.columns if c in syn.columns and c not in (entity, time)]
    if not cols:
        return {"columns": 0}
    r = real.group_by(entity).agg([pl.col(c).n_unique().alias(c) for c in cols])
    s = syn.group_by(entity).agg([pl.col(c).n_unique().alias(c) for c in cols])
    out = {}
    for c in cols:
        share_real = float((r[c] == 1).mean() or 0.0)
        if share_real >= 0.5 and real[c].n_unique() > 1:
            out[c] = (round(share_real, 3), round(float((s[c] == 1).mean() or 0.0), 3))
    real_mean = float(np.mean([v[0] for v in out.values()])) if out else None
    syn_mean = float(np.mean([v[1] for v in out.values()])) if out else None
    return {"columns": len(out), "real": real_mean, "synthetic": syn_mean}


def ks(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a), np.sort(b)
    grid = np.union1d(a, b)
    fa = np.searchsorted(a, grid, side="right") / a.size
    fb = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(fa - fb)))


def entity_membership(train_f: pl.DataFrame, hold_f: pl.DataFrame, syn_f: pl.DataFrame,
                      ) -> float | None:
    """AUC of 'closer to a synthetic entity means a training entity' (0.5: no signal)."""
    cols = [c for c in train_f.columns if c in syn_f.columns]
    if not cols or syn_f.height == 0:
        return None
    allf = pl.concat([train_f.select(cols), hold_f.select(cols)])
    mu = allf.mean().row(0)
    sd = [v if v and v > 0 else 1.0 for v in allf.std().row(0)]

    def z(df: pl.DataFrame) -> np.ndarray:
        x = df.select(cols).to_numpy().astype(np.float64)
        x = (x - np.asarray(mu, dtype=np.float64)) / np.asarray(sd, dtype=np.float64)
        return np.nan_to_num(x, nan=0.0)

    s = z(syn_f)

    def nearest(x: np.ndarray) -> np.ndarray:
        return np.array([float(np.min(np.sqrt(((s - row) ** 2).sum(axis=1)))) for row in x])

    dt, dh = nearest(z(train_f)), nearest(z(hold_f))
    # AUC of the score -distance for members (train) against non-members (holdout)
    allv = np.r_[dt, dh]
    ranks = allv.argsort().argsort() + 1.0
    r_train = ranks[: dt.size]
    u = r_train.sum() - dt.size * (dt.size + 1) / 2
    return float(1.0 - u / (dt.size * dh.size))


def run(args: argparse.Namespace) -> dict[str, Any]:
    from harness import metrics as M

    import ectype
    from ectype.temporal.pipeline import generate_temporal

    if not Path(ectype.__file__).resolve().is_relative_to(
            Path(__file__).resolve().parents[2]):
        raise SystemExit(f"ectype is imported from {ectype.__file__}, not this repository")
    spec = TABLES[args.table]
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    tp, hp = cache / f"{spec.name}-train.parquet", cache / f"{spec.name}-hold.parquet"
    if not tp.exists():
        full = spec.load(Path(args.data))
        tr, ho = split_entities(full, spec.entity, SEED_SPLIT, MAX_ROWS)
        tr.write_parquet(tp)
        ho.write_parquet(hp)
    train, hold = pl.read_parquet(tp), pl.read_parquet(hp)
    e, t = spec.entity, spec.time

    t0 = time.perf_counter()
    if args.mode == "flat":
        fp = ectype.Profiler(seed=SEED_FIT).fit(train)
        fit_s = time.perf_counter() - t0
        sugg = [s.to_dict() for s in getattr(fp, "temporal_suggestions", [])]
        syn = ectype.Generator(fp).generate(train.height, seed=SEED_GEN)
    else:
        probe = ectype.Profiler(seed=SEED_FIT).fit(train)
        sugg = [s.to_dict() for s in probe.temporal_suggestions]
        if not probe.temporal_suggestions:
            raise SystemExit("no temporal suggestion for this table")
        t0 = time.perf_counter()
        fp = ectype.Profiler(seed=SEED_FIT, temporal=probe.temporal_suggestions[0]).fit(train)
        fit_s = time.perf_counter() - t0
        syn = generate_temporal(fp, mode="resample", count_policy="natural", seed=SEED_GEN)
    gen_s = time.perf_counter() - t0 - fit_s

    values = [c for c in _numeric_cols(hold, {e, t}) if c in syn.columns]
    row_cols = [c for c in hold.columns if c in syn.columns and c != e]
    out: dict[str, Any] = {"table": spec.name, "mode": args.mode,
                           "train": list(train.shape), "holdout": list(hold.shape),
                           "synthetic": list(syn.shape), "fit_s": round(fit_s, 1),
                           "generate_s": round(gen_s, 1), "suggestions": sugg,
                           "row_columns": len(row_cols), "value_columns": values}
    rr = hold.group_by(e).len()["len"].to_numpy().astype(float)
    rs = syn.group_by(e).len()["len"].to_numpy().astype(float)
    out["rows_per_entity"] = {
        "real_q10_50_90": [float(np.quantile(rr, q)) for q in (0.1, 0.5, 0.9)],
        "syn_q10_50_90": [float(np.quantile(rs, q)) for q in (0.1, 0.5, 0.9)],
        "real_entities": int(rr.size), "syn_entities": int(rs.size), "ks": ks(rr, rs)}
    out["lag1"] = {c: {"real": lag1(hold, e, t, c), "syn": lag1(syn, e, t, c)} for c in values}
    out["constant"] = constant_shares(hold, syn, e, t)

    # classifier on rows (common columns, entity key left out), against the training table
    # (the population the model saw) and against the holdout (entities it never saw)
    kinds = {c: ("numerical" if hold.schema[c].is_numeric() or hold.schema[c] == pl.Date
                 else "categorical") for c in row_cols}
    syn_ev = _as_eval(syn.select(row_cols))
    fs = entity_features(syn, e, t, values)
    fk = {c: "numerical" for c in fs.columns}
    for ref_name, ref in (("train", train), ("holdout", hold)):
        ref_ev = _as_eval(ref.select(row_cols))
        syn_c, _ = M.conform(syn_ev, ref_ev)
        det = M.detection(M.to_eval_pandas(ref_ev, kinds), M.to_eval_pandas(syn_c, kinds),
                          kinds, SEED_FIT, 2)
        out[f"row_auc_{ref_name}"] = round(det["detection_auc"], 3)
        out[f"row_giveaways_{ref_name}"] = det["detectable_columns"]
        if args.mode == "flat":
            # the same row classifier on the columns the panel path generates
            sub = [c for c in [t, *values] if c in row_cols]
            k2 = {c: kinds[c] for c in sub}
            d2 = M.detection(M.to_eval_pandas(ref_ev.select(sub), k2),
                             M.to_eval_pandas(syn_c.select(sub), k2), k2, SEED_FIT, 2)
            out[f"row_auc_panel_columns_{ref_name}"] = round(d2["detection_auc"], 3)
        # classifier on per-entity features
        fr = entity_features(ref, e, t, values)
        fd = M.detection(M.to_eval_pandas(fr, fk), M.to_eval_pandas(fs, fk), fk, SEED_FIT, 2)
        out[f"entity_auc_{ref_name}"] = round(fd["detection_auc"], 3)
        out[f"entity_auc_n_{ref_name}"] = fd["detection_n"]
        out[f"entity_giveaways_{ref_name}"] = fd["detectable_columns"]

    # membership
    priv_cols = [c for c in row_cols if c in train.columns]
    pr = M.privacy_suite(_as_eval(syn.select(priv_cols)), _as_eval(train.select(priv_cols)),
                         _as_eval(hold.select(priv_cols)), SEED_FIT)
    out["mia_auc"] = pr["mia_auc"]
    out["dcr_median_ratio"] = pr["dcr_median_ratio"]
    out["exact_match_excess"] = pr["exact_match_excess"]
    if args.mode == "flat":
        # the same attack on the columns the panel path generates
        sub = [c for c in [t, *values] if c in priv_cols]
        p2 = M.privacy_suite(_as_eval(syn.select(sub)), _as_eval(train.select(sub)),
                             _as_eval(hold.select(sub)), SEED_FIT)
        out["mia_auc_panel_columns"] = p2["mia_auc"]
    out["entity_membership_auc"] = entity_membership(entity_features(train, e, t, values),
                                                     entity_features(hold, e, t, values), fs)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="the public-data folder")
    ap.add_argument("--table", required=True, choices=sorted(TABLES))
    ap.add_argument("--mode", required=True, choices=["flat", "panel"])
    ap.add_argument("--cache", default="panel-cache", help="folder for the sampled tables")
    ap.add_argument("--out", required=True, help="JSON lines file to append the result to")
    args = ap.parse_args()
    res = run(args)
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("lag1", "suggestions")},
                     indent=1))


if __name__ == "__main__":
    main()
