"""Panel output checks on the fabricated panels of ``tests/panels/panel_tables.py`` (ADR-0026).

Fits each panel with ``Profiler(seed=1, effort="fast", temporal={...})`` (the flat model does
not take part in panel generation; ``effort="fast"`` only keeps the fit short) and generates
``generate_temporal(mode="resample", count_policy="natural")`` for seeds 0 to 4 (or
``--seeds``). Prints, per value column, the source value and the mean and range over the seeds
of:

* ``neg``: share of rows below zero;
* ``nonwhole``: share of rows that are not whole numbers (whole-number columns only);
* ``outside``: share of rows outside the source's [min, max];
* ``q01 q10 q50 q90 q99 max``: quantiles of the values;
* ``spread``: 90th over 10th percentile of the entity means (when they are all positive;
  otherwise their difference over the pooled within-entity standard deviation);
* ``cv``: median within-entity coefficient of variation (standard deviation over the absolute
  mean; for a column that changes sign, the within-entity standard deviation over the
  standard deviation of all values);
* ``step``: median absolute change from one period to the next over the entity's mean
  absolute value (the typical week-over-week change for a positive column);
* ``lag1``: pooled within-entity lag-1 autocorrelation (entity means removed);
* the grid and period totals (``shape_stats``): rows, entities, duplicate (entity, period)
  pairs, missing periods inside lifetimes, the median total per period over all entities,
  its median period-over-period change and lag-1 autocorrelation, and for a tied pair of
  columns the share of rows whose ratio leaves the source's range;
* ``maxmed``: the largest value over its entity's median (positive columns; for others the
  largest absolute deviation from the entity median over the pooled within-entity
  standard deviation).

Entities with fewer than 3 rows are left out of the entity statistics. Run from the
repository root::

    python benchmarks/panels/panel_checks.py run [--panels retail,tickets] [--seeds 5]
        [--json out.jsonl] [--season 0.3] [--label NAME]
    python benchmarks/panels/panel_checks.py report benchmarks/panels/baseline-0.1.1.jsonl \
        out.jsonl

``run`` writes one JSON line per (fixture, column, seed) with the engine version and the
commit (``column`` is ``__shape__`` for the grid and the period totals) and prints its table;
metric names are stable: add metrics, do not rename them. ``report`` prints the before/after
table of one or more such files, one column per file. ``baseline-0.1.1.jsonl`` holds the
rows of the 0.1.1 engine (seeds 0 to 4).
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "panels"))

from panel_tables import PANELS  # noqa: E402

METRICS = ("neg", "nonwhole", "outside", "q01", "q10", "q50", "q90", "q99", "max", "spread",
           "cv", "step", "lag1", "maxmed")


def column_stats(df: pl.DataFrame, entity: str, time_col: str, col: str,
                 ref: dict[str, Any] | None = None) -> dict[str, float]:
    """The measures of the module docstring for ``col``. ``ref`` (the source's stats) gives
    the range and whole-number-ness that ``outside`` and ``nonwhole`` are measured against."""
    d = (df.select(entity, time_col, pl.col(col).cast(pl.Float64).alias("y"))
         .drop_nulls().sort(entity, time_col))
    y = d["y"].to_numpy()
    out: dict[str, float] = {}
    out["neg"] = float(np.mean(y < 0)) if y.size else float("nan")
    whole = ref["_whole"] if ref is not None else bool(np.all(np.abs(y - np.round(y)) < 1e-9))
    out["_whole"] = whole
    out["nonwhole"] = (float(np.mean(np.abs(y - np.round(y)) > 1e-9)) if whole
                       else float("nan"))
    lo, hi = (ref["_min"], ref["_max"]) if ref is not None else (float(y.min()),
                                                                 float(y.max()))
    out["_min"], out["_max"] = lo, hi
    out["outside"] = float(np.mean((y < lo - 1e-9) | (y > hi + 1e-9)))
    for name, q in (("q01", 0.01), ("q10", 0.1), ("q50", 0.5), ("q90", 0.9), ("q99", 0.99)):
        out[name] = float(np.quantile(y, q))
    out["max"] = float(y.max())
    sign_changing = ref["_signed"] if ref is not None else bool(np.mean(y < 0) > 0.01)
    out["_signed"] = sign_changing
    g = (d.group_by(entity, maintain_order=True)
         .agg(n=pl.len(), mean=pl.col("y").mean(), sd=pl.col("y").std(),
              med=pl.col("y").median(), absmean=pl.col("y").abs().mean())
         .filter(pl.col("n") >= 3))
    d = d.join(g.select(entity, "mean", "med", "absmean", "sd"), on=entity)
    d = d.with_columns(r=pl.col("y") - pl.col("mean"),
                       dy=(pl.col("y") - pl.col("y").shift(1)).over(entity))
    d = d.with_columns(prev=pl.col("r").shift(1).over(entity))
    within_sd = float(np.sqrt(np.nanmean(d["r"].to_numpy() ** 2)))
    means = g["mean"].to_numpy()
    if not sign_changing and np.all(means > 0):
        out["spread"] = float(np.quantile(means, 0.9) / np.quantile(means, 0.1))
        cv = (g["sd"] / g["mean"].abs()).to_numpy()
        out["cv"] = float(np.nanmedian(cv))
        ratio = (d["y"] / d["med"]).to_numpy()
        ratio = ratio[np.isfinite(ratio) & (d["med"].to_numpy() > 0)]
        out["maxmed"] = float(np.max(ratio)) if ratio.size else float("nan")
    else:
        out["spread"] = float((np.quantile(means, 0.9) - np.quantile(means, 0.1))
                              / max(within_sd, 1e-12))
        out["cv"] = float(np.nanmedian(g["sd"].to_numpy()) / max(float(np.std(y)), 1e-12))
        dev = np.abs((d["y"] - d["med"]).to_numpy()) / max(within_sd, 1e-12)
        out["maxmed"] = float(np.max(dev))
    step = (d["dy"].abs() / d["absmean"]).to_numpy()
    step = step[np.isfinite(step)]
    out["step"] = float(np.median(step)) if step.size else float("nan")
    a, b = d["r"].to_numpy(), d["prev"].to_numpy()
    ok = np.isfinite(a) & np.isfinite(b)
    den = float(np.sqrt(np.sum(a[ok] ** 2) * np.sum(b[ok] ** 2)))
    out["lag1"] = float(np.sum(a[ok] * b[ok]) / den) if den > 0 else float("nan")
    return out


SHAPE_METRICS = ("rows", "entities", "dup_pairs", "gap_share", "tot_med", "tot_step",
                 "tot_lag1", "ratio_out")


def shape_stats(df: pl.DataFrame, entity: str, time_col: str, step_days: float,
                values: list[str], ratio: tuple[str, str] | None = None,
                ref: dict[str, Any] | None = None) -> dict[str, float]:
    """The grid and the period totals: rows, entities, duplicate (entity, period) pairs,
    missing periods inside an entity's lifetime (share of its span), and of the total of the
    first value column over all entities per period: its median, the median absolute change
    from one period to the next over the median total, and its lag-1 autocorrelation (linear
    trend removed). ``ratio`` = (numerator, denominator): the share of rows (denominator > 0)
    whose ratio is outside the source's range (``ref``)."""
    out: dict[str, float] = {"rows": float(df.height),
                             "entities": float(df[entity].n_unique())}
    out["dup_pairs"] = float(df.height - df.select(entity, time_col).unique().height)
    span = (df.group_by(entity).agg(lo=pl.col(time_col).min(), hi=pl.col(time_col).max(),
                                    n=pl.col(time_col).n_unique())
            .with_columns(span=((pl.col("hi") - pl.col("lo")).dt.total_days() / step_days
                                + 1).round()))
    out["gap_share"] = float(1.0 - span["n"].sum() / span["span"].sum())
    tot = (df.group_by(time_col).agg(pl.col(values[0]).cast(pl.Float64).sum())
           .sort(time_col)[values[0]].to_numpy())
    out["tot_med"] = float(np.median(tot))
    out["tot_step"] = float(np.median(np.abs(np.diff(tot))) / max(np.median(tot), 1e-12))
    tt = np.arange(tot.size)
    r = tot - np.polyval(np.polyfit(tt, tot, 1), tt) if tot.size > 2 else tot
    den = float(np.sqrt(np.sum(r[1:] ** 2) * np.sum(r[:-1] ** 2)))
    out["tot_lag1"] = float(np.sum(r[1:] * r[:-1]) / den) if den > 0 else float("nan")
    if ratio is not None:
        num, dnm = ratio
        d = df.filter(pl.col(dnm) > 0)
        q = (d[num].cast(pl.Float64) / d[dnm].cast(pl.Float64)).to_numpy()
        lo, hi = (ref["_rlo"], ref["_rhi"]) if ref is not None else (float(q.min()),
                                                                     float(q.max()))
        out["_rlo"], out["_rhi"] = lo, hi
        out["ratio_out"] = float(np.mean((q < lo - 1e-12) | (q > hi + 1e-12)))
    else:
        out["ratio_out"] = float("nan")
    return out


RATIOS = {"retail_tx": ("transactions", "traffic"), "branch": None}


def fit_panel(df: pl.DataFrame, time_col: str, entity: str, values: list[str],
              **fit_kwargs: Any) -> Any:
    import ectype

    return ectype.Profiler(seed=1, effort="fast", suggest_temporal=False,
                           temporal={"time_col": time_col, "entity_col": entity,
                                     "value_cols": values}, **fit_kwargs).fit(df)


def generate(fp: Any, seed: int) -> pl.DataFrame:
    """The source's shape: ``mode="resample"`` with lifetimes drawn like the source's."""
    import ectype

    return ectype.generate_temporal(fp, mode="resample", count_policy="natural", seed=seed)


def _commit() -> str:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - outside a checkout
        return "unknown"


def run(name: str, seeds: int, season: float | None, label: str) -> list[dict[str, Any]]:
    """Fit ``name`` and generate ``seeds`` panels; one row per (fixture, column, seed), with
    the source's value of every metric beside the generated one. ``column`` is
    ``"__shape__"`` for the grid and period-total metrics."""
    import ectype

    build, time_col, entity, values = PANELS[name]
    kwargs = {"season": season} if season is not None and name.startswith("retail") else {}
    df = build(0, **kwargs)
    t0 = time.perf_counter()
    fp = fit_panel(df, time_col, entity, values)
    fit_s = time.perf_counter() - t0
    src = {c: column_stats(df, entity, time_col, c) for c in values}
    times = df[time_col].unique().sort()
    step_days = float(np.median(np.diff(times.cast(pl.Int64).to_numpy())))
    ratio = RATIOS.get(name)
    src_shape = shape_stats(df, entity, time_col, step_days, values, ratio)
    rows: list[dict[str, Any]] = []
    base = {"fixture": name, "engine": ectype.__version__, "commit": label,
            "fit_seconds": round(fit_s, 2), "season": season}
    for s in range(seeds):
        sim = generate(fp, s)
        rows.append({**base, "column": "__shape__", "seed": s, "source": _clean(src_shape),
                     "generated": _clean(shape_stats(sim, entity, time_col, step_days,
                                                     values, ratio, ref=src_shape))})
        for c in values:
            rows.append({**base, "column": c, "seed": s, "source": _clean(src[c]),
                         "generated": _clean(column_stats(sim, entity, time_col, c,
                                                          ref=src[c]))})
    return rows


def load_rows(path: str) -> list[dict[str, Any]]:
    """Rows of a JSON-lines file written by ``run``. The 0.1.1 baseline of this directory
    (one row per fixture and column, the seeds as a list under ``generated``) is read too."""
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if isinstance(rec.get("generated"), list):
                for s, g in enumerate(rec["generated"]):
                    out.append({"fixture": rec["panel"], "column": rec["column"], "seed": s,
                                "commit": rec.get("commit", "0.1.1"), "source": rec["source"],
                                "generated": g})
            else:
                out.append(rec)
    return out


def report(paths: list[str]) -> None:
    """The before/after table: per fixture, column and metric, the source's value and, per
    file (labelled by its commit), the mean and range over the seeds."""
    sets = [(p, load_rows(p)) for p in paths]
    labels = [rows[0]["commit"] if rows else p for p, rows in sets]
    keys: dict[tuple[str, str], dict[str, float]] = {}
    for _, rows in sets:
        for r in rows:
            keys.setdefault((r["fixture"], r["column"]), r["source"])
    for (fx, col), src in keys.items():
        print(f"\n== {fx} / {col}")
        head = f"    {'metric':<10}{'source':>11}"
        for lb in labels:
            head += f"  {lb + ' mean [min, max]':>34}"
        print(head)
        names = SHAPE_METRICS if col == "__shape__" else METRICS
        for m in names:
            sv = float(src.get(m, float("nan")))
            line = f"    {m:<10}{_f(sv):>11}"
            shown = bool(np.isfinite(sv))
            for _, rows in sets:
                v = [float(r["generated"].get(m, float("nan"))) for r in rows
                     if r["fixture"] == fx and r["column"] == col]
                v = [x for x in v if np.isfinite(x)]
                if v:
                    shown = True
                    cell = f"{_f(float(np.mean(v)))} [{_f(min(v))}, {_f(max(v))}]"
                else:
                    cell = "-"
                line += f"  {cell:>34}"
            if shown:
                print(line)


def _clean(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _f(x: float) -> str:
    if not np.isfinite(x):
        return "nan" if np.isnan(x) else ("inf" if x > 0 else "-inf")
    a = abs(x)
    if a != 0 and (a >= 1e6 or a < 1e-3):
        return f"{x:.3g}"
    if a >= 100:
        return f"{x:,.0f}"
    return f"{x:.3f}"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("run", "report", "-h", "--help"):
        argv = ["run", *argv]
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="fit and generate; append JSON lines")
    r.add_argument("--panels", default=",".join(PANELS))
    r.add_argument("--seeds", type=int, default=5)
    r.add_argument("--season", type=float, default=None,
                   help="annual peak-to-trough of the retail panels minus one (default 0)")
    r.add_argument("--label", default=None, help="label of the rows (default: the commit)")
    r.add_argument("--json", default=None, help="append the rows to this JSON-lines file")
    rp = sub.add_parser("report", help="print the before/after table of JSON-lines files")
    rp.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "report":
        report(args.files)
        return 0
    label = args.label or _commit()
    rows: list[dict[str, Any]] = []
    for name in args.panels.split(","):
        rows += run(name.strip(), args.seeds, args.season, label)
    path = Path(args.json) if args.json else ROOT / ".work" / "panel_checks_last.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.json else "w"
    with open(path, mode, encoding="utf-8") as fh:
        for rec in rows:
            fh.write(json.dumps(rec) + "\n")
    report([str(path)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
