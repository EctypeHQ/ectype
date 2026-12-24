"""Measurements of the grid-then-fill prototype (ADR-0030), fabricated panels only.

For each fixture: the source, the 0.2 panel model (``02``, as ``panel_checks.py`` fits it) and
the prototype variants (``F0``, ``F1``, ``F2``, ``F3``, ``F2n``; see ``gridfill.py``), each
fitted once (fit seed 1) and generated for seeds 0 to ``--seeds - 1`` in the source's shape.
Measures: ``panel_checks.column_stats`` and ``shape_stats`` (ADR-0026's measures), and the
extra measures of :func:`extra_stats` (entity identity over time, zeros and outage runs,
partial weeks, categorical columns, two kinds of entity). One JSON line per (fixture,
method, column, seed) in ``--json`` (default ``.work/gridfill/results.jsonl``).

    python benchmarks/panels/gridfill_proto/run_proto.py run --fixtures retail --methods F2 --seeds 5
    python benchmarks/panels/gridfill_proto/run_proto.py report .work/gridfill/results.jsonl
    python benchmarks/panels/gridfill_proto/run_proto.py runaway --fixtures retail --methods F2,F3 --seeds 20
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "benchmarks" / "panels"))
sys.path.insert(0, str(ROOT / "tests" / "panels"))

import gridfill  # noqa: E402
from panel_checks import RATIOS, column_stats, shape_stats  # noqa: E402
from panel_tables import PANELS  # noqa: E402
from proto_tables import PROTO_PANELS  # noqa: E402

FIXTURES: dict[str, tuple[Any, str, str, list[str], list[str]]] = {
    **{k: (b, t, e, v, []) for k, (b, t, e, v) in PANELS.items()}, **PROTO_PANELS}
METHODS = ("02", *gridfill.VARIANTS)
#: two_kind: entity means between the kinds (sales between these) belong to neither kind
BETWEEN = (2_000.0, 10_000.0)


def _log(y: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(y, 0.0))


def extra_stats(df: pl.DataFrame, entity: str, time_col: str, col: str, positive: bool,
                ref: dict[str, Any] | None = None) -> dict[str, Any]:
    """Measures the ADR-0026 script does not have.

    Numeric columns: ``level_ks`` (KS distance of the entity means on the log scale, against
    ``ref``), ``persist`` (correlation over entities of the mean of the first and second half
    of the entity's periods; entities with 20 or more), ``drift_sd`` (standard deviation over
    entities of the mean of the last quarter of its periods minus the first), ``sd_q1`` /
    ``sd_q4`` (standard deviation of entity means in the first and last quarter of the
    window), ``zero_share``, ``zero_after_zero`` (share of zero rows whose previous period is
    zero), ``outage_rows`` (share of rows in runs of 3 or more zero periods), ``between``
    (two_kind only: share of entities whose mean lies between the kinds).
    Categorical columns: ``share:<level>``, ``switch`` (share of consecutive periods whose
    label changes), ``stay_non_dominant`` (share of consecutive pairs that stay on a label
    other than the most common one, given they start on one)."""
    d = df.select(entity, time_col, pl.col(col).alias("y")).drop_nulls().sort(entity, time_col)
    out: dict[str, Any] = {}
    if not df.schema[col].is_numeric():
        y = d["y"].cast(pl.String)
        vc = y.value_counts(sort=True)
        for lv, n in zip(vc["y"].to_list(), vc["count"].to_list()):
            out[f"share:{lv}"] = n / y.len()
        dom = (ref or {}).get("_dominant") or vc["y"][0]
        out["_dominant"] = dom
        d2 = d.with_columns(prev=pl.col("y").shift(1).over(entity))
        pr = d2.drop_nulls("prev")
        out["switch"] = float((pr["y"] != pr["prev"]).mean())
        nd = pr.filter(pl.col("prev") != dom)
        out["stay_non_dominant"] = (float((nd["y"] == nd["prev"]).mean()) if nd.height
                                    else float("nan"))
        return out
    yv = d["y"].cast(pl.Float64)
    d = d.with_columns(y=yv, x=pl.Series(_log(yv.to_numpy())) if positive else yv)
    d = d.with_columns(i=pl.int_range(pl.len()).over(entity), n=pl.len().over(entity))
    g = d.group_by(entity).agg(m=pl.col("x").mean(), n=pl.len())
    g = g.filter(pl.col("n") >= 3)
    means = np.sort(g["m"].to_numpy())
    out["_means"] = means.tolist()
    if ref is not None and ref.get("_means"):
        a = np.asarray(ref["_means"])
        grid = np.union1d(a, means)
        fa = np.searchsorted(a, grid, side="right") / a.size
        fb = np.searchsorted(means, grid, side="right") / means.size
        out["level_ks"] = float(np.max(np.abs(fa - fb)))
    long = d.filter(pl.col("n") >= 20)
    h = long.group_by(entity).agg(
        a=pl.col("x").filter(pl.col("i") < pl.col("n") // 2).mean(),
        b=pl.col("x").filter(pl.col("i") >= pl.col("n") // 2).mean(),
        q1=pl.col("x").filter(pl.col("i") < pl.col("n") // 4).mean(),
        q4=pl.col("x").filter(pl.col("i") >= 3 * pl.col("n") // 4).mean())
    if h.height >= 5:
        out["persist"] = float(np.corrcoef(h["a"].to_numpy(), h["b"].to_numpy())[0, 1])
        out["drift_sd"] = float(np.std(h["q4"].to_numpy() - h["q1"].to_numpy()))
    tmin, tmax = d[time_col].min(), d[time_col].max()
    span = (tmax - tmin)
    q1 = d.filter(pl.col(time_col) <= tmin + span / 4).group_by(entity).agg(m=pl.col("x").mean())
    q4 = d.filter(pl.col(time_col) >= tmax - span / 4).group_by(entity).agg(m=pl.col("x").mean())
    out["sd_q1"] = float(q1["m"].std() or 0.0)
    out["sd_q4"] = float(q4["m"].std() or 0.0)
    y = d["y"].to_numpy()
    out["zero_share"] = float(np.mean(y == 0))
    d3 = d.with_columns(z=(pl.col("y") == 0), pz=(pl.col("y").shift(1).over(entity) == 0))
    zz = d3.filter(pl.col("z"))
    out["zero_after_zero"] = float(zz["pz"].fill_null(False).mean()) if zz.height else 0.0
    runs = d3.with_columns(run=(pl.col("z") != pl.col("z").shift(1).over(entity))
                           .fill_null(True).cum_sum().over(entity))
    rl = runs.filter(pl.col("z")).group_by(entity, "run").agg(n=pl.len())
    out["outage_rows"] = float(rl.filter(pl.col("n") >= 3)["n"].sum() / max(d.height, 1))
    out["zero_runs"] = float(rl.height)
    if col == "sales":
        raw = d.group_by(entity).agg(m=pl.col("y").mean())["m"].to_numpy()
        out["between"] = float(np.mean((raw > BETWEEN[0]) & (raw < BETWEEN[1])))
    return out


def _clean(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def fit_method(method: str, name: str, df: pl.DataFrame, fit_seed: int = 1
               ) -> tuple[Any, float, dict[str, Any]]:
    build, t, e, values, attrs = FIXTURES[name]
    t0 = time.perf_counter()
    if method == "02":
        numeric = [c for c in values if df.schema[c].is_numeric()]
        fp = gridfill.fit_02(df, t, e, numeric)
        return fp, time.perf_counter() - t0, {}
    gf = gridfill.GridFill(method, fit_seed=fit_seed).fit(df, t, e, values, attrs)
    return gf, time.perf_counter() - t0, {"timings": gf.timings,
                                          "structure": gf.structure_summary(),
                                          "order": [gf.gen.joint.columns[j]
                                                    for j in gf.gen.joint.order]}


def generate(method: str, model: Any, seed: int) -> pl.DataFrame:
    if method == "02":
        return gridfill.generate_02(model, seed)
    return model.generate(seed)


def source_stats(name: str, df: pl.DataFrame) -> dict[str, Any]:
    build, t, e, values, attrs = FIXTURES[name]
    times = df[t].unique().sort()
    step_days = float(np.median(np.diff(times.cast(pl.Int64).to_numpy())))
    numeric = [c for c in values if df.schema[c].is_numeric()]
    src: dict[str, Any] = {"__shape__": shape_stats(df, e, t, step_days, numeric,
                                                    RATIOS.get(name))}
    for c in values:
        pos = bool(df.schema[c].is_numeric() and df[c].min() >= 0)
        s = column_stats(df, e, t, c) if df.schema[c].is_numeric() else {}
        s.update(extra_stats(df, e, t, c, pos))
        s["_positive"] = pos
        src[c] = s
    if "traffic_days" in values:
        src["traffic_days"]["partial"] = float((df["traffic_days"] < 7).mean())
    src["_step_days"] = step_days
    return src


def measure(name: str, sim: pl.DataFrame, src: dict[str, Any]) -> dict[str, dict[str, Any]]:
    build, t, e, values, attrs = FIXTURES[name]
    numeric = [c for c in values if sim.schema.get(c) is not None and sim.schema[c].is_numeric()]
    out = {"__shape__": shape_stats(sim, e, t, src["_step_days"], numeric, RATIOS.get(name),
                                    ref=src["__shape__"])}
    for c in values:
        if c not in sim.columns:
            continue
        s = (column_stats(sim, e, t, c, ref=src[c]) if sim.schema[c].is_numeric() else {})
        s.update(extra_stats(sim, e, t, c, src[c]["_positive"], ref=src[c]))
        if c == "traffic_days":
            s["partial"] = float((sim["traffic_days"] < 7).mean())
        out[c] = s
    return out


def run(fixtures: list[str], methods: list[str], seeds: list[int], path: Path,
        label: str, fit_seed: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for name in fixtures:
        build = FIXTURES[name][0]
        df = build(0)
        src = source_stats(name, df)
        for method in methods:
            try:
                model, fit_s, info = fit_method(method, name, df, fit_seed)
            except Exception as ex:  # noqa: BLE001 - a failed variant is a result
                rec = {"fixture": name, "method": method, "label": label,
                       "failed": f"{type(ex).__name__}: {ex}"[:2000]}
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(name, method, "FAILED", rec["failed"][:300], flush=True)
                continue
            for s in seeds:
                t0 = time.perf_counter()
                try:
                    sim = generate(method, model, s)
                except Exception as ex:  # noqa: BLE001
                    rec = {"fixture": name, "method": method, "seed": s, "label": label,
                           "failed": f"generate: {type(ex).__name__}: {ex}"[:2000]}
                    with open(path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    print(name, method, s, "FAILED", rec["failed"][:300], flush=True)
                    continue
                gen_s = time.perf_counter() - t0
                got = measure(name, sim, src)
                extra = getattr(model, "last", {}) if method != "02" else {}
                with open(path, "a", encoding="utf-8") as fh:
                    for col, g in got.items():
                        fh.write(json.dumps({
                            "fixture": name, "method": method, "column": col, "seed": s,
                            "label": label, "fit_seed": fit_seed, "fit_seconds": round(fit_s, 2),
                            "gen_seconds": round(gen_s, 2), "info": info if s == 0 else {},
                            "gen_info": {k: v for k, v in extra.items() if k != "seconds"},
                            "source": _clean(src[col]), "generated": _clean(g)},
                            default=str) + "\n")
                print(f"{name:<12}{method:<5} seed {s}: fit {fit_s:6.1f} s, generate "
                      f"{gen_s:6.1f} s, rows {sim.height}", flush=True)


def load(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def _f(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "-"
    a = abs(x)
    if a != 0 and (a >= 1e6 or a < 1e-3):
        return f"{x:.3g}"
    if a >= 100:
        return f"{x:,.0f}"
    return f"{x:.3f}"


def report(paths: list[str], metrics: list[str] | None = None, ranges: bool = False) -> None:
    rows = [r for p in paths for r in load(p)]
    fails = [r for r in rows if "failed" in r]
    rows = [r for r in rows if "failed" not in r]
    keys: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        keys.setdefault((r["fixture"], r["column"]), r["source"])
    seen = {r["method"] for r in rows}
    methods = [m for m in METHODS if m in seen] + sorted(seen - set(METHODS))
    for (fx, col), src in keys.items():
        print(f"\n== {fx} / {col}")
        print(f"    {'metric':<20}{'source':>10}" + "".join(
            (f"{m:>22}" if ranges else f"{m:>10}") for m in methods))
        names = metrics or sorted({k for r in rows if r["fixture"] == fx and r["column"] == col
                                   for k in r["generated"]})
        for m in names:
            sv = src.get(m)
            line = f"    {m:<20}{_f(sv) if isinstance(sv, (int, float)) else '-':>10}"
            shown = False
            for me in methods:
                v = [r["generated"].get(m) for r in rows if r["fixture"] == fx
                     and r["column"] == col and r["method"] == me]
                v = [float(x) for x in v if isinstance(x, (int, float)) and np.isfinite(x)]
                if v:
                    shown = True
                    cell = (f"{_f(float(np.mean(v)))} [{_f(min(v))},{_f(max(v))}]" if ranges
                            else _f(float(np.mean(v))))
                else:
                    cell = "-"
                line += f"{cell:>22}" if ranges else f"{cell:>10}"
            if shown:
                print(line)
    secs: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for r in rows:
        if r["column"] == "__shape__":
            secs.setdefault((r["fixture"], r["method"]), []).append((r["fit_seconds"],
                                                                     r["gen_seconds"]))
    print("\n== seconds (fit; generation mean over seeds)")
    for (fx, me), v in secs.items():
        print(f"    {fx:<12}{me:<5} fit {v[0][0]:7.1f}  generate {np.mean([x[1] for x in v]):7.2f}")
    for r in fails:
        print("FAILED", r["fixture"], r["method"], r.get("seed"), r["failed"][:400])


def runaway(fixtures: list[str], methods: list[str], seeds: int, path: Path) -> None:
    """ADR-0026 section 5: over seeds 0 to 19 the largest value over its entity's median
    (signed columns: deviation over the within-entity sd) stays within 2 times the source's."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for name in fixtures:
        build, t, e, values, attrs = FIXTURES[name]
        df = build(0)
        numeric = [c for c in values if df.schema[c].is_numeric()]
        src = {c: column_stats(df, e, t, c) for c in numeric}
        for method in methods:
            model, fit_s, _ = fit_method(method, name, df)
            got: dict[str, list[float]] = {c: [] for c in numeric}
            spread: dict[str, list[float]] = {c: [] for c in numeric}
            for s in range(seeds):
                sim = generate(method, model, s)
                for c in numeric:
                    cs = column_stats(sim, e, t, c, ref=src[c])
                    got[c].append(cs["maxmed"])
                    spread[c].append(cs["spread"])
            for c in numeric:
                rec = {"fixture": name, "method": method, "column": c, "seeds": seeds,
                       "source": src[c]["maxmed"], "maxmed": got[c],
                       "median": float(np.median(got[c])), "largest": float(np.max(got[c])),
                       "ratio": float(np.max(got[c]) / src[c]["maxmed"]),
                       "spread_source": src[c]["spread"], "spread": spread[c]}
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(f"{name:<12}{method:<5}{c:<14} source {src[c]['maxmed']:.2f} median "
                      f"{rec['median']:.2f} largest {rec['largest']:.2f} ratio "
                      f"{rec['ratio']:.2f}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--fixtures", default=",".join(FIXTURES))
    r.add_argument("--methods", default=",".join(METHODS))
    r.add_argument("--seeds", type=int, default=5)
    r.add_argument("--first-seed", type=int, default=0)
    r.add_argument("--json", default=str(ROOT / ".work" / "gridfill" / "results.jsonl"))
    r.add_argument("--label", default="proto")
    r.add_argument("--fit-seed", type=int, default=1,
                   help="fit seed of the prototype variants (the 0.2 model keeps seed 1)")
    rp = sub.add_parser("report")
    rp.add_argument("files", nargs="+")
    rp.add_argument("--metrics", default=None)
    rp.add_argument("--ranges", action="store_true")
    ra = sub.add_parser("runaway")
    ra.add_argument("--fixtures", default="retail,retail_tx,temperature,tickets,branch")
    ra.add_argument("--methods", default="F2,F3")
    ra.add_argument("--seeds", type=int, default=20)
    ra.add_argument("--json", default=str(ROOT / ".work" / "gridfill" / "runaway.jsonl"))
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.fixtures.split(","), a.methods.split(","),
            list(range(a.first_seed, a.first_seed + a.seeds)), Path(a.json), a.label,
            a.fit_seed)
    elif a.cmd == "report":
        report(a.files, a.metrics.split(",") if a.metrics else None, a.ranges)
    else:
        runaway(a.fixtures.split(","), a.methods.split(","), a.seeds, Path(a.json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
