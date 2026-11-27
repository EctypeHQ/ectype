"""Multi-seed benchmark: default vs independent vs auto joint (design doc section 10.3).

Protocol, per dataset and seed ``s``:

1. shuffle the full table with seed ``s`` and split it 80/20 into train and holdout;
2. for each configuration (``default`` = ``Profiler(seed=s)``, ``independent`` =
   ``joint="independent"``, ``auto`` = ``joint="auto"``) fit, generate ``len(train)`` rows with
   seed ``s`` and run ``validate(fp, syn, holdout=holdout)``;
3. record sealed / holdout / calibration pass rates, pass rates per metric family (and family
   group), fit and generation time, fingerprint size in bytes and the joint kind actually used;
4. for ``default`` only, run ``run_privacy_suite`` on a 5k-row subsample of train, holdout and
   synthetic rows.

Datasets: full UCI Adult and UCI Credit Default, plus the synthetic suite's ``mixed_types``,
``mixture`` and ``missing_mar`` at 20k rows (drawn once with data seed 0; only the split varies
with ``s``, as for the real tables).

Every finished run is appended to ``benchmarks/results/multiseed-<dataset>.parquet`` straight
away, and runs already present (status ok) are skipped, so the script is resumable.

Usage (from the repo root)::

    python benchmarks/multiseed.py run                       # everything (resumes)
    python benchmarks/multiseed.py run --datasets adult --seeds 0 1 --configs default auto
    python benchmarks/multiseed.py report                    # tables, JSON summary and SVG

This script is never run by the test suite.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
import platform
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow `python benchmarks/multiseed.py`
    sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "benchmarks" / "results"
DOC_PATH = ROOT / "docs" / "results" / "benchmarks.md"
SVG_NAME = "benchmarks-sealed.svg"
SUMMARY_PATH = RESULTS_DIR / "multiseed-summary.json"

DATASETS = ("adult", "credit_default", "mixed_types", "mixture", "missing_mar")
SYNTHETIC_ROWS = 20_000
SYNTHETIC_DATA_SEED = 0
SEEDS = (0, 1, 2, 3, 4)
CONFIGS = {"default": None, "independent": "independent", "auto": "auto",
           "forest": "forest_copula"}
TRAIN_FRACTION = 0.8
PRIVACY_ROWS = 5_000
PRIVACY_BOOTSTRAP = 200
FAMILY_GROUPS = ("univariate", "bivariate", "missingness", "multivariate")

SENSITIVE: dict[str, list[str]] = {
    "adult": ["income", "sex"],
    "credit_default": ["default payment next month", "SEX"],
    "mixed_types": ["segment", "is_member"],
    "missing_mar": ["region"],
    "mixture": ["channel"],
}

SCHEMA: dict[str, Any] = {
    "run_id": pl.String, "dataset": pl.String, "source": pl.String, "config": pl.String,
    "joint_requested": pl.String, "joint_kind": pl.String, "seed": pl.Int64,
    "n_train": pl.Int64, "n_holdout": pl.Int64, "n_synthetic": pl.Int64,
    "size_bytes": pl.Int64,
    "fit_s": pl.Float64, "generate_s": pl.Float64, "validate_s": pl.Float64,
    "privacy_s": pl.Float64,
    "n_calibration": pl.Int64, "n_sealed": pl.Int64, "n_holdout_targets": pl.Int64,
    "calibration_pass_rate": pl.Float64, "sealed_pass_rate": pl.Float64,
    "holdout_pass_rate": pl.Float64,
    **{f"{s}_pass_{g}": pl.Float64 for s in ("sealed", "holdout") for g in FAMILY_GROUPS},
    "sealed_families": pl.String, "holdout_families": pl.String,
    "mia_auc": pl.Float64, "mia_auc_lo": pl.Float64, "mia_auc_hi": pl.Float64,
    "mia_advantage": pl.Float64, "dcr_median_ratio": pl.Float64,
    "exact_match_rate": pl.Float64, "holdout_exact_match_rate": pl.Float64,
    "exact_match_excess": pl.Float64, "risk_level": pl.String,
    "status": pl.String, "error": pl.String, "finished_at": pl.String,
}


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------


def load_full(name: str) -> tuple[pl.DataFrame, str]:
    """The full table for ``name`` and its source (``real`` | ``synthetic``)."""
    from benchmarks.synthetic_suite import SUITE

    if name in SUITE:
        df, _ = SUITE[name](SYNTHETIC_ROWS, SYNTHETIC_DATA_SEED)
        return df, "synthetic"
    from benchmarks import fetch

    return fetch.load_dataset(name, download=True), "real"


def split(df: pl.DataFrame, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    idx = np.random.default_rng(seed).permutation(df.height)
    n_tr = int(round(df.height * TRAIN_FRACTION))
    return df[idx[:n_tr]], df[idx[n_tr:]]


# ---------------------------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------------------------


def _group(family: str) -> str:
    return family.split(".", 1)[0]


def _group_rates(section: Any, prefix: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    results = section.results if section is not None else []
    for g in FAMILY_GROUPS:
        vals = [r.passed for r in results if _group(r.family or r.metric) == g]
        out[f"{prefix}_pass_{g}"] = float(np.mean(vals)) if vals else None
    fams = section.by_family() if section is not None else {}
    out[f"{prefix}_families"] = json.dumps(
        {k: [v["passed"], v["n"]] for k, v in fams.items()}, sort_keys=True)
    return out


def _joint_kind(fp: Any) -> str | None:
    sel = (fp.diagnostics.get("marginal_selection") or {}).get("__joint_selection__")
    if isinstance(sel, dict) and sel.get("chosen"):
        return str(sel["chosen"])
    joint = fp.manifest.model.joint
    return joint.kind if joint is not None else None


def privacy_summary(fp: Any, train: pl.DataFrame, holdout: pl.DataFrame, syn: pl.DataFrame,
                    dataset: str, seed: int) -> dict[str, Any]:
    from ectype.privacy import run_privacy_suite
    from ectype.types import Role

    rng = np.random.default_rng(seed + 10_000)

    def sub(df: pl.DataFrame) -> pl.DataFrame:
        if df.height <= PRIVACY_ROWS:
            return df
        return df[np.sort(rng.choice(df.height, PRIVACY_ROWS, replace=False))]

    exclude = [c.name for c in fp.manifest.columns if c.role in (Role.IDENTIFIER, Role.EXCLUDED)]
    sens = [s for s in SENSITIVE.get(dataset, []) if s in train.columns and s not in exclude]
    pr = run_privacy_suite(sub(syn), sub(train), sub(holdout), sensitive=sens or None,
                           seed=seed, n_bootstrap=PRIVACY_BOOTSTRAP, exclude=exclude,
                           max_rows=PRIVACY_ROWS)
    return {
        "mia_auc": float(pr.mia.auc), "mia_auc_lo": float(pr.mia.auc_ci[0]),
        "mia_auc_hi": float(pr.mia.auc_ci[1]), "mia_advantage": float(pr.mia.advantage),
        "dcr_median_ratio": float(pr.dcr.median_ratio),
        "exact_match_rate": float(pr.dcr.exact_match_rate),
        "holdout_exact_match_rate": float(pr.dcr.holdout_exact_match_rate),
        "exact_match_excess": float(pr.dcr.excess_exact_match_rate),
        "risk_level": str(pr.risk_level),
    }


def run_one(dataset: str, source: str, train: pl.DataFrame, holdout: pl.DataFrame,
            config: str, seed: int, workdir: Path, run_id: str) -> dict[str, Any]:
    import ectype as ts

    joint = CONFIGS[config]
    row: dict[str, Any] = {
        "run_id": run_id, "dataset": dataset, "source": source, "config": config,
        "joint_requested": joint or "default", "seed": seed, "n_train": train.height,
        "n_holdout": holdout.height, "n_synthetic": train.height, "status": "ok",
        "error": None,
    }
    try:
        kwargs: dict[str, Any] = {"seed": seed, "name": dataset}
        if joint is not None:
            kwargs["joint"] = joint
        t0 = time.perf_counter()
        fp = ts.Profiler(**kwargs).fit(train)
        row["fit_s"] = time.perf_counter() - t0
        row["joint_kind"] = _joint_kind(fp)
        path = workdir / f"{dataset}-{config}-{seed}.dfp"
        fp.save(path)
        row["size_bytes"] = int(path.stat().st_size)
        path.unlink(missing_ok=True)
        t0 = time.perf_counter()
        syn = ts.Generator.from_fingerprint(fp).generate(train.height, seed=seed)
        row["generate_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        rep = ts.validate(fp, syn, holdout=holdout)
        row["validate_s"] = time.perf_counter() - t0
        row["n_calibration"] = rep.calibration.n
        row["n_sealed"] = rep.sealed.n
        row["n_holdout_targets"] = rep.holdout.n if rep.holdout is not None else 0
        row["calibration_pass_rate"] = rep.calibration.pass_rate
        row["sealed_pass_rate"] = rep.sealed.pass_rate
        row["holdout_pass_rate"] = rep.holdout.pass_rate if rep.holdout is not None else None
        row.update(_group_rates(rep.sealed, "sealed"))
        row.update(_group_rates(rep.holdout, "holdout"))
        if config == "default":
            t0 = time.perf_counter()
            row.update(privacy_summary(fp, train, holdout, syn, dataset, seed))
            row["privacy_s"] = time.perf_counter() - t0
        del syn, rep, fp
    except Exception as exc:  # recorded, not fatal
        row["status"], row["error"] = "error", f"{type(exc).__name__}: {exc}"
    row["finished_at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    return row


def to_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    data = {k: [r.get(k) for r in rows] for k in SCHEMA}
    for k, dtype in SCHEMA.items():
        if dtype == pl.Float64:
            data[k] = [None if v is None else float(v) for v in data[k]]
    return pl.DataFrame(data, schema=SCHEMA)


def parquet_path(dataset: str) -> Path:
    return RESULTS_DIR / f"multiseed-{dataset}.parquet"


def append_row(row: dict[str, Any]) -> None:
    """Append one run to the dataset's Parquet file (atomic replace; error rows for the same
    key are dropped when the run is redone)."""
    path = parquet_path(row["dataset"])
    new = to_frame([row])
    if path.exists():
        old = pl.read_parquet(path)
        old = old.filter(~((pl.col("seed") == row["seed"]) & (pl.col("config") == row["config"])))
        new = pl.concat([old, new], how="diagonal_relaxed").select(list(SCHEMA)).cast(SCHEMA)
    tmp = path.with_suffix(".parquet.tmp")
    new.write_parquet(tmp)
    tmp.replace(path)


def done_keys(dataset: str) -> set[tuple[int, str]]:
    path = parquet_path(dataset)
    if not path.exists():
        return set()
    df = pl.read_parquet(path).filter(pl.col("status") == "ok")
    return {(int(s), str(c)) for s, c in zip(df["seed"], df["config"], strict=True)}


def cmd_run(args: argparse.Namespace) -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = "multiseed-" + dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    t_all = time.perf_counter()
    todo_total = 0
    with tempfile.TemporaryDirectory(prefix="multiseed-") as tmp:
        for name in args.datasets:
            done = done_keys(name)
            todo = [(s, c) for s in args.seeds for c in args.configs if (s, c) not in done]
            if not todo:
                print(f"[{name}] nothing to do", flush=True)
                continue
            full, source = load_full(name)
            print(f"[{name}] {full.height} rows x {full.width} cols; {len(todo)} runs to do",
                  flush=True)
            for seed in sorted({s for s, _ in todo}):
                train, holdout = split(full, seed)
                for cfg in [c for c in args.configs if (seed, c) in todo]:
                    t0 = time.perf_counter()
                    row = run_one(name, source, train, holdout, cfg, seed, Path(tmp), run_id)
                    append_row(row)
                    todo_total += 1
                    if row["status"] == "ok":
                        msg = (f"joint={row['joint_kind']} sealed={row['sealed_pass_rate']:.3f} "
                               f"hold={row['holdout_pass_rate']:.3f} "
                               f"fit={row['fit_s']:.1f}s size={row['size_bytes']}")
                        if cfg == "default":
                            msg += f" auc={row['mia_auc']:.3f} risk={row['risk_level']}"
                    else:
                        msg = row["error"]
                    print(f"[{name}] seed={seed} {cfg:11s} {time.perf_counter() - t0:6.1f}s "
                          f"{msg}  (elapsed {time.perf_counter() - t_all:.0f}s)", flush=True)
                del train, holdout
            del full
    print(f"done: {todo_total} runs in {time.perf_counter() - t_all:.0f}s", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------


def mean_ci(values: Sequence[float | None]) -> tuple[float, float, int]:
    """Mean and the 95% t-interval half-width (nan when n < 2)."""
    from scipy import stats

    x = np.array([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    n = int(x.size)
    if n == 0:
        return math.nan, math.nan, 0
    if n == 1:
        return float(x[0]), math.nan, 1
    half = float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n))
    return float(x.mean()), half, n


def paired_diff(df: pl.DataFrame, metric: str, a: str, b: str) -> tuple[float, float, int]:
    """Mean and CI of (a - b) paired by seed."""
    pa = df.filter(pl.col("config") == a).select("seed", pl.col(metric).alias("a"))
    pb = df.filter(pl.col("config") == b).select("seed", pl.col(metric).alias("b"))
    j = pa.join(pb, on="seed").drop_nulls()
    return mean_ci((j["a"] - j["b"]).to_list())


def load_results(datasets: Sequence[str]) -> pl.DataFrame:
    parts = [pl.read_parquet(parquet_path(d)) for d in datasets if parquet_path(d).exists()]
    if not parts:
        raise SystemExit("no results; run `python benchmarks/multiseed.py run` first")
    return pl.concat(parts, how="diagonal_relaxed").filter(pl.col("status") == "ok")


def family_table(df: pl.DataFrame, dataset: str, config: str, section: str) -> list[dict]:
    """Per-family pass rates pooled per seed, then mean +- CI over seeds."""
    part = df.filter((pl.col("dataset") == dataset) & (pl.col("config") == config))
    per: dict[str, list[float]] = {}
    counts: dict[str, int] = {}
    for blob in part[f"{section}_families"].to_list():
        for fam, (passed, n) in json.loads(blob or "{}").items():
            per.setdefault(fam, []).append(passed / n)
            counts[fam] = n
    out = []
    for fam, vals in per.items():
        m, h, n = mean_ci(vals)
        out.append({"family": fam, "mean": m, "ci": h, "n_seeds": n, "n_targets": counts[fam]})
    return sorted(out, key=lambda r: (r["mean"], r["family"]))


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------

METRICS: tuple[tuple[str, str, int], ...] = (
    ("sealed_pass_rate", "sealed pass rate", 3),
    ("holdout_pass_rate", "holdout pass rate", 3),
    ("calibration_pass_rate", "calibration pass rate", 3),
    *((f"sealed_pass_{g}", f"sealed: {g}", 3) for g in FAMILY_GROUPS),
    *((f"holdout_pass_{g}", f"holdout: {g}", 3) for g in FAMILY_GROUPS),
    ("fit_s", "fit time (s)", 1),
    ("generate_s", "generation time (s)", 2),
    ("size_bytes", "fingerprint size (kB)", 1),
)
CFG_ORDER = ("independent", "default", "forest", "auto")
COLORS = {"independent": "#2a78d6", "default": "#eb6834", "auto": "#1baf7a",
          "forest": "#8e5bd6"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _pm(m: float, h: float, d: int, scale: float = 1.0) -> str:
    if not math.isfinite(m):
        return "–"
    s = f"{m / scale:.{d}f}"
    return s + (f" ± {h / scale:.{d}f}" if math.isfinite(h) else "")


def _signed(m: float, h: float, d: int, scale: float = 1.0) -> str:
    if not math.isfinite(m):
        return "–"
    s = f"{m / scale:+.{d}f}"
    return s + (f" ± {h / scale:.{d}f}" if math.isfinite(h) else "")


def summarize(df: pl.DataFrame, datasets: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ds in datasets:
        part = df.filter(pl.col("dataset") == ds)
        if part.is_empty():
            continue
        d: dict[str, Any] = {"n_train": int(part["n_train"][0]),
                             "n_holdout": int(part["n_holdout"][0]),
                             "source": part["source"][0], "configs": {}, "vs_independent": {}}
        for cfg in CFG_ORDER:
            p = part.filter(pl.col("config") == cfg)
            if p.is_empty():
                continue
            c: dict[str, Any] = {"n_seeds": p.height}
            for m, _, _ in METRICS:
                mean, half, n = mean_ci(p[m].to_list())
                c[m] = {"mean": mean, "ci95": half, "n": n}
            kinds = p["joint_kind"].to_list()
            c["joint_kind"] = {k: kinds.count(k) for k in sorted(set(map(str, kinds)))}
            if cfg == "default":
                for m in ("mia_auc", "mia_auc_lo", "mia_auc_hi", "mia_advantage",
                          "dcr_median_ratio", "exact_match_rate", "exact_match_excess"):
                    mean, half, n = mean_ci(p[m].to_list())
                    c[m] = {"mean": mean, "ci95": half, "n": n}
                levels = p["risk_level"].to_list()
                c["risk_level"] = {k: levels.count(k) for k in sorted(set(map(str, levels)))}
            d["configs"][cfg] = c
        for cfg in ("default", "auto"):
            d["vs_independent"][cfg] = {}
            for m in ("sealed_pass_rate", "holdout_pass_rate", "calibration_pass_rate"):
                mean, half, n = paired_diff(part, m, cfg, "independent")
                d["vs_independent"][cfg][m] = {"mean": mean, "ci95": half, "n": n}
        mean, half, n = paired_diff(part, "sealed_pass_rate", "auto", "default")
        d["auto_vs_default_sealed"] = {"mean": mean, "ci95": half, "n": n}
        mean, half, n = paired_diff(part, "holdout_pass_rate", "auto", "default")
        d["auto_vs_default_holdout"] = {"mean": mean, "ci95": half, "n": n}
        out[ds] = d
    return out


def bars_svg(summary: dict[str, Any], datasets: Sequence[str]) -> str:
    W, H = 760, 380
    left, right, top, bottom = 56, 16, 64, 64
    pw, ph = W - left - right, H - top - bottom
    dss = [d for d in datasets if d in summary]
    gw = pw / max(1, len(dss))
    bw = gw * 0.22

    def y(v: float) -> float:
        return top + ph * (1 - v)

    title = "Sealed pass rate by dataset and configuration (mean ± 95% CI, n = 5 seeds)"
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
         f'height="{H}" font-family="system-ui, -apple-system, Segoe UI, sans-serif" '
         f'font-size="12" role="img" aria-label="{html.escape(title)}">',
         f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
         f'<text x="16" y="24" font-size="15" font-weight="600" fill="{INK}">'
         f'{html.escape(title)}</text>']
    lx = 16
    for cfg in CFG_ORDER:
        label = {"default": "default (Gaussian copula)", "independent": "independent baseline",
                 "auto": 'joint="auto"', "forest": "forest copula"}[cfg]
        o.append(f'<rect x="{lx}" y="36" width="12" height="12" rx="2" fill="{COLORS[cfg]}"/>'
                 f'<text x="{lx + 18}" y="46" fill="{INK2}">{html.escape(label)}</text>')
        lx += 30 + 7 * len(label)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        o.append(f'<line x1="{left}" x2="{W - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
                 f'stroke="{GRID}"/><text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end" '
                 f'fill="{INK2}">{v:.2f}</text>')
    o.append(f'<text transform="translate(16 {top + ph / 2}) rotate(-90)" text-anchor="middle" '
             f'fill="{INK2}">sealed pass rate</text>')
    for i, ds in enumerate(dss):
        cx = left + gw * (i + 0.5)
        for j, cfg in enumerate(CFG_ORDER):
            c = summary[ds]["configs"].get(cfg)
            if not c:
                continue
            m, h = c["sealed_pass_rate"]["mean"], c["sealed_pass_rate"]["ci95"]
            x0 = cx + (j - 1.5) * bw + 1
            o.append(f'<g><title>{html.escape(f"{ds} / {cfg}: {_pm(m, h, 3)}")}</title>'
                     f'<rect x="{x0:.1f}" y="{y(m):.1f}" width="{bw - 2:.1f}" '
                     f'height="{max(0.0, y(0) - y(m)):.1f}" rx="2" fill="{COLORS[cfg]}"/></g>')
            if math.isfinite(h):
                xc = x0 + (bw - 2) / 2
                lo, hi = max(0.0, m - h), min(1.0, m + h)
                o.append(f'<path d="M{xc:.1f},{y(lo):.1f}V{y(hi):.1f}M{xc - 4:.1f},{y(lo):.1f}'
                         f'h8M{xc - 4:.1f},{y(hi):.1f}h8" stroke="{INK}" stroke-width="1.4" '
                         f'fill="none"/>')
        o.append(f'<text x="{cx:.1f}" y="{y(0) + 18:.1f}" text-anchor="middle" fill="{INK}">'
                 f'{html.escape(ds)}</text>')
        o.append(f'<text x="{cx:.1f}" y="{y(0) + 34:.1f}" text-anchor="middle" fill="{INK2}" '
                 f'font-size="11">{summary[ds]["n_train"]:,} train rows</text>')
    o.append(f'<line x1="{left}" x2="{W - right}" y1="{y(0):.1f}" y2="{y(0):.1f}" '
             f'stroke="{INK2}"/>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


def _versions() -> dict[str, str]:
    import polars
    import scipy

    import ectype

    return {"ectype": ectype.__version__, "FORMAT_VERSION": str(ectype.FORMAT_VERSION),
            "numpy": np.__version__, "polars": polars.__version__, "scipy": scipy.__version__,
            "python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "cpu_count": str(__import__("os").cpu_count())}


FINDINGS_BEGIN, FINDINGS_END = "<!-- discussion:begin -->", "<!-- discussion:end -->"


def render_doc(df: pl.DataFrame, summary: dict[str, Any], datasets: Sequence[str],
               versions: dict[str, str], keep: str | None) -> str:
    dss = [d for d in datasets if d in summary]
    run_ids = sorted(set(df["run_id"].to_list()))
    wall = df["fit_s"].sum() + df["generate_s"].sum() + df["validate_s"].sum() + \
        df["privacy_s"].fill_null(0).sum()
    p: list[str] = [
        "# Multi-seed benchmarks",
        "",
        "Generated by `benchmarks/multiseed.py` (design doc §10.3). Raw results: "
        "`benchmarks/results/multiseed-<dataset>.parquet` (one row per dataset × seed × "
        "configuration) and `multiseed-summary.json`. Run id(s): " + ", ".join(run_ids) + ".",
        "",
        "## Method",
        "",
        "**Datasets.** The full UCI Adult and UCI Credit Default tables, plus three tables "
        f"from the known-process synthetic suite at {SYNTHETIC_ROWS:,} rows: `mixed_types`, "
        f"`mixture` and `missing_mar`. The synthetic tables are drawn once (data seed "
        f"{SYNTHETIC_DATA_SEED}); like the real tables, only the split changes between seeds.",
        "",
        "**Seeds and split.** Five seeds, s = 0…4. For each seed the table is shuffled with "
        "`numpy.random.default_rng(s)` and split 80/20 into train and holdout. The holdout rows "
        "are never seen by the fit.",
        "",
        "**Configurations.**",
        "",
        "- `default`: `Profiler(seed=s)`, which is the standard policy with a Gaussian copula.",
        "- `independent`: `Profiler(seed=s, joint=\"independent\")`. This is the baseline: the "
        "same marginals, with no dependence.",
        "- `forest`: `Profiler(seed=s, joint=\"forest_copula\")`. The adversarial-random-forest "
        "copula (ADR 0006).",
        "- `auto`: `Profiler(seed=s, joint=\"auto\")`. Every candidate copula is fitted and "
        "scored on the calibration targets only.",
        "",
        "**Per run.** Fit on train, generate `len(train)` rows with seed s, then "
        "`validate(fp, syn, holdout=holdout)`. The report gives three separate sections:",
        "",
        "- **sealed** targets: withheld from the fit's calibration. This is the primary fidelity "
        "evidence.",
        "- **holdout**: the same targets re-measured on the held-out real rows, plus energy "
        "distance and C2ST.",
        "- **calibration** targets: optimizer evidence only, reported for the gap.",
        "",
        "Pass rate is the share of targets within tolerance. Family-group rates pool the targets "
        "whose family starts with `univariate.`, `bivariate.`, `missingness.` or "
        "`multivariate.`. Fit and generation are wall-clock seconds, and size is the saved "
        "`.dfp` file in bytes.",
        "",
        f"**Privacy** (`default` only). `run_privacy_suite` on a random {PRIVACY_ROWS:,}-row "
        "subsample each of train (members), holdout (non-members) and the synthetic rows, with "
        f"{PRIVACY_BOOTSTRAP} bootstrap resamples. Recorded per seed:",
        "",
        "- distance-based MIA AUC, with its bootstrap 95% CI;",
        "- the median DCR ratio train/holdout (1 = no memorization signal);",
        "- the exact-match excess: the synthetic-to-train exact-match rate minus the "
        "synthetic-to-holdout rate, floored at 0;",
        "- the suite's risk level.",
        "",
        "**Statistics.** Each cell is mean ± the half-width of a 95% t-interval over the 5 "
        "seeds (t₀.₉₇₅,₄ = 2.776). Improvements over `independent` are paired by seed: both "
        "configurations see the same split, so the CI is on the per-seed difference.",
        "",
        "**Environment.**",
        "",
        f"- Versions: ectype {versions['ectype']}, FORMAT_VERSION {versions['FORMAT_VERSION']}, "
        f"numpy {versions['numpy']}, polars {versions['polars']}, scipy {versions['scipy']}, "
        f"Python {versions['python']}.",
        f"- Hardware: {versions['platform']}, {versions['processor']}, "
        f"{versions['cpu_count']} logical CPUs.",
        "- Everything ran sequentially in a single process. The machine was shared with a "
        "long-running GPU workload, so the timings are indicative, not tuned.",
        f"- Summed fit + generate + validate + privacy time: {wall / 60:.1f} min.",
        "",
        "| dataset | source | rows | train | holdout | columns | seeds |",
        "|---|---|---|---|---|---|---|",
    ]
    for ds in dss:
        s = summary[ds]
        p.append(f"| {ds} | {s['source']} | {s['n_train'] + s['n_holdout']:,} | "
                 f"{s['n_train']:,} | {s['n_holdout']:,} | {s.get('n_columns', '–')} | "
                 f"{min(c['n_seeds'] for c in s['configs'].values())} |")

    # headline
    p += ["", "## Headline numbers", "",
          "Mean ± 95% CI over n = 5 seeds. \"Δ vs independent\" is paired by seed.", "",
          "| dataset | sealed pass, default | sealed pass, independent | Δ sealed vs independent "
          "| holdout pass, default | Δ holdout vs independent | MIA AUC (default) |",
          "|---|---|---|---|---|---|---|"]
    for ds in dss:
        s = summary[ds]
        c, ci = s["configs"].get("default"), s["configs"].get("independent")
        if not c or not ci:
            continue
        dv = s["vs_independent"]["default"]
        p.append(f"| {ds} | {_pm(c['sealed_pass_rate']['mean'], c['sealed_pass_rate']['ci95'], 3)} | "
                 f"{_pm(ci['sealed_pass_rate']['mean'], ci['sealed_pass_rate']['ci95'], 3)} | "
                 f"{_signed(dv['sealed_pass_rate']['mean'], dv['sealed_pass_rate']['ci95'], 3)} | "
                 f"{_pm(c['holdout_pass_rate']['mean'], c['holdout_pass_rate']['ci95'], 3)} | "
                 f"{_signed(dv['holdout_pass_rate']['mean'], dv['holdout_pass_rate']['ci95'], 3)} | "
                 f"{_pm(c['mia_auc']['mean'], c['mia_auc']['ci95'], 3)} |")
    p += ["", "Compact form, ready to copy (mean ± 95% CI, n = 5 seeds, 80/20 split):", "",
          "```text"]
    for ds in dss:
        s = summary[ds]
        c, ci = s["configs"].get("default"), s["configs"].get("independent")
        if not c or not ci:
            continue
        p.append(f"{ds:15s} sealed pass {_pm(c['sealed_pass_rate']['mean'], c['sealed_pass_rate']['ci95'], 3)}"
                 f" (independent {_pm(ci['sealed_pass_rate']['mean'], ci['sealed_pass_rate']['ci95'], 3)})"
                 f"  holdout {_pm(c['holdout_pass_rate']['mean'], c['holdout_pass_rate']['ci95'], 3)}"
                 f"  MIA AUC {_pm(c['mia_auc']['mean'], c['mia_auc']['ci95'], 3)}")
    p += ["```", "", f"![Sealed pass rate by dataset and configuration]({SVG_NAME})", ""]

    # auto
    p += ["## What `joint=\"auto\"` picks", "",
          "| dataset | chosen joint (seeds) | Δ sealed, auto − default | Δ holdout, auto − default "
          "| fit time, auto / default |",
          "|---|---|---|---|---|"]
    for ds in dss:
        s = summary[ds]
        a, c = s["configs"].get("auto"), s["configs"].get("default")
        if not a or not c:
            continue
        kinds = ", ".join(f"{k} ({v})" for k, v in a["joint_kind"].items())
        ratio = a["fit_s"]["mean"] / c["fit_s"]["mean"] if c["fit_s"]["mean"] else math.nan
        p.append(f"| {ds} | {kinds} | "
                 f"{_signed(s['auto_vs_default_sealed']['mean'], s['auto_vs_default_sealed']['ci95'], 3)} | "
                 f"{_signed(s['auto_vs_default_holdout']['mean'], s['auto_vs_default_holdout']['ci95'], 3)} | "
                 f"{ratio:.1f}× |")

    # privacy
    p += ["", "## Privacy (default configuration)", "",
          f"{PRIVACY_ROWS:,}-row subsamples. The MIA AUC column is the mean over seeds, with a "
          "t-CI. The bootstrap-CI column gives the lowest lower bound and the highest upper "
          "bound of the per-seed bootstrap CIs.", "",
          "| dataset | MIA AUC | per-seed bootstrap CI range | MIA advantage | DCR ratio | "
          "exact-match excess | risk level (seeds) |",
          "|---|---|---|---|---|---|---|"]
    for ds in dss:
        c = summary[ds]["configs"].get("default")
        if not c:
            continue
        part = df.filter((pl.col("dataset") == ds) & (pl.col("config") == "default"))
        lo, hi = part["mia_auc_lo"].min(), part["mia_auc_hi"].max()
        risk = ", ".join(f"{k} ({v})" for k, v in c["risk_level"].items())
        p.append(f"| {ds} | {_pm(c['mia_auc']['mean'], c['mia_auc']['ci95'], 3)} | "
                 f"[{lo:.3f}, {hi:.3f}] | "
                 f"{_pm(c['mia_advantage']['mean'], c['mia_advantage']['ci95'], 3)} | "
                 f"{_pm(c['dcr_median_ratio']['mean'], c['dcr_median_ratio']['ci95'], 3)} | "
                 f"{_pm(c['exact_match_excess']['mean'], c['exact_match_excess']['ci95'], 4)} | "
                 f"{risk} |")

    p += ["", "## Discussion", "", FINDINGS_BEGIN,
          keep.strip() if keep else "_To be written after the run._", FINDINGS_END, ""]

    # per dataset
    p += ["## Results per dataset", "",
          "Rows are metrics and columns are configurations, each as mean ± 95% CI over 5 seeds. "
          "The last two columns are the paired improvement over the `independent` baseline. "
          "Size is in kB (1 kB = 1000 B).", ""]
    for ds in dss:
        s = summary[ds]
        p += [f"### {ds}", "",
              "| metric | independent | default | auto | Δ default − indep. | Δ auto − indep. |",
              "|---|---|---|---|---|---|"]
        part = df.filter(pl.col("dataset") == ds)
        for m, label, d in METRICS:
            scale = 1000.0 if m == "size_bytes" else 1.0
            cells = []
            for cfg in CFG_ORDER:
                c = s["configs"].get(cfg)
                cells.append(_pm(c[m]["mean"], c[m]["ci95"], d, scale) if c else "–")
            deltas = []
            for cfg in ("default", "auto"):
                mean, half, _ = paired_diff(part, m, cfg, "independent")
                deltas.append(_signed(mean, half, d, scale))
            if all(x == "–" for x in cells):  # family absent on this dataset
                continue
            p.append(f"| {label} | " + " | ".join(cells + deltas) + " |")
        p.append("")

    # worst families on credit (and per dataset, default config)
    p += ["### Worst metric families, `default` configuration", "",
          "These are the five lowest sealed and holdout family pass rates per dataset, as "
          "mean ± CI over seeds. `targets` is the number of targets in that family for one "
          "seed.", ""]
    for ds in dss:
        p += [f"**{ds}**", "", "| section | family | pass rate | targets |", "|---|---|---|---|"]
        for sec in ("sealed", "holdout"):
            for r in family_table(df, ds, "default", sec)[:5]:
                p.append(f"| {sec} | `{r['family']}` | {_pm(r['mean'], r['ci'], 3)} | "
                         f"{r['n_targets']} |")
        p.append("")
    return "\n".join(p)


def cmd_report(args: argparse.Namespace) -> int:
    df = load_results(args.datasets)
    summary = summarize(df, args.datasets)
    for ds in summary:
        try:
            summary[ds]["n_columns"] = load_full(ds)[0].width
        except Exception:  # pragma: no cover - report still renders
            pass
    versions = _versions()
    SUMMARY_PATH.write_text(json.dumps({"versions": versions, "protocol": {
        "seeds": sorted({int(s) for s in df["seed"].to_list()}),
        "train_fraction": TRAIN_FRACTION, "synthetic_rows": SYNTHETIC_ROWS,
        "synthetic_data_seed": SYNTHETIC_DATA_SEED, "privacy_rows": PRIVACY_ROWS,
        "privacy_bootstrap": PRIVACY_BOOTSTRAP, "ci": "95% t-interval over seeds",
    }, "datasets": summary}, indent=2, allow_nan=True).replace("NaN", "null"), encoding="utf-8")
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    (DOC_PATH.parent / SVG_NAME).write_text(bars_svg(summary, args.datasets), encoding="utf-8")
    keep = None
    if DOC_PATH.exists():
        text = DOC_PATH.read_text(encoding="utf-8")
        if FINDINGS_BEGIN in text and FINDINGS_END in text:
            keep = text.split(FINDINGS_BEGIN, 1)[1].split(FINDINGS_END, 1)[0]
    DOC_PATH.write_text(render_doc(df, summary, args.datasets, versions, keep), encoding="utf-8")
    print(f"wrote {DOC_PATH}, {SVG_NAME} and {SUMMARY_PATH}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        sp = sub.add_parser(name)
        sp.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
        if name == "run":
            sp.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
            sp.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
