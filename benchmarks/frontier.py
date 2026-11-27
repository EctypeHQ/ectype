"""Size-fidelity-leakage frontier study (M28; design doc sections 1.1 and 10.4).

For each dataset, fingerprints are fitted over a fractional grid of depth knobs:

* disclosure policy: ``strict`` / ``standard`` / ``research``;
* quantile resolution 10 / 50 / 200 on a custom policy that is ``standard`` otherwise;
* joint model: ``independent`` / ``gaussian_copula`` / ``gaussian_mixture_copula`` /
  ``vine_copula``.

(Conditional categoricals are not varied: ``Profiler`` does not expose the switch; it exists
only on ``MixedEncoder.fit(conditional=...)``. Every configuration uses the default, on.)

Each configuration records

* **size**: total ``.dfp`` bytes plus compressed bytes per zip section (manifest, arrays,
  targets, diagnostics);
* **fidelity**: every configuration's synthetic output is validated against one shared
  *reference* fingerprint (``standard`` policy, Gaussian copula, fitted on the same train
  rows) and the row-level holdout. This gives sealed and holdout pass rates, plus the mean
  normalized distance (distance / tolerance, capped at ``RATIO_CAP``) per metric family group;
* **leakage**: distance-based MIA AUC and advantage, the median DCR ratio, the exact-match rate
  and the attribute-inference gap on designated sensitive columns;
* **time**: fit and generation seconds.

The Pareto set minimizes size and leakage (MIA advantage) and maximizes fidelity (holdout pass
rate). See ``docs/results/frontier.md``.

Usage (from the repo root; each dataset run writes its own Parquet file)::

    python benchmarks/frontier.py run --datasets adult --max-train 12000 --max-holdout 4000
    python benchmarks/frontier.py run --datasets mixed_types missing_mar --synthetic-rows 5000
    python benchmarks/frontier.py report        # combine frontier-*.parquet, write doc + SVGs

This script is never run by the test suite (the unit test drives its functions on a tiny
table).
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
import sys
import tempfile
import time
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow `python benchmarks/frontier.py`
    sys.path.insert(0, str(ROOT))

from ectype.fingerprint.disclosure import POLICIES  # noqa: E402
from ectype.fingerprint.schema import DisclosurePolicySpec  # noqa: E402

RESULTS_DIR = ROOT / "benchmarks" / "results"
DOC_PATH = ROOT / "docs" / "results" / "frontier.md"
RATIO_CAP = 10.0
JOINTS = ("independent", "gaussian_copula", "gaussian_mixture_copula", "vine_copula")
FAMILY_GROUPS = ("univariate", "bivariate", "missingness", "multivariate")
SECTIONS = ("manifest", "arrays", "targets", "diagnostics", "other")

# Sensitive columns for the attribute-inference attack, per dataset.
SENSITIVE: dict[str, list[str]] = {
    "adult": ["income", "sex"],
    "credit_default": ["default payment next month", "SEX"],
    "mixed_types": ["segment", "is_member"],
    "missing_mar": ["region"],
    "mixture": ["channel"],
}

# Pareto objectives: (column, "min" | "max").
OBJECTIVES: tuple[tuple[str, str], ...] = (
    ("size_bytes", "min"),
    ("holdout_pass_rate", "max"),
    ("mia_advantage", "min"),
)

# Result schema (one row per dataset x configuration).
SCHEMA: dict[str, Any] = {
    "run_id": pl.String, "dataset": pl.String, "source": pl.String, "config": pl.String,
    "policy": pl.String, "quantile_resolution": pl.Int64, "joint": pl.String,
    "conditional": pl.Boolean, "n_train": pl.Int64, "n_holdout": pl.Int64,
    "n_synthetic": pl.Int64, "seed": pl.Int64,
    "size_bytes": pl.Int64,
    **{f"bytes_{s}": pl.Int64 for s in SECTIONS},
    "sealed_pass_rate": pl.Float64, "holdout_pass_rate": pl.Float64,
    "n_sealed": pl.Int64, "n_holdout_targets": pl.Int64,
    **{f"sealed_dist_{g}": pl.Float64 for g in FAMILY_GROUPS if g != "multivariate"},
    **{f"holdout_dist_{g}": pl.Float64 for g in FAMILY_GROUPS},
    "mia_auc": pl.Float64, "mia_auc_lo": pl.Float64, "mia_auc_hi": pl.Float64,
    "mia_advantage": pl.Float64, "dcr_median_ratio": pl.Float64,
    "dcr_closer_to_train": pl.Float64, "exact_match_rate": pl.Float64,
    "holdout_exact_match_rate": pl.Float64, "attr_gap_max": pl.Float64,
    "attr_gaps": pl.String,
    "fit_s": pl.Float64, "generate_s": pl.Float64, "eval_s": pl.Float64,
    "status": pl.String, "error": pl.String,
}


# ---------------------------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    """One point of the depth grid. ``quantile_resolution`` overrides ``standard`` when set."""

    policy: str
    joint: str
    quantile_resolution: int | None = None
    conditional: bool = True

    @property
    def name(self) -> str:
        pol = self.policy if self.quantile_resolution is None else f"q{self.quantile_resolution}"
        return f"{pol}/{self.joint}"

    @property
    def policy_label(self) -> str:
        return "custom" if self.quantile_resolution is not None else self.policy

    def policy_spec(self) -> DisclosurePolicySpec:
        base = POLICIES[self.policy]
        if self.quantile_resolution is None:
            return base.model_copy()
        return DisclosurePolicySpec.model_validate(
            {**base.model_dump(), "profile": "custom",
             "quantile_resolution": int(self.quantile_resolution)})

    def effective_resolution(self) -> int:
        return int(self.policy_spec().quantile_resolution)


def build_grid(kind: str = "full") -> list[Config]:
    """Fractional design.

    ``full`` (21 configs): policy x joint (12, the complete product) + quantile resolution
    {10, 50, 200} x {gaussian_copula, vine_copula} (6) + {10, 200} x independent (2) +
    200 x gaussian_mixture_copula (1). ``small`` (3 configs) is for tests.
    """
    if kind == "small":
        return [Config("strict", "independent"), Config("standard", "gaussian_copula"),
                Config("standard", "gaussian_copula", quantile_resolution=10)]
    if kind != "full":
        raise ValueError(f"unknown grid {kind!r}")
    grid = [Config(p, j) for p in ("strict", "standard", "research") for j in JOINTS]
    grid += [Config("standard", j, quantile_resolution=q)
             for q in (10, 50, 200) for j in ("gaussian_copula", "vine_copula")]
    grid += [Config("standard", "independent", quantile_resolution=q) for q in (10, 200)]
    grid += [Config("standard", "gaussian_mixture_copula", quantile_resolution=200)]
    return grid


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------


@dataclass
class Dataset:
    name: str
    source: str
    train: pl.DataFrame
    holdout: pl.DataFrame
    sensitive: list[str]


def load_datasets(names: Sequence[str], *, max_train: int = 12_000, max_holdout: int = 4_000,
                  synthetic_rows: int = 5_000, seed: int = 0) -> list[Dataset]:
    """Real datasets are shuffled and split into disjoint train/holdout subsamples. Synthetic
    suite datasets use ``synthetic_rows`` train rows and an independent draw (seed + 1) of
    ``synthetic_rows // 3`` holdout rows from the same generator."""
    from benchmarks import fetch
    from benchmarks.synthetic_suite import SUITE

    out = []
    for name in names:
        sens = SENSITIVE.get(name, [])
        if name in SUITE:
            train, _ = SUITE[name](synthetic_rows, seed)
            hold, _ = SUITE[name](max(200, synthetic_rows // 3), seed + 1)
            out.append(Dataset(name, "synthetic", train, hold, sens))
            continue
        df = fetch.load_dataset(name, download=True)
        idx = np.random.default_rng(seed).permutation(df.height)
        n_tr = min(max_train, int(df.height * 0.75))
        n_ho = min(max_holdout, df.height - n_tr)
        out.append(Dataset(name, "real", df[idx[:n_tr]], df[idx[n_tr:n_tr + n_ho]], sens))
    return out


# ---------------------------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------------------------


def section_bytes(path: Path) -> dict[str, int]:
    """Compressed bytes per ``.dfp`` zip section, plus ``size_bytes`` (the file size, which
    also counts zip headers and the central directory)."""
    out = {f"bytes_{s}": 0 for s in SECTIONS}
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            top = info.filename.split("/", 1)[0]
            key = ("manifest" if info.filename == "manifest.json"
                   else top if top in ("arrays", "targets", "diagnostics") else "other")
            out[f"bytes_{key}"] += int(info.compress_size)
    out["size_bytes"] = int(path.stat().st_size)
    return out


def _group(family: str) -> str:
    return family.split(".", 1)[0]


def _ratio(r: Any) -> float:
    x = float(r.ratio)
    return RATIO_CAP if not math.isfinite(x) else min(x, RATIO_CAP)


def fidelity_summary(report: Any) -> dict[str, Any]:
    """Pass rates and the mean capped distance/tolerance per family group."""
    out: dict[str, Any] = {}
    sealed = report.sealed.results
    hold = report.holdout.results if report.holdout is not None else []
    out["n_sealed"] = len(sealed)
    out["n_holdout_targets"] = len(hold)
    out["sealed_pass_rate"] = float(np.mean([r.passed for r in sealed])) if sealed else math.nan
    out["holdout_pass_rate"] = float(np.mean([r.passed for r in hold])) if hold else math.nan
    for prefix, results, groups in (("sealed", sealed, FAMILY_GROUPS[:3]),
                                    ("holdout", hold, FAMILY_GROUPS)):
        for g in groups:
            vals = [_ratio(r) for r in results if _group(r.family) == g]
            out[f"{prefix}_dist_{g}"] = float(np.mean(vals)) if vals else math.nan
    return out


def leakage_summary(train: pl.DataFrame, holdout: pl.DataFrame, syn: pl.DataFrame,
                    sensitive: list[str], exclude: list[str], seed: int,
                    n_bootstrap: int) -> dict[str, Any]:
    from ectype.privacy import run_privacy_suite

    sens = [s for s in sensitive if s in train.columns and s not in exclude]
    pr = run_privacy_suite(syn, train, holdout, sensitive=sens or None, seed=seed,
                           n_bootstrap=n_bootstrap, exclude=exclude)
    gaps = {r.column: float(r.gap) for r in pr.attribute.results} if pr.attribute else {}
    return {
        "mia_auc": float(pr.mia.auc), "mia_auc_lo": float(pr.mia.auc_ci[0]),
        "mia_auc_hi": float(pr.mia.auc_ci[1]), "mia_advantage": float(pr.mia.advantage),
        "dcr_median_ratio": float(pr.dcr.median_ratio),
        "dcr_closer_to_train": float(pr.dcr.closer_to_train_share),
        "exact_match_rate": float(pr.dcr.exact_match_rate),
        "holdout_exact_match_rate": float(pr.dcr.holdout_exact_match_rate),
        "attr_gap_max": max(gaps.values()) if gaps else math.nan,
        "attr_gaps": json.dumps(gaps, sort_keys=True),
    }


def evaluate_config(cfg: Config, ds: Dataset, reference: Any, workdir: Path, *, seed: int = 0,
                    n_bootstrap: int = 100, run_id: str = "") -> dict[str, Any]:
    """Fit, save, generate, validate (against ``reference``) and attack one configuration.
    Failures become a ``status="error"`` row instead of aborting the run."""
    import ectype as ts
    from ectype.types import Role

    row: dict[str, Any] = {
        "run_id": run_id, "dataset": ds.name, "source": ds.source, "config": cfg.name,
        "policy": cfg.policy_label, "quantile_resolution": cfg.effective_resolution(),
        "joint": cfg.joint, "conditional": cfg.conditional, "n_train": ds.train.height,
        "n_holdout": ds.holdout.height, "n_synthetic": ds.train.height, "seed": seed,
        "status": "ok", "error": None,
    }
    try:
        t0 = time.perf_counter()
        fp = ts.Profiler(policy=cfg.policy_spec(), joint=cfg.joint, seed=seed,
                         name=ds.name).fit(ds.train)
        row["fit_s"] = time.perf_counter() - t0
        path = workdir / f"{ds.name}-{cfg.name.replace('/', '-')}.dfp"
        fp.save(path)
        row.update(section_bytes(path))
        t0 = time.perf_counter()
        syn = ts.Generator.from_fingerprint(fp).generate(ds.train.height, seed=seed + 1)
        row["generate_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        report = ts.validate(reference, syn, holdout=ds.holdout, seed=seed)
        row.update(fidelity_summary(report))
        exclude = [c.name for c in reference.manifest.columns
                   if c.role in (Role.IDENTIFIER, Role.EXCLUDED)]
        row.update(leakage_summary(ds.train, ds.holdout, syn, ds.sensitive, exclude, seed,
                                   n_bootstrap))
        row["eval_s"] = time.perf_counter() - t0
    except Exception as exc:  # recorded, not fatal
        row["status"], row["error"] = "error", f"{type(exc).__name__}: {exc}"
    return row


def to_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Rows -> a frame with exactly ``SCHEMA`` (missing values are null)."""
    data = {k: [r.get(k) for r in rows] for k in SCHEMA}
    for k, dtype in SCHEMA.items():
        if dtype == pl.Float64:
            data[k] = [None if v is None else float(v) for v in data[k]]
    return pl.DataFrame(data, schema=SCHEMA)


# ---------------------------------------------------------------------------------------------
# Pareto
# ---------------------------------------------------------------------------------------------


def pareto_mask(points: np.ndarray, senses: Sequence[str]) -> np.ndarray:
    """``True`` for non-dominated rows of ``points`` (n x k). ``senses[j]`` is "min" or "max".
    A point is dominated when another is at least as good on every objective and strictly
    better on one. Rows containing NaN are never on the front (and never dominate)."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != len(senses):
        raise ValueError("points must be n x len(senses)")
    sign = np.array([1.0 if s == "min" else -1.0 if s == "max" else np.nan for s in senses])
    if np.isnan(sign).any():
        raise ValueError(f"senses must be 'min' or 'max': {senses}")
    x = pts * sign                                         # everything minimized
    valid = ~np.isnan(x).any(axis=1)
    keep = valid.copy()
    for i in np.flatnonzero(valid):
        others = x[valid]
        dominated = np.any(np.all(others <= x[i], axis=1) & np.any(others < x[i], axis=1))
        keep[i] = not dominated
    return keep


def add_pareto(df: pl.DataFrame, objectives: Sequence[tuple[str, str]] = OBJECTIVES
               ) -> pl.DataFrame:
    """Add a boolean ``pareto`` column, computed per dataset over ``status == "ok"`` rows."""
    parts = []
    for (_name,), part in df.group_by(["dataset"], maintain_order=True):
        ok = (part["status"] == "ok").to_numpy()
        pts = part.select([c for c, _ in objectives]).to_numpy().astype(float)
        mask = np.zeros(part.height, dtype=bool)
        if ok.any():
            mask[ok] = pareto_mask(pts[ok], [s for _, s in objectives])
        parts.append(part.with_columns(pl.Series("pareto", mask)))
    if not parts:
        return df.with_columns(pl.lit(False).alias("pareto"))
    return pl.concat(parts)


# ---------------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------------


def run_dataset(ds: Dataset, configs: Sequence[Config], *, seed: int = 0,
                n_bootstrap: int = 100, run_id: str = "", verbose: bool = True
                ) -> pl.DataFrame:
    """Fit the shared reference fingerprint, then evaluate every configuration."""
    import ectype as ts

    rows = []
    with tempfile.TemporaryDirectory(prefix="frontier-") as tmp:
        t0 = time.perf_counter()
        reference = ts.Profiler(policy="standard", joint="gaussian_copula", seed=seed,
                                name=ds.name).fit(ds.train)
        if verbose:
            print(f"[{ds.name}] reference fitted in {time.perf_counter() - t0:.1f}s "
                  f"({ds.train.height} train / {ds.holdout.height} holdout rows)", flush=True)
        for i, cfg in enumerate(configs, 1):
            t0 = time.perf_counter()
            row = evaluate_config(cfg, ds, reference, Path(tmp), seed=seed,
                                  n_bootstrap=n_bootstrap, run_id=run_id)
            rows.append(row)
            if verbose:
                msg = (f"size={row.get('size_bytes')} hold={row.get('holdout_pass_rate', 0):.3f} "
                       f"adv={row.get('mia_advantage', 0):.3f}" if row["status"] == "ok"
                       else row["error"])
                print(f"[{ds.name}] {i:2d}/{len(configs)} {cfg.name:34s} "
                      f"{time.perf_counter() - t0:5.1f}s  {msg}", flush=True)
    return add_pareto(to_frame(rows))


def _stamp() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")


def cmd_run(args: argparse.Namespace) -> int:
    configs = build_grid(args.grid)
    if args.max_configs:
        configs = configs[:args.max_configs]
    run_id = f"frontier-{_stamp()}"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    for ds in load_datasets(args.datasets, max_train=args.max_train,
                            max_holdout=args.max_holdout, synthetic_rows=args.synthetic_rows,
                            seed=args.seed):
        t0 = time.perf_counter()
        df = run_dataset(ds, configs, seed=args.seed, n_bootstrap=args.n_bootstrap,
                         run_id=run_id)
        out = RESULTS_DIR / f"frontier-{ds.name}.parquet"
        df.write_parquet(out)
        print(f"[{ds.name}] {df.height} configs in {time.perf_counter() - t0:.0f}s -> {out}",
              flush=True)
    print(f"total {time.perf_counter() - t_all:.0f}s")
    return 0


# ---------------------------------------------------------------------------------------------
# Report: SVG plots and markdown
# ---------------------------------------------------------------------------------------------

JOINT_COLORS = {"independent": "#2a78d6", "gaussian_copula": "#eb6834",
                "gaussian_mixture_copula": "#1baf7a", "vine_copula": "#eda100"}
JOINT_SHORT = {"independent": "indep", "gaussian_copula": "gauss",
               "gaussian_mixture_copula": "gmm", "vine_copula": "vine"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _marker(policy: str, x: float, y: float, color: str, ring: bool, tip: str) -> str:
    stroke = f'stroke="{INK}" stroke-width="2"' if ring else f'stroke="{SURFACE}" stroke-width="1.5"'
    r = 6.0
    if policy == "strict":
        shape = (f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r:.0f}" '
                 f'height="{2 * r:.0f}" rx="1.5" fill="{color}" {stroke}/>')
    elif policy == "research":
        pts = f"{x:.1f},{y - r - 1:.1f} {x + r + 1:.1f},{y + r:.1f} {x - r - 1:.1f},{y + r:.1f}"
        shape = f'<polygon points="{pts}" fill="{color}" {stroke}/>'
    elif policy == "custom":
        pts = f"{x:.1f},{y - r - 1:.1f} {x + r + 1:.1f},{y:.1f} {x:.1f},{y + r + 1:.1f} {x - r - 1:.1f},{y:.1f}"
        shape = f'<polygon points="{pts}" fill="{color}" {stroke}/>'
    else:
        shape = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" {stroke}/>'
    return f'<g><title>{html.escape(tip)}</title>{shape}</g>'


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return [lo]
    step = 10 ** math.floor(math.log10((hi - lo) / n))
    for m in (1, 2, 2.5, 5, 10):
        if (hi - lo) / (step * m) <= n:
            step *= m
            break
    start = math.ceil(lo / step) * step
    return [start + i * step for i in range(int((hi - start) / step) + 1)]


def _fmt_bytes(b: float) -> str:
    return f"{b / 1e6:.1f} MB" if b >= 1e6 else f"{b / 1e3:.0f} kB" if b >= 1e3 else f"{b:.0f} B"


def scatter_svg(df: pl.DataFrame, x: str, y: str, *, title: str, xlabel: str, ylabel: str,
                logx: bool = False) -> str:
    """Small multiples (one panel per dataset): color = joint model, shape = policy,
    dark ring = Pareto-optimal. Hover titles name each configuration."""
    ok = df.filter(pl.col("status") == "ok")
    datasets = list(dict.fromkeys(ok["dataset"].to_list()))
    cols = 2
    pw, ph, ml, mr, mt, mb = 360, 250, 62, 14, 30, 44
    rows_n = max(1, math.ceil(len(datasets) / cols))
    W, H0 = cols * (pw + ml + mr), 56
    H = H0 + rows_n * (ph + mt + mb) + 70
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
           f'height="{H}" font-family="system-ui, -apple-system, Segoe UI, sans-serif" '
           f'font-size="11" role="img" aria-label="{html.escape(title)}">',
           f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
           f'<text x="16" y="24" font-size="15" font-weight="600" fill="{INK}">'
           f'{html.escape(title)}</text>',
           f'<text x="16" y="42" fill="{INK2}">Dark ring = Pareto-optimal (min size, max '
           f'holdout pass rate, min MIA advantage), computed per dataset.</text>']
    for k, name in enumerate(datasets):
        part = ok.filter(pl.col("dataset") == name)
        ox = (k % cols) * (pw + ml + mr) + ml
        oy = H0 + (k // cols) * (ph + mt + mb) + mt
        xs = part[x].cast(pl.Float64).to_numpy()
        ys = part[y].cast(pl.Float64).to_numpy()
        tx = np.log10(np.maximum(xs, 1.0)) if logx else xs
        x0, x1 = float(np.nanmin(tx)), float(np.nanmax(tx))
        y0, y1 = float(np.nanmin(ys)), float(np.nanmax(ys))
        padx = (x1 - x0) * 0.08 or (0.1 if logx else abs(x0) * 0.1 or 0.01)
        pady = (y1 - y0) * 0.1 or (abs(y0) * 0.05 or 0.01)
        x0, x1, y0, y1 = x0 - padx, x1 + padx, y0 - pady, y1 + pady

        def sx(v: float, x0: float = x0, x1: float = x1, ox: int = ox) -> float:
            return ox + (v - x0) / (x1 - x0) * pw

        def sy(v: float, y0: float = y0, y1: float = y1, oy: int = oy) -> float:
            return oy + ph - (v - y0) / (y1 - y0) * ph

        out.append(f'<text x="{ox}" y="{oy - 10}" font-size="13" font-weight="600" '
                   f'fill="{INK}">{html.escape(name)}</text>')
        for t in _ticks(y0, y1):
            out.append(f'<line x1="{ox}" x2="{ox + pw}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" '
                       f'stroke="{GRID}"/>')
            out.append(f'<text x="{ox - 6}" y="{sy(t) + 4:.1f}" text-anchor="end" '
                       f'fill="{INK2}">{t:.3g}</text>')
        if logx:
            xt = [math.log10(v) for v in _ticks(10 ** x0, 10 ** x1) if v > 0]
            labels = [_fmt_bytes(10 ** t) for t in xt]
        else:
            xt = _ticks(x0, x1)
            labels = [f"{t:.3g}" for t in xt]
        for t, lab in zip(xt, labels):
            out.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{oy}" y2="{oy + ph}" '
                       f'stroke="{GRID}"/>')
            out.append(f'<text x="{sx(t):.1f}" y="{oy + ph + 15}" text-anchor="middle" '
                       f'fill="{INK2}">{lab}</text>')
        out.append(f'<line x1="{ox}" x2="{ox + pw}" y1="{oy + ph}" y2="{oy + ph}" '
                   f'stroke="{INK2}"/>')
        out.append(f'<line x1="{ox}" x2="{ox}" y1="{oy}" y2="{oy + ph}" stroke="{INK2}"/>')
        out.append(f'<text x="{ox + pw / 2}" y="{oy + ph + 32}" text-anchor="middle" '
                   f'fill="{INK}">{html.escape(xlabel)}</text>')
        out.append(f'<text transform="translate({ox - 46},{oy + ph / 2}) rotate(-90)" '
                   f'text-anchor="middle" fill="{INK}">{html.escape(ylabel)}</text>')
        recs = part.to_dicts()
        order = sorted(range(len(recs)), key=lambda i: recs[i]["pareto"])  # front drawn last
        for i in order:
            r = recs[i]
            if not (math.isfinite(tx[i]) and math.isfinite(ys[i])):
                continue
            tip = (f"{r['config']}: size {_fmt_bytes(r['size_bytes'])}, holdout pass "
                   f"{r['holdout_pass_rate']:.3f}, MIA adv {r['mia_advantage']:.3f}"
                   + (" (Pareto)" if r["pareto"] else ""))
            out.append(_marker(r["policy"], sx(tx[i]), sy(ys[i]), JOINT_COLORS[r["joint"]],
                               bool(r["pareto"]), tip))
    # legend
    ly = H - 52
    lx = 16
    out.append(f'<text x="{lx}" y="{ly}" font-weight="600" fill="{INK}">Joint model</text>')
    lx += 82
    for j, c in JOINT_COLORS.items():
        out.append(f'<circle cx="{lx + 6}" cy="{ly - 4}" r="6" fill="{c}"/>')
        out.append(f'<text x="{lx + 16}" y="{ly}" fill="{INK}">{j}</text>')
        lx += 30 + 6.2 * len(j)
    ly += 26
    lx = 16
    out.append(f'<text x="{lx}" y="{ly}" font-weight="600" fill="{INK}">Policy</text>')
    lx += 82
    for p, lab in (("strict", "strict"), ("standard", "standard"), ("research", "research"),
                   ("custom", "standard + quantile_resolution override")):
        out.append(_marker(p, lx + 6, ly - 4, INK2, False, lab))
        out.append(f'<text x="{lx + 18}" y="{ly}" fill="{INK}">{lab}</text>')
        lx += 34 + 6.2 * len(lab)
    out.append(_marker("standard", lx + 6, ly - 4, SURFACE, True, "Pareto"))
    out.append(f'<text x="{lx + 18}" y="{ly}" fill="{INK}">Pareto-optimal</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _f(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:.{nd}f}"


def dataset_table(part: pl.DataFrame) -> str:
    head = ("| config | q | size | arrays | targets | sealed pass | holdout pass | "
            "uni d | biv d | miss d | multi d | MIA AUC | MIA adv | DCR ratio | exact | "
            "attr gap | fit s | gen s | Pareto |")
    sep = "|" + "---|" * 19
    lines = [head, sep]
    for r in part.sort("size_bytes").to_dicts():
        if r["status"] != "ok":
            lines.append(f"| {r['config']} | | error: {r['error']} |" + " |" * 16)
            continue
        lines.append(
            f"| {r['config']} | {r['quantile_resolution']} | {_fmt_bytes(r['size_bytes'])} | "
            f"{_fmt_bytes(r['bytes_arrays'])} | {_fmt_bytes(r['bytes_targets'])} | "
            f"{_f(r['sealed_pass_rate'])} | {_f(r['holdout_pass_rate'])} | "
            f"{_f(r['holdout_dist_univariate'], 2)} | {_f(r['holdout_dist_bivariate'], 2)} | "
            f"{_f(r['holdout_dist_missingness'], 2)} | {_f(r['holdout_dist_multivariate'], 2)} | "
            f"{_f(r['mia_auc'])} | {_f(r['mia_advantage'])} | {_f(r['dcr_median_ratio'])} | "
            f"{_f(r['exact_match_rate'], 4)} | {_f(r['attr_gap_max'])} | {_f(r['fit_s'], 1)} | "
            f"{_f(r['generate_s'], 2)} | {'**yes**' if r['pareto'] else ''} |")
    return "\n".join(lines)


FINDINGS_BEGIN = "<!-- findings:begin -->"
FINDINGS_END = "<!-- findings:end -->"


def render_doc(df: pl.DataFrame, svgs: list[str], findings: str) -> str:
    ok = df.filter(pl.col("status") == "ok")
    meta = []
    for (name,), part in df.group_by(["dataset"], maintain_order=True):
        r = part.row(0, named=True)
        meta.append(f"| {name} | {r['source']} | {r['n_train']} | {r['n_holdout']} | "
                    f"{r['n_synthetic']} | {', '.join(SENSITIVE.get(name, [])) or '–'} | "
                    f"{part.height} | {int((part['status'] == 'ok').sum())} |")
    total_s = float(ok["fit_s"].sum() + ok["generate_s"].sum() + ok["eval_s"].sum())
    parts = [
        "# Size–fidelity–leakage frontier (M28)",
        "",
        "Generated by `benchmarks/frontier.py` (design doc §1.1, §10.4; build map M28). "
        f"Raw results: `benchmarks/results/frontier-*.parquet` and `frontier.json`. "
        f"Run id(s): {', '.join(sorted(set(df['run_id'].to_list())))}.",
        "",
        "## Method",
        "",
        "**Grid.** A fractional design of 21 configurations per dataset over three depth knobs:",
        "",
        "- the complete product policy ∈ {strict, standard, research} × joint ∈ {independent, "
        "gaussian_copula, gaussian_mixture_copula, vine_copula} (12 configurations);",
        "- quantile resolution ∈ {10, 50, 200} on a custom policy that is `standard` in every "
        "other respect (labelled `q10`, `q50`, `q200`), crossed with gaussian_copula and "
        "vine_copula (6), with independent at 10 and 200 (2), and with "
        "gaussian_mixture_copula at 200 (1). `standard` itself is the q100 point.",
        "",
        "Conditional categoricals (the M17 Chow-Liu decode) are **not** ablated: `Profiler` "
        "does not expose the switch (only `MixedEncoder.fit(conditional=...)` does), so every "
        "configuration uses the default (on).",
        "",
        "**Size.** Total `.dfp` file bytes, plus compressed bytes per zip section "
        "(`manifest.json`, `arrays/`, `targets/`, `diagnostics/`).",
        "",
        "**Fidelity against a common reference.** Each fingerprint seals its own targets, "
        "measured under its own policy: a strict fingerprint stores coarser, clipped targets "
        "and a research one stores sharper ones, and the sealed partition differs. Scoring "
        "each configuration on its own seal would therefore compare different exams. Instead, "
        "per dataset one **reference** fingerprint is fitted (standard policy, Gaussian "
        "copula, same train rows, same seed), and every configuration's synthetic output is "
        "validated against *that* fingerprint's sealed targets and against the row-level "
        "holdout (each reference target re-measured on held-out real rows, plus the "
        "data-requiring energy-distance and C2ST checks). All configurations sit the same "
        "exam. The reference is itself one of the grid points (`standard/gaussian_copula`), so "
        "its sealed pass rate is the in-sample case; holdout is the out-of-sample measure and "
        "the fidelity axis of the frontier.",
        "",
        "Per family group (univariate, bivariate, missingness, multivariate) the tables report "
        f"the mean normalized distance `distance / tolerance` (capped at {RATIO_CAP:g}; "
        "≤ 1 means within tolerance) on the holdout targets. Sealed per-family values are in "
        "the Parquet file (`sealed_dist_*`).",
        "",
        "**Leakage.** `ectype.privacy` attacks on the synthetic sample (as many rows "
        "as train) versus the train rows (members) and holdout rows (non-members): "
        "distance-based MIA AUC (with bootstrap 95% CI) and advantage max(TPR − FPR), the "
        "median DCR ratio train/holdout (1 = no memorization signal), the exact-match rate, "
        "and the kNN attribute-inference gap (member − non-member accuracy) on the sensitive "
        "columns listed below. Identifier columns are excluded from the attacks.",
        "",
        "**Pareto set.** Per dataset, the configurations not dominated on (size ↓, holdout pass "
        "rate ↑, MIA advantage ↓). The advantage of a no-leak generator is not 0: with ~4000 "
        "members and non-members, max(TPR − FPR) has a noise floor of about 0.02–0.03, so "
        "advantage differences below that are not meaningful and Pareto membership on that "
        "axis is partly noise.",
        "",
        "| dataset | source | train rows | holdout rows | synthetic rows | sensitive columns | "
        "configs | ok |",
        "|---|---|---|---|---|---|---|---|",
        *meta,
        "",
        f"Single seed (0), one process. Summed fit + generate + evaluate time over all "
        f"configurations: {total_s / 60:.1f} min (the per-dataset reference fit is extra).",
        "",
        "## Plots",
        "",
        *[f"![{Path(s).stem}]({Path(s).name})\n" for s in svgs],
        "## Findings",
        "",
        FINDINGS_BEGIN,
        findings.strip() or "_To be written from the tables below._",
        FINDINGS_END,
        "",
        "## Pareto set",
        "",
        "| dataset | config | size | holdout pass | sealed pass | MIA adv | MIA AUC | "
        "attr gap |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in ok.filter(pl.col("pareto")).sort(["dataset", "size_bytes"]).to_dicts():
        parts.append(f"| {r['dataset']} | {r['config']} | {_fmt_bytes(r['size_bytes'])} | "
                     f"{_f(r['holdout_pass_rate'])} | {_f(r['sealed_pass_rate'])} | "
                     f"{_f(r['mia_advantage'])} | {_f(r['mia_auc'])} | "
                     f"{_f(r['attr_gap_max'])} |")
    parts += ["", "## Results per dataset", "",
              "Columns: `q` effective quantile resolution; `uni/biv/miss/multi d` mean "
              "holdout distance/tolerance per family group; `exact` exact-match rate; "
              "`attr gap` the largest attribute-inference gap over the sensitive columns. "
              "Sorted by size.", ""]
    for (name,), part in df.group_by(["dataset"], maintain_order=True):
        parts += [f"### {name}", "", dataset_table(part), ""]
    return "\n".join(parts) + "\n"


def cmd_report(args: argparse.Namespace) -> int:
    files = sorted(RESULTS_DIR.glob("frontier-*.parquet"))
    if not files:
        print("no frontier-*.parquet results; run `frontier.py run` first")
        return 1
    df = add_pareto(pl.concat([pl.read_parquet(f).drop("pareto", strict=False)
                               for f in files]))
    (RESULTS_DIR / "frontier.json").write_text(
        json.dumps({"generated": _stamp(), "objectives": OBJECTIVES, "rows": df.to_dicts()},
                   indent=1, default=str), encoding="utf-8")
    doc_dir = DOC_PATH.parent
    doc_dir.mkdir(parents=True, exist_ok=True)
    plots = [
        ("frontier-size-fidelity.svg", "size_bytes", "holdout_pass_rate",
         "Fingerprint size vs holdout fidelity", "fingerprint size (log scale)",
         "holdout pass rate", True),
        ("frontier-leakage-fidelity.svg", "mia_advantage", "holdout_pass_rate",
         "Membership-inference advantage vs holdout fidelity", "MIA advantage max(TPR−FPR)",
         "holdout pass rate", False),
        ("frontier-size-leakage.svg", "size_bytes", "dcr_closer_to_train",
         "Fingerprint size vs DCR closer-to-train share", "fingerprint size (log scale)",
         "closer-to-train share (0.5 = none)", True),
    ]
    svgs = []
    for fname, x, y, title, xl, yl, logx in plots:
        (doc_dir / fname).write_text(scatter_svg(df, x, y, title=title, xlabel=xl, ylabel=yl,
                                                 logx=logx), encoding="utf-8")
        svgs.append(fname)
    findings = ""
    if DOC_PATH.exists():
        text = DOC_PATH.read_text(encoding="utf-8")
        if FINDINGS_BEGIN in text and FINDINGS_END in text:
            findings = text.split(FINDINGS_BEGIN, 1)[1].split(FINDINGS_END, 1)[0]
    DOC_PATH.write_text(render_doc(df, svgs, findings), encoding="utf-8")
    print(f"wrote {DOC_PATH}, {len(svgs)} SVGs, {RESULTS_DIR / 'frontier.json'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="evaluate the grid on datasets")
    r.add_argument("--datasets", nargs="+", required=True)
    r.add_argument("--grid", default="full", choices=["full", "small"])
    r.add_argument("--max-configs", type=int, default=0, help="truncate the grid (0 = all)")
    r.add_argument("--max-train", type=int, default=12_000)
    r.add_argument("--max-holdout", type=int, default=4_000)
    r.add_argument("--synthetic-rows", type=int, default=5_000)
    r.add_argument("--n-bootstrap", type=int, default=100)
    r.add_argument("--seed", type=int, default=0)
    sub.add_parser("report", help="combine results, write frontier.json, doc and SVGs")
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
