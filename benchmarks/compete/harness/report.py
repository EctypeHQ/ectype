"""Build docs/results/compete.md and docs/results/compete-ranks.svg from the result rows.

Only needs polars + numpy (works in the compete venv and in ectype's own venv).

Which rows are reported (``select_rows``), given ``--origins`` earliest first:

* **Ectype's rows all come from one pass**: the last origin listed that has any. A method name
  does not mean the same thing on every engine (``ectype`` passes nothing to ``Profiler``, so
  it was the Gaussian copula before ADR-0015 and is the chain copula since), so rows of two
  engine builds are never merged into one cell, not even to fill a missing seed.
* **The other methods** do not depend on the engine: for them a later origin replaces an
  earlier one per (dataset, method, seed), as it always did (``local`` then ``remote``).
* Smoke rows are never reported.

How Ectype's rows are named (``describe_engine``): each row records what it fitted. When that
is what the method name means today (``specs.ECTYPE_FITS``) the row carries today's name, and
``ectype`` is the headline row "Ectype (default)". Rows of an earlier engine are named by what
they measured, with the engine build, and the report says that today's default is not in it.

What is ranked (``default_twins``): every method with results on every dataset, each model
once. An Ectype method whose every run fitted the model the default fitted and scored the same
(``effort="best"`` on tables the work budget does not limit, ``joint="auto"`` where it keeps
the default) is the default again: its rows stay in the tables, and it is not ranked a second
time, which would cost the default row half a place wherever it leads and move every method
below it down.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import math
import platform
import re
import tomllib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from harness.common import (
    BENCH_DIR,
    COMPETE_DIR,
    DOC_PATH,
    SVG_NAME,
    atomic_write_text,
    dist_version,
)
from harness.results import load_rows
from harness.specs import (
    DATASET_ORDER,
    DATASETS,
    ECTYPE_FITS,
    FINAL_ECTYPE,
    METHODS,
    is_ectype,
)

T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306,
        10: 2.262}
METHOD_ORDER = ["ectype", "ectype-fast", "ectype-best", "ectype-auto", "ectype-forest",
                "ectype-chain", "ectype-independent",
                "sdv-gaussiancopula", "cart", "arf", "sdv-ctgan", "sdv-tvae", "mostlyai",
                "synthcity-ddpm", "real-train"]

#: what the passes are, for the provenance paragraph (an origin not listed is named as is)
PASS_NAMES = {"local": "local lane", "remote": "first pass", "remote2": "second pass",
              "remote3": "third pass", "remote4": "final pass"}
#: Engine commits of passes whose rows record only the source hash, as written down in
#: remote/RUNLOG.md at the time. Rows of later passes carry their commit themselves.
RUNLOG_COMMITS = {"9159f0ca1769c81b": "307c6ea"}
RUNLOG = "benchmarks/compete/remote/RUNLOG.md"
ADR_DEFAULTS = "[ADR-0015](../adr/0015-defaults-and-dirty-data.md)"
KIND_WORDS = {"gaussian_copula": "Gaussian copula", "chain_copula": "chain copula",
              "forest_copula": "forest copula", "vine_copula": "vine copula",
              "gaussian_mixture_copula": "Gaussian mixture copula",
              "independent": "independent marginals"}


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    better: int                              # +1 higher is better, -1 lower is better
    group: str
    fmt: str = "{:.3f}"
    clip: Callable[[float], float] | None = None
    short: str = ""                          # two-line SVG header, lines split by "|"


METRICS = [
    Metric("quality_score", "SDMetrics quality", +1, "Fidelity", short="SDMetrics|quality"),
    Metric("column_shapes", "Column shapes", +1, "Fidelity", short="Column|shapes"),
    Metric("column_pair_trends", "Pair trends", +1, "Fidelity", short="Pair|trends"),
    Metric("detection_auc", "Detection AUC", -1, "Detection", clip=lambda v: max(v, 0.5),
           short="Detection|AUC"),
    Metric("tstr", "TSTR", +1, "Utility", short="TSTR"),
    Metric("mia_auc", "MIA AUC", -1, "Privacy", clip=lambda v: max(v, 0.5),
           short="MIA|AUC"),
    Metric("dcr_plain_ratio", "DCR syn/real", +1, "Privacy", clip=lambda v: min(v, 1.0),
           short="DCR|syn/real"),
    Metric("exact_match_excess", "Exact-match excess", -1, "Privacy", fmt="{:.4f}",
           short="Exact-match|excess"),
    Metric("time_s", "Fit + sample seconds", -1, "Cost", fmt="{:.0f}",
           short="Fit+sample|time"),
    Metric("peak_rss_mb", "Peak RSS MB", -1, "Cost", fmt="{:.0f}", short="Peak|RSS"),
]
BY_KEY = {m.key: m for m in METRICS}


# ------------------------------------------------------------------------------- loading


@dataclass
class Selection:
    """The rows a report uses, and what was left out and why."""

    df: pl.DataFrame
    origins: list[str]
    engine_origin: str | None = None           # the one pass every Ectype row comes from
    unused: dict[str, tuple[int, list[str]]] = field(default_factory=dict)
    # ^ origin -> (Ectype rows of an earlier pass that are not used, their source hashes)
    replaced: int = 0                          # other methods' rows replaced by a later origin
    same_as_default: int = 0                   # ectype-chain rows not shown (see build_report)
    smoke_rows: int = 0


def select_rows(origins: list[str], include_smoke: bool = False) -> Selection:
    """See the module docstring: one pass for Ectype's rows, later-origin-wins for the rest."""
    df = load_rows([o for o in origins if include_smoke or o != "smoke"])
    sel = Selection(df, list(origins))
    if df.height == 0:
        return sel
    if not include_smoke:
        df = df.filter(pl.col("smoke").fill_null(0) == 0)
    sel.smoke_rows = df.filter(pl.col("smoke").fill_null(0) != 0).height
    ours = pl.col("method").str.starts_with("ectype")
    engine, others = df.filter(ours), df.filter(~ours)
    have = set(engine["origin"].to_list())
    sel.engine_origin = next((o for o in reversed(origins) if o in have), None)
    for o in origins:
        part = engine.filter(pl.col("origin") == o)
        if o != sel.engine_origin and part.height:
            hashes = sorted({h for h in part["ectype_src_hash"].to_list() if h})
            sel.unused[o] = (part.height, hashes)
    engine = engine.filter(pl.col("origin") == sel.engine_origin)
    rank = {o: -i for i, o in enumerate(origins)}
    before = others.height
    others = (others.with_columns(pl.col("origin").replace_strict(rank, default=1,
                                                                  return_dtype=pl.Int64)
                                  .alias("_pref"))
              .sort(["_pref", "finished_at"], descending=[False, True])
              .unique(subset=["dataset", "method", "seed"], keep="first", maintain_order=True)
              .drop("_pref"))
    sel.replaced = before - others.height
    df = pl.concat([engine, others], how="diagonal_relaxed")
    sel.df = df.with_columns((pl.col("fit_s") + pl.col("sample_s")).alias("time_s"))
    return sel


@dataclass
class Engine:
    """What the Ectype rows of a report measured, and how they are named."""

    origin: str | None
    current: bool                      # every row is what its method name means today
    default_kind: str | None           # what Profiler() fitted in this pass
    hashes: Counter
    commits: Counter
    trees: Counter                     # git tree ids of src/ectype, where the rows have them
    commit_source: str                 # "rows" | "runlog" | ""
    tag: str                           # short name of the build for row labels
    facts: dict[str, dict[str, Any]]   # method -> kinds, efforts, limited, known, ok
    names: dict[str, str] = field(default_factory=dict)      # markdown row names
    plain: dict[str, str] = field(default_factory=dict)      # the same without markup


def describe_engine(sel: Selection) -> Engine:
    df = sel.df
    ok = (df.filter(pl.col("method").str.starts_with("ectype") & (pl.col("status") == "ok"))
          if df.height else df)
    facts: dict[str, dict[str, Any]] = {}
    for r in ok.iter_rows(named=True) if ok.height else ():
        f = facts.setdefault(r["method"], {"kinds": Counter(), "efforts": Counter(),
                                           "limited": 0, "known": 0, "ok": 0})
        f["ok"] += 1
        f["kinds"][r.get("joint_kind")] += 1
        f["efforts"][r.get("effort")] += 1
        if r.get("joint_limited") is not None and r.get("joint_kind") == "chain_copula":
            # only the chain copula has a work budget
            f["known"] += 1
            f["limited"] += bool(r["joint_limited"])
    current = True
    for m, f in facts.items():
        kind, effort = ECTYPE_FITS.get(m, (None, None))
        if set(f["efforts"]) != {effort} or (kind is not None and set(f["kinds"]) != {kind}):
            current = False
    hashes = Counter(h for h in (ok["ectype_src_hash"].to_list() if ok.height else []) if h)
    commits = Counter(c for c in (ok["ectype_commit"].to_list() if ok.height else []) if c)
    trees = Counter(t for t in (ok["ectype_tree"].to_list() if ok.height else []) if t)
    source = "rows" if commits else ""
    if not commits and hashes and all(h in RUNLOG_COMMITS for h in hashes):
        commits = Counter({RUNLOG_COMMITS[h]: n for h, n in hashes.items()})
        source = "runlog"
    if len(commits) == 1:
        tag = next(iter(commits))[:7]
    elif len(hashes) == 1:
        tag = next(iter(hashes))[:8]
    else:
        tag = sel.engine_origin or "?"
    default = facts.get("ectype", {}).get("kinds")
    eng = Engine(sel.engine_origin, current, default.most_common(1)[0][0] if default else None,
                 hashes, commits, trees, source, tag, facts)
    for m in METHOD_ORDER:
        if not is_ectype(m):
            eng.names[m] = f"`{m}`"
            eng.plain[m] = "real train (ref.)" if m == "real-train" else m
        elif current:
            eng.names[m] = "**Ectype** (default)" if m == "ectype" else f"`{m}`"
            eng.plain[m] = "Ectype (default)" if m == "ectype" else m
        elif m == "ectype":
            words = KIND_WORDS.get(str(eng.default_kind), str(eng.default_kind))
            eng.plain[m] = f"Ectype {words} (default of engine {tag})"
            eng.names[m] = eng.plain[m]
        else:
            eng.plain[m] = f"{m} (engine {tag})"
            eng.names[m] = f"`{m}` (engine {tag})"
    return eng


def ci(values: list[float]) -> tuple[float, float | None]:
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return float("nan"), None
    if a.size == 1:
        return float(a[0]), None
    t = T975.get(int(a.size), 1.96)
    return float(a.mean()), float(t * a.std(ddof=1) / math.sqrt(a.size))


@dataclass
class Cell:
    rows: list[dict[str, Any]]

    @property
    def ok(self) -> list[dict[str, Any]]:
        return [r for r in self.rows if r["status"] == "ok"]

    def statuses(self) -> Counter:
        return Counter(r["status"] for r in self.rows)

    def values(self, key: str) -> list[float]:
        return [float(r[key]) for r in self.ok if r.get(key) is not None
                and not (isinstance(r[key], float) and math.isnan(r[key]))]

    def mean(self, key: str) -> float | None:
        v = self.values(key)
        return float(np.mean(v)) if v else None

    def by_seed(self, key: str) -> dict[int, float]:
        return {int(r["seed"]): float(r[key]) for r in self.ok if r.get(key) is not None}


def build_cells(df: pl.DataFrame) -> dict[tuple[str, str], Cell]:
    cells: dict[tuple[str, str], Cell] = {}
    for r in df.iter_rows(named=True):
        cells.setdefault((r["dataset"], r["method"]), Cell([])).rows.append(r)
    return cells


# ------------------------------------------------------------------------------- ranking


def _rank(values: dict[str, float | None], better: int) -> dict[str, float]:
    """Average ranks (1 = best); missing values tie for last place."""
    present = {m: v for m, v in values.items() if v is not None}
    missing = [m for m in values if m not in present]
    order = sorted(present, key=lambda m: -better * present[m])
    ranks: dict[str, float] = {}
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and math.isclose(present[order[j + 1]], present[order[i]],
                                                  rel_tol=1e-12, abs_tol=1e-12):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    if missing:
        last = (len(present) + 1 + len(values)) / 2
        for m in missing:
            ranks[m] = last
    return ranks


def rank_table(cells: dict[tuple[str, str], Cell], datasets: list[str], methods: list[str]
               ) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, list[float]]] = {m: {k.key: [] for k in METRICS} for m in methods}
    for d in datasets:
        for metric in METRICS:
            vals: dict[str, float | None] = {}
            for m in methods:
                cell = cells.get((d, m))
                v = cell.mean(metric.key) if cell else None
                if v is not None and metric.clip:
                    v = metric.clip(v)
                vals[m] = v
            for m, r in _rank(vals, metric.better).items():
                out[m][metric.key].append(r)
    return {m: {k: float(np.mean(v)) for k, v in mk.items() if v} for m, mk in out.items()}


TWIN_KEYS = ("quality_score", "column_shapes", "column_pair_trends", "detection_auc", "tstr",
             "mia_auc", "dcr_plain_ratio", "exact_match_excess")


def default_twins(cells: dict[tuple[str, str], Cell], datasets: list[str],
                  methods: list[str]) -> list[str]:
    """Ectype methods of ``methods`` that are the default row again: on every dataset and
    seed the method has an ok row where the default has one, the two rows record the same
    joint model, the work budget limited neither fit unless both ran at the same effort, and
    every score of ``TWIN_KEYS`` is equal. Decided from the rows alone; a single run that
    differs keeps the method ranked."""
    if "ectype" not in methods:
        return []
    out = []
    for m in methods:
        if m == "ectype" or not is_ectype(m):
            continue
        same = True
        for d in datasets:
            ca, cb = cells.get((d, m)), cells.get((d, "ectype"))
            ra = {int(r["seed"]): r for r in (ca.ok if ca else [])}
            rb = {int(r["seed"]): r for r in (cb.ok if cb else [])}
            if not ra or set(ra) != set(rb):
                same = False
                break
            for seed, a in ra.items():
                b = rb[seed]
                unlimited = a.get("joint_limited") is False and b.get("joint_limited") is False
                if (a.get("joint_kind") != b.get("joint_kind") or not a.get("joint_kind")
                        or not (a.get("effort") == b.get("effort") or unlimited)):
                    same = False
                    break
                for key in TWIN_KEYS:
                    va, vb = a.get(key), b.get(key)
                    if (va is None) != (vb is None) or (va is not None and not math.isclose(
                            float(va), float(vb), rel_tol=0.0, abs_tol=1e-12)):
                        same = False
                        break
                if not same:
                    break
            if not same:
                break
        if same:
            out.append(m)
    return out


# ---------------------------------------------------------------------------- formatting


def fmt_cell(cell: Cell | None, metric: Metric, expected: int) -> str:
    if cell is None or not cell.rows:
        return "pending"
    st = cell.statuses()
    vals = cell.values(metric.key)
    if not vals:
        if st.get("timeout"):
            return f"timeout ({st['timeout']}/{len(cell.rows)})"
        if st.get("error"):
            return f"error ({st['error']}/{len(cell.rows)})"
        return "n/a"
    mean, hw = ci(vals)
    txt = metric.fmt.format(mean)
    if hw is not None:
        txt += " ± " + metric.fmt.format(hw)
    flags = []
    if len(vals) < expected:
        flags.append(f"{len(vals)}/{expected}")
    if st.get("timeout"):
        flags.append(f"{st['timeout']} timeout")
    if st.get("error"):
        flags.append(f"{st['error']} error")
    return txt + (f" ({', '.join(flags)})" if flags else "")


def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def human_s(sec: float) -> str:
    if sec < 120:
        return f"{sec:.0f} s"
    if sec < 7200:
        return f"{sec / 60:.1f} min"
    return f"{sec / 3600:.1f} h"


# -------------------------------------------------------------------------------- svg


RAMP = ["#0d366b", "#104281", "#184f95", "#1c5cab", "#256abf", "#2a78d6", "#3987e5",
        "#5598e7", "#6da7ec", "#86b6ef", "#9ec5f4", "#b7d3f6", "#cde2fb"]


def rank_svg(ranks: dict[str, dict[str, float]], methods: list[str], n_datasets: int,
             n_methods: int, labels: dict[str, str]) -> str:
    cols = [m for m in METRICS if any(m.key in ranks[x] for x in methods)]
    cw, ch, top = 74, 30, 104
    left = max(176, int(6.6 * max(len(labels.get(m, m)) for m in methods)) + 26)
    width = left + cw * len(cols) + 24
    height = top + ch * len(methods) + 64
    surface, ink, ink2, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
    title = "Average rank across datasets (1 = best)"
    ds_txt = f"{n_datasets} dataset" + ("s" if n_datasets != 1 else "")
    sub = (f"{n_methods} methods ranked on each of {ds_txt}; mean over seeds per "
           f"dataset, then ranks averaged. Darker = better.")
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           f'width="{width}" height="{height}" font-family="system-ui, -apple-system, Segoe UI, '
           f'sans-serif" font-size="12" role="img" aria-label="{html.escape(title)}">',
           f'<rect width="{width}" height="{height}" fill="{surface}"/>',
           f'<text x="16" y="26" font-size="15" font-weight="600" fill="{ink}">'
           f'{html.escape(title)}</text>',
           f'<text x="16" y="46" fill="{ink2}">{html.escape(sub)}</text>']
    groups: list[tuple[str, int, int]] = []
    for i, m in enumerate(cols):
        if groups and groups[-1][0] == m.group:
            groups[-1] = (m.group, groups[-1][1], i)
        else:
            groups.append((m.group, i, i))
    for g, a, b in groups:
        x0, x1 = left + a * cw, left + (b + 1) * cw
        out.append(f'<text x="{(x0 + x1) / 2:.1f}" y="70" text-anchor="middle" '
                   f'font-weight="600" fill="{ink2}">{html.escape(g)}</text>')
        out.append(f'<line x1="{x0 + 4}" x2="{x1 - 4}" y1="76" y2="76" stroke="{grid}"/>')
    for i, m in enumerate(cols):
        x = left + i * cw + cw / 2
        words = (m.short or m.label).split("|")
        for k, w in enumerate(words):
            out.append(f'<text x="{x:.1f}" y="{90 + 12 * k}" text-anchor="middle" '
                       f'font-size="10.5" fill="{muted}">{html.escape(w)}</text>')
    lo, hi = 1.0, float(max(n_methods, 2))
    for r, meth in enumerate(methods):
        y = top + r * ch
        weight = ' font-weight="600"' if meth.startswith("ectype") else ""
        out.append(f'<text x="{left - 10}" y="{y + ch / 2 + 4:.1f}" text-anchor="end" '
                   f'fill="{ink}"{weight}>{html.escape(labels.get(meth, meth))}</text>')
        for i, m in enumerate(cols):
            v = ranks[meth].get(m.key)
            x = left + i * cw
            if v is None:
                out.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" '
                           f'rx="4" fill="{surface}" stroke="{grid}"/>')
                continue
            t = (v - lo) / (hi - lo) if hi > lo else 0.0
            color = RAMP[min(len(RAMP) - 1, max(0, int(round(t * (len(RAMP) - 1)))))]
            idx = RAMP.index(color)
            txt_color = "#ffffff" if idx <= 6 else ink
            tip = (f"{labels.get(meth, meth)} | {m.label}: average rank {v:.2f} of "
                   f"{n_methods}")
            out.append(f'<g><title>{html.escape(tip)}</title><rect x="{x + 1}" y="{y + 1}" '
                       f'width="{cw - 2}" height="{ch - 2}" rx="4" fill="{color}"/>'
                       f'<text x="{x + cw / 2:.1f}" y="{y + ch / 2 + 4:.1f}" '
                       f'text-anchor="middle" fill="{txt_color}">{v:.1f}</text></g>')
    ly = top + ch * len(methods) + 26
    out.append(f'<text x="{left}" y="{ly + 12}" fill="{ink2}">best</text>')
    for k, color in enumerate(RAMP):
        out.append(f'<rect x="{left + 34 + k * 18}" y="{ly}" width="16" height="16" rx="3" '
                   f'fill="{color}"/>')
    out.append(f'<text x="{left + 40 + len(RAMP) * 18}" y="{ly + 12}" fill="{ink2}">worst '
               f'(rank {n_methods})</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------ report


def _registry() -> dict[str, dict[str, Any]]:
    with open(BENCH_DIR / "datasets.toml", "rb") as fh:
        return tomllib.load(fh)["datasets"]


def _paired(cells: dict[tuple[str, str], Cell], d: str, a: str, b: str, metric: Metric
            ) -> tuple[float, float | None] | None:
    ca, cb = cells.get((d, a)), cells.get((d, b))
    if not ca or not cb:
        return None
    sa, sb = ca.by_seed(metric.key), cb.by_seed(metric.key)
    common = sorted(set(sa) & set(sb))
    if not common:
        return None
    clip = metric.clip or (lambda v: v)
    return ci([clip(sa[s]) - clip(sb[s]) for s in common])


def compare(cells: dict[tuple[str, str], Cell], datasets: list[str], a: str, b: str,
            metric: Metric) -> dict[str, Any]:
    """How method ``a`` does against ``b`` on ``metric`` across datasets (paired by seed)."""
    better, worse, clear_b, clear_w, gaps = [], [], [], [], []
    for d in datasets:
        p = _paired(cells, d, a, b, metric)
        if p is None:
            continue
        mean, hw = p
        good = metric.better * mean
        gaps.append((d, mean))
        if good > 1e-12:
            better.append(d)
            if hw is not None and abs(mean) > hw:
                clear_b.append(d)
        elif good < -1e-12:
            worse.append(d)
            if hw is not None and abs(mean) > hw:
                clear_w.append(d)
    return {"better": better, "worse": worse, "clear_better": clear_b,
            "clear_worse": clear_w, "n": len(gaps), "gaps": gaps}


def wins_losses(cells: dict[tuple[str, str], Cell], datasets: list[str],
                competitors: list[str]) -> tuple[list[str], list[str]]:
    wins: list[str] = []
    losses: list[str] = []
    focus = [m for m in METRICS if m.key != "peak_rss_mb"]
    for metric in focus:
        beat, lost = [], []
        for c in competitors:
            r = compare(cells, datasets, "ectype", c, metric)
            if not r["n"]:
                continue
            tag = f"{c} ({len(r['better'])}/{r['n']})"
            if len(r["better"]) > len(r["worse"]):
                beat.append(tag)
            elif len(r["worse"]) > len(r["better"]):
                worst = sorted(r["gaps"], key=lambda g: metric.better * g[1])[:2]
                gap_txt = ", ".join(f"{d} {metric.fmt.format(abs(v))}" for d, v in worst
                                    if metric.better * v < 0)
                lost.append(f"{c} (behind on {len(r['worse'])}/{r['n']}"
                            + (f"; largest gaps {gap_txt}" if gap_txt else "") + ")")
        name = metric.label + (" (lower is better)" if metric.better < 0 else "")
        if beat:
            wins.append(f"**{name}:** ahead of {', '.join(beat)}.")
        if lost:
            losses.append(f"**{name}:** behind {', '.join(lost)}.")
    return wins, losses


def build_report(origins: list[str], doc: str | None = None, include_smoke: bool = False
                 ) -> int:
    sel = select_rows(origins, include_smoke)
    eng = describe_engine(sel)
    if eng.current and sel.df.height and {"ectype", "ectype-chain"} <= set(
            sel.df["method"].to_list()):
        # the default IS the chain copula: a row that names it fits the same model
        sel.same_as_default = sel.df.filter(pl.col("method") == "ectype-chain").height
        sel.df = sel.df.filter(pl.col("method") != "ectype-chain")
        sel.smoke_rows = sel.df.filter(pl.col("smoke").fill_null(0) != 0).height
        eng = describe_engine(sel)
    df = sel.df
    name = eng.names
    doc_path = Path(doc) if doc else DOC_PATH
    svg_path = doc_path.with_name(SVG_NAME)
    reg = _registry()
    cells = build_cells(df) if df.height else {}
    datasets = [d for d in DATASET_ORDER if any(k[0] == d for k in cells)]
    present = {k[1] for k in cells}
    competitors_all = [m for m in METHOD_ORDER if m not in ("real-train",)
                       and not is_ectype(m)]
    expected = {d: max((len({r["seed"] for c in cells.values() for r in c.rows
                             if r["dataset"] == d and r["method"] == m})
                        for m in present), default=0) for d in datasets}
    full = [m for m in METHOD_ORDER if m != "real-train" and m in present
            and all((d, m) in cells for d in datasets)]
    partial = [m for m in METHOD_ORDER if m != "real-train" and m in present and m not in full]
    # Ectype methods a report is waiting for: today's final-pass set, unless the Ectype rows
    # are those of an earlier engine (they ran what existed then, and are named as such)
    awaited = set(FINAL_ECTYPE) - {"ectype-forest"} if eng.current else set()
    pending = [m for m in METHOD_ORDER if m != "real-train" and m not in present
               and (m in awaited if is_ectype(m) else True)]
    forest_missing = "ectype-forest" not in present
    twins = default_twins(cells, datasets, full) if eng.current else []
    ranked = [m for m in full if m not in twins]
    ranks = rank_table(cells, datasets, ranked) if ranked and datasets else {}

    lines: list[str] = []
    w = lines.append
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
    w("# Head-to-head: Ectype vs established synthesizers")
    w("")
    w(f"Generated by `python benchmarks/compete/run.py report --origins {' '.join(origins)}` "
      f"on {now} from {df.height} result rows. Raw rows: "
      "`benchmarks/compete/results/<origin>/<dataset>/<method>__s<seed>.parquet`. "
      "Wins and losses are both reported; nothing below is hand-picked.")
    w("")
    w(_provenance(sel, eng))
    w("")
    if sel.smoke_rows:
        w(f"> **Test output, not for publication.** {sel.smoke_rows} of these rows are smoke "
          "rows: a plumbing check on a subsampled table with one seed. Tables that mix them "
          "with full-size rows compare different data.")
        w("")
    if len(eng.hashes) > 1:
        w(f"> **Ectype's rows in this pass record {len(eng.hashes)} engine builds** (source "
          "hashes above). A pass is meant to run one engine: find out why before publishing "
          "these tables.")
        w("")
    if not eng.current:
        w(_earlier_engine_note(eng, present))
        w("")
    if pending or partial:
        w("> **Interim report.** "
          + (f"Pending (no rows yet): {', '.join(pending)}. " if pending else "")
          + (f"Partial coverage (excluded from average ranks): {', '.join(partial)}. "
             if partial else "")
          + "Rerun the report when the remaining rows are collected "
            "(`benchmarks/compete/remote/README.md`).")
        w("")
    if forest_missing:
        w("> `ectype-forest` (`joint=\"forest_copula\"`) has not run: the joint is not "
          "registered in the engine yet. The harness probes for it before every run and "
          "includes it automatically once it exists.")
        w("")

    # ------------------------------------------------------------------ summary
    w("## Summary")
    w("")
    if ranks:
        rank_rows = []
        for m in sorted(ranked, key=lambda x: np.mean([ranks[x].get(k, np.nan) for k in
                                                       ("quality_score", "detection_auc",
                                                        "tstr")])):
            rank_rows.append([name[m]] + [f"{ranks[m][k.key]:.1f}" if k.key in ranks[m]
                                          else "–" for k in METRICS])
        n_ds = f"{len(datasets)} dataset" + ("s" if len(datasets) != 1 else "")
        w(f"Average rank across {n_ds} (1 = best of {len(ranked)}; per "
          "dataset the methods are ranked by their mean over seeds, missing results tie for "
          "last). Detection and MIA AUC rank by max(AUC, 0.5); DCR syn/real by "
          "min(ratio, 1), so only a ratio below 1 (copying) counts against a method. "
          "Fit-plus-sample time and peak RSS depend on the hardware column of each row; see "
          "the cost note under Method."
          + (" " + _twins_note(twins, name, cells, datasets) if twins else ""))
        w("")
        w(md_table(["method"] + [m.label for m in METRICS], rank_rows))
        w("")
        w(f"![Average rank per metric]({SVG_NAME})")
        w("")
        w(_headline_table(cells, datasets, full + (["real-train"] if any(
            k[1] == "real-train" for k in cells) else []), name))
        w("")
    else:
        w("No complete results yet.")
        w("")

    comps = [c for c in competitors_all if c in full]
    if "ectype" in full and comps:
        wins, losses = wins_losses(cells, datasets, comps)
        who = "Ectype (default)" if eng.current else eng.plain["ectype"]
        w(f"### Where {who} wins")
        w("")
        w(("Ectype here is the default: `Profiler()` with nothing passed. " if eng.current
           else f"This is the row {name['ectype']}. ")
          + "Counts are datasets where its mean (paired by seed) is better than the "
            "competitor's, out of the datasets where both have results.")
        w("")
        for s in wins or ["Nowhere on these metrics."]:
            w(f"- {s}")
        w("")
        w(f"### Where {who} loses")
        w("")
        for s in losses or ["Nowhere on these metrics."]:
            w(f"- {s}")
        w("")
        why = []
        for d in datasets:
            c = cells.get((d, "ectype"))
            tops = sorted((int(r["seed"]), r["detectable_columns"]) for r in (c.ok if c else [])
                          if r.get("detectable_columns"))
            if tops:
                why.append(f"{d}: {tops[0][1]}")
        if why:
            w("What gives it away. These are the columns a one-feature LightGBM detector "
              f"separates best for {name['ectype']}, scored by single-column ROC AUC on the "
              "lowest seed with results; 0.5 means invisible. "
              + "; ".join(f"**{s.split(':', 1)[0]}** {s.split(':', 1)[1].strip()}"
                          for s in why) + ".")
            w("")
        w(_variant_notes(cells, datasets, full, eng, twins))
        w("")

    # ------------------------------------------------------------------ method
    w("## Method")
    w("")
    w("**Protocol.** For each dataset and seed s: the table is permuted with "
      "`numpy.random.default_rng(s)` and split 80/20 into train and holdout (the same "
      "procedure as `benchmarks/multiseed.py`). Each method is fitted on the train split "
      "with its library defaults and generates `len(train)` rows. Every score below compares "
      "against the **holdout**, which no method saw. Ectype's own validator is not used for "
      "anything here.")
    w("")
    w("**Metrics.**")
    w("")
    w("- *Fidelity:* the SDMetrics single-table `QualityReport` (synthetic vs holdout): "
      "Column Shapes (KS complement for numerical columns, TV complement for categorical) and "
      "Column Pair Trends; the quality score is their mean. SDMetrics 0.33 by default "
      "averages Pair Trends only over pairs whose real correlation exceeds 0.5 (numerical) or "
      "whose real association exceeds 0.3 (categorical or mixed); the mean over all pairs is "
      "kept in the raw rows as `pair_trends_all`. String and boolean columns, and the "
      "integer-coded categories listed under Datasets, are evaluated as categorical.")
    w("- *Detection:* LightGBM (defaults) separating the real holdout from an equal-size "
      "synthetic subsample, 5-fold stratified CV ROC AUC. 0.5 means indistinguishable.")
    w("- *ML efficacy:* LightGBM trained on the synthetic rows and tested on the holdout "
      "(TSTR), next to the same model trained on the real train split (TRTR). Binary targets "
      "use ROC AUC, the multiclass target macro F1, and the regression targets R² (online_news "
      "on log1p(shares); beijing_pm25 drops rows with a missing target from TSTR and TRTR "
      "only).")
    w("- *Privacy:* `ectype.privacy.run_privacy_suite` with the synthetic frame passed "
      "directly. It is an attack (distance-based membership inference AUC, DCR ratio, "
      "exact-match excess over the holdout rate), not a validator, so it favours no method. "
      "The suite attacks 5,000-row subsamples of each side, so even a verbatim copy of a "
      "large train split scores well below an MIA AUC of 1. The `real-train` row shows that "
      "ceiling per dataset. Plus a plain distance-to-closest-record check against the *full* "
      "train split: the median distance from synthetic rows to the nearest train row, divided "
      "by the same median for real holdout rows (3,000 query rows each; standardized "
      "numerics, one-hot categories). A ratio below 1 means the synthetic rows sit closer to "
      "the training rows than fresh real rows do (copying); a verbatim copy scores 0.")
    w("- *Cost:* fit and sample wall-clock seconds measured inside the worker, and the "
      "worker's peak RSS (Windows peak working set or Linux ru_maxrss, and the polled peak "
      "of the whole process tree, whichever is larger).")
    w("")
    w("**Statistics.** Each cell is the mean ± the half-width of a 95% t-interval over the "
      "seeds that finished (t₀.₉₇₅ with n−1 degrees of freedom; a bare number means one seed). "
      "A suffix such as `(2/3)` means only that many seeds have results. `pending` means the "
      "run has not produced a row yet. A timeout or error is a result: a method with no "
      "finished seed on a dataset ranks last there, and one with some seeds finished is "
      "ranked on those.")
    w("")
    w("**Fairness choices.**")
    w("")
    w("- Library defaults everywhere: SDV metadata from `Metadata.detect_from_dataframes`, "
      "CTGAN and TVAE at 300 epochs, MOSTLY AI TabularARGN at its defaults (value protection "
      "on), synthcity `ddpm` and `arf` at their defaults, and Ectype's `Profiler()` with "
      "nothing passed but the seed. Every other Ectype row passes one argument, listed under "
      "Versions.")
    w("- Report generation that does not change the model is switched off for MOSTLY AI, so "
      "it does not count as fit or sample time.")
    w("- CART, ARF and TabDDPM cannot take missing values, so they get the same neutral "
      "encoding: a missing category becomes `__NA__`, and a numeric gap becomes an indicator "
      "column plus a median fill, decoded back to nulls afterwards. Only adult and "
      "beijing_pm25 contain missing values.")
    w("- `cart` is **our** implementation of synthpop's CART method on scikit-learn trees: "
      "columns are visited in order, `min_samples_leaf=5`, and each value is sampled from the "
      "training rows in the synthetic row's leaf. It is not synthpop itself.")
    w("- `real-train` is the train split itself, scored like a method. It is a reference "
      "showing each metric's best attainable value, and that the privacy attack catches "
      "exact copies. It is never ranked.")
    w("- Each method used its own type detection on the same table. SDV's detected sdtypes "
      "are stored in each row's `info` column.")
    w("")
    dev = _deviations(df)
    if dev:
        w(dev)
        w("")
    w(_hardware_section(df, sel))
    w("")
    w(_versions_section(df, eng, sel.origins))
    w("")
    w(_datasets_section(reg, cells, datasets))
    w("")

    # ------------------------------------------------------------------ per dataset
    w("## Results per dataset")
    w("")
    w("Mean ± 95% CI over seeds. ↑ higher is better, ↓ lower is better. The real-train row "
      "is a reference, not a method.")
    w("")
    table_metrics = [BY_KEY[k] for k in ("quality_score", "column_shapes",
                                          "column_pair_trends", "detection_auc", "tstr",
                                          "mia_auc", "dcr_plain_ratio", "exact_match_excess",
                                          "time_s", "peak_rss_mb")]
    arrows = {+1: " ↑", -1: " ↓"}
    for d in datasets:
        spec = DATASETS[d]
        some = next((r for (dd, _), c in cells.items() if dd == d for r in c.rows), None)
        trtr_vals = [float(r["trtr"]) for (dd, _), c in cells.items() if dd == d
                     for r in c.ok if r.get("trtr") is not None]
        tmetric = next((r["tstr_metric"] for (dd, _), c in cells.items() if dd == d
                        for r in c.ok if r.get("tstr_metric")), "")
        seeds_trtr = {}
        for (dd, _), c in cells.items():
            if dd == d:
                for r in c.ok:
                    if r.get("trtr") is not None:
                        seeds_trtr[int(r["seed"])] = float(r["trtr"])
        tm, th = ci(list(seeds_trtr.values())) if seeds_trtr else (float("nan"), None)
        n_tr = some["n_train"] if some else None
        n_ho = some["n_holdout"] if some else None
        w(f"### {d}")
        w("")
        seeds_txt = f"{expected[d]} seed" + ("s" if expected[d] != 1 else "")
        w(f"{spec.label}; target `{spec.target}` ({spec.task}); {n_tr:,} train / {n_ho:,} "
          f"holdout rows, {some['n_columns']} columns; up to {seeds_txt}."
          if some else f"{spec.label}.")
        sizes = Counter(int(r["n_train"]) for (dd, _), c in cells.items() if dd == d
                        for r in c.rows if r.get("n_train"))
        if len(sizes) > 1:
            w("**Rows of different table sizes are mixed in this table** (train rows: "
              + ", ".join(f"{k:,} in {v} rows" for k, v in sizes.most_common())
              + "); the scores are not comparable across them.")
        if trtr_vals:
            w(f"TSTR metric: {tmetric}. TRTR (LightGBM on the real train split): "
              f"{tm:.3f}" + (f" ± {th:.3f}" if th is not None else "") + ".")
        scored = [(r.get("pairs_scored"), r.get("pairs_total")) for (dd, _), c in cells.items()
                  if dd == d for r in c.ok if r.get("pairs_total")]
        if scored:
            k = Counter(s for s in scored).most_common(1)[0][0]
            w(f"Pair trends (SDMetrics defaults) scores the {k[0]} of {k[1]} column pairs whose "
              "real association passes the library's thresholds (most rows).")
        w("")
        header = ["method"] + [m.label + arrows[m.better] for m in table_metrics] + ["hardware"]
        rows = []
        for m in METHOD_ORDER:
            cell = cells.get((d, m))
            if cell is None:
                if m in present or m in pending:
                    rows.append([name[m]] + ["pending"] * len(table_metrics) + ["–"])
                continue
            hw = Counter(f"{r['origin']}/{r['lane']}" for r in cell.rows)
            rows.append([name[m]] + [fmt_cell(cell, metric, expected[d])
                                     for metric in table_metrics]
                        + [", ".join(f"{k}" for k in hw)])
        w(md_table(header, rows))
        w("")
    row_versions = {}
    if df.height:
        g = (df.filter(pl.col("library_version").is_not_null() & (pl.col("library_version") != ""))
             .group_by("method").agg(pl.col("library_version").mode().first()))
        row_versions = {r["method"]: r["library_version"] for r in g.iter_rows(named=True)}
    lines.append(_licences_section(row_versions, present))
    lines.append("")
    atomic_write_text(doc_path, "\n".join(lines).rstrip() + "\n")
    if ranks:
        atomic_write_text(svg_path, rank_svg(ranks, sorted(
            ranked, key=lambda x: np.mean([ranks[x].get(k, np.nan) for k in
                                           ("quality_score", "detection_auc", "tstr")])),
            len(datasets), len(ranked), eng.plain))
    print(f"wrote {doc_path}" + (f" and {svg_path}" if ranks else ""))
    return 0


def _twins_note(twins: list[str], name: dict[str, str], cells: dict[tuple[str, str], Cell],
                datasets: list[str]) -> str:
    runs = sum(len(cells[(d, "ectype")].ok) for d in datasets if (d, "ectype") in cells)
    who = " and ".join(name[m] for m in twins)
    one = len(twins) == 1
    return (f"{who} {'is' if one else 'are'} not ranked: on all {runs} runs "
            f"{'it' if one else 'each'} fitted the model the default fitted and scored the "
            f"same, so {'it is' if one else 'they are'} the default row again. "
            f"{'Its' if one else 'Their'} rows are in the tables per dataset.")


def _when(rows: pl.DataFrame) -> str:
    done = [t for t in rows["finished_at"].to_list() if t]
    return max(done)[:10] if done else "date not recorded"


def _provenance(sel: Selection, eng: Engine) -> str:
    """Which pass and which engine build each group of rows comes from."""
    df = sel.df
    if df.height == 0:
        return "**Where the rows come from.** No rows yet."
    out = ["**Where the rows come from.**"]
    others = df.filter(~pl.col("method").str.starts_with("ectype"))
    parts = []
    for o in sel.origins:
        part = others.filter(pl.col("origin") == o)
        if part.height:
            parts.append(f"{part.height} rows from `{o}` ({PASS_NAMES.get(o, 'origin ' + o)}, "
                         f"finished {_when(part)})")
    if parts:
        out.append("The other methods and the real-train reference: " + "; ".join(parts) + "."
                   + (f" Where two origins have the same dataset, method and seed, the one "
                      f"listed later is used ({sel.replaced} rows replaced)."
                      if sel.replaced else ""))
    ours = df.filter(pl.col("method").str.starts_with("ectype"))
    if ours.height:
        o = str(eng.origin)
        hashes = ", ".join(f"`{h}`" + (f" ({n})" if len(eng.hashes) > 1 else "")
                           for h, n in eng.hashes.most_common())
        commits = ", ".join(f"`{c}`" + (f" ({n})" if len(eng.commits) > 1 else "")
                            for c, n in eng.commits.most_common())
        if eng.commit_source == "rows":
            trees = ", ".join(f"`{t}`" for t in eng.trees)
            build = (f"commit {commits}" + (f", whose `src/ectype` is git tree {trees}"
                                            if trees else "") + f" (source hash {hashes})")
            build += _same_source_here(eng)
        elif eng.commit_source == "runlog":
            build = (f"engine commit {commits} as written in `{RUNLOG}`; the rows themselves "
                     f"record the source hash {hashes}")
        else:
            build = f"engine source hash {hashes or 'not recorded'}; the commit was not recorded"
        builds = ("one engine build" if len(eng.hashes) <= 1
                  else f"{len(eng.hashes)} engine builds")
        out.append(f"Ectype: {ours.height} rows, all from `{o}` "
                   f"({PASS_NAMES.get(o, 'origin ' + o)}, finished {_when(ours)}), "
                   f"{builds}: {build}.")
    if sel.unused:
        def build_of(hashes: list[str]) -> str:
            if not hashes:
                return ""
            known = [RUNLOG_COMMITS[h] for h in hashes if h in RUNLOG_COMMITS]
            return ((f", engine commit `{'`, `'.join(known)}` (`{RUNLOG}`)"
                     if len(known) == len(hashes) else "")
                    + f", source hash `{'`, `'.join(hashes)}`")

        out.append("Ectype rows of earlier passes are not used ("
                   + "; ".join(f"{n} in `{o}`" + build_of(h)
                               for o, (n, h) in sel.unused.items())
                   + "): " + ("they ran earlier engine builds, and " if not any(
                       h in eng.hashes for _, hs in sel.unused.values() for h in hs) else "")
                   + "Ectype rows of two passes are never merged into one table.")
    if sel.same_as_default:
        n = sel.same_as_default
        out.append(f"{n} `ectype-chain` row{'s are' if n != 1 else ' is'} not shown: "
                   f"{'they name' if n != 1 else 'it names'} the chain copula, which the "
                   "default row already fits.")
    return " ".join(out)


def _same_source_here(eng: Engine) -> str:
    """Say so when the checkout building the report has the engine source the rows ran: the
    git tree id of ``src/ectype`` is the same for every commit that leaves the engine alone."""
    import subprocess

    from harness.common import REPO_ROOT

    if len(eng.trees) != 1:
        return ""
    try:
        def git(*args: str) -> str:
            return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True,
                                  text=True, timeout=60, check=True).stdout.strip()

        head, tree = git("rev-parse", "HEAD")[:12], git("rev-parse", "HEAD:src/ectype")[:12]
    except Exception:  # noqa: BLE001 - no git here: nothing to add
        return ""
    if tree != next(iter(eng.trees)) or any(c.startswith(head) for c in eng.commits):
        return ""
    return f"; commit `{head}`, from which this report was built, has the same `src/ectype`"


def _earlier_engine_note(eng: Engine, present: set[str]) -> str:
    kind = KIND_WORDS.get(str(eng.default_kind), str(eng.default_kind))
    txt = ("> **The Ectype rows in this report are those of an earlier engine.** On that "
           f"build `Profiler()` with nothing passed fitted the {kind}. Today it fits the chain "
           f"copula within a work budget ({ADR_DEFAULTS}). Each Ectype row is therefore named "
           f"by what it measured and by its engine build (`{eng.tag}`). Today's default has "
           "no rows here.")
    if "ectype-chain" in present:
        txt += (f" The model it fits was measured on the earlier build as "
                f"{eng.names['ectype-chain']}, before the work budget existed.")
    return txt


def _deviations(df: pl.DataFrame) -> str:
    """What did not go by the protocol, from the rows themselves (full account: RUNLOG.md)."""
    if df.height == 0:
        return ""
    items: list[str] = []
    marker = "library bug worked around"
    total = Counter((r["method"], r["dataset"]) for r in df.iter_rows(named=True))
    worked: dict[tuple[str, str], list[dict]] = {}
    failed: dict[tuple[str, str], list[dict]] = {}
    for r in df.iter_rows(named=True):
        if r["status"] != "ok":
            failed.setdefault((r["method"], r["dataset"]), []).append(r)
        if marker in str(r.get("notes") or ""):
            worked.setdefault((r["method"], r["dataset"]), []).append(r)
    by_method: dict[str, list[str]] = {}
    for (m, d), rows in sorted(worked.items(), key=lambda kv: (
            kv[0][0], DATASET_ORDER.index(kv[0][1]) if kv[0][1] in DATASET_ORDER else 99)):
        cols: set[str] = set()
        for r in rows:
            try:
                notes = json.loads(r["notes"])
            except (TypeError, ValueError):
                notes = [str(r["notes"])]
            for note in notes if isinstance(notes, list) else [str(notes)]:
                hit = re.search(r"\(([^()]*)\)\s*$", str(note)) if marker in str(note) else None
                if hit:
                    cols.update(c.strip() for c in hit.group(1).split(","))
        by_method.setdefault(m, []).append(
            f"{d} ({len(rows)} of {total[(m, d)]} runs; column"
            f"{'s' if len(cols) != 1 else ''} {', '.join(sorted(cols))})")
    for m, where in by_method.items():
        version = next((r.get("library_version") for rows in worked.values() for r in rows
                        if r["method"] == m and r.get("library_version")), "")
        retried = [r for rows in worked.values() for r in rows
                   if r["method"] == m and "retry" in str(r.get("lane"))]
        items.append(
            f"- `{m}` ran with a workaround on {' and on '.join(where)}. "
            f"{METHODS[m].library.capitalize()} {version} as released cannot fit these tables: "
            "after its "
            "own quantile transform it classifies a continuous column as categorical and uses "
            "its values as class indices, which stops training. The harness keeps such a "
            "column continuous, as the library's own encoder had classified it. The model, "
            "its preprocessing and its hyperparameters are otherwise unchanged, and a run the "
            "library completes by itself is not touched."
            + (f" {len(retried)} of these runs first crashed and were run again in an extra "
               f"lane (`{retried[0]['origin']}/{retried[0]['lane']}`) while "
               f"{retried[0]['gpu_shared']} processes shared the GPU." if retried else ""))
    for (m, d), rows in failed.items():
        seeds = sorted(int(r["seed"]) for r in rows)
        last = Counter(" ".join(str(r.get("error") or "").strip().splitlines()[-1:])[:160]
                       for r in rows).most_common(1)[0][0]
        kinds = Counter(r["status"] for r in rows)
        what = "timed out" if set(kinds) == {"timeout"} else "failed"
        done = total[(m, d)] - len(rows)
        items.append(
            f"- `{m}` {what} on {d}, seed{'s' if len(seeds) != 1 else ''} "
            f"{' and '.join(map(str, seeds))}" + (f" (`{last}`)" if last else "")
            + ". The runs are reported as failures and were not repeated with other settings; "
            + (f"its cells for {d} are the mean of the {done} seed{'s' if done != 1 else ''} "
               "that finished." if done else f"it has no result on {d} and ranks last there."))
    if not items:
        return ""
    return "\n".join(["**Deviations from the protocol** (full account: "
                      f"`{RUNLOG}`).", "", *items])


def _headline_table(cells: dict[tuple[str, str], Cell], datasets: list[str],
                    methods: list[str], name: dict[str, str]) -> str:
    """Per-method means across datasets (orientation only; the ranks are the comparison)."""
    rows = []
    for m in sorted(methods, key=lambda x: (x == "real-train", x != "ectype", x)):
        def across(key: str, ratio_to: str | None = None, m: str = m) -> str:
            vals = []
            for d in datasets:
                c = cells.get((d, m))
                if not c:
                    continue
                v = c.mean(key)
                if v is None:
                    continue
                if ratio_to:
                    base = c.mean(ratio_to)
                    if not base:
                        continue
                    v = v / base
                vals.append(v)
            if not vals:
                return "–"
            return f"{np.mean(vals):.3f}" + (f" ({len(vals)})" if len(vals) < len(datasets)
                                             else "")
        rows.append([name[m], across("quality_score"), across("detection_auc"),
                     across("tstr", ratio_to="trtr"), across("mia_auc"),
                     across("dcr_plain_ratio")])
    return ("Headline means across datasets, for orientation only; the ranks above are the "
            "comparison. TSTR/TRTR is the utility kept relative to training on real data. "
            "A number in brackets counts the datasets with results, when that is fewer than "
            "all.\n\n" + md_table(["method", "SDMetrics quality ↑", "detection AUC ↓",
                                   "TSTR / TRTR ↑", "MIA AUC ↓", "DCR syn/real"], rows))


def _variant_notes(cells: dict[tuple[str, str], Cell], datasets: list[str],
                   full: list[str], eng: Engine, twins: list[str] | None = None) -> str:
    out = ["### Ectype variants", ""]
    twins = twins or []
    if eng.current:
        pairs = [("ectype", "ectype-independent", "dependence modelling (the default vs the "
                  "independent-marginals baseline)"),
                 ("ectype", "ectype-fast", 'the default (chain copula) vs `effort="fast"` '
                  "(Gaussian copula)"),
                 ("ectype-best", "ectype", '`effort="best"` (chain copula in full) vs the '
                  "default"),
                 ("ectype-auto", "ectype", '`joint="auto"` vs the default'),
                 ("ectype-forest", "ectype", '`joint="forest_copula"` vs the default')]
    else:
        base = (f"that engine's default, the "
                f"{KIND_WORDS.get(str(eng.default_kind), str(eng.default_kind))}")
        pairs = [("ectype", "ectype-independent", f"dependence modelling ({base}, vs the "
                  "independent-marginals baseline)"),
                 ("ectype-auto", "ectype", f'`joint="auto"` vs {base}'),
                 ("ectype-forest", "ectype", f'`joint="forest_copula"` vs {base}')]
    for a, b, what in pairs:
        if a not in full or b not in full:
            if a == "ectype-forest":
                out.append(f"- {what}: not run yet (the `forest_copula` joint is not "
                           "registered in this build).")
            continue
        if a in twins or b in twins:
            runs = sum(len(cells[(d, "ectype")].ok) for d in datasets
                       if (d, "ectype") in cells)
            cost = []
            for m in (a, b):
                per = [cells[(d, m)].mean("time_s") for d in datasets if (d, m) in cells]
                cost.append(float(np.mean([v for v in per if v is not None])))
            out.append(f"- {what}: the same model and the same scores on all {runs} runs; "
                       f"fit plus sample took {cost[0]:.0f} s against {cost[1]:.0f} s (mean "
                       "over datasets).")
            continue
        parts = []
        for key in ("quality_score", "detection_auc", "tstr", "mia_auc"):
            r = compare(cells, datasets, a, b, BY_KEY[key])
            parts.append(f"{BY_KEY[key].label} better on {len(r['better'])}/{r['n']}, worse "
                         f"on {len(r['worse'])}/{r['n']}")
        out.append(f"- {what}: " + "; ".join(parts) + ".")
    f = eng.facts.get("ectype")
    if eng.current and f and f["known"]:
        out.append(f"- The work budget limited {f['limited']} of the {f['known']} default "
                   "fits" + ('; where it limits none, `effort="best"` fits the same model as '
                             "the default." if not f["limited"] and "ectype-best" not in twins
                             else "."))
    chosen = Counter(r.get("joint_kind") for (d, m), c in cells.items() if m == "ectype-auto"
                     for r in c.ok if r.get("joint_kind"))
    if chosen:
        out.append("- `joint=\"auto\"` chose: " + ", ".join(f"{k} ({v} runs)"
                                                          for k, v in chosen.most_common())
                   + ".")
    return "\n".join(out)


def _hardware_section(df: pl.DataFrame, sel: Selection) -> str:
    out = ["**Hardware and throttling.**", ""]
    if df.height == 0:
        return "\n".join(out + ["No rows yet."])
    g = (df.group_by(["origin", "lane", "hw_label"])
         .agg(pl.len().alias("rows"), pl.col("method").unique().sort().alias("methods"))
         .sort(["origin", "lane"]))
    for r in g.iter_rows(named=True):
        label = str(r["hw_label"] or "")
        prefix = f"{r['origin']}/{r['lane']}: "
        out.append(f"- `{r['origin']}/{r['lane']}` ({r['rows']} rows: "
                   f"{', '.join(r['methods'])}): "
                   f"{label[len(prefix):] if label.startswith(prefix) else label}.")
    out.append("")
    origins = set(df["origin"].to_list())
    para = ""
    if "local" in origins:
        para += ("The local machine was shared with a long-running GPU job. Its standing rule "
                 "is no CPU stress, so every local run was capped at 2 threads (OMP, MKL, "
                 "OpenBLAS, numexpr, Polars, `torch.set_num_threads`), ran at below-normal "
                 "priority with the GPU hidden (`CUDA_VISIBLE_DEVICES=\"\"`, CPU-only torch), "
                 "had a 45-minute cap per run, and ran one at a time. ")
    if origins - {"local"}:
        para += ("Remote rows ran unthrottled with no cap, in parallel lanes. In the first "
                 "pass, CPU-light methods ran in a CPU lane on 12 threads with the GPU hidden, "
                 "ARF in `arf-K` lanes with 2 threads each, and deep methods in two GPU lanes "
                 "on 6 threads each, sharing one GPU (`gpu_shared=2`). A pass that reran "
                 "Ectype's methods alone used CPU lanes only; the list above gives their "
                 "thread counts. ")
    para += ("Absolute times are only comparable within one hardware label."
             + (" A GPU-lane fit time includes contention from the other GPU lane."
                if df.filter(pl.col("gpu_shared") > 1).height else ""))
    other_origins = sorted(set(df.filter(~pl.col("method").str.starts_with("ectype"))
                               ["origin"].to_list()))
    if sel.engine_origin and other_origins and other_origins != [sel.engine_origin]:
        para += (f" Ectype's rows were timed in `{sel.engine_origin}` and the other methods' "
                 f"in {', '.join(f'`{o}`' for o in other_origins)}: two passes with different "
                 "lanes running alongside, so time and memory differences between Ectype and "
                 "the other methods are indicative.")
    out.append(para)
    return "\n".join(out)


def _versions_section(df: pl.DataFrame, eng: Engine, order: list[str]) -> str:
    out = ["**Versions.**", ""]
    if df.height:
        g = (df.filter(pl.col("impl").is_not_null()).group_by("method")
             .agg(pl.col("impl").mode().first().alias("impl"),
                  pl.col("python").mode().first().alias("python")))
        impl = {r["method"]: (r["impl"], r["python"]) for r in g.iter_rows(named=True)}
        for m in METHOD_ORDER:
            if m not in impl:
                continue
            fitted = ""
            f = eng.facts.get(m)
            if f:
                kinds = ", ".join(f"{k} ({n} runs)" if len(f["kinds"]) > 1 else f"{k}"
                                  for k, n in f["kinds"].most_common())
                efforts = [e for e in f["efforts"] if e]
                fitted = f"; fitted {kinds}" + (f" at effort {', '.join(efforts)}"
                                                if efforts else "")
                if f["known"]:
                    fitted += (f", {f['limited']} of {f['known']} fits limited by the work "
                               "budget")
            out.append(f"- {eng.names[m]}: {impl[m][0]}{fitted} (Python {impl[m][1]})")
    out.append(_evaluation_line(df, order))
    note = clone_note(set(df["method"].unique().to_list()) if df.height else set())
    if note:
        out.append(note)
    return "\n".join(out)


def clone_note(present: set[str]) -> str:
    """What a clone of the repository cannot rerun as published: rows of methods that run in
    the synthcity environment, which is not in the repository (``envs/`` is ignored by git).
    Without it ``synthcity-ddpm`` is unavailable and ``arf`` falls back to arfpy
    (``harness/lanes.py``, ``harness/methods.py``). Empty when no such method has rows."""
    synth = [m for m in METHOD_ORDER if m in present and METHODS[m].env == "synthcity"]
    if not synth:
        return ""
    named = " and ".join(f"`{m}`" for m in synth)
    what = []
    if "synthcity-ddpm" in synth:
        what.append("`synthcity-ddpm` (TabDDPM) is unavailable")
    if "arf" in synth:
        what.append("`arf` runs through arfpy directly instead of the synthcity plugin")
    return (f"- The synthcity environment (`benchmarks/compete/envs/synthcity/`) that made the "
            f"{named} rows is not in the repository. From a clone, " + " and ".join(what)
            + "; every other method's libraries are pinned in `benchmarks/compete/uv.lock`.")


EVAL_LIBRARIES = ("sdmetrics", "lightgbm", "scikit-learn", "numpy", "pandas", "polars")


def _lock_pins() -> dict[str, str]:
    """Versions of the scoring libraries pinned by ``benchmarks/compete/uv.lock``."""
    try:
        with open(COMPETE_DIR / "uv.lock", "rb") as fh:
            packages = tomllib.load(fh).get("package", [])
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    pins: dict[str, str] = {}
    for pkg in packages:
        if pkg.get("name") in EVAL_LIBRARIES and pkg.get("version"):
            pins.setdefault(pkg["name"], str(pkg["version"]))
    return pins


def _evaluation_line(df: pl.DataFrame, order: list[str]) -> str:
    """Which versions of the scoring libraries scored the rows, from the rows themselves.
    Rows written before the harness recorded them are said to be without, next to what the
    lockfile pins; the versions installed where the report is built are not evidence."""
    def versions(v: dict[str, Any]) -> str:
        return ", ".join(f"{k} {v[k]}" for k in EVAL_LIBRARIES if v.get(k))

    def where(origins: list[str]) -> str:
        listed = [o for o in order if o in origins] + sorted(set(origins) - set(order))
        return " and ".join(f"`{o}`" for o in listed)

    scored = df.filter(pl.col("status") == "ok") if df.height else df
    parts = []
    if scored.height:
        have = scored.filter(pl.col("eval_versions").is_not_null())
        for text, n in Counter(have["eval_versions"].to_list()).most_common():
            rows = have.filter(pl.col("eval_versions") == text)
            origins = rows["origin"].unique().to_list()
            try:
                shown = versions(json.loads(text))
            except (TypeError, ValueError):
                shown = str(text)
            parts.append(f"{shown} (recorded in the {n} scored rows of {where(origins)})")
        without = scored.filter(pl.col("eval_versions").is_null())
        if without.height:
            origins = without["origin"].unique().to_list()
            pins = _lock_pins()
            parts.append(
                f"the {without.height} scored rows of {where(origins)} do not record the "
                "versions of the scoring libraries (rows record them from the final pass on)"
                + (f"; `benchmarks/compete/uv.lock` pins {versions(pins)}" if pins else ""))
    return ("- evaluation: " + "; ".join(parts or ["no scored rows"])
            + f". Report built with Python {platform.python_version()}.")


def _datasets_section(reg: dict[str, dict[str, Any]], cells: dict[tuple[str, str], Cell],
                      datasets: list[str]) -> str:
    out = ["**Datasets.** All public, fetched and sha256-verified by `benchmarks/fetch.py` "
           "(`benchmarks/datasets.toml` holds sources, licences and citations). Six of the "
           "nine are the benchmark suite of the TabSyn paper (Zhang et al., ICLR 2024: Adult, "
           "Default, Shoppers, Magic, Beijing, News). Our splits, preprocessing and metrics "
           "differ from that paper, so the numbers are not directly comparable with it.", ""]
    rows = []
    for d in DATASET_ORDER:
        spec, entry = DATASETS[d], reg.get(d, {})
        some = next((r for (dd, _), c in cells.items() if dd == d for r in c.rows), None)
        shape = (f"{some['n_train'] + some['n_holdout']:,} × {some['n_columns']}" if some
                 else "–")
        extra = list(spec.notes)
        if spec.categorical:
            cats = [c for c in spec.categorical if c != spec.target]
            if cats:
                extra.append("integer-coded categories: " + (", ".join(cats) if len(cats) <= 6
                                                             else f"{len(cats)} indicator "
                                                                  "columns"))
        rows.append([f"`{d}`", entry.get("title", spec.label), entry.get("license", "?"),
                     shape, f"`{spec.target}` ({spec.task})", spec.tabsyn or "–",
                     "; ".join(extra) or "–", "yes" if d in datasets else "not run yet"])
    out.append(md_table(["dataset", "source", "licence", "rows × columns", "target",
                         "TabSyn suite", "notes", "in results"], rows))
    return "\n".join(out)


def _venv_version(dist: str) -> str:
    """Version of ``dist`` installed in the synthcity venv (not importable from this one)."""
    from harness.common import ENV_DIRS

    base = ENV_DIRS["synthcity"] / ".venv"
    for site in (base / "Lib" / "site-packages", *base.glob("lib/python3*/site-packages")):
        for info in sorted(site.glob(f"{dist}-*.dist-info")):
            return info.name[len(dist) + 1:-len(".dist-info")]
    return ""


def _licences_section(row_versions: dict[str, str], present: set[str]) -> str:
    rows = []
    ours = [m for m in METHOD_ORDER if is_ectype(m) and m in present]
    if ours:
        version = next((row_versions[m] for m in ours if row_versions.get(m)),
                       dist_version("ectype") or "–")
        rows.append(["Ectype (every Ectype row)", "Ectype engine",
                     "ectype-data (imported as `ectype`)", version, METHODS["ectype"].licence])
    for m in METHOD_ORDER:
        spec = METHODS[m]
        if m == "real-train" or is_ectype(m):
            continue
        version = (row_versions.get(m) or dist_version(spec.library)
                   or _venv_version(spec.library) or "–")
        rows.append([f"`{m}`", spec.label, spec.library or "–", version, spec.licence or "–"])
    rows.append(["evaluation", "SDMetrics QualityReport", "sdmetrics",
                 dist_version("sdmetrics") or "–", "MIT"])
    rows.append(["evaluation", "detection / TSTR classifier", "lightgbm",
                 dist_version("lightgbm") or "–", "MIT"])
    return ("## Licences\n\nCompetitor libraries are installed only in the separate "
            "`benchmarks/compete` venvs, for local benchmarking. None is a dependency of ectype, "
            "and nothing is vendored or redistributed. SDV and its CTGAN and TVAE synthesizers "
            "are under the Business Source License 1.1 and are used here for benchmarking "
            "only.\n\n"
            + md_table(["method", "what", "package", "version", "licence"], rows))
