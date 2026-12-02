"""The measures of the panel benchmark (``benchmarks/panels/bench_measures.py``) find planted
defects in small fabricated panels: periods shuffled within an entity, seasonality flattened,
entities made identical, grid cells duplicated, outages removed, rules broken. Each defect is
compared with a clean second draw of the same process, so a measure must separate the defect
from ordinary sampling noise. The detector tests need LightGBM and scikit-learn (the benchmark
environment) and are skipped without them."""

from __future__ import annotations

import datetime as dt
import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[2]
PANELS = ROOT / "benchmarks" / "panels"


def load_benchmark(folder: Path, prefix: str, *names: str) -> list[ModuleType]:
    """Import modules of a benchmark folder without leaving its module names behind.

    Benchmark folders share module names (``tables`` is in ``benchmarks/panels`` and in
    ``benchmarks/colmeaning``) and their modules import each other by the bare name, so in one
    pytest process the folder imported first would own the name for every later test. While
    the modules load, the folder is first on ``sys.path`` and owns its names; afterwards each
    of its modules stays in ``sys.modules`` as ``<prefix>_<name>`` only, and ``sys.path`` and
    the modules the names held before are restored."""
    own = {p.stem for p in folder.glob("*.py")}
    path = list(sys.path)
    held = {n: sys.modules.pop(n) for n in own if n in sys.modules}
    sys.path.insert(0, str(folder))
    try:
        return [importlib.import_module(n) for n in names]
    finally:
        for n in own:
            if n in sys.modules:
                sys.modules[f"{prefix}_{n}"] = sys.modules.pop(n)
        sys.modules.update(held)
        sys.path[:] = path


M, T = load_benchmark(PANELS, "panels_bench", "bench_measures", "bench_tables")
Rule, choose_entities, split = T.Rule, T.choose_entities, T.split

START = dt.date(2022, 1, 5)  # a Wednesday
WEEKS = 104
MEASURES = ("sales", "visits")

has_ml = (importlib.util.find_spec("lightgbm") is not None
          and importlib.util.find_spec("sklearn") is not None)


def fab_panel(seed: int, n: int = 40, *, season: float = 0.3, phi: float = 0.8,
              outages: bool = True, prefix: str = "E") -> pl.DataFrame:
    """Weekly sales and visits per store: lognormal store levels, an annual season, AR(1)
    noise on the log scale, visits about a third of sales, a few late openers, and on
    every fourth store a run of four zero weeks (an outage)."""
    rng = np.random.default_rng(seed)
    t = np.arange(WEEKS)
    seas = season * np.sin(2 * np.pi * t / 52.18)
    rows = []
    for e in range(n):
        level = rng.normal(8.0, 0.6)
        first = int(rng.integers(10, 60)) if e % 7 == 3 else 0
        k = WEEKS - first
        eps = np.zeros(k)
        eps[0] = rng.normal(0, 0.25)
        for i in range(1, k):
            eps[i] = phi * eps[i - 1] + rng.normal(0, 0.25 * np.sqrt(1 - phi * phi))
        tt = t[first:]
        sales = np.round(np.exp(level + seas[tt] + eps))
        visits = np.round(sales * rng.uniform(0.25, 0.4))
        if outages and e % 4 == 0 and k > 30:
            j = int(rng.integers(5, k - 10))
            sales[j:j + 4] = 0
            visits[j:j + 4] = 0
        for i, ti in enumerate(tt):
            rows.append((f"{prefix}{e:03d}", START + dt.timedelta(weeks=int(ti)),
                         float(sales[i]), float(visits[i])))
    return pl.DataFrame(rows, schema=["entity", "period", *MEASURES], orient="row")


@pytest.fixture(scope="module")
def setup() -> dict:
    train, clean = fab_panel(1), fab_panel(2, prefix="F")
    cal = M.calendar(pl.concat([train["period"], clean["period"]]), "weekly")
    sc = M.scales(train, MEASURES)
    prep = {"train": M.prepare(train, cal, "weekly", MEASURES, sc),
            "clean": M.prepare(clean, cal, "weekly", MEASURES, sc)}
    st = M.real_stats(prep["train"], MEASURES, "weekly", cal.len())
    sc_clean = M.real_stats(prep["clean"], MEASURES, "weekly", cal.len())
    return {"train": train, "clean": clean, "cal": cal, "scales": sc, "prep": prep,
            "stats": st, "clean_dist": M.distances(st, sc_clean)}


def _dist(s: dict, df: pl.DataFrame) -> dict[str, float]:
    d = M.prepare(df, s["cal"], "weekly", MEASURES, s["scales"])
    return M.distances(s["stats"], M.real_stats(d, MEASURES, "weekly", s["cal"].len()))


def shuffle_within(df: pl.DataFrame, seed: int = 0) -> pl.DataFrame:
    """Each entity keeps its periods and its values, in a random order."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in df.group_by("entity", maintain_order=True):
        perm = rng.permutation(g.height)
        parts.append(g.with_columns([pl.Series(c, g[c].to_numpy()[perm]) for c in MEASURES]))
    return pl.concat(parts)


def test_shuffled_periods_break_persistence(setup: dict) -> None:
    d = _dist(setup, shuffle_within(setup["clean"]))
    clean = setup["clean_dist"]
    assert d["acf_lag1"] > 0.5 > 3 * clean["acf_lag1"]
    assert d["change_ks"] > 3 * clean["change_ks"]
    assert d["change_size_logratio"] > 3 * clean["change_size_logratio"]


def test_flattened_seasonality(setup: dict) -> None:
    flat = fab_panel(2, season=0.0, prefix="F")
    d = _dist(setup, flat)
    assert d["season_rms"] > 3 * setup["clean_dist"]["season_rms"]
    assert d["season_rms"] > 0.2


def test_identical_entities_lose_the_spread(setup: dict) -> None:
    clean = setup["clean"]
    one = clean.filter(pl.col("entity") == clean["entity"].min())
    same = pl.concat([one.with_columns(entity=pl.lit(f"C{i:03d}")) for i in range(40)])
    d = _dist(setup, same)
    assert d["icc"] > 0.4 > 3 * setup["clean_dist"]["icc"]
    assert d["level_ks"] > max(0.45, 2 * setup["clean_dist"]["level_ks"])


def test_duplicated_cells_are_counted(setup: dict) -> None:
    clean = setup["clean"]
    dup = pl.concat([clean, clean.head(100)])
    g, g0 = M.grid(dup, setup["cal"]), M.grid(clean, setup["cal"])
    assert g0["dup_share"] == 0.0
    assert g["dup_share"] == pytest.approx(200 / dup.height)
    off = clean.with_columns(pl.col("period") + dt.timedelta(days=1))
    assert M.grid(off, setup["cal"])["impossible_share"] == 1.0
    assert M.grid(clean, setup["cal"])["impossible_share"] == 0.0


def test_outages_and_lifetimes(setup: dict) -> None:
    clean = setup["clean"]
    s = M.zero_runs(setup["prep"]["clean"], "sales")
    assert s["entities"] == pytest.approx(10 / 40)
    no_out = fab_panel(2, outages=False, prefix="F")
    assert _dist(setup, no_out)["outage_entities"] > 0.15
    # every entity alive over the whole window, and holes punched inside the lifetimes
    full = fab_panel(2, prefix="F").filter(pl.col("entity").str.slice(1).cast(pl.Int32) % 7 != 3)
    holes = full.filter(pl.col("period").dt.week() % 5 != 0)
    d = _dist(setup, holes)
    assert d["gap_share"] > 0.15
    assert d["entry"] > 0.1
    life = M.lifetimes(setup["prep"]["clean"], setup["cal"].len())
    assert 0.0 < life["entry"] < 0.3 and life["gap_share"] == 0.0
    assert clean.height > 0


def test_rules_and_domain(setup: dict) -> None:
    rules = [Rule("visits_le_sales", "visits", "<=", ("sales",)),
             Rule("sum", "sales", "==", ("sales", "visits"))]
    clean = setup["clean"]
    v = M.rule_violations(clean, rules)
    assert v["visits_le_sales"] == 0.0
    broken = clean.with_columns(visits=pl.col("sales") * 2 + 1)
    assert M.rule_violations(broken, rules)["visits_le_sales"] == 1.0
    neg = clean.with_columns(sales=pl.col("sales") - 1e6 + 0.5)
    dom = M.domain(setup["train"], neg, ["sales"])
    assert dom["negative"] > 0.9 and dom["nonwhole"] > 0.9 and dom["outside"] > 0.9
    assert M.domain(setup["train"], setup["train"], MEASURES)["outside"] == 0.0


def test_entity_membership_matches_the_existing_measure(setup: dict) -> None:
    (measure,) = load_benchmark(PANELS, "panels_bench", "measure")
    entity_features, old = measure.entity_features, measure.entity_membership

    def ef(df: pl.DataFrame) -> pl.DataFrame:
        return entity_features(df, "entity", "period", list(MEASURES))

    tr, ho = split(pl.concat([setup["train"], setup["clean"]]), 0)
    syn = tr.with_columns(pl.col("entity") + "x")  # copies of the training entities
    new = M.entity_membership(ef(tr), ef(ho), ef(syn), 0)
    assert new["auc"] == pytest.approx(old(ef(tr), ef(ho), ef(syn)), abs=1e-6)
    assert new["auc"] > 0.5 + new["null_halfwidth"]
    fresh = M.entity_membership(ef(tr), ef(ho), ef(fab_panel(9, prefix="G")), 0)
    assert abs(fresh["auc"] - 0.5) < 0.25


def test_split_and_pool_keep_entities_whole() -> None:
    df = fab_panel(3, n=30)
    tr, ho = split(df, 1)
    assert not set(tr["entity"]) & set(ho["entity"])
    assert tr.height + ho.height == df.height
    assert tr["entity"].n_unique() == 20
    keep = choose_entities(df.group_by("entity").len(), max_rows=1000, seed=0)
    sizes = dict(df.group_by("entity").len().iter_rows())
    assert sum(sizes[k] for k in keep) <= 1000
    assert keep == choose_entities(df.group_by("entity").len(), max_rows=1000, seed=0)


def test_windows_are_consecutive(setup: dict) -> None:
    x, g = M.windows(setup["prep"]["clean"], MEASURES, 8)
    assert x.shape[0] > 200 and x.shape[0] == g.size
    assert x.shape[1] == len(MEASURES) * (8 + 2) + 2
    assert int(np.max(np.bincount(g))) <= M.MAX_WINDOWS_PER_ENTITY


@pytest.mark.skipif(not has_ml, reason="needs LightGBM and scikit-learn")
def test_window_detector_sees_shuffled_periods(setup: dict) -> None:
    prep = setup["prep"]
    shuf = M.prepare(shuffle_within(setup["clean"]), setup["cal"], "weekly", MEASURES,
                     setup["scales"])
    clean = M.window_detector(prep["train"], prep["clean"], MEASURES, 8, 10**9, 0)
    bad = M.window_detector(prep["train"], shuf, MEASURES, 8, 10**9, 0)
    assert clean["auc"] < 0.65
    assert bad["auc"] > 0.85
    # a row detector on the same rows cannot see it: the rows are the real rows
    cols = ["period", *MEASURES]
    rows = M.row_detector(setup["clean"], shuffle_within(setup["clean"]), cols, [], 10**9, 0,
                          "lgbm")
    assert rows["auc"] < 0.6


@pytest.mark.skipif(not has_ml, reason="needs LightGBM and scikit-learn")
def test_entity_and_strict_detectors(setup: dict) -> None:
    prep = setup["prep"]
    clean = setup["clean"]
    one = clean.filter(pl.col("entity") == clean["entity"].min())
    same = pl.concat([one.with_columns(entity=pl.lit(f"C{i:03d}")) for i in range(40)])
    ds = M.prepare(same, setup["cal"], "weekly", MEASURES, setup["scales"])
    assert M.entity_detector(prep["train"], ds, MEASURES, 0)["auc"] > 0.85
    flat = setup["train"].with_columns(pl.col("sales") * 3)
    cols = ["period", *MEASURES]
    assert M.row_detector(setup["train"], flat, cols, [], 2000, 0, "hgb")["auc"] > 0.9
    assert M.row_detector(setup["train"], setup["clean"], cols, [], 2000, 0, "hgb")["auc"] < 0.7
