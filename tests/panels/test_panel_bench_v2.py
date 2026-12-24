"""The measures that version 2 of the panel benchmark protocol adds
(``benchmarks/panels/bench_measures_v2.py``): trajectory exposure, n-gram exposure and the
total per period. Each is checked on small fabricated panels against a clean second draw of
the same process: generated entities that copy training courses must score as exposed, a
fresh draw must score like the holdout reference, and totals that are too smooth or too rough
must show it. No detector is involved, so these tests run in the package environment."""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "panels"))

import bench_measures as M  # noqa: E402
import bench_measures_v2 as V  # noqa: E402

START = dt.date(2022, 1, 5)
WEEKS = 104
MEASURES = ("sales", "visits")


def panel(seed: int, n: int = 40, *, prefix: str = "E", noise: float = 0.25,
          shock: float = 0.0, outages: bool = True, season: float = 0.3) -> pl.DataFrame:
    """Weekly sales and visits per store (the process of ``test_panel_bench.fab_panel``):
    lognormal store levels, an annual season, AR(1) noise on the log scale with standard
    deviation ``noise``, visits about a third of sales, a few late openers, an outage of four
    zero weeks on every fourth store. ``shock``: the standard deviation of a log-scale shock
    shared by all stores in a week (independent over weeks), which makes the weekly total
    rough. ``shock`` is drawn from its own generator so that the stores are the same."""
    rng = np.random.default_rng(seed)
    t = np.arange(WEEKS)
    seas = season * np.sin(2 * np.pi * t / 52.18)
    common = np.random.default_rng([seed, 99]).normal(0.0, shock, WEEKS) if shock else 0.0 * t
    phi = 0.8
    rows = []
    for e in range(n):
        level = rng.normal(8.0, 0.6)
        first = int(rng.integers(10, 60)) if e % 7 == 3 else 0
        k = WEEKS - first
        z = rng.normal(0.0, 1.0, k)
        eps = np.zeros(k)
        eps[0] = noise * z[0]
        for i in range(1, k):
            eps[i] = phi * eps[i - 1] + noise * math.sqrt(1 - phi * phi) * z[i]
        tt = t[first:]
        sales = np.round(np.exp(level + seas[tt] + eps + common[tt]))
        visits = np.round(sales * rng.uniform(0.25, 0.4))
        j = int(rng.integers(5, max(k - 10, 6)))
        if outages and e % 4 == 0 and k > 30:
            sales[j:j + 4] = 0
            visits[j:j + 4] = 0
        for i, ti in enumerate(tt):
            rows.append((f"{prefix}{e:03d}", START + dt.timedelta(weeks=int(ti)),
                         float(sales[i]), float(visits[i])))
    return pl.DataFrame(rows, schema=["entity", "period", *MEASURES], orient="row")


@pytest.fixture(scope="module")
def setup() -> dict:
    train, hold, fresh = panel(1), panel(2, prefix="H"), panel(3, prefix="F")
    cal = M.calendar(pl.concat([train["period"], hold["period"], fresh["period"]]), "weekly")
    sc = M.scales(train, MEASURES)

    def prep(df: pl.DataFrame) -> pl.DataFrame:
        return M.prepare(df, cal, "weekly", MEASURES, sc)

    return {"train": train, "cal": cal, "prep": prep, "dt": prep(train), "dh": prep(hold),
            "fresh": prep(fresh)}


def copy_of(train: pl.DataFrame, *, jitter: float = 0.0, share: float = 1.0,
            seed: int = 5) -> pl.DataFrame:
    """Generated entities that follow training courses: every training entity under a new
    key, its values multiplied by exp(N(0, jitter)); with ``share`` < 1 only that share of the
    entities is copied and the rest come from a fresh draw."""
    rng = np.random.default_rng(seed)
    ents = sorted(train["entity"].unique().to_list())
    keep = set(ents[: int(round(share * len(ents)))])
    c = train.filter(pl.col("entity").is_in(sorted(keep)))
    if jitter:
        f = np.exp(rng.normal(0.0, jitter, c.height))
        c = c.with_columns([(pl.col(m) * pl.Series(f)).round() for m in MEASURES])
    c = c.with_columns((pl.lit("C") + pl.col("entity")).alias("entity"))
    if share < 1.0:
        rest = panel(7, n=len(ents) - len(keep), prefix="G")
        c = pl.concat([c, rest])
    return c


# --------------------------------------------------------------------- trajectory exposure


def test_trajectory_copies_are_exposed_and_a_fresh_draw_is_not(setup: dict) -> None:
    """With 40 entities a side the share itself moves by about 0.1 between draws (nearest
    neighbours share hubs), so a fresh draw is only required to stay near the reference; the
    copies sit at or near 1, and the median distance ratio separates them sharply."""
    n_cal = setup["cal"].len()
    ref = V.trajectory(setup["dt"], setup["dh"], None, MEASURES, n_cal)
    assert ref["n"] == 40 and 0.2 < ref["share"] < 0.8
    fresh = V.trajectory(setup["dt"], setup["dh"], setup["fresh"], MEASURES, n_cal)
    assert fresh["n"] == 40
    assert abs(fresh["share"] - ref["share"]) < 0.3 and fresh["median_ratio"] > 0.8
    exact = V.trajectory(setup["dt"], setup["dh"], setup["prep"](copy_of(setup["train"])),
                         MEASURES, n_cal)
    assert exact["share"] == 1.0 and exact["median_ratio"] == 0.0
    near = V.trajectory(setup["dt"], setup["dh"],
                        setup["prep"](copy_of(setup["train"], jitter=0.03)), MEASURES, n_cal)
    assert near["share"] > 0.95 and near["share"] - ref["share"] > 0.3
    assert near["median_ratio"] < 0.2
    half = V.trajectory(setup["dt"], setup["dh"],
                        setup["prep"](copy_of(setup["train"], share=0.5)), MEASURES, n_cal)
    assert fresh["share"] + 0.1 < half["share"] < exact["share"] - 0.1


def test_trajectory_pools_and_common_periods(setup: dict) -> None:
    """The leave-one-out pools give the generated entities the holdout pool size of the
    reference (n_h - 1); with every course shorter than ``MIN_COMMON`` periods nothing is
    scored."""
    n_cal = setup["cal"].len()
    fresh = V.trajectory(setup["dt"], setup["dh"], setup["fresh"], MEASURES, n_cal)
    # all holdout entities in the pool: never less often closer to holdout
    assert fresh["share_all_holdout"] <= fresh["share"] + 1e-12
    assert fresh["n_entities"] == 40
    short = setup["fresh"].filter(pl.col("idx") < V.MIN_COMMON - 1)
    none = V.trajectory(setup["dt"], setup["dh"], short, MEASURES, n_cal)
    assert none["n"] == 0 and math.isnan(none["share"])


def test_trajectory_ties_count_half() -> None:
    a = np.zeros((1, 30, 1))
    d1, d2 = V.nearest_two(a, np.zeros((2, 30, 1)))
    assert d1[0] == 0.0 and d2[0] == 0.0
    assert V.closer_share(np.array([0.0]), np.array([0.0]), np.array([0.0]), 2) == 0.5


# ----------------------------------------------------------------------- n-gram exposure


def test_ngram_copies_are_exposed_and_a_fresh_draw_is_not(setup: dict) -> None:
    cuts = V.ngram_cuts(setup["dt"], MEASURES)
    assert all(len(v) == 9 for v in cuts.values())
    ref = V.ngram(setup["dt"], setup["dh"], MEASURES, cuts)
    assert ref["n"] > 2000 and 0.1 < ref["share"] < 0.9
    fresh = V.ngram(setup["dt"], setup["fresh"], MEASURES, cuts)
    assert abs(fresh["share"] - ref["share"]) < 0.08
    exact = V.ngram(setup["dt"], setup["prep"](copy_of(setup["train"])), MEASURES, cuts)
    assert exact["share"] == 1.0
    half = V.ngram(setup["dt"], setup["prep"](copy_of(setup["train"], share=0.5)), MEASURES,
                   cuts)
    # half the entities copied closes at least 40% of the gap between a fresh draw and 1
    assert half["share"] - fresh["share"] > 0.4 * (1.0 - fresh["share"])
    # per measure the space is small and the share saturates: recorded, not scored
    assert ref["per_measure"] > ref["share"]


def test_ngram_counts_only_consecutive_periods(setup: dict) -> None:
    cuts = V.ngram_cuts(setup["dt"], MEASURES)
    every_other = setup["fresh"].filter(pl.col("idx") % 2 == 0)
    out = V.ngram(setup["dt"], every_other, MEASURES, cuts)
    assert out["n"] == 0 and math.isnan(out["share"])
    one = setup["fresh"].filter(pl.col("entity") == "F000")
    assert V.ngram(setup["dt"], one, MEASURES, cuts)["n"] == one.height - V.NGRAM_K + 1


def test_ngram_empty_cells_are_a_symbol(setup: dict) -> None:
    cuts = V.ngram_cuts(setup["dt"], MEASURES)
    blank = setup["fresh"].with_columns(pl.lit(None, pl.Float64).alias("visits"))
    # training never has an empty visits cell, so no k-gram with one is found there
    assert V.ngram(setup["dt"], blank, MEASURES, cuts)["share"] == 0.0


# ---------------------------------------------------------------------- period totals


def test_totals_too_rough_and_too_smooth_show() -> None:
    """A weaker season (0.1) than the other fixtures, so that the weekly total's change is
    not the season's alone. Too rough: a log-scale shock shared by all stores each week (sd
    0.08). Too smooth: store noise sd 0.03 instead of 0.25 and no outages."""
    train = panel(1, season=0.1)
    cal = M.calendar(train["period"], "weekly")
    sc = M.scales(train, MEASURES)

    def tot(df: pl.DataFrame) -> dict:
        return V.period_totals(M.prepare(df, cal, "weekly", MEASURES, sc), MEASURES)

    t = tot(train)
    clean = V.total_distances(t, tot(panel(3, prefix="F", season=0.1)))
    rough = V.total_distances(t, tot(panel(3, prefix="F", season=0.1, shock=0.08)))
    smooth = V.total_distances(t, tot(panel(3, prefix="F", season=0.1, noise=0.03,
                                            outages=False)))
    assert clean["total_change_logratio"] < 0.35
    assert rough["total_change_logratio"] > max(0.5, 2 * clean["total_change_logratio"])
    assert smooth["total_change_logratio"] > max(0.5, 2 * clean["total_change_logratio"])
    # a shared weekly shock independent over weeks lowers the total's persistence
    assert rough["total_acf1"] > clean["total_acf1"] + 0.1
    # the absolute difference of the steps (recorded, not scored) hardly sees the smooth one
    assert smooth["total_change_absdiff"] < 0.02


def test_totals_definitions() -> None:
    """step: median absolute change over consecutive periods over the absolute median total;
    lag-1: autocorrelation of the total with a linear trend removed."""
    idx = np.arange(40)
    tot = 100.0 + 2.0 * idx + np.where(idx % 2 == 0, 1.0, -1.0)
    d = pl.DataFrame({"entity": ["a"] * 40, "idx": idx, "y": tot})
    out = V.period_totals(d, ["y"])["y"]
    assert out["step"] == pytest.approx(np.median(np.abs(np.diff(tot))) / np.median(tot))
    assert out["acf1"] == pytest.approx(-1.0, abs=0.01)
    assert out["n"] == 40
    # a period whose values are all empty has no total; changes skip it
    gap = d.with_columns(pl.when(pl.col("idx") == 10).then(None).otherwise(pl.col("y"))
                         .alias("y"))
    assert V.period_totals(gap, ["y"])["y"]["n"] == 39
    flat = V.period_totals(d.with_columns(pl.lit(5.0).alias("y")), ["y"])["y"]
    assert flat["step"] == 0.0
    # a zero step is left out of the log ratio, as v1 leaves out a zero change size
    dist = V.total_distances({"y": flat}, {"y": out})
    assert math.isnan(dist["total_change_logratio"])
    assert dist["total_change_absdiff"] == pytest.approx(out["step"])


# --------------------------------------------------------------------------- wiring


def test_totals_of_the_output_on_as_many_entities_as_the_holdout(setup: dict) -> None:
    """The primary form: S's totals on n_h of its entities (five draws without replacement,
    seeds 0 to 4, the distances averaged), so that S and H are sums over as many entities.
    The full-S form is recorded as ``dist_full``."""
    big = setup["prep"](pl.concat([panel(3, prefix="F"), panel(4, prefix="G")]))
    assert big["entity"].n_unique() == 80
    ref = V.reference_v2(setup["dt"], setup["dh"], MEASURES, setup["cal"].len())
    line = V.measure_v2(ref, big, list(MEASURES))
    t = ref["totals_train"]
    expect = []
    for s in V.TOTAL_DRAWS:
        sub = V.entity_subsample(big, 40, s)
        assert sub["entity"].n_unique() == 40
        expect.append(V.total_distances(t, V.period_totals(sub, MEASURES)))
    for k in ("total_change_logratio", "total_acf1", "total_change_absdiff"):
        assert line["dist"][k] == pytest.approx(float(np.nanmean([e[k] for e in expect])))
    full = V.total_distances(t, V.period_totals(big, MEASURES))
    assert line["dist_full"] == pytest.approx(full)
    # an output with no more entities than the holdout is used whole
    assert V.entity_subsample(setup["fresh"], 40, 0).height == setup["fresh"].height
    # draws differ, and are reproducible
    a, b = V.entity_subsample(big, 40, 0), V.entity_subsample(big, 40, 1)
    assert set(a["entity"]) != set(b["entity"])
    assert V.entity_subsample(big, 40, 0).equals(a)


def test_reference_and_measure_records(setup: dict) -> None:
    ref = V.reference_v2(setup["dt"], setup["dh"], MEASURES, setup["cal"].len())
    assert set(ref["out"]) >= {"trajectory", "ngram", "totals", "totals_train", "dist"}
    assert set(ref["out"]["dist"]) == {"total_change_logratio", "total_acf1",
                                       "total_change_absdiff"}
    assert ref["out"]["n_entities_totals"] == 40
    line = V.measure_v2(ref, setup["fresh"], list(MEASURES))
    assert set(line) >= {"trajectory", "ngram", "totals", "dist", "dist_full"}
    assert line["trajectory"]["n"] == 40
    # the holdout's share beside the output's, so that a table without room shows
    assert line["ngram"]["ref_share"] == ref["out"]["ngram"]["share"]
    assert line["trajectory"]["ref_share"] == ref["out"]["trajectory"]["share"]


def test_runner_records_v2_beside_v1_and_an_error_changes_nothing_else() -> None:
    """``bench_run.add_v2`` runs after every version-1 measure of a line: its result goes
    under ``v2``; if it raises, the error is recorded under ``v2_error`` and the version-1
    entries are left as they were (a version-2 failure never makes a method 'failed')."""
    import bench_run

    v1 = {"grid": {"dup_share": 0.0}, "row_hgb": {"auc": 0.61}}
    out = bench_run.add_v2(dict(v1), lambda: {"ngram": {"share": 0.5}})
    assert out == {**v1, "v2": {"ngram": {"share": 0.5}}}

    def boom() -> dict:
        raise ValueError("no courses")

    bad = bench_run.add_v2(dict(v1), boom)
    assert {k: bad[k] for k in v1} == v1 and "v2" not in bad
    assert bad["v2_error"] == "ValueError: no courses"
    assert "bench_measures_v2.py" in bench_run.HASHED


def test_result_lines_name_the_engine_source() -> None:
    """Version-2 result lines carry the content hash of the imported engine's source (the
    head-to-head harness's ``ectype_src_hash``) and the source the runner was told, so that
    a line says which engine made it, not only its version string."""
    import bench_run
    from harness.common import ectype_src_hash

    ident = bench_run.engine_identity("released-0.2.0")
    assert ident["engine_src_hash"] == ectype_src_hash() and len(ident["engine_src_hash"]) == 16
    assert ident["engine_source"] == "released-0.2.0"
    assert ident["engine_path"].endswith("ectype")


def _line(method: str, seed: int, share: float, lr: float, **extra: Any) -> dict:
    v2 = {"trajectory": {"share": share, "share_all_holdout": share - 0.01, "n": 30},
          "ngram": {"share": share, "per_measure": 0.99, "n": 500},
          "dist": {"total_change_logratio": lr, "total_acf1": 0.1,
                   "total_change_absdiff": 0.01}}
    if method != "reference":
        v2["dist_full"] = dict(v2["dist"])
    return {"table": "co-retail", "method": method, "seed": seed, "status": "ok",
            "grid": {"dup_share": 0.0, "impossible_share": 0.0}, "v2": v2, **extra}


def test_report_v2_excess_and_verdicts() -> None:
    """Excess = max(score - holdout score, 0) per seed; paired verdicts with the floors of
    the draft's section 7 (0.05 for the change log ratio)."""
    import bench_report_v2 as R2

    rows = []
    for s in (0, 1, 2):
        rows.append(_line("reference", s, 0.60, 0.10))
        rows.append(_line("table", s, 0.55 + 0.001 * s, 0.10 + 0.04 + 0.001 * s))
        rows.append(_line("panel", s, 0.90 + 0.001 * s, 0.10 + 0.01 * s))
    R = R2.ResultsV2(rows)
    assert R.excess("co-retail", "table", 0, "trajectory") == 0.0
    assert R.excess("co-retail", "panel", 1, "trajectory") == pytest.approx(0.301)
    assert R.compare("co-retail", "table", "panel", "trajectory") == "worse"
    # a mean difference of the log ratio's excess below its floor of 0.05 is unchanged
    assert R.compare("co-retail", "panel", "table", "total_change_logratio") == "same"
    assert R.value("co-retail", "reference", 0, "trajectory_all_holdout") == 0.60
    assert R.value("co-retail", "panel", 0, "trajectory_all_holdout") == pytest.approx(0.89)


def test_compare_v1_lists_differences_and_ignores_what_v2_adds(tmp_path: Path) -> None:
    import compare_v1

    old = {"table": "co-retail", "method": "panel", "seed": 0, "fit_s": 1.0,
           "fingerprint_bytes": 100, "row_hgb": {"auc": 0.9}, "hashes": {"a": "1"}}
    same = {**old, "fit_s": 2.0, "fingerprint_bytes": 90, "hashes": {"a": "2"},
            "v2": {"x": 1}, "engine_src_hash": "h"}
    out: list = []
    compare_v1.diff(old, same, "", out)
    assert out == []
    compare_v1.diff(old, {**same, "row_hgb": {"auc": 0.91}}, "", out)
    assert out == [("row_hgb.auc", 0.9, 0.91)]


def test_compare_v1_counts_the_engine_version_as_naming_the_run(tmp_path: Path,
                                                                 capsys) -> None:
    """The top-level ``engine`` version string names the run, as ``engine_src_hash``,
    ``engine_path`` and ``engine_source`` do (ruling of 2026-11-28 on the fill's tuning run):
    a difference in it is not a score difference, and the script prints it separately."""
    import compare_v1

    old = {"table": "co-retail", "method": "panel", "seed": 0, "engine": "0.2.0",
           "row_hgb": {"auc": 0.9}}
    out: list = []
    compare_v1.diff(old, {**old, "engine": "0.3.0"}, "", out)
    assert out == []
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(json.dumps(old) + "\n", encoding="utf-8")
    b.write_text(json.dumps({**old, "engine": "0.3.0"}) + "\n", encoding="utf-8")
    sys.argv = ["compare_v1.py", str(a), str(b)]
    assert compare_v1.main() == 0
    text = capsys.readouterr().out
    assert "values compared 4; differences 0" in text      # table, method, seed, auc
    assert "run-naming entries compared 1, differing 1" in text
