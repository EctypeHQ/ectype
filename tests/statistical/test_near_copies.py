"""A near-copy is modeled as a copy plus a model of when and how it differs (ADR-0021).

A fabricated table of 20,000 rows has an original amount and a current amount. The current
amount equals the original on 95% of the rows; where it differs is not random: in segment
``d`` a quarter of the rows differ, elsewhere 2%, and more often for large amounts. Where it
differs it is the original times a factor between 0.6 and 1.4, rounded to the cent. A second
pair is a timestamp exported twice, the second copy shifted by one to two hours, either way,
on 6% of the rows (so that neither is always the later: that would be an ordering, ADR-0009).

Modeled as two dependent columns (``structure="off"``), the generated pair agrees on a small
share of the rows. Modeled as a near-copy, the generated pair agrees about as often as the
source pair, in each segment, and the rows that differ are spread like the source's.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest
from scipy import stats

from ectype.generation.generator import Generator
from ectype.profiler import Profiler

N = 20_000


def _table(n: int, seed: int) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    seg = r.choice(["a", "b", "c", "d"], size=n, p=[0.35, 0.3, 0.2, 0.15])
    x = r.normal(size=n)
    original = np.round(np.exp(6 + 0.7 * x + r.normal(0, 0.5, size=n)), 2)
    p = np.where(seg == "d", 0.25, 0.02) * np.where(original > np.median(original), 1.3, 0.7)
    differs = r.random(n) < p
    current = np.where(differs, np.round(original * r.uniform(0.6, 1.4, size=n), 2), original)
    t0 = dt.datetime(2024, 1, 1)
    secs = r.integers(0, 300 * 86400, size=n)
    shift = np.where(r.random(n) < 0.06, r.integers(3600, 7200, size=n), 0)
    shift = shift * r.choice([-1, 1], size=n)         # either way: not an ordering
    return pl.DataFrame({
        "segment": seg, "x": np.round(x, 3), "original": original, "current": current,
        "logged": pl.Series([t0 + dt.timedelta(seconds=int(s)) for s in secs],
                            dtype=pl.Datetime("us")),
        "exported": pl.Series([t0 + dt.timedelta(seconds=int(s + h))
                               for s, h in zip(secs, shift)], dtype=pl.Datetime("us")),
    })


def _agreement(df: pl.DataFrame, a: str, b: str) -> float:
    return float(df.select((pl.col(a) == pl.col(b)).mean()).item())


@pytest.fixture(scope="module")
def runs():
    src = _table(N, 0)
    out = {}
    for mode in ("auto", "off"):
        fp = Profiler(seed=0, structure=mode).fit(src)
        out[mode] = (fp, Generator(fp).generate(N, seed=1))
    return src, out


def test_the_pairs_are_modeled_as_near_copies(runs):
    _, out = runs
    fp, _ = out["auto"]
    copies = {t.target: t.inputs[0] for t in fp.manifest.model.transforms if t.kind == "copy"}
    assert copies == {"current": "original", "exported": "logged"}


def test_agreement_is_recovered_overall_and_where_it_varies(runs):
    src, out = runs
    _, syn = out["auto"]
    _, off = out["off"]
    for a, b in (("original", "current"), ("logged", "exported")):
        real = _agreement(src, a, b)
        assert abs(_agreement(syn, a, b) - real) < 0.01, (a, b)
        assert _agreement(off, a, b) < real - 0.05      # what two dependent columns give
    # when it differs: by segment (the joint model sees the latent's missingness indicator)
    for seg, tol in (("a", 0.01), ("b", 0.01), ("c", 0.015), ("d", 0.03)):
        real = _agreement(src.filter(pl.col("segment") == seg), "original", "current")
        gen = _agreement(syn.filter(pl.col("segment") == seg), "original", "current")
        assert abs(gen - real) < tol, (seg, real, gen)
    # ... and by size
    med = float(src["original"].median())
    for big in (True, False):
        sel = (pl.col("original") > med) if big else (pl.col("original") <= med)
        real = _agreement(src.filter(sel), "original", "current")
        gen = _agreement(syn.filter(sel), "original", "current")
        assert abs(gen - real) < 0.015, (big, real, gen)


def test_how_it_differs_is_recovered(runs):
    src, out = runs
    _, syn = out["auto"]

    def ratios(df: pl.DataFrame) -> np.ndarray:
        d = df.filter(pl.col("original") != pl.col("current"))
        return (d["current"] / d["original"]).to_numpy()

    real, gen = ratios(src), ratios(syn)
    assert 0.6 < np.median(gen) < 1.4
    # the joint model ties the differing value to its base: the ratio stays near its range
    assert np.mean((gen > 0.5) & (gen < 1.6)) > 0.9
    assert stats.ks_2samp(real, gen).statistic < 0.2
    # the marginal of the copy is the source's
    assert stats.ks_2samp(src["current"].to_numpy(), syn["current"].to_numpy()).statistic < 0.02
    shift = (syn["exported"] - syn["logged"]).dt.total_seconds()
    moved = shift.filter(shift != 0).to_numpy()
    assert np.mean(np.abs(moved) < 3 * 3600) > 0.8


# ---------------------------------------------------------------------------------------------
# direction: which column of a pair is the base
# ---------------------------------------------------------------------------------------------


def _fit_with_base(src: pl.DataFrame, base: str, monkeypatch) -> tuple:
    """Fit with the copy's direction forced: ``base`` may not be the target of a copy."""
    import ectype.profiling.copies as copies

    real = copies.detect_copies

    def forced(*args, not_targets=(), **kw):
        return real(*args, not_targets=[*not_targets, base], **kw)

    with monkeypatch.context() as m:
        m.setattr(copies, "detect_copies", forced)
        fp = Profiler(seed=0).fit(src)
    return fp, Generator(fp).generate(N, seed=1)


def _pair_summary(df: pl.DataFrame) -> dict[str, float]:
    d = df.filter(pl.col("original") != pl.col("current"))
    ratio = (d["current"] / d["original"]).to_numpy()
    out = {"agree": _agreement(df, "original", "current"),
           "ratio_median": float(np.median(ratio)),
           "ratio_iqr": float(np.subtract(*np.percentile(ratio, [75, 25])))}
    for seg in ("a", "d"):
        out[f"agree_{seg}"] = _agreement(df.filter(pl.col("segment") == seg), "original",
                                         "current")
    return out


def test_the_pair_is_generated_the_same_whichever_column_is_the_base(monkeypatch):
    """An "original" amount and a "current" one revised on 5% of the rows: modeled with the
    original as the base (the current amount a near-copy of it) or the other way round, the
    generated pair has the same agreement, the same agreement by segment, the same marginals
    and the same spread of revisions, within sampling noise."""
    src = _table(N, 0)
    fp_o, by_original = _fit_with_base(src, "original", monkeypatch)
    fp_c, by_current = _fit_with_base(src, "current", monkeypatch)
    assert [(t.target, t.inputs) for t in fp_o.manifest.model.transforms
            if t.kind == "copy" and "original" in (t.target, *t.inputs)] == \
        [("current", ["original"])]
    assert [(t.target, t.inputs) for t in fp_c.manifest.model.transforms
            if t.kind == "copy" and "original" in (t.target, *t.inputs)] == \
        [("original", ["current"])]
    s_real, s_o, s_c = (_pair_summary(x) for x in (src, by_original, by_current))
    for k in ("agree", "agree_a", "agree_d"):
        assert abs(s_o[k] - s_c[k]) < 0.02 and abs(s_o[k] - s_real[k]) < 0.03, k
    assert abs(s_o["ratio_median"] - s_c["ratio_median"]) < 0.05
    assert abs(s_o["ratio_iqr"] - s_c["ratio_iqr"]) < 0.1
    for col in ("original", "current"):
        assert stats.ks_2samp(by_original[col].to_numpy(),
                              by_current[col].to_numpy()).statistic < 0.02, col
    # the joint of the pair: a two-sample test on the (log original, log revision) cloud
    # of the differing rows, both ways round
    def cloud(df):
        d = df.filter(pl.col("original") != pl.col("current"))
        return np.log(d["original"].to_numpy()), np.log((d["current"] / d["original"]).to_numpy())

    (xo, ro), (xc, rc) = cloud(by_original), cloud(by_current)
    assert stats.ks_2samp(xo, xc).statistic < 0.1
    assert stats.ks_2samp(ro, rc).statistic < 0.1
