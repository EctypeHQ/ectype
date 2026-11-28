"""The score is a stated function of the stored findings (ADR-0027, section 2)."""

from __future__ import annotations

import math

import polars as pl
import pytest
from quality_tables import alternative_scores, defects, ladder

import ectype
from ectype.quality.record import score_pillar, scored_share


@pytest.fixture(scope="module")
def record():
    df, _ = defects(1)
    return ectype.Profiler(seed=1).fit(df).quality.to_dict()


def test_scores_recompute_from_the_shown_numbers(record):
    """R, C and E from each finding's count, below, of and weight; the score from R, C, E."""
    for p in record["pillars"]:
        if p["score"] is None:
            continue
        fs = [f for f in record["findings"] if f["pillar"] == p["pillar"]]
        rows, ents, cols = [], [], {}
        for f in fs:
            if f["weight"] <= 0:
                continue
            s = f["weight"] * f["count"] / f["of"]
            if f["basis"] == "rows":
                rows.append(s)
            elif f["basis"] == "entities":
                ents.append(s)
            else:
                cols.setdefault(f.get("column") or f["columns"][0], []).append(s)
        r = 1 - math.prod(1 - x for x in rows)
        e = 1 - math.prod(1 - x for x in ents)
        c = sum(1 - math.prod(1 - x for x in v) for v in cols.values()) / p["K"]
        score = math.floor(100 * (1 - r) * (1 - c) * (1 - e) + 1e-9)
        if rows or ents or cols:
            score = min(score, 99)
        assert (round(r, 6), round(c, 6), round(e, 6)) == (p["R"], p["C"], p["E"])
        assert score == p["score"], p["pillar"]


def test_the_score_uses_the_stored_count_only():
    f = {"basis": "rows", "weight": 1.0, "count": 10, "of": 1000}
    assert scored_share(f) == 0.01
    assert score_pillar([f], 5)["score"] == 99


def test_nothing_flagged_is_100_and_anything_flagged_at_most_99():
    assert score_pillar([], 3)["score"] == 100
    tiny = {"basis": "cells", "weight": 0.5, "count": 1, "of": 10**6, "columns": ["a"]}
    assert score_pillar([tiny], 3)["score"] == 99


def test_a_pillar_with_nothing_to_check_is_not_applicable():
    df = pl.DataFrame({"a": list(range(300)), "b": [x % 7 for x in range(300)]})
    q = ectype.Profiler().fit(df).quality
    t = q.pillar("timeliness")
    assert t.score is None and t.status == "not_applicable" and "date" in t.reason


def _tau(pairs: list[tuple[int, float]]) -> float:
    conc = disc = 0
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            dr = pairs[i][0] - pairs[j][0]
            ds = pairs[j][1] - pairs[i][1]            # a worse rank has a lower score
            conc += dr * ds > 0
            disc += dr * ds < 0
    return (conc - disc) / max(conc + disc, 1)


def test_the_chosen_formula_orders_the_ladder_as_the_analyst_does():
    """Kendall's tau between each formula and the analyst's ranks, per pillar: the table-share
    formula agrees fully; the mean and the worst check do not (ADR-0027, section 8)."""
    by_pillar: dict[str, list[tuple[int, dict]]] = {}
    for _name, pillar, rank, df in ladder(0):
        rec = ectype.Profiler(seed=0, suggest_temporal=False).fit(df).quality.to_dict()
        by_pillar.setdefault(pillar, []).append((rank, alternative_scores(rec)[pillar]))
    taus = {f: [_tau([(r, s[f]) for r, s in items]) for items in by_pillar.values()]
            for f in ("mean", "worst", "share")}
    assert min(taus["share"]) == 1.0, taus
    assert min(taus["mean"]) < 1.0 and min(taus["worst"]) < 1.0, taus
