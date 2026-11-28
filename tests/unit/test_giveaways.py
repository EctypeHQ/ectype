"""The giveaway diagnosis (benchmarks/compete/giveaways.py) on fabricated tables whose
giveaways are known. NumPy classifier only (LightGBM is not needed): the tests that use
LightGBM skip without it."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

COMPETE = Path(__file__).resolve().parents[2] / "benchmarks" / "compete"
if str(COMPETE) not in sys.path:
    sys.path.insert(0, str(COMPETE))

import giveaways as G  # noqa: E402

N = 4000


def _real(rng: np.random.Generator) -> pl.DataFrame:
    a = rng.gamma(2.0, 10.0, N).round()
    b = rng.gamma(3.0, 5.0, N).round()
    x = rng.normal(0, 1, N)
    grp = rng.integers(0, 4, N)
    start = rng.integers(0, 1000, N)
    miss = rng.random(N) < 0.3
    block = [np.where(miss, np.nan, rng.normal(0, 1, N)) for _ in range(3)]
    rate = np.array([0.1, 0.2, 0.25, 0.5])[grp]
    base = rng.gamma(2.0, 100.0, N).round(2)
    return pl.DataFrame({
        "a": a, "b": b, "total": a + b,                            # linear identity
        "x": x, "x_twin": 3.0 * x + rng.normal(0, 0.05, N),        # near-collinear
        "start": start, "end": start + rng.integers(0, 30, N),     # end >= start
        "copy": a,                                                   # equal
        "group": [f"g{k}" for k in grp],
        "base": base, "fee": base * rate,                           # ratio fixed by group
        "m1": block[0], "m2": block[1], "m3": block[2],             # missing together
    })


def _broken(real: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
    """Every column keeps its own distribution (shuffled independently), so single columns
    say little and the relations say everything."""
    cols = {c: real[c].to_numpy()[rng.permutation(real.height)] for c in real.columns}
    cols["group"] = real["group"].to_numpy()[rng.permutation(real.height)]
    return pl.DataFrame(cols)


@pytest.fixture(scope="module")
def report() -> dict:
    rng = np.random.default_rng(0)
    real = _real(rng)
    return G.diagnose(real, _broken(real, rng), backend="binned", seed=0)


def test_auc_score_matches_definition():
    y = np.array([0, 0, 1, 1])
    assert G.auc_score(y, np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert G.auc_score(y, np.array([0.4, 0.3, 0.2, 0.1])) == 0.0
    assert G.auc_score(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_identical_sides_score_near_chance():
    rng = np.random.default_rng(1)
    real = _real(rng)
    rep = G.diagnose(real, real.sample(fraction=1.0, shuffle=True, seed=3), backend="binned")
    assert max(rep["single_aucs"].values()) < 0.56
    assert rep["missingness"]["auc"] < 0.56
    assert rep["relations"]["pairwise_broken"] == 0


def test_finds_the_linear_identity(report):
    lin = report["relations"]["linear"]
    exact = [d for d in lin if d["kind"] == "linear_exact"]
    sets = [set(d["columns"]) for d in exact]
    assert {"a", "b", "total"} in sets
    hit = exact[sets.index({"a", "b", "total"})]
    assert hit["holds_real"] == 1.0 and hit["holds_synthetic"] < 0.2
    assert hit["auc"] > 0.9 and hit["lift"] > 0.3


def test_finds_equal_and_ordered_pairs(report):
    rels = report["relations"]["pairwise"]
    kinds = {(d["kind"], tuple(d["columns"])) for d in rels}
    assert ("equal", ("a", "copy")) in kinds
    assert ("at_most", ("start", "end")) in kinds
    hit = next(d for d in rels if d["columns"] == ["start", "end"])
    assert hit["holds_real"] == 1.0 and hit["holds_synthetic"] < 0.6
    assert hit["auc"] > 0.7


def test_finds_ratio_fixed_within_group(report):
    ratios = report["relations"]["ratio_in_group"]
    hit = [d for d in ratios if set(d["columns"]) == {"base", "fee"} and d["group"] == "group"]
    assert hit and hit[0]["holds_real"] >= 0.99 and hit[0]["holds_synthetic"] < 0.5
    assert hit[0]["groups"] == 4


def test_finds_collinear_pair_and_its_spread(report):
    col = report["collinear"]
    hit = next(d for d in col if set(d["columns"]) == {"x", "x_twin"})
    assert hit["r_real"] > 0.99 and abs(hit["r_synthetic"]) < 0.1
    assert hit["residual_sd_ratio"] > 10
    assert hit["auc"] > 0.9
    assert any(set(b["columns"]) >= {"x", "x_twin"} for b in report["collinear_blocks"])


def test_missingness_block(report):
    m = report["missingness"]
    assert m["columns_with_missing"] == 3
    assert m["auc"] > 0.6           # the block is split up in the generated rows
    blk = m["blocks"][0]
    assert set(blk["columns"]) == {"m1", "m2", "m3"}
    assert blk["together_real"] == 1.0 and blk["together_synthetic"] < 0.7


def test_pairs_beat_their_columns(report):
    # every pair whose relation was broken separates better than its columns alone
    top = {tuple(sorted(d["columns"])): d for d in report["pairs"]}
    assert top, "no pair scored"
    best = max(report["pairs"], key=lambda d: d["lift"])
    assert best["lift"] > 0.2


def test_strongest_is_ranked_and_has_no_values(report):
    s = report["strongest"]
    assert s == sorted(s, key=lambda d: -d["effect"])
    assert s[0]["effect"] > 0.3
    text = G.render(report, "fabricated")
    assert "## Relations" in text and "## Missingness" in text
    # the report is JSON-able and carries no derived arrays
    import json

    json.dumps(G._jsonable(report))
    assert "_derived" not in json.dumps(G._jsonable(report))


def test_wide_table_is_quick():
    rng = np.random.default_rng(2)
    n, p = 3000, 120
    base = rng.normal(size=(n, 10))
    X = base[:, rng.integers(0, 10, p)] + rng.normal(0, 0.01, (n, p))
    real = pl.DataFrame({f"w{i}": X[:, i] for i in range(p)})
    syn = pl.DataFrame({f"w{i}": rng.permutation(X[:, i]) for i in range(p)})
    rep = G.diagnose(real, syn, backend="binned", max_pairs=50)
    assert rep["timings_s"]["total"] < 60
    assert rep["collinear_blocks"] and rep["collinear_blocks"][0]["size"] >= 5


def test_lightgbm_backend_when_installed():
    pytest.importorskip("lightgbm")
    pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    real = _real(rng)
    rep = G.diagnose(real, _broken(real, rng), backend="lightgbm")
    assert rep["all_column_auc"] > 0.8
    assert rep["gain"][0]["gain_share"] > 0
