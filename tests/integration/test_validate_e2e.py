"""End-to-end: Profiler -> Generator -> validate, plus fingerprint drift injection (M12/M13)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.comparison import compare
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.validation.validator import validate

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from synthetic_suite import mixed_types  # noqa: E402

N = 5000


@pytest.fixture(scope="module")
def fitted():
    # The suite table is drawn from a Gaussian copula, and this module checks the validator
    # end to end, so it fits the model the data comes from. (At 5,000 rows the default chain
    # copula keeps too little of this table's moderate correlations: 73% of the sealed targets
    # for 100%; ADR-0015, "What the default is worse at". tests/unit/test_defaults.py pins it.)
    df, _ = mixed_types(N, 0)
    fp = Profiler(seed=0, joint="gaussian_copula").fit(df)
    return df, fp


@pytest.fixture(scope="module")
def synthetic(fitted):
    _, fp = fitted
    return Generator.from_fingerprint(fp).generate(N, seed=1)


def test_generated_sample_validates(fitted, synthetic, tmp_path):
    _, fp = fitted
    holdout, _ = mixed_types(3000, 7)
    rep = validate(fp, synthetic, holdout=holdout, seed=0)
    # Measured (seed 0/1, n=5000): calibration 28/28 = 100%, sealed 24/24 = 100%,
    # holdout 53/54 = 98.1% (univariate.tail:income slightly over), energy and c2st pass.
    assert rep.structural_passed
    assert not rep.hard_violations
    assert rep.calibration.n > 10 and rep.sealed.n > 10
    assert rep.calibration.pass_rate >= 0.9
    assert rep.sealed.pass_rate >= 0.85
    assert rep.holdout is not None and rep.holdout.pass_rate >= 0.8
    multi = {r.metric: r for r in rep.holdout.results if r.metric.startswith("multivariate.")}
    assert set(multi) == {"multivariate.energy", "multivariate.c2st"}
    assert all(r.passed for r in multi.values())
    assert abs(rep.fidelity_gap["pass_rate_gap"]) <= 0.15

    d = json.loads(rep.to_json(tmp_path / "v.json").read_text(encoding="utf-8"))
    assert set(d["sections"]) == {"calibration", "sealed", "holdout"}
    assert d["merged_score"] is None
    html = rep.to_html(tmp_path / "v.html").read_text(encoding="utf-8")
    assert "Sealed targets" in html and fp.content_hash() in html
    assert "sealed" in rep.summary()


def test_shifted_data_fails_more_sealed_targets(fitted):
    _, fp = fitted
    fresh, _ = mixed_types(N, 11)
    shifted = fresh.with_columns(
        (pl.col("income") * 1.5).round(2),
        pl.col("age") + 8,
        pl.when(pl.col("segment") == "premium").then(pl.lit("basic"))
        .otherwise(pl.col("segment")).alias("segment"),
    )
    r_fresh = validate(fp, fresh, include_multivariate=False)
    r_shift = validate(fp, shifted, include_multivariate=False)
    # Measured: a fresh real sample fails 1 of 24 sealed targets; the shifted one fails 6.
    assert r_shift.sealed.n_failed > r_fresh.sealed.n_failed
    assert r_shift.sealed.n_failed >= 3
    assert not r_shift.passed
    assert r_fresh.structural_passed


def _drift_base(n: int = 4000, seed: int = 0) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    a = r.normal(size=n)
    b = 0.75 * a + np.sqrt(1 - 0.75 ** 2) * r.normal(size=n)
    c = r.gamma(3.0, 2.0, n)
    d = r.normal(50, 10, n)
    e = 0.6 * d / 10 + 0.8 * r.normal(size=n)
    seg = np.array(["red", "green", "blue"])[r.choice(3, n, p=[0.5, 0.3, 0.2])]
    kind = np.array(["k1", "k2", "k3", "k4"])[r.integers(0, 4, n)]
    flag = r.random(n) < 0.3
    return pl.DataFrame({"a": np.round(a, 4), "b": np.round(b, 4), "c": np.round(c, 3),
                         "d": np.round(d, 2), "e": np.round(e, 4), "seg": seg, "kind": kind,
                         "flag": flag})


def test_drift_injection_is_localised():
    df = _drift_base()
    r = np.random.default_rng(99)
    n = df.height
    # (1) shift c; (2) weaken corr(a, b) by permuting b within 70% of rows (b's marginal is
    # unchanged); (3) introduce a new category "purple" in seg.
    bb = df["b"].to_numpy().copy()
    idx = np.flatnonzero(r.random(n) < 0.7)
    bb[idx] = bb[r.permutation(idx)]
    seg = df["seg"].to_numpy().copy()
    seg[r.random(n) < 0.12] = "purple"
    mod = df.with_columns(pl.col("c") + 2.0, pl.Series("b", bb), pl.Series("seg", seg))

    fa = Profiler(seed=0).fit(df)
    fb = Profiler(seed=0).fit(mod)
    rep = compare(fa, fb)
    # Measured: 11/120 targets drift. Columns: c (score 24.2), seg (categories + frequencies).
    # Pairs: a x b (26.5), then seg x kind and seg x flag (contingency, via the new category).
    altered_cols = {"c", "seg"}
    untouched = {"a", "b", "d", "e", "kind", "flag"}
    assert rep.drifted
    assert set(rep.drifted_columns[:2]) == altered_cols
    assert len(set(rep.drifted_columns) & untouched) <= 1          # false-positive allowance
    assert rep.schema["category_changes"] == {"seg": {"added": ["purple"], "removed": []}}
    assert rep.drifted_pairs[0] == ("a", "b")
    # every flagged pair involves an altered column (a, b via the correlation; c; seg)
    touched = altered_cols | {"a", "b"}
    assert all(set(p) & touched for p in rep.drifted_pairs)
    assert not any(set(p) <= {"d", "e", "kind", "flag"} for p in rep.drifted_pairs)
    assert not rep.policy_warnings

    # control: a fresh sample of the same process shows little drift (measured: 2/120 targets)
    ctrl = compare(fa, Profiler(seed=0).fit(_drift_base(seed=1)))
    assert len(ctrl.drifted_targets) <= 0.05 * len(ctrl.targets)
    assert not ctrl.schema_changed
