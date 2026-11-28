"""The exact findings live on the fitted object only (ADR-0027, section 4): no route that
moves a fingerprint out of the process carries them, and a date column too short for the
policy's clip bounds says why coverage could not be judged."""

from __future__ import annotations

import pickle

import numpy as np
import polars as pl

import ectype


def _fitted():
    n = 3000
    rng = np.random.default_rng(9)
    v = rng.choice(["red", "blue"], n).astype(object)
    v[:3] = "N/A"
    df = pl.DataFrame({"v": v.astype(str), "y": rng.normal(size=n)})
    return ectype.Profiler(policy="strict", seed=0).fit(df)


def test_a_pickled_fingerprint_does_not_carry_the_exact_findings():
    fp = _fitted()
    assert fp.quality.withheld == 1          # held for the owner at fit time
    blob = pickle.dumps(fp)
    assert b"3 of 3,000" not in blob
    back = pickle.loads(blob)
    assert not back.quality.withheld and back.quality.exact_findings == []
    assert back.content_hash() == fp.content_hash()


def test_coverage_says_why_it_did_not_run_when_the_clip_bounds_leave_nothing():
    n = 3000
    rng = np.random.default_rng(6)
    d = [None] * n
    for i in range(20):
        d[i] = f"2024-01-{1 + i % 28:02d}"
    df = pl.DataFrame({"g": rng.choice(list("abc"), n), "y": rng.normal(size=n),
                       "d": pl.Series(d, dtype=pl.String).str.to_date()})
    rec = ectype.Profiler(policy="strict", seed=0).fit(df).quality.to_dict()
    cov = next(c for c in rec["checks"] if c["check"] == "coverage_gaps")
    assert cov["status"] == "not_run"
    assert "clip" in cov["reason"], cov
