"""A failure inside the analysis never fails the fit, and every text view says the analysis
could not be completed instead of printing an empty analysis of 0 rows (ADR-0027)."""

from __future__ import annotations

import numpy as np
import polars as pl

import ectype
import ectype.quality.checks as checks
from ectype.cli import _quality_text  # type: ignore[attr-defined]


def test_a_failed_analysis_is_said_in_every_text_view(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("planted failure")

    monkeypatch.setattr(checks, "analyse", boom)
    rng = np.random.default_rng(0)
    df = pl.DataFrame({"a": rng.normal(size=300), "g": rng.choice(["x", "y"], 300)})
    fp = ectype.Profiler(seed=0).fit(df)
    q = fp.quality
    assert q is not None and "planted failure" in q.error
    for text in (q.summary(), _quality_text(q)):
        assert "could not be completed" in text and "planted failure" in text
        assert "every row (0)" not in text
