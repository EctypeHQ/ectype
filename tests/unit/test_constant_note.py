"""A column whose other values are held by fewer rows than the minimum is a constant (ADR-0031,
third form); its note says so in the same words whether no row or up to m - 1 rows differ, so
that the note itself tells nothing of those rows. Under research the note is as before."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype


def _table(k: int, n: int = 200) -> pl.DataFrame:
    v = np.zeros(n, dtype=np.int64)
    v[:k] = 3
    return pl.DataFrame({"x": np.random.default_rng(0).normal(0, 1, n), "c": v})


@pytest.mark.parametrize("policy,m", [("standard", 10), ("strict", 20)])
def test_the_note_of_a_constant_says_fewer_than_the_minimum_differ(policy, m):
    notes = [ectype.Profiler(policy, seed=0).fit(_table(k)).manifest.column("c").notes
             for k in (0, 1, m - 1)]
    assert notes[0] == notes[1] == notes[2]
    assert any("fewer than" in n and str(m) in n for n in notes[0]), notes[0]


def test_research_keeps_the_note():
    c = ectype.Profiler("research", seed=0).fit(_table(0)).manifest.column("c")
    assert c.notes == ["single distinct non-null value"]
