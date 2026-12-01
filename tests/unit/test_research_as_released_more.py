"""Two more places where the family reached ``research`` (ADR-0031: ``research`` stays bit for
bit with the released 0.3.0, tag ``released-0.3.0``). Found with the panel stage's
``research`` tables (long-plant: a computed column's step breakpoints 1611 -> 1613,
``null_fraction`` rounded to 10 significant digits).

- ``d5cdf0d`` cut a step function's breakpoint at the round number nearest the middle of the
  gap (``_round_cut_centred``) for every policy; the released cut is the smallest roundest
  number in the gap (``_round_cut``). Under a minimum of 1 the released cut holds.
- ``4471fe3`` stored every column's ``null_fraction`` as a stored share (coarsened to the
  policy's digits) for every policy; the released file stores the exact share. Under a
  minimum of 1 it is stored as it is.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.profiling.functional import detect_functions
from ectype.profiling.structural import profile_structure

N = 4000


def _bands() -> pl.DataFrame:
    r = np.random.default_rng(11)
    value = np.where(r.random(N) < 0.5, r.integers(0, 40, N), r.integers(60, 100, N))
    return pl.DataFrame({"value": value, "band": np.where(value < 50, "lo", "hi"),
                         "z": r.normal(size=N)})


@pytest.mark.parametrize("policy, cut", [("research", 40), ("standard", 50)])
def test_a_step_breakpoint_under_research_is_the_released_cut(policy, cut):
    df = _bands()
    found = {f.column: f for f in detect_functions(df, profile_structure(df, policy=policy),
                                                   policy)[0]}
    assert found["band"].expression == f"step(value, 'lo', {cut}, 'hi')"


def test_null_fraction_under_research_is_stored_as_it_is():
    r = np.random.default_rng(5)
    n = 3001
    y = r.normal(size=n)
    y[r.choice(n, 7, replace=False)] = np.nan
    df = pl.DataFrame({"x": r.normal(size=n), "y": y}).with_columns(pl.col("y").fill_nan(None))
    research = ectype.Profiler("research", seed=0).fit(df)
    col = {c.name: c for c in research.manifest.columns}["y"]
    assert col.null_fraction == 7 / n                       # 0.0023325558147284237, exact
    standard = ectype.Profiler("standard", seed=0).fit(df)
    col = {c.name: c for c in standard.manifest.columns}["y"]
    assert col.null_fraction == 0.0                         # 7 < m = 10: none (ADR-0031)


def test_the_exceptions_note_under_research_quotes_its_source_rows_as_released():
    """``d3fcf4f`` dropped "of N source rows" from every exceptions note (``tolerance.note``),
    for every policy; under ``research`` the released clause stands (the panel stage's
    lat-plant line: "of 5293 source rows")."""
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.profiling.tolerance import Verdict, note

    v = Verdict(tier="stray", exceptions=3, rows=5293)
    got = note(v, resolve_policy("research"), breaks="break it")
    assert got == "0.06% of 5293 source rows break it (stray rows); they are not reproduced"
    assert note(v, resolve_policy("standard"), breaks="break it") == ""
