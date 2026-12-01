"""Fewer than ``m`` rows do not drop an identity in the prescreen of a wide table (ADR-0031,
R1 and R3; ``profiling.constraints._identities_that_may_hold``, reading 159).

On a table whose candidate budget is spent before the identities, every identity
``c == a op b`` is first looked at on a sample of 16 rows and passed to the full check only
when at most one sampled row breaks it and at least 8 sampled rows are complete: two
breaking rows, or nine empty cells, that fell into the sample dropped a suggestion the full
check (``max(the share, m - 1)``) keeps. Now, under a minimum above 1, the sample has
``16 m`` rows, at most ``m - 1`` of them may break it and at least ``8 m`` must be complete
(the same shares as 1 and 8 of 16; decision of 2026-11-30). The sample is drawn from the fit
seed and the row count alone, which a plant of values does not move. All values are
fabricated.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from below_minimum import minimum

from ectype.fingerprint.disclosure import resolve_policy
from ectype.profiling.constraints import (
    PRESCREEN_IDENTITY_ROWS,
    _prescreen_rows,
    suggest_constraints,
)
from ectype.profiling.structural import profile_structure

N = 2000


def _sample(size: int) -> set[int]:
    return set(_prescreen_rows(SimpleNamespace(n=N), 0, size).tolist())


def _rows(k: int, inside: bool, m: int) -> list[int]:
    """``k`` row numbers: the released 16-row sample's first (``inside``), or rows in
    neither that sample nor the ``16 m``-row one."""
    small = sorted(_sample(PRESCREEN_IDENTITY_ROWS))
    if inside:
        large = sorted(_sample(PRESCREEN_IDENTITY_ROWS * m) - set(small))
        return (small + large)[:k]
    out = sorted(_sample(PRESCREEN_IDENTITY_ROWS) | _sample(PRESCREEN_IDENTITY_ROWS * m))
    return [i for i in range(N) if i not in set(out)][:k]


def _table(rows: list[int], *, empty: bool = False) -> pl.DataFrame:
    """``c == a + b`` on ``N`` rows; on ``rows`` ``c`` is off by 7 (or ``a`` is empty)."""
    r = np.random.default_rng(2)
    a = r.integers(100, 1000, N).astype(float)
    b = r.integers(100, 1000, N).astype(float)
    c = a + b
    d = r.integers(100, 1000, N).astype(float)
    if empty:
        a[rows] = np.nan
    else:
        c[rows] += 7
    return pl.DataFrame({"a": a, "b": b, "c": c, "d": d}).fill_nan(None)


def _identities(policy: str, df: pl.DataFrame, *, shuffle_rate: bool = True) -> list[str]:
    """The identity suggestions, every field, with the candidate budget spent at once (so
    every identity goes through the prescreen). ``shuffle_rate=False`` leaves out the
    evidence's ``null_violation_rate``: the rate of a shuffle of the rows where all three
    columns are filled, which moves in its fourth digit with the places of the empty cells
    (a statistic over every row, outside by design as for reading 151; not the prescreen)."""
    cols = profile_structure(df, policy=policy)
    out = suggest_constraints(df, cols, resolve_policy(policy), max_candidates=1, seed=0,
                              limit=None)
    recs = [s.model_dump(mode="json") for s in out if s.family == "identity"]
    if not shuffle_rate:
        for r in recs:
            r["evidence"].pop("null_violation_rate", None)
    return sorted(json.dumps(r, sort_keys=True) for r in recs)


@pytest.mark.parametrize(("policy", "k"), [("standard", 2), ("standard", 9), ("strict", 2),
                                           ("strict", 19)])
def test_k_breaking_rows_in_the_sample_leave_the_identity(policy, k):
    """``k`` breaking rows in the sample store what ``k`` breaking rows outside it do."""
    m = minimum(policy)
    a = _identities(policy, _table(_rows(k, True, m)))
    b = _identities(policy, _table(_rows(k, False, m)))
    assert b
    assert a == b


@pytest.mark.parametrize(("policy", "k"), [("standard", 9), ("strict", 9), ("strict", 19)])
def test_k_empty_cells_in_the_sample_leave_the_identity(policy, k):
    """``k`` empty cells of ``a`` in the sample store what ``k`` outside it do (the shuffle
    rate aside: see ``_identities``)."""
    m = minimum(policy)
    a = _identities(policy, _table(_rows(k, True, m), empty=True), shuffle_rate=False)
    b = _identities(policy, _table(_rows(k, False, m), empty=True), shuffle_rate=False)
    assert b
    assert a == b


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_m_breaking_rows_in_the_sample_drop_it(policy):
    """Counter-test: ``m`` breaking rows in the sample drop the identity before the full
    check, which keeps it for ``m`` breaking rows elsewhere when the share allows them."""
    m = minimum(policy)
    assert not _identities(policy, _table(_rows(m, True, m)))


def test_research_drops_it_on_two_sampled_rows():
    """Under ``research`` the released prescreen: two breaking rows in its 16 rows drop it,
    two elsewhere do not."""
    assert not _identities("research", _table(_rows(2, True, 1)))
    assert _identities("research", _table(_rows(2, False, 1)))
