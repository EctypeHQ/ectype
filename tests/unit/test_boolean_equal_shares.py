"""A boolean column in which neither level holds the policy's minimum of rows stores equal
shares (ADR-0031).

Both levels below the minimum decide nothing, so neither the share nor which level is held is
stored: 0.5 and 0.5, whatever the split. Before, ``_boolean_marginal``'s partition gave the
whole column to the first level when each level's complement was below the minimum (5 True
and 5 False under ``standard``: all False in the released 0.3.0), or, when every level was
withheld, stored the exact counts as they were (a count below the minimum read back). With one
level at the minimum the other is withheld as before. ``research`` keeps the counts.

On this branch such a column does not reach the marginal end to end: the structural profile
makes it a constant of its most frequent value (``profiling.structural``, no support side;
repaired on ``below-minimum-detectors``, not merged here). The end-to-end tests are marked
for that merge; the marginal itself is tested through ``fit_categorical``."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.disclosure import count_minimum, resolve_policy

N = 1000


def _fit(policy: str, n_true: int, n_false: int):
    col: list[bool | None] = [None] * N
    for i, v in enumerate([True] * n_true + [False] * n_false):
        col[i * 7] = v
    df = pl.DataFrame({"x": pl.Series(col, dtype=pl.Boolean),
                       "noise": np.random.default_rng(3).normal(0, 1, N)})
    return ectype.Profiler(policy, seed=0).fit(df)


def _shares(fp) -> dict[str, float]:
    mg = fp.manifest.model.marginals["x"]
    labels = [str(v) for v in fp.arrays.get(mg.arrays["labels"]).tolist()]
    return dict(zip(labels, fp.arrays.get(mg.arrays["probs"]).tolist()))


def _splits(m: int) -> list[tuple[int, int]]:
    """(True, False) splits in which neither level holds ``m`` rows."""
    h = m // 2
    return [(h, h), (h - 1, h + 1), (h + 1, h - 1), (1, m - 1), (m - 1, m - 1), (m - 2, m - 1)]


#: the end-to-end tests wait for the structural profile's support side (see the docstring)

def _fit_marginal(policy: str, n_true: int, n_false: int, *, empty: int = 50
                  ) -> dict[str, float]:
    from ectype.fingerprint.schema import ColumnSchema
    from ectype.profiling.univariate import fit_categorical
    from ectype.types import LogicalType

    col = ColumnSchema(name="x", logical_type=LogicalType.BOOLEAN, physical_dtype="Boolean")
    s = pl.Series("x", [True] * n_true + [False] * n_false + [None] * empty, dtype=pl.Boolean)
    model = fit_categorical(s, col, resolve_policy(policy))
    return dict(zip(model.labels.tolist(), model.probs.tolist()))


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_the_marginal_of_a_boolean_without_a_level_at_the_minimum_has_equal_shares(policy):
    m = count_minimum(resolve_policy(policy))
    for t, f in _splits(m) + [(2, 1), (0, 3), (1, 0), (0, m - 1)]:
        for empty in (0, 50, 990):
            got = _fit_marginal(policy, t, f, empty=empty)
            assert got == {"False": 0.5, "True": 0.5}, (policy, t, f, empty, got)
    for t, f, held in [(2 * m, m - 1, "True"), (m - 1, 2 * m, "False"), (m, 1, "True")]:
        got = _fit_marginal(policy, t, f)
        assert got[held] == 1.0, (policy, t, f, got)        # counter-test


def test_research_keeps_the_counts_of_the_marginal():
    for t, f in [(5, 5), (4, 6), (1, 9), (2, 1)]:
        got = _fit_marginal("research", t, f)
        assert got["True"] == pytest.approx(t / (t + f), rel=1e-6), (t, f, got)


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_neither_level_at_the_minimum_stores_equal_shares(policy):
    m = count_minimum(resolve_policy(policy))
    for t, f in _splits(m):
        fp = _fit(policy, t, f)
        assert _shares(fp) == {"False": 0.5, "True": 0.5}, (policy, t, f, _shares(fp))
        g = ectype.Generator(fp).generate(4000, seed=1)["x"].drop_nulls()
        if g.len() >= 40:
            share = float(g.sum()) / g.len()
            assert 0.3 < share < 0.7, (policy, t, f, share)


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_split_and_its_mirror_store_the_same_shares(policy):
    """Plant and control: which level the fewer rows hold, and how many, is not stored."""
    m = count_minimum(resolve_policy(policy))
    for t, f in [(1, m - 1), (m // 2 - 1, m // 2 + 1), (m - 1, m - 2)]:
        assert _shares(_fit(policy, t, f)) == _shares(_fit(policy, f, t)), (policy, t, f)


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_level_at_the_minimum_is_stored_and_the_other_withheld(policy):
    """Counter-test: a level of at least ``m`` rows (clear of the edge: ``2 m``) is the column's
    and the level below the minimum is not generated."""
    m = count_minimum(resolve_policy(policy))
    for t, f, held in [(2 * m, m - 1, "True"), (m - 1, 2 * m, "False")]:
        fp = _fit(policy, t, f)
        if "x" in fp.manifest.model.marginals:
            s = _shares(fp)
            assert s[held] == 1.0, (policy, t, f, s)
        else:                                # the column is a constant: the held level
            assert str(fp.manifest.model.constants["x"]) == held, (policy, t, f)
        g = ectype.Generator(fp).generate(2000, seed=1)["x"].drop_nulls()
        assert g.len() and set(map(str, g.unique().to_list())) == {held}, (policy, t, f)


def test_research_keeps_the_counts():
    for t, f in [(5, 5), (4, 6), (1, 9), (2, 1)]:
        s = _shares(_fit("research", t, f))
        assert s["True"] == pytest.approx(t / (t + f), rel=1e-6), (t, f, s)
