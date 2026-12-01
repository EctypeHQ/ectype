"""Columns named as polars names its own result columns fit under every policy.

``Series.value_counts()`` names its counts column ``count`` (``proportion`` when normalised),
and other polars results carry fixed names (``len``, ``index``, ``literal``, ``counts``). A
reading of the rows that joins a user's column with such a fixed name fails on a table whose
column has that name (the copies detector's distinct count did: polars ``DuplicateError`` on a
column named ``count`` under ``standard`` and ``strict``). The fit must not depend on a
column's name, so every such name is fitted here under all three policies, on a table that
reaches the copies detector (a near-copy pair) and the functional detector (a function of
the named column).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype

#: (``__n__`` is left out: ``profiler.stored_distinct`` and
#: ``validation/metrics/univariate.category_codes_from_data`` name their counts ``__n__``,
#: code of the 0.3.2 development line from before this branch forked; listed for the release review)
NAMES = ("count", "counts", "proportion", "len", "index", "literal", "n")
POLICIES = ("research", "standard", "strict")


def _table(name: str, n: int = 400) -> pl.DataFrame:
    r = np.random.default_rng(3)
    v = r.integers(0, 60, n)
    copy = v.astype(float)
    copy[r.permutation(n)[:150]] = r.integers(0, 60, 150)
    return pl.DataFrame({name: v, "x": r.normal(0, 1, n), "copy": copy,
                         "f": (v % 7).astype(np.int64)})


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("name", NAMES)
def test_a_column_may_have_the_name_of_a_polars_result(name, policy):
    df = _table(name)
    fp = ectype.Profiler(policy, seed=0).fit(df)
    out = ectype.Generator(fp).generate(50, seed=1)
    assert out.columns == df.columns


@pytest.mark.parametrize("policy", ("standard", "strict"))
def test_the_name_changes_no_decision(policy):
    """The fingerprint of a table does not depend on what its column is called: the
    ``count`` table stores what the ``v`` table stores, the name aside."""
    def decisions(name):
        m = ectype.Profiler(policy, seed=0).fit(_table(name)).manifest.model_dump(mode="json")
        d = m.get("diagnostics") or {}
        copies = [(r["column"], r["base"], r["form"])
                  for r in (d.get("copies") or {}).get("applied", [])]
        derived = [x["expression"].replace(name, "<v>") for x in m["model"].get("derived", [])]
        return [(c.replace(name, "<v>"), b.replace(name, "<v>"), f) for c, b, f in copies], \
            derived
    assert decisions("count") == decisions("v")
