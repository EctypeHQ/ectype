"""The room a reference key's dtype must leave for fresh keys reads the stored count of the
filled rows (ADR-0031, R3; ``profiling.reference.has_room``, reading 85).

A numeric key column is a reference only when its dtype leaves ``100 x`` its filled rows of
room above the source's largest key (rounded up); the count was exact, so at the edge one
empty cell made a column a reference key (fresh keys generated) or left it a feature. Now,
under a minimum above 1, the stored count of the filled rows is read. All values are
fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import POLICIES, fit, ks, minimum

#: Int16 (largest 32,767): keys up to 120 start fresh keys at 1,000, which leaves 31,767 of
#: room: enough for 317 filled rows, not for 318
N = 318


def _keys(n: int, k: int, empty: bool) -> pl.DataFrame:
    """``n`` rows of repeated keys 1 to 120 (two or three rows each) in an Int16 column
    named ``customer_id``; ``k`` of them empty (plant) or as they are (control)."""
    r = np.random.default_rng(11)
    vals: list[int | None] = [int(v) for v in r.integers(1, 121, n)]
    if empty:
        for i in np.random.default_rng(4).permutation(n)[:k]:
            vals[int(i)] = None
    return pl.DataFrame({"customer_id": pl.Series(vals, dtype=pl.Int16),
                         "x": r.normal(0, 1, n)})


def _role(fp) -> str:
    return [c for c in fp.manifest.columns if c.name == "customer_id"][0].role.value


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
def test_a_few_empty_cells_leave_the_room_of_a_reference_key(policy, k):
    """At the room's edge (318 filled rows: no room, the column stays a feature) ``k`` empty
    cells store the role the filled column does."""
    fp, fc = fit(policy, _keys(N, k, True)), fit(policy, _keys(N, k, False))
    assert _role(fc) == "feature"
    assert _role(fp) == _role(fc)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_column_with_room_is_a_reference(policy):
    """Counter-test: 2m rows fewer leave room, and the column is a reference key."""
    assert _role(fit(policy, _keys(N - 2 * minimum(policy), 0, False))) == "reference"


def test_research_is_not_changed():
    """Under ``research`` no reference default applies (as released): a feature either way."""
    assert _role(fit("research", _keys(N, 1, True))) == "feature"
