"""The uniqueness suggestion's chance probability counts the filled rows as stored
(ADR-0031, R6; ``profiling.constraints._unique``).

Its birthday bound read the exact number of filled rows, and the stored ``log10_p_chance``
(with the table's row count) gave the number of empty cells back: one empty cell among 8,789
keys moved it. Under a minimum above 1 the bound reads the stored count of the filled rows.
All values are fabricated.
"""

from __future__ import annotations

import pytest
from below_minimum import POLICIES, assert_plant_is_control, fit, ks
from test_below_minimum_formats import _tight


def _unique(fp) -> list:
    return [s for s in fp.manifest.constraints.suggested if s.family == "unique"]


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
def test_a_few_empty_cells_leave_the_uniqueness_suggestion(policy, k):
    """``k`` empty cells among 8,789 distinct keys store the file the filled column stores,
    the uniqueness suggestion included."""
    fc = assert_plant_is_control(policy, _tight(k, True), _tight(k, False))
    assert len(_unique(fc)) == 1


def test_research_bound_reads_the_filled_rows():
    """Under ``research`` the exact filled rows, as released: one empty cell moves it."""
    a, b = fit("research", _tight(1, True)), fit("research", _tight(1, False))
    assert _unique(a)[0].model_dump() != _unique(b)[0].model_dump()
