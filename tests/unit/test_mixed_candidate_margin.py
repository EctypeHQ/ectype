"""The mixed model joins a count column's candidates where fewer rows than the minimum could
bring it in (ADR-0031, R1).

A finite support stores only the values that at least ``m`` rows hold; with more than
``MERGE_LOSS_MAX`` (5%) of the rows on other values the mixed model is a candidate as well. Up
to 0.3.3 the limit was read plainly, so ``m - 1`` rows on rare values took a column from one
side to the other and changed its model.
"""

from __future__ import annotations

import numpy as np
import pytest

from ectype.fingerprint.disclosure import count_minimum, resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.profiling.univariate import MERGE_LOSS_MAX, default_candidates, discrete_merge_loss
from ectype.types import LogicalType, Role

COL = ColumnSchema(name="v", logical_type=LogicalType.DISCRETE, role=Role.FEATURE,
                   physical_dtype="Int64", integer_valued=True)
N = 1000


def _column(rare: int) -> np.ndarray:
    """1,000 rows on 20 common values, ``rare`` of them on values that one row holds."""
    x = np.repeat(np.arange(20), N // 20).astype(float)
    x[np.arange(rare) * 19 % N] = 100 + np.arange(rare) % 30
    return x


def _candidates(x: np.ndarray, policy: str) -> list[str]:
    pol = resolve_policy(policy)
    return default_candidates(x, COL, pol.min_category_support, None, pol)


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_m_minus_1_rare_rows_do_not_bring_the_mixed_model_in(policy):
    pol = resolve_policy(policy)
    few = count_minimum(pol) - 1
    base = int(MERGE_LOSS_MAX * N) - few + 1
    control, plant = _column(base), _column(base + few)
    loss = [discrete_merge_loss(x, pol.min_category_support) for x in (control, plant)]
    assert loss[0] <= MERGE_LOSS_MAX < loss[1]      # the two sides of the plain limit
    assert "mixed" in _candidates(control, policy)
    assert _candidates(control, policy) == _candidates(plant, policy)


def test_the_limit_is_read_plainly_under_a_minimum_of_1():
    x = np.repeat(np.arange(20), N // 20).astype(float)
    assert "mixed" not in _candidates(x, "research")
    assert "mixed" not in _candidates(x, "standard")    # far from the limit: as before
