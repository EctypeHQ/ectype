"""A count family is not refused by where m - 1 planted rows push the others (ADR-0031, R1).

The family refitted on all rows is checked at the 1% and 99% quantiles of the rank-only values.
``m - 1`` rows below a count column's values (negative ones, say) take the places of the most
extreme rows, bring as many of the others into view and move the 1% quantile; up to 0.3.3 the
family was then refused and the column kept its observed values. A count family close to all
the rows now has its tails read with a margin of ``m - 1`` ranks.
"""

from __future__ import annotations

import numpy as np
import pytest

from ectype.fingerprint.disclosure import count_minimum, resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.profiling.univariate import COUNT_FAMILIES, fit_marginal
from ectype.rng import stream
from ectype.types import LogicalType, Role

COL = ColumnSchema(name="v", logical_type=LogicalType.DISCRETE, role=Role.FEATURE,
                   physical_dtype="Int64", integer_valued=True)
SEEDS = range(20)


def _refused(x: np.ndarray, policy: str) -> bool:
    """Whether a count family was refused by its tail on all rows and none was chosen."""
    model, diag = fit_marginal(x, COL, policy, stream(0, "margin"))
    return model.kind not in COUNT_FAMILIES and any(
        "refit tail error" in r for c in COUNT_FAMILIES
        for r in diag["candidates"].get(c, {}).get("reject_reasons", []))


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_m_minus_1_low_rows_refuse_no_close_count_family(policy):
    few = count_minimum(resolve_policy(policy)) - 1
    plant = control = 0
    for seed in SEEDS:
        r = np.random.default_rng([seed, 41])
        x = r.poisson(40, 1000).astype(float)
        rows = r.choice(1000, few, replace=False)
        control += _refused(x, policy)
        x[rows] = -1.0 - x[rows]
        plant += _refused(x, policy)
    assert control == 0
    assert plant <= 2


def test_a_family_far_from_the_rows_is_still_refused():
    """Two groups of counts: no margin for a family that is not close to the rows."""
    r = np.random.default_rng(5)
    x = np.concatenate([r.poisson(5, 500), r.poisson(60, 500)]).astype(float)
    assert fit_marginal(x, COL, "standard", stream(0, "margin"))[0].kind not in COUNT_FAMILIES
