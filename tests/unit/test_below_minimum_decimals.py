"""The stored decimals of a column with many distinct values do not move with one row
(ADR-0031, R1; ``profiling.structural._detect_decimals``).

Above ``DECIMALS_SAMPLE`` distinct values the decimals were read on a systematic pick of the
distinct values. One row written as a new value shifts the pick, so the rows written with more
decimals that the pick meets could cross the minimum (at this branch) or be met at all (on the
released 0.3.0), and the stored decimals moved between 2 and 4: about 1,980 of 2,000 generated
values then had the extra decimals, none without. Under a minimum above 1 every distinct value
is read now. All values are fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import fit, generated, minimum

N = 13_000


def _amounts(seed: int, n3: int, planted: bool) -> pl.DataFrame:
    """``N`` values with 2 decimals (about 12,000 distinct), ``n3`` of them with 4; the last
    row is a new 2-decimal value (planted) or a copy of the row before (control)."""
    r = np.random.default_rng(seed)
    v = np.round(r.uniform(0, 1000, N), 2)
    v[:n3] = np.round(r.uniform(0, 1000, n3), 3) + 0.0005
    v[-1] = 1234.56 if planted else v[-2]
    return pl.DataFrame({"amount": v})


def _decimals(fp) -> int | None:
    return [c for c in fp.manifest.columns if c.name == "amount"][0].decimals


#: (policy, rows with 4 decimals, table seed): the first of each policy moved on the released
#: 0.3.0 (one such row, met by the pick or not), the second at this branch before the repair
CASES = [("standard", 1, 1), ("standard", 1, 11), ("standard", 10, 3),
         ("strict", 1, 1), ("strict", 1, 11), ("strict", 21, 8)]


@pytest.mark.parametrize(("policy", "n3", "seed"), CASES)
def test_one_new_value_leaves_the_stored_decimals(policy, n3, seed):
    """A new value written in one row stores the decimals the control stores (equal manifest
    field, and no extra decimals generated in one and not the other)."""
    fp = fit(policy, _amounts(seed, n3, True))
    fc = fit(policy, _amounts(seed, n3, False))
    assert _decimals(fp) == _decimals(fc)
    expected = 4 if n3 >= minimum(policy) else 2
    assert _decimals(fc) == expected


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_2m_rows_with_more_decimals_decide_them(policy):
    """At least ``m`` rows (here ``2 m``) written with more decimals decide the decimals
    (counter-test): the generated values carry them."""
    fp = fit(policy, _amounts(3, 2 * minimum(policy), False))
    assert _decimals(fp) == 4
    g = generated(fp)["amount"].to_numpy()
    assert int(np.sum(np.abs(np.round(g * 100) - g * 100) > 1e-6)) > 0
