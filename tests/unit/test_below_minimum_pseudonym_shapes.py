"""The shapes and the style of a pseudonym column's stand-ins are decided on the levels held
by at least ``m`` rows (ADR-0031, R2/R4; ``profiling.pseudonym._common_shapes`` and
``token_style``).

A shape was kept for the stand-ins when at least 5% of the column's distinct values had it and
at least the support of them did, counted with the rare values: rare values of a second shape
(each held by fewer than ``m`` rows) made that shape a stand-in shape once there were enough
of them, so one row more of a new value moved the stored stand-ins. Now, under a minimum
above 1, the kept levels decide (the rare ones, when no level is kept). All values are
fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import fit, minimum
from test_below_minimum_pseudonym import OVERRIDES, _pool_and_other, _stored

N = 2000


def _codes(policy: str, pooled: int, k: int, planted: bool) -> pl.DataFrame:
    """Phone-like codes: 40 kept levels; ``m - 1`` single-row values of the shape
    ``AA-9999`` and single-row phone-like values up to ``pooled`` rare rows; ``k`` rows of
    new ``AA-9999`` values (plant) or of new phone-like values (control: the same counts,
    so the marginal stores the same partition and the token stream is the same)."""
    m = minimum(policy)
    r = np.random.default_rng(5)
    vals: list[str | None] = [f"({200 + int(i) % 100}) 555-{int(i):04d}"
                              for i in r.integers(0, 40, N)]
    for j in range(pooled):
        vals[j] = f"AB-{1000 + j}" if j < m - 1 else f"({300 + j % 100}) 555-{j:04d}"
    for j in range(k):
        vals[pooled + j] = f"CD-{2000 + j}" if planted else f"({400 + j}) 556-{j:04d}"
    return pl.DataFrame({"who": vals, "x": np.random.default_rng(3).normal(0, 1, N)})


#: (policy, k, pooled rows of the control): sizes where the marginal stores the same
#: ``__other__`` count for plant and control (checked by the test)
CASES = [("standard", 1, 60), ("standard", 9, 85), ("strict", 1, 60), ("strict", 19, 70)]


@pytest.mark.parametrize(("policy", "k", "pooled"), CASES)
def test_k_rare_values_of_another_shape_leave_the_stand_in_shapes(policy, k, pooled):
    """``k`` rows of new values of the rare shape store the stand-ins (labels, pool and its
    shapes) that ``k`` empty cells do."""
    fp = fit(policy, _codes(policy, pooled, k, True), overrides=OVERRIDES)
    fc = fit(policy, _codes(policy, pooled, k, False), overrides=OVERRIDES)
    assert _pool_and_other(fp)[1] == _pool_and_other(fc)[1]
    (lp, _, sp), (lc, _, sc) = _stored(fp), _stored(fc)
    assert lp == lc
    assert list(sp) == list(sc)
    assert fp.manifest.model.stand_ins["who"].params == fc.manifest.model.stand_ins["who"].params


def test_the_shape_of_many_levels_counts():
    """Counter-test (the shape decision itself): 2m levels of the shape AA-9999 among the
    levels make it a stand-in shape."""
    from ectype.profiling.pseudonym import _common_shapes

    m = minimum("standard")
    levels = pl.Series("who", [f"({200 + i % 100}) 555-{i:04d}" for i in range(40)]
                       + [f"AB-{1000 + j}" for j in range(2 * m)])
    shapes, _ = _common_shapes(levels, m, levels.len(), False)
    assert "AA-9999" in shapes
