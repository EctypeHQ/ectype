"""A column is a constant by the rule only if its value is held by at least the minimum of
rows (ADR-0031; found on the merged 0.3.2 development line, point 3 of the release review).

``90d3398`` made a column a constant when the rows of all its other values together are
fewer than ``m``. With ``m`` filled cells of ``m`` different values (each held by one row)
that stored ONE row's value as the column's constant (standard, 10 of 1,000 rows:
``734561.25``, ``'QZX-lone-77'``), and a tie (9 and 9 rows, or a boolean 5/5) stored the
value the label order put first. Now the value must reach ``m`` rows; otherwise the column is
fitted as before the rule (a summary, pooled labels, a boolean of two levels).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype

MINIMUM = {"standard": 10, "strict": 20}


def _table(policy: str, counts: list[int], n: int = 1000, seed: int = 0) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    vals: list = []
    for j, c in enumerate(counts):
        vals += [734561.25 + 1.5 * j] * c
    v = vals + [None] * (n - len(vals))
    t = [None if x is None else f"QZX-{x}" for x in v]
    return pl.DataFrame({"x_f": pl.Series(v, dtype=pl.Float64), "x_t": t,
                         "noise": np.round(r.normal(0, 1, n), 3)})


def _cases():
    out = []
    for policy, m in MINIMUM.items():
        out += [pytest.param(policy, [1] * m, id=f"{policy}-{m}-distinct"),
                pytest.param(policy, [m - 1, m - 1], id=f"{policy}-tie-{m - 1}"),
                pytest.param(policy, [m - 1, 1], id=f"{policy}-lead-below-m")]
    return out


@pytest.mark.parametrize(("policy", "counts"), _cases())
def test_no_constant_of_a_value_fewer_than_m_rows_hold(policy, counts):
    df = _table(policy, counts)
    fp = ectype.Profiler(policy, seed=0).fit(df)
    consts = fp.manifest.model.constants or {}
    for c in ("x_f", "x_t"):
        values = set(df[c].drop_nulls().to_list())
        assert consts.get(c) not in values, (c, consts.get(c))


@pytest.mark.parametrize("policy", list(MINIMUM))
def test_a_value_of_m_rows_beside_fewer_is_still_the_constant(policy):
    m = MINIMUM[policy]
    df = _table(policy, [m, m - 1])
    fp = ectype.Profiler(policy, seed=0).fit(df)
    roles = {c.name: c.role.value for c in fp.manifest.columns}
    assert roles["x_f"] == roles["x_t"] == "constant"
    assert fp.manifest.model.constants["x_f"] == 734561.25
