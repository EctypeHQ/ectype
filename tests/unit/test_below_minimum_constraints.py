"""The suggested constraints are decided by no fewer than ``m`` rows (ADR-0031;
``profiling.constraints``).

One repeated value took the suggestion "ticket is unique" away (a probe of the lattice):
uniqueness is now the test "fewer than ``m`` rows in excess" (R1; a column has at least
``UNIQUE_MIN_ROWS`` rows, so the support side holds). The categorical gate of the functional
dependencies counts the labels left with ``m - 1`` rows taken away (R3 / R4), and so does the
``mapping_size`` it stores (R4). The plant gives the ``k`` largest tickets the value of the
``m``-th largest: they enter the column's model by rank only.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import POLICIES, assert_plant_is_control, fit, ks, minimum, rand_rows

N = 1000


def _tickets() -> pl.DataFrame:
    v = np.random.default_rng(121).choice(np.arange(3000), N, replace=False).astype(np.int64)
    return pl.DataFrame({"ticket": v, "noise": np.random.default_rng(11).normal(0, 1, N)})


def _top_to_mth(df: pl.DataFrame, k: int, m: int) -> pl.DataFrame:
    v = df["ticket"].to_numpy().copy()
    order = np.argsort(v, kind="stable")
    v[order[-k:]] = v[order[-m]]
    return df.with_columns(pl.Series("ticket", v))


def _unique(fp) -> bool:
    return any(s.family == "unique"
               for s in fp.manifest.constraints.suggested)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_few_repeated_values_leave_the_unique_suggestion(policy):
    m = minimum(policy)
    for k in ks(policy):
        control = _tickets()
        fc = assert_plant_is_control(policy, _top_to_mth(control, k, m), control)
        assert _unique(fc)


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_repeated_values_take_the_unique_suggestion(policy):
    m = minimum(policy)
    v = _tickets()["ticket"].to_numpy().copy()
    rows = rand_rows(N, 2 * m)
    v[rows[m:]] = v[rows[:m]]
    assert not _unique(fit(policy, _tickets().with_columns(pl.Series("ticket", v))))


def test_research_reads_every_row():
    control = _tickets()
    assert not _unique(fit("research", _top_to_mth(control, 1, 2)))
    assert _unique(fit("research", control))
