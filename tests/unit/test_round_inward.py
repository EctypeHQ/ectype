"""Rounding to a column's step keeps within a hard bound of the model (ADR-0031).

A stored bound is coarsened (six significant digits under ``standard``) and need not lie on the
column's step: a date's lower bound at 17:53:20 on a column recorded to the minute. A value
generated at the bound was floored to 17:53, 20 s below it
(``test_sentinel_dates.py::test_generated_dates_are_readable_and_within_the_stated_bounds
[149-1-standard-high-us]`` and ``[...-ms]``, failing from ``4a9ad41`` on, when a neighbouring
column's change of family changed the chain's draws). A generated value never lies outside a
bound the fit stored as hard, so the rounding is inward at such a bound.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ectype.fingerprint.schema import ColumnSchema
from ectype.io.values import inward, values_to_column
from ectype.models.marginals import EmpiricalMarginal, NormalMarginal, hard_bounds
from ectype.profiling.intraday import IntradaySpec, place
from ectype.types import LogicalType, Role

US_MINUTE = 60_000_000.0
US_DAY = 86_400_000_000.0


def test_inward_moves_only_the_values_rounding_took_beyond_a_bound():
    v = np.array([2.3, 2.6, 5.0, 7.7, 7.2])
    rounded = np.rint(v)                                  # 2, 3, 5, 8, 7
    out = inward(v, rounded, (2.3, 7.7), 1.0)
    assert out.tolist() == [3.0, 3.0, 5.0, 7.0, 7.0]
    assert inward(v, rounded, None, 1.0).tolist() == rounded.tolist()
    # no lattice point within the bounds: left as rounded
    assert inward(np.array([2.4]), np.array([2.0]), (2.3, 2.45), 1.0).tolist() == [2.0]


def test_a_date_at_a_coarsened_bound_is_rounded_inside_it():
    col = ColumnSchema(name="d", logical_type=LogicalType.DATETIME, role=Role.FEATURE,
                       physical_dtype="Date", is_date=True)
    v = np.array([19704.3, 19704.6, 19800.0])
    s = values_to_column(v, col, bounds=(19704.3, 19900.0))
    days = s.cast(pl.Int32).to_numpy()
    assert days.min() >= 19704.3
    assert values_to_column(v, col).cast(pl.Int32).to_numpy()[0] == 19704     # as before


def test_the_step_of_the_time_of_day_is_floored_inside_a_hard_lower_bound():
    spec = IntradaySpec(column="t", unit="us", step=int(US_MINUTE))
    lo = 19704 * US_DAY + 17 * 3600e6 + 53 * US_MINUTE + 20e6          # 17:53:20
    clock = np.array([lo, lo + 30e6, lo + 3 * US_MINUTE])          # 17:53:20, :50, 17:56:20
    u = np.full(3, 0.5)
    before = place(clock, [], spec, u, u)
    assert before[0] < lo                                              # floored to 17:53
    after = place(clock, [], spec, u, u, bounds=(lo, np.inf))
    assert after.min() >= lo and after[:2].tolist() == [lo + 40e6] * 2  # 17:54
    assert after[2] == before[2]                                       # the other as before


def test_hard_bounds_are_those_a_model_stores():
    e = EmpiricalMarginal(np.array([0.1, 0.5, 0.9]), np.array([1.0, 2.0, 3.0]),
                          lower_bound=0.5, upper_bound=3.5)
    assert hard_bounds(e) == (0.5, 3.5)
    assert hard_bounds(NormalMarginal(mu=0.0, sigma=1.0)) is None
