"""The time-of-day step keeps the day the model drew, also at a hard bound (ADR-0018,
ADR-0031).

``a0e17dc`` made the step's floor keep within a hard bound of the column's marginal
(``io.values.inward``). A stored bound is coarsened and padded and need not lie on the
column's lattice: a booking date stored as a timestamp at midnight, its marginal's lower bound
at 13:13:20 of its first day. A row of that day was floored to midnight, below the bound, and
moved to the next lattice point inside it, the next midnight: another day
(``tests/statistical/test_intraday_recovery.py::test_durations_and_order_are_kept``, 4 of
20,000 rows). The step decides the time of day, never the day; where the lattice point inside
the bound is on another day the row keeps the step's value.
"""

from __future__ import annotations

import numpy as np

from ectype.profiling.intraday import IntradaySpec, place

US_DAY = 86_400_000_000.0
US_MINUTE = 60_000_000.0


def test_a_day_step_does_not_move_a_row_to_the_next_day_at_a_bound():
    spec = IntradaySpec(column="booked", unit="us", step=int(US_DAY))
    day0 = 19716 * US_DAY
    lo = day0 + 13 * 3600e6 + 13 * US_MINUTE + 20e6               # 13:13:20 of day0
    clock = np.array([day0 + 17 * 3600e6, day0 + 20 * 3600e6, day0 + US_DAY + 5 * 3600e6])
    u = np.full(3, 0.5)
    out = place(clock, [], spec, u, u, bounds=(lo, np.inf))
    assert np.floor(out / US_DAY).tolist() == np.floor(clock / US_DAY).tolist()
    assert out.tolist() == [day0, day0, day0 + US_DAY]


def test_a_minute_step_still_rounds_inward_on_the_same_day():
    spec = IntradaySpec(column="t", unit="us", step=int(US_MINUTE))
    lo = 19704 * US_DAY + 17 * 3600e6 + 53 * US_MINUTE + 20e6      # 17:53:20
    clock = np.array([lo, lo + 30e6])
    u = np.full(2, 0.5)
    out = place(clock, [], spec, u, u, bounds=(lo, np.inf))
    assert out.min() >= lo and out.tolist() == [lo + 40e6] * 2       # 17:54
