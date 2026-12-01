"""A date stored as a timestamp: fewer than ``m`` rows with a time of day do not deny that the
column holds whole days (ADR-0031, third form).

Two readings asked whether every value is at midnight: the candidates of the selection
(``univariate.is_day_valued``: the spike-and-slab model is tried only for whole days) and the
lattice of the mixed model (a day lattice for a timestamp whose voters are all at midnight).
One row at 13:37 among 1,000 midnight timestamps with a heap on one day made the stored kind
``empirical`` where the same row at midnight gave ``mixed`` with the heap as an atom (both
policies, 1 and ``m - 1`` rows), while the time-of-day detection already read the column as
at midnight. Now both readings let fewer than ``m`` rows off midnight pass; the plant rows are
on the day lattice the control's rows are on (the nearest midnight).
"""

from __future__ import annotations

import numpy as np
import pytest

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.models.marginals import MixedMarginal
from ectype.profiling.univariate import fit_marginal, is_day_valued
from ectype.types import LogicalType, Role

DAY = 86_400_000_000
COL = ColumnSchema(name="ts", logical_type=LogicalType.DATETIME, role=Role.FEATURE,
                   physical_dtype="Datetime(time_unit='us', time_zone=None)",
                   datetime_unit="us")


def _pair(n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    r = np.random.default_rng([n, 5])
    days = np.where(r.random(n) < 0.3, 19_800, 19_700 + r.integers(0, 366, n))
    base = days.astype(np.float64) * DAY
    rows = np.argsort(base, kind="stable")[n // 2: n // 2 + k]
    plant = base.copy()
    plant[rows] += (13 * 60 + 37) * 60_000_000
    control = np.rint(plant / DAY) * DAY                    # the nearest midnight
    return plant, control


def _stored(model) -> tuple:
    store = ArrayStore()
    spec = model.to_spec(store, "x")
    return (spec.kind, spec.params,
            {a: store.get(ref).tolist() for a, ref in spec.arrays.items()})


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_few_rows_with_a_time_of_day_leave_the_column_day_valued(policy):
    pol = resolve_policy(policy)
    m = pol.min_category_support
    for k in (1, m - 1):
        plant, control = _pair(1000, k)
        assert is_day_valued(plant, COL, pol) and is_day_valued(control, COL, pol), k
        sp = _stored(MixedMarginal.fit(plant, column=COL, policy=pol,
                                       rng=np.random.default_rng(0)))
        sc = _stored(MixedMarginal.fit(control, column=COL, policy=pol,
                                       rng=np.random.default_rng(0)))
        assert sp == sc, k
        mp, _ = fit_marginal(plant, COL, pol, np.random.default_rng(0))
        mc, _ = fit_marginal(control, COL, pol, np.random.default_rng(0))
        assert mc.kind == "mixed"
        assert _stored(mp) == _stored(mc), k


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_m_rows_with_a_time_of_day_are_a_time_of_day(policy):
    pol = resolve_policy(policy)
    plant, _ = _pair(1000, pol.min_category_support)
    assert not is_day_valued(plant, COL, pol)


def test_research_reads_every_row():
    pol = resolve_policy("research")
    plant, control = _pair(1000, 1)
    assert is_day_valued(control, COL, pol) and not is_day_valued(plant, COL, pol)
    assert not is_day_valued(plant, COL)                    # no policy: as before
