"""The ``mixed`` model's lattice is decided by the voters only (ADR-0031).

Under a minimum ``m`` above 1 the ``m - 1`` most extreme values on each side enter by rank
only. Their own parity, digits and divisibility decided the lattice: ``strict``, a date column
of 60 rows, 19 rows at day 40000 gave a step of 2 days and the same rows at the others'
maximum plus 10 days a step of 1; amounts in hundreds, 19 rows at 1,000,000 gave a step of
200; the rounding levels read the far rows' divisibility (``strict``, 400 rows on a cent
lattice: a level of 0.1 only for the tail control). Bringing them to the ``m``-th value instead
let them vote with that value's residue, so that a plant at the ``m``-th value decided the step
(``test_generated_plants``, ``amount_off_step``).

Now those rows abstain from every lattice property: decimals, the step, the rounding levels and
their probabilities are detected on the voters only, the values from the ``m``-th lowest to the
``m``-th highest. Among them fewer than ``m`` off a step are none, as before, and a step coarser
than the decimal unit needs at least ``3 m`` non-zero voters on it, so that a step is not
adopted by coincidence.

The survey compares every stored parameter and array by content, far against tail control, on
several far values and several tail controls (multiples of the step just beyond the others'
extreme), both policies.
"""

from __future__ import annotations

import numpy as np
import pytest

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.models.marginals import (
    DiscreteEmpiricalMarginal,
    EmpiricalMarginal,
    MixedMarginal,
    SummaryMarginal,
)
from ectype.types import LogicalType, Role


def _col(name: str, kind: LogicalType, **kw) -> ColumnSchema:
    return ColumnSchema(name=name, logical_type=kind, role=Role.FEATURE, **kw)


#: column -> (schema, values, far values, tail-control offsets beyond the others' maximum)
_COLS = {
    "continuous": (_col("c", LogicalType.CONTINUOUS, physical_dtype="Float64", decimals=2),
                   lambda r, n: np.round(r.lognormal(3, 0.5, n), 2),
                   [1e4, 10000.01, 12345.67, 500.5], [0.01, 0.07, 1.0]),
    "discrete": (_col("k", LogicalType.DISCRETE, physical_dtype="Int64", integer_valued=True),
                 lambda r, n: np.where(r.random(n) < 0.7, 0, r.poisson(4, n) + 1).astype(float),
                 [1000.0, 1001.0, 25000.0], [1.0, 2.0, 5.0]),
    "even": (_col("e", LogicalType.DISCRETE, physical_dtype="Int64", integer_valued=True),
             lambda r, n: (2 * r.poisson(30, n)).astype(float),
             [1000.0, 1001.0, 25000.0], [2.0, 10.0, 24.0]),
    "hundreds": (_col("h", LogicalType.CONTINUOUS, physical_dtype="Float64", decimals=0),
                 lambda r, n: (100 * np.round(r.lognormal(2, 0.6, n))).astype(float),
                 [1e6, 1e6 + 1, 123456.0], [100.0, 300.0, 1000.0]),
    "date": (_col("d", LogicalType.DATETIME, physical_dtype="Date", is_date=True),
             lambda r, n: (19000 + np.round(r.normal(0, 200, n))).astype(float),
             [40000.0, 40001.0, 25000.0], [10.0, 11.0, 1.0]),
}
_KINDS = {"mixed": MixedMarginal, "summary": SummaryMarginal, "empirical": EmpiricalMarginal,
          "discrete_empirical": DiscreteEmpiricalMarginal}


def _stored(cls, v, col, pol):
    m = cls.fit(v, column=col, policy=pol, rng=np.random.default_rng(0))
    store = ArrayStore()
    spec = m.to_spec(store, "x")
    return (spec.kind, spec.params,
            {a: store.get(ref).tolist() for a, ref in spec.arrays.items()})


@pytest.mark.parametrize("policy", ["strict", "standard"])
@pytest.mark.parametrize("name", list(_COLS))
@pytest.mark.parametrize("n", [60, 150, 400])
def test_far_values_and_tail_controls_store_the_same_model(policy, name, n):
    pol = resolve_policy(policy)
    col, f, fars, offsets = _COLS[name]
    base = f(np.random.default_rng([n, 7]), n)
    k = pol.min_category_support - 1
    top = np.sort(base[k:])[-1]
    kinds = [c for kn, c in _KINDS.items() if kn != "discrete_empirical" or name == "discrete"]
    for cls in kinds:
        seen = []
        for value in [*fars, *(top + o for o in offsets)]:
            v = base.copy()
            v[:k] = value
            seen.append(_stored(cls, v, col, pol))
        assert all(s == seen[0] for s in seen[1:]), (cls.__name__, value)


@pytest.mark.parametrize("policy,sizes", [("standard", (40, 60, 100)), ("strict", (80, 120, 200))])
def test_a_coarse_step_is_not_adopted_by_coincidence(policy, sizes):
    """Evenly spread whole numbers have no step above 1: at most 1 of 200 tables per size
    adopts one."""
    pol = resolve_policy(policy)
    col = _COLS["discrete"][0]
    for n in sizes:
        adopted = 0
        for seed in range(200):
            v = np.random.default_rng([n, seed, 23]).integers(0, 1000, n).astype(float)
            m = MixedMarginal.fit(v, column=col, policy=pol, rng=np.random.default_rng(0))
            adopted += int(m.granularity > 1.0)
        assert adopted <= 1, (n, adopted)


def test_research_keeps_the_far_rows_values():
    """Under ``research`` (a minimum of 1) every row votes: one row off a step of 2 makes the
    step 1, as before."""
    pol = resolve_policy("research")
    v = 2.0 * np.arange(60, dtype=np.float64)
    assert MixedMarginal.fit(v, policy=pol, rng=np.random.default_rng(0)).granularity == 2.0
    v[0] = 1001.0
    assert MixedMarginal.fit(v, policy=pol, rng=np.random.default_rng(0)).granularity == 1.0


#: (lattice, multiple that must not be adopted by chance)
_MULTIPLES = [(50, 100), (5, 10), (3, 6), (3, 12)]


@pytest.mark.parametrize("policy,sizes", [("standard", (40, 60, 100)), ("strict", (80, 120, 200))])
def test_a_multiple_of_a_lattice_is_not_adopted_by_coincidence(policy, sizes):
    """Values evenly spread on a lattice of 50, 5 or 3 adopt no multiple of it (100, 10, 6,
    12): at most 1 of 200 tables per size and pair."""
    pol = resolve_policy(policy)
    col = _COLS["discrete"][0]
    for n in sizes:
        for base, mult in _MULTIPLES:
            adopted = 0
            for seed in range(200):
                r = np.random.default_rng([n, seed, base, mult, 31])
                v = (base * r.integers(1, 400, n)).astype(float)
                m = MixedMarginal.fit(v, column=col, policy=pol, rng=np.random.default_rng(0))
                adopted += int(m.granularity > base)
            assert adopted <= 1, (n, base, mult, adopted)


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_the_support_of_a_coarse_step_is_derived_from_its_smallest_prime(policy):
    """A step whose smallest prime factor is ``p`` (in units of the decimal unit) needs at least
    ``m`` non-zero voters on it and the fewest ``on`` with ``P(Binomial(on + m - 1, 1 - 1/p) <=
    m - 1)`` below the spike level: on ``standard`` 29 for p = 2, 17 for 3, 11 for 5, 10 for 7;
    on ``strict`` 45, 26, 20, 20. A table of ``4 m`` rows (``2 m + 2`` voters, fewer than the
    fixed ``3 m`` asked for before) keeps a step of 5 or 7, and not a step of 2."""
    pol = resolve_policy(policy)
    m = pol.min_category_support
    col = _COLS["discrete"][0]
    n = 4 * m                                   # 2 m + 2 voters
    for step, kept in ((5, True), (7, True), (2, False)):
        r = np.random.default_rng([n, step, 37])
        v = (step * r.integers(1, 200, n)).astype(float)
        g = MixedMarginal.fit(v, column=col, policy=pol, rng=np.random.default_rng(0)).granularity
        assert (g == step) == kept, (step, g)
