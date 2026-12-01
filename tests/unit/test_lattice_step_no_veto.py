"""No single row decides the step of a lattice (ADR-0031, third form).

The step of ``mixed`` was the exact greatest common divisor of the voters, and fewer than ``m``
rows were allowed off a step only for the round steps ``{1, 2, 5, 25} x 10^e`` (times 1 or the
divisor). So one row in the body of a column, one unit off a step only the divisor found (3, 7,
12, 15), made the step 1 (or 2, or 5) and the generated values left the step: 1,000 rows on a
step of 3, one median row at +1, stored step 1 and about 13,000 of 20,000 generated values off
the step; the same row on the step: step 3, none off.

Now the step under a minimum ``m`` above 1 is the largest whole multiple ``s`` of the decimal
unit such that fewer than ``m`` voters are off it and the support condition holds. A plant of
1 or ``m - 1`` rows off the step (one decimal unit or half a step), in the body, at the
``m``-th lowest value and in the tail, gives the model its control gives: the same rows on the
lattice point the plant is rounded to. Compared by content: every stored parameter and array of
``MixedMarginal.fit``; through ``fit_marginal`` the chosen kind and the stored step, and every
parameter and array of a kind built from ranks and counts (a parametric family fitted on
magnitudes moves with any row's magnitude, the planted rows' as any other).
"""

from __future__ import annotations

import numpy as np
import pytest

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.models.marginals import MixedMarginal
from ectype.profiling.univariate import BY_RANK_AND_COUNT, fit_marginal
from ectype.types import LogicalType, Role

STEPS = (3, 4, 7, 12, 15, 0.25, 100)


def _column(step: float) -> ColumnSchema:
    return ColumnSchema(name="a", logical_type=LogicalType.CONTINUOUS, role=Role.FEATURE,
                        physical_dtype="Float64", decimals=2 if step < 1 else 0)


def _base(step: float, n: int) -> np.ndarray:
    """A skewed amount on the step (sorted)."""
    r = np.random.default_rng([int(step * 100), n, 5])
    k = np.round(r.lognormal(5, 1.0, n)).astype(np.int64) + 1
    return np.sort(np.round(step * k, 2))


def _positions(where: str, n: int, m: int, k: int) -> np.ndarray:
    """Sorted positions of the planted rows: around the median, from the ``m``-th lowest
    value up, and the highest ``k`` (the tail)."""
    if where == "body":
        return np.arange(n // 2, n // 2 + k)
    if where == "mth":
        return np.arange(m - 1, m - 1 + k)
    return np.arange(n - k, n)


def _pair(step: float, n: int, m: int, k: int, where: str, off: str
          ) -> tuple[np.ndarray, np.ndarray]:
    v = _base(step, n)
    pos = _positions(where, n, m, k)
    unit = 0.01 if step < 1 else 1.0
    plant = v.copy()
    plant[pos] = np.round(plant[pos] + (unit if off == "unit" else step / 2), 3)
    control = v.copy()
    control[pos] = np.round(step * np.rint(plant[pos] / step), 2)
    perm = np.random.default_rng([n, 3]).permutation(n)
    return plant[perm], control[perm]


def _stored(model) -> tuple:
    store = ArrayStore()
    spec = model.to_spec(store, "x")
    return (spec.kind, spec.params,
            {a: store.get(ref).tolist() for a, ref in spec.arrays.items()})


def _cells(policy: str):
    m = resolve_policy(policy).min_category_support
    for k in (1, m - 1):
        for where in ("body", "mth", "tail"):
            for off in ("unit", "half"):
                yield k, where, off


@pytest.mark.parametrize("n", [200, 1000])
@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_plant_off_the_step_stores_the_controls_mixed_model(policy, step, n):
    pol = resolve_policy(policy)
    m = pol.min_category_support
    col = _column(step)
    differ = []
    for k, where, off in _cells(policy):
        plant, control = _pair(step, n, m, k, where, off)
        sp = _stored(MixedMarginal.fit(plant, column=col, policy=pol,
                                       rng=np.random.default_rng(0)))
        sc = _stored(MixedMarginal.fit(control, column=col, policy=pol,
                                       rng=np.random.default_rng(0)))
        if sp != sc:
            differ.append((k, where, off, sp[1].get("granularity"), sc[1].get("granularity")))
    assert not differ
    # the control keeps the true step
    plant, control = _pair(step, n, m, 1, "body", "unit")
    assert MixedMarginal.fit(control, column=col, policy=pol,
                             rng=np.random.default_rng(0)).granularity == step


@pytest.mark.parametrize("n", [200, 1000])
@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_plant_off_the_step_selects_the_controls_model(policy, step, n):
    pol = resolve_policy(policy)
    m = pol.min_category_support
    col = _column(step)
    differ = []
    for k, where, off in _cells(policy):
        plant, control = _pair(step, n, m, k, where, off)
        mp, _ = fit_marginal(plant, col, pol, np.random.default_rng(0))
        mc, _ = fit_marginal(control, col, pol, np.random.default_rng(0))
        sp, sc = _stored(mp), _stored(mc)
        same = (sp == sc if sp[0] in BY_RANK_AND_COUNT
                else (sp[0], sp[1].get("granularity")) == (sc[0], sc[1].get("granularity")))
        if not same:
            differ.append((k, where, off, sp[0], sp[1].get("granularity"),
                           sc[0], sc[1].get("granularity")))
    assert not differ


def test_research_keeps_the_exact_divisor():
    """Under ``research`` every row votes and none may be off: one row off a step of 3 makes
    the step 1, as before."""
    pol = resolve_policy("research")
    col = _column(3)
    v = _base(3, 200)
    assert MixedMarginal.fit(v, column=col, policy=pol,
                             rng=np.random.default_rng(0)).granularity == 3.0
    v[100] += 1
    assert MixedMarginal.fit(v, column=col, policy=pol,
                             rng=np.random.default_rng(0)).granularity == 1.0
