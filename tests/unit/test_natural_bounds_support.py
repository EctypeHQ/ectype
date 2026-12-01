"""The natural bounds of a column (``[0, inf)``, ``[0, 1]``) with the support side of R1
(ADR-0031): fewer rows than the policy's minimum outside a natural bound do not remove it only
when at least the minimum lie inside it. Where neither side holds the minimum (a column of
fewer values than the minimum, or one of between ``m`` and ``2 m - 1`` values with fewer than
``m`` inside), nothing is decided by the rule: the bound stands only if no value lies outside,
the decision of the released versions. Under ``research`` the decision is the released one in
every case. The readers of the same bound (the beta's unit support, ``is_bounded``) follow it."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ectype.fingerprint.disclosure import count_minimum, resolve_policy
from ectype.models.marginals import _beta_support, is_bounded, natural_bounds


def _released(a: np.ndarray) -> tuple[float, float]:
    """The released versions' natural bounds (0.3.0): raw minimum and maximum."""
    lo = 0.0 if float(a.min()) >= 0.0 else -math.inf
    hi = 1.0 if lo == 0.0 and float(a.max()) <= 1.0 else math.inf
    return lo, hi


def _column(n_in: int, k_out: int, *, unit: bool, seed: int = 0) -> np.ndarray:
    """``n_in`` values inside the natural bound and ``k_out`` outside it: below 0 (``unit``
    False: non-negative values inside), or above 1 (``unit`` True: shares inside)."""
    r = np.random.default_rng([seed, n_in, k_out, int(unit)])
    if unit:
        inside = np.round(r.uniform(0.05, 0.95, n_in), 3)
        outside = np.round(r.uniform(1.2, 1.8, k_out), 3)
    else:
        inside = np.round(r.lognormal(2.0, 0.5, n_in), 2)
        outside = -np.round(r.uniform(1.0, 5.0, k_out), 2)
    return r.permutation(np.concatenate([inside, outside]))


def _cases(m: int) -> list[tuple[int, int, bool]]:
    """(rows inside, rows outside, the bound stands) for a minimum ``m`` above 1."""
    return [
        (m - 2, 1, False),         # fewer values than the minimum: neither side holds m
        (m - 1, m - 1, False),     # between m and 2m - 1 rows, m - 1 inside: neither side
        (m - 1, 1, False),         # m rows in all, m - 1 inside
        (m, m - 1, True),          # 2m - 1 rows: m inside, m - 1 outside (R1)
        (m, 1, True),
        (2 * m, m - 1, True),      # clear of the edge
        (2 * m, m, False),         # the minimum outside refuses the bound (counter-test)
        (m - 1, 0, True),          # nothing outside: the bound stands, as released
    ]


@pytest.mark.parametrize("unit", [False, True], ids=["zero", "unit"])
@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_natural_bound_stands_only_with_the_minimum_inside(policy, unit):
    pol = resolve_policy(policy)
    m = count_minimum(pol)
    for n_in, k_out, stands in _cases(m):
        a = _column(n_in, k_out, unit=unit)
        lo, hi = natural_bounds(a, pol)
        got = (hi == 1.0) if unit else (lo == 0.0)
        assert got == stands, (policy, unit, n_in, k_out, (lo, hi))
        if k_out and not stands and n_in < m:
            # neither side holds the minimum: the released decision, bound for bound
            assert (lo, hi) == _released(a), (policy, unit, n_in, k_out)


@pytest.mark.parametrize("unit", [False, True], ids=["zero", "unit"])
def test_research_keeps_the_released_natural_bounds(unit):
    pol = resolve_policy("research")
    for n_in in (1, 5, 30, 400):
        for k_out in (0, 1, 3):
            a = _column(n_in, k_out, unit=unit)
            assert natural_bounds(a, pol) == _released(a), (n_in, k_out)
            assert natural_bounds(a, None) == _released(a), (n_in, k_out)


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_the_unit_support_follows_the_natural_bounds(policy):
    """The beta's support and ``is_bounded`` read the unit interval as ``natural_bounds``
    does (no column bounds given): with the minimum inside, fewer outside do not remove it;
    where neither side holds the minimum, the released decision."""
    pol = resolve_policy(policy)
    m = count_minimum(pol)
    for n_in, k_out, stands in _cases(m):
        a = _column(n_in, k_out, unit=True)
        assert is_bounded(a, None, pol) == stands, (policy, n_in, k_out)
        assert (_beta_support(a, None, pol) == (0.0, 1.0)) == stands, (policy, n_in, k_out)
