"""The shared helpers of the detectors' readings of ADR-0031 (R1, R3, R4): ``few``,
``allowed_strays``, ``count_without`` and ``distinct_without``."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ectype.fingerprint.disclosure import (
    POLICIES,
    allowed_strays,
    count_minimum,
    count_without,
    distinct_kept,
    distinct_without,
    few,
)

STANDARD = POLICIES["standard"]
STRICT = POLICIES["strict"]
RESEARCH = POLICIES["research"]


@pytest.mark.parametrize("policy", [STANDARD, STRICT])
def test_few_is_fewer_than_the_minimum(policy):
    m = count_minimum(policy)
    assert few(0, policy) and few(1, policy) and few(m - 1, policy)
    assert not few(m, policy) and not few(2 * m, policy)


@pytest.mark.parametrize("policy", [RESEARCH, None])
def test_few_under_a_minimum_of_one_is_only_zero(policy):
    assert few(0, policy)
    assert not few(1, policy)


@pytest.mark.parametrize("policy", [STANDARD, STRICT])
def test_allowed_strays_is_the_larger_of_the_share_and_m_minus_one(policy):
    m = count_minimum(policy)
    assert allowed_strays(100, 0.01, policy) == m - 1           # floor(1) below m - 1
    assert allowed_strays(0, 0.0, policy) == m - 1
    assert allowed_strays(10_000, 0.01, policy) == 100          # the share above m - 1
    assert allowed_strays(1999, 0.01, policy) == max(19, m - 1)  # floor, not round


@pytest.mark.parametrize("policy", [RESEARCH, None])
def test_allowed_strays_under_a_minimum_of_one_is_the_share_as_before(policy):
    for n, share in [(0, 0.0), (100, 0.01), (1999, 0.01), (10_000, 0.005), (37, 0.1)]:
        assert allowed_strays(n, share, policy) == math.floor(share * n)


@pytest.mark.parametrize("policy", [STANDARD, STRICT])
def test_count_without_takes_m_minus_one_rows_away(policy):
    m = count_minimum(policy)
    assert count_without(0, policy) == 0
    assert count_without(m - 1, policy) == 0
    assert count_without(m, policy) == 1
    assert count_without(100, policy) == 100 - (m - 1)


@pytest.mark.parametrize("policy", [RESEARCH, None])
def test_count_without_under_a_minimum_of_one_is_the_count(policy):
    for c in [0, 1, 7, 1000]:
        assert count_without(c, policy) == c


@pytest.mark.parametrize("policy", [STANDARD, STRICT])
def test_distinct_without_removes_the_smallest_groups_first(policy):
    m = count_minimum(policy)
    big = [5 * m] * 50
    # m - 1 things of one row each: all removed
    assert distinct_without(np.array(big + [1] * (m - 1)), policy) == 50
    # one thing of m - 1 rows: removed
    assert distinct_without(np.array(big + [m - 1]), policy) == 50
    # one thing of m rows: kept
    assert distinct_without(np.array(big + [m]), policy) == 51
    # m things of one row: one survives the m - 1 removals
    assert distinct_without(np.array(big + [1] * m), policy) == 51
    # a thing of three rows costs three removals: with m - 1 = 3 q + r, q of them go
    sizes = np.array(big + [3] * 10)
    assert distinct_without(sizes, policy) == 60 - min(10, (m - 1) // 3)
    # mixed sizes: 1 + 2 + 3 + ... until the budget runs out
    sizes = np.array([1, 2, 3, 4, 5, 100])
    budget, gone, acc = m - 1, 0, 0
    for s in sorted(sizes):
        if acc + s > budget:
            break
        acc += s
        gone += 1
    assert distinct_without(sizes, policy) == 6 - gone
    # empty groups are not things; order of the input does not matter
    assert distinct_without(np.array([0, 0, 4 * m, 1]), policy) == 1
    assert distinct_without(np.array([1, 4 * m, 0]), policy) == 1
    assert distinct_without(np.array([], dtype=np.int64), policy) == 0
    # everything removable: nothing left
    assert distinct_without(np.array([1] * (m - 1)), policy) == 0


@pytest.mark.parametrize("policy", [RESEARCH, None])
def test_distinct_without_under_a_minimum_of_one_is_the_distinct_count(policy):
    assert distinct_without(np.array([1, 1, 1, 5, 0]), policy) == 4
    assert distinct_without(np.array([], dtype=np.int64), policy) == 0


@pytest.mark.parametrize("policy", [STANDARD, STRICT])
def test_distinct_kept_has_a_support_side(policy):
    m = count_minimum(policy)
    # the things left hold m rows or more: the reduced count
    assert distinct_kept(np.array([m] + [1] * (m - 1)), policy) == 1
    assert distinct_kept(np.array([5 * m] * 50 + [1] * (m - 1)), policy) == 50
    # the things left hold fewer than m rows: the plain count (30 values of one row each)
    assert distinct_kept(np.ones(m + 5, dtype=np.int64), policy) == m + 5
    assert distinct_kept(np.ones(2 * m - 2, dtype=np.int64), policy) == 2 * m - 2
    # exactly m rows left: reduced
    assert distinct_kept(np.ones(2 * m - 1, dtype=np.int64), policy) == m
    assert distinct_kept(np.array([], dtype=np.int64), policy) == 0


@pytest.mark.parametrize("policy", [RESEARCH, None])
def test_distinct_kept_under_a_minimum_of_one_is_the_distinct_count(policy):
    assert distinct_kept(np.array([1, 1, 1, 5, 0]), policy) == 4
