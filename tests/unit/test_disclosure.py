"""Tests for fingerprint/disclosure.py: the disclosure policies and the rules they apply."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ectype.errors import PolicyError
from ectype.fingerprint.disclosure import (
    OTHER,
    POLICIES,
    clip_bounds,
    coarsen,
    coarsen_array,
    pool_categories,
    quantile_levels,
    resolve_policy,
    suppress_counts,
)
from ectype.fingerprint.schema import DisclosurePolicySpec

STANDARD = POLICIES["standard"]
STRICT = POLICIES["strict"]
RESEARCH = POLICIES["research"]


# --------------------------------------------------------------------------- POLICIES / resolve


def test_policies_present_and_ordered_by_strictness():
    assert set(POLICIES) == {"strict", "entity", "standard", "research"}
    assert (STRICT.min_category_support > STANDARD.min_category_support
            > RESEARCH.min_category_support)
    assert STRICT.quantile_resolution < STANDARD.quantile_resolution < RESEARCH.quantile_resolution
    assert RESEARCH.tail_clip == (0.0, 1.0)
    assert RESEARCH.sensitive and not STANDARD.sensitive
    for name, p in POLICIES.items():
        assert p.profile == name


def test_resolve_policy_none_is_standard_copy():
    p = resolve_policy(None)
    assert p == STANDARD
    assert p is not STANDARD


@pytest.mark.parametrize("name", ["strict", "standard", "research"])
def test_resolve_policy_by_name_returns_copy(name):
    p = resolve_policy(name)
    assert p == POLICIES[name]
    assert p is not POLICIES[name]


def test_resolve_policy_spec_is_copied():
    spec = DisclosurePolicySpec(profile="custom", min_category_support=3)
    p = resolve_policy(spec)
    assert p == spec and p is not spec


@pytest.mark.parametrize("bad", ["Standard", "lenient", "", 5])
def test_resolve_policy_unknown_raises_policy_error(bad):
    with pytest.raises(PolicyError, match="unknown disclosure policy"):
        resolve_policy(bad)


@pytest.mark.parametrize("bad", [["strict"], {"profile": "strict", "min_category_support": 0}])
def test_resolve_policy_unhashable_raises_policy_error(bad):
    with pytest.raises(PolicyError):
        resolve_policy(bad)


def test_policy_spec_validation():
    with pytest.raises(ValueError):
        DisclosurePolicySpec(tail_clip=(0.9, 0.1))
    with pytest.raises(ValueError):
        DisclosurePolicySpec(min_category_support=0)


# --------------------------------------------------------------------------- quantile_levels


def test_quantile_levels_capped_by_resolution():
    q = quantile_levels(1_000_000, STANDARD)
    assert len(q) == STANDARD.quantile_resolution + 1
    assert q[0] == pytest.approx(STANDARD.tail_clip[0])
    assert q[-1] == pytest.approx(STANDARD.tail_clip[1])
    assert np.all(np.diff(q) > 0)
    assert len(quantile_levels(1_000_000, STRICT)) == STRICT.quantile_resolution + 1
    assert len(quantile_levels(10**7, RESEARCH)) == RESEARCH.quantile_resolution + 1


def test_quantile_levels_capped_by_support():
    # 500 rows / 10 per quantile -> 50 intervals
    assert len(quantile_levels(500, STANDARD)) == 51
    assert len(quantile_levels(500, STRICT)) == 26
    # research: support 1, so the row count caps it
    assert len(quantile_levels(300, RESEARCH)) == 301


@pytest.mark.parametrize("n", [0, 1, 5, 19])
def test_quantile_levels_minimum_one_interval(n):
    # Too few rows for any interval to reach min support: a single interval (two levels). With
    # fewer than 2 * min support rows no level can keep min support rows beyond it on both
    # sides, so the levels collapse onto the median.
    q = quantile_levels(n, STANDARD)
    assert q.size == 2
    np.testing.assert_allclose(q, [0.5, 0.5], atol=1e-5)
    assert q[0] < q[1]


@pytest.mark.parametrize("n", [10, 100, 12_345, 10**6])
@pytest.mark.parametrize("policy", [STRICT, STANDARD])
def test_quantile_levels_respect_support_when_enough_rows(n, policy):
    q = quantile_levels(n, policy)
    intervals = len(q) - 1
    if n >= 2 * policy.min_category_support:
        assert n / intervals >= policy.min_category_support


# --------------------------------------------------------------------------- pool_categories


def test_pool_categories_no_pooling_orders_by_count_then_label():
    labels, counts, n_pooled = pool_categories(np.array(["b", "a", "c"]),
                                               np.array([20, 20, 30]), STANDARD)
    assert labels.tolist() == ["c", "a", "b"]
    assert counts.tolist() == [30, 20, 20]
    assert n_pooled == 0
    assert OTHER not in labels.tolist()


def test_pool_categories_pools_rare_into_other_last():
    labels, counts, n_pooled = pool_categories(
        np.array(["x", "y", "z", "w", "v"]), np.array([100, 3, 50, 9, 10]), STANDARD)
    assert labels.tolist() == ["x", "z", "v", OTHER]
    assert counts.tolist() == [100, 50, 10, 12]
    assert n_pooled == 2
    assert counts.sum() == 172


def test_pool_categories_threshold_depends_on_policy():
    lab = np.array(["a", "b"])
    cnt = np.array([100, 15])
    assert pool_categories(lab, cnt, STANDARD)[2] == 0
    # under strict "b" (15 rows) is pooled, and a pool below the minimum is not stored
    assert pool_categories(lab, cnt, STRICT)[0].tolist() == ["a"]
    three = pool_categories(np.array(["a", "b", "c"]), np.array([100, 12, 9]), STRICT)
    assert three[0].tolist() == ["a", OTHER]
    assert pool_categories(lab, np.array([100, 1]), RESEARCH)[2] == 0


def test_pool_categories_all_rare():
    labels, counts, n_pooled = pool_categories(np.array(["a", "b"]), np.array([2, 3]), STANDARD)
    assert labels.tolist() == [OTHER]
    # nothing is kept: the column holds fewer rows than the minimum, and its pool is not
    # rounded up (ADR-0031); it is the only label, so only its share 1 is stored
    assert counts.tolist() == [5]
    assert n_pooled == 2


def test_pool_categories_non_string_labels_and_determinism():
    labels, counts, _ = pool_categories(np.array([3, 1, 2]), np.array([10, 10, 10]), STANDARD)
    assert labels.tolist() == ["1", "2", "3"]
    again = pool_categories(np.array([2, 3, 1]), np.array([10, 10, 10]), STANDARD)
    assert again[0].tolist() == labels.tolist()


def test_pool_categories_empty():
    labels, counts, n_pooled = pool_categories(np.array([]), np.array([]), STANDARD)
    assert labels.size == 0 and counts.size == 0 and n_pooled == 0


def test_pool_categories_label_collision_with_other():
    labels, _, _ = pool_categories(np.array([OTHER, "rare"]), np.array([50, 2]), STANDARD)
    assert len(set(labels.tolist())) == len(labels)


def test_pool_categories_pooled_mass_meets_support():
    _, counts, n_pooled = pool_categories(np.array(["a", "b"]), np.array([100, 3]), STANDARD)
    assert n_pooled == 1
    assert counts[-1] >= STANDARD.min_category_support


# --------------------------------------------------------------------------- coarsen


@pytest.mark.parametrize("x, policy, expected", [
    (123456789.0, STANDARD, 123457000.0),
    (123456789.0, STRICT, 123500000.0),
    (-0.000123456789, STRICT, -0.0001235),
    (1.0, STANDARD, 1.0),
    (0.0, STANDARD, 0.0),
    (5, STANDARD, 5.0),
    (2.5e-300, STRICT, 2.5e-300),
    (1.23456789, RESEARCH, 1.234567890),
])
def test_coarsen_significant_digits(x, policy, expected):
    assert coarsen(x, policy) == pytest.approx(expected, rel=1e-12)
    assert isinstance(coarsen(x, policy), float)


def test_coarsen_non_finite_and_none():
    assert math.isnan(coarsen(float("nan"), STANDARD))
    assert coarsen(float("inf"), STANDARD) == float("inf")
    assert coarsen(float("-inf"), STANDARD) == float("-inf")
    assert coarsen(None, STANDARD) is None


def test_coarsen_is_idempotent():
    for x in [3.14159265, -98765.4321, 1e-7 * 1.23456789]:
        once = coarsen(x, STRICT)
        assert coarsen(once, STRICT) == once


def test_coarsen_array_preserves_shape_and_nan():
    a = np.array([[123456.789, np.nan], [0.0, -1.23456789]])
    out = coarsen_array(a, STRICT)
    assert out.shape == a.shape
    assert out[0, 0] == pytest.approx(123500.0)
    assert math.isnan(out[0, 1])
    assert out[1, 1] == pytest.approx(-1.235)


# --------------------------------------------------------------------------- clip_bounds


def test_clip_bounds_uses_tail_clip_quantiles():
    v = np.arange(4001, dtype=float)
    assert clip_bounds(v, STANDARD) == (20.0, 3980.0)
    assert clip_bounds(v, STRICT) == (40.0, 3960.0)
    assert clip_bounds(v, RESEARCH) == (0.0, 4000.0)
    # smaller tables: the order statistic with min_category_support rows beyond each bound
    w = np.arange(1001, dtype=float)
    assert clip_bounds(w, STANDARD) == (10.0, 990.0)
    assert clip_bounds(w, STRICT) == (20.0, 980.0)
    assert clip_bounds(w, RESEARCH) == (0.0, 1000.0)


def test_clip_bounds_hides_extremes():
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(size=10_000), [1e9]])
    lo, hi = clip_bounds(v, STANDARD)
    assert hi < 10 and lo > -10


def test_clip_bounds_ignores_non_finite_and_coarsens():
    v = np.array([np.nan, np.inf, -np.inf, 1.23456789, 2.3456789])
    lo, hi = clip_bounds(v, RESEARCH)
    assert (lo, hi) == (1.23456789, 2.3456789)
    lo, hi = clip_bounds(v, STRICT)
    assert lo == coarsen(lo, STRICT) and hi == coarsen(hi, STRICT)


def test_clip_bounds_empty_is_nan():
    lo, hi = clip_bounds(np.array([np.nan, np.inf]), STANDARD)
    assert math.isnan(lo) and math.isnan(hi)
    lo, hi = clip_bounds(np.array([]), STANDARD)
    assert math.isnan(lo) and math.isnan(hi)


# --------------------------------------------------------------------------- suppress_counts


def test_suppress_counts_zeroes_rare_cells_without_mutating():
    c = np.array([[1, 10], [9, 11]])
    out = suppress_counts(c, STANDARD)
    assert out.tolist() == [[0, 10], [0, 11]]
    assert c.tolist() == [[1, 10], [9, 11]]
    assert out.dtype == np.int64


def test_suppress_counts_policy_dependent():
    c = np.array([5, 15, 25])
    assert suppress_counts(c, STRICT).tolist() == [0, 0, 25]
    assert suppress_counts(c, RESEARCH).tolist() == [5, 15, 25]
    assert suppress_counts(np.array([0, 1]), RESEARCH).tolist() == [0, 1]


def test_resolve_policy_dict_merges_profile():
    p = resolve_policy({"profile": "strict", "quantile_resolution": 30})
    assert p.profile == "strict" and p.quantile_resolution == 30 and p.min_category_support == 20


# --------------------------------------------------------------------------- stored counts (ADR-0031)

from ectype.fingerprint.disclosure import (  # noqa: E402
    count_minimum,
    stored_count,
    stored_partition,
    stored_share,
)


@pytest.mark.parametrize("policy", [STANDARD, STRICT])
def test_stored_count_follows_the_three_rules(policy):
    m = count_minimum(policy)
    t = 10_003
    for c in range(0, t + 1, 7):
        q = stored_count(c, t, policy)
        if c < m:
            assert q == 0
        elif t - c < m:
            assert q == t
        else:
            assert q % m == 0 and m <= q <= t - m       # at least m from 0 and from the total
            assert abs(q - c) <= m                      # the nearest multiple, clamped
    # halves go up, whatever the parity of the count: nothing but the multiple is given back
    assert stored_count(m + m // 2, t, policy) == 2 * m
    assert stored_count(2 * m + m // 2, t, policy) == 3 * m
    assert stored_count(m + m // 2 - 1, t, policy) == m


def test_stored_counts_never_differ_by_a_withheld_count():
    """Rule 3: every stored count but the total is a multiple of the minimum, so any two
    differ by, and add up to, 0 or at least the minimum."""
    m, t = 10, 5_000
    qs = sorted({stored_count(c, t, STANDARD) for c in range(t + 1)} - {t})
    for a in qs:
        for b in qs:
            assert abs(a - b) % m == 0 and (a + b) % m == 0


def test_research_counts_are_unchanged():
    for c in (0, 1, 3, 9, 10, 9_999, 10_000):
        assert stored_count(c, 10_000, RESEARCH) == c
    counts = np.array([3.0, 0.0, 9_997.0])
    out = stored_partition(counts, 10_000, RESEARCH)
    assert out.tolist() == counts.tolist() and out is not counts
    assert stored_share(3, 10_000, RESEARCH) == coarsen(3 / 10_000, RESEARCH)


@pytest.mark.parametrize("policy", [STANDARD, STRICT])
def test_stored_partition_adds_up_and_hides_the_withheld_parts(policy):
    m = count_minimum(policy)
    for counts, total in [([5000, 4990, 3], 9993), ([1283, 1250, 1240, 1227], 5000),
                          ([15 * m, 15, 1], 15 * m + 16), ([m, m, m], 3 * m)]:
        out = stored_partition(np.array(counts, float), total, policy)
        assert out.sum() == total
        kept = np.array(counts) >= m
        assert np.all(out[~kept] == 0)
        assert np.all(out[kept] >= m)
        big = int(np.argmax(counts))
        assert all(out[i] % m == 0 for i in range(len(counts)) if i != big)
    # the withheld part changes nothing a reader sees: its rows are counted in the kept parts
    with_three = stored_partition(np.array([5000.0, 4990.0, 3.0]), 9993, policy)
    without = stored_partition(np.array([5000.0, 4993.0, 0.0]), 9993, policy)
    np.testing.assert_array_equal(with_three, without)
    # one part holding all but fewer than m rows is stored as the total
    assert stored_partition(np.array([9995.0, 5.0]), 10_000, policy).tolist() == [10_000, 0]
