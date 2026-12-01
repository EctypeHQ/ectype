"""The stored partition does not depend on the order of its input (ADR-0031; the release review's
decision of 2026-11-29).

``disclosure.stored_partition`` (and the draw ``spread_rows`` it gives the withheld rows by)
depended on the order of its input in three ways: the draw was seeded with the counts in input
order and gave out the rows in that order, the largest-remainder tie went by position (and its
remainders were compared as floats, so a tie was broken by rounding noise), and the largest
part was found by position. Now the partition is computed on the parts by count, descending,
and the parts of one count by their position, which a caller makes the label (it passes them
in label order); the seed is the total and the sorted counts. So a part's stored count is a
function of the multiset of counts, the total and, among equal counts, the label.

``profiling.univariate.fit_categorical`` stored the labels in the order of their exact counts
and then partitioned them in that order: a label order that fewer than ``m`` rows decide, and
a partition that differed from the one in label order. Now the labels are ordered by the
stored partition, descending, then by the label (``__other__`` last).
"""

from __future__ import annotations

import inspect

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import (
    count_minimum,
    pool_categories,
    resolve_policy,
    spread_rows,
    stored_count,
    stored_partition,
)
from ectype.fingerprint.schema import ColumnSchema
from ectype.profiling.univariate import fit_categorical
from ectype.types import LogicalType

POLICIES = ["standard", "strict"]


def _random_parts(r: np.random.Generator, m: int) -> tuple[np.ndarray, int]:
    """Counts of 2 to 9 parts, some below the minimum, some equal (drawn from few values),
    and a total near their sum (a stored count of filled rows may be below or above it)."""
    k = int(r.integers(2, 10))
    pool = r.integers(0, 12 * m, size=int(r.integers(2, k + 1)))
    c = r.choice(pool, size=k).astype(np.int64)
    t = max(int(c.sum()) + int(r.integers(-(m - 1), 2 * m)), 0)
    return c, t


def _stable_permutation(r: np.random.Generator, c: np.ndarray) -> np.ndarray:
    """A random permutation that keeps parts of equal count in their relative order (the
    order a caller's labels give them)."""
    p = r.permutation(c.size)
    q = p.copy()
    for v in np.unique(c):
        at = np.flatnonzero(c[p] == v)
        q[at] = np.sort(p[at])
    return q


@pytest.mark.parametrize("policy", POLICIES)
def test_the_partition_does_not_depend_on_the_order_of_its_input(policy):
    pol = resolve_policy(policy)
    m = count_minimum(pol)
    r = np.random.default_rng([31, m])
    for _ in range(200):
        c, t = _random_parts(r, m)
        base = stored_partition(c, t, pol)
        # any order: the same stored count for every count (a multiset of pairs)
        p = r.permutation(c.size)
        got = stored_partition(c[p], t, pol)
        assert sorted(zip(c[p].tolist(), got.tolist())) == sorted(
            zip(c.tolist(), base.tolist())), (c.tolist(), t, p.tolist())
        # an order that keeps equal counts in their (label) order: part for part
        q = _stable_permutation(r, c)
        assert np.array_equal(stored_partition(c[q], t, pol), base[q]), (c.tolist(), t)
        # among equal counts the earlier part gets at least as many rows
        for v in np.unique(c):
            at = np.flatnonzero(c == v)
            assert np.all(np.diff(base[at]) <= 0), (c.tolist(), t, base.tolist())


@pytest.mark.parametrize("policy", POLICIES)
def test_the_draw_of_the_withheld_rows_does_not_depend_on_the_order(policy):
    m = count_minimum(resolve_policy(policy))
    r = np.random.default_rng([37, m])
    for _ in range(200):
        c, t = _random_parts(r, m)
        if c.sum() <= 0:
            continue
        base = spread_rows(c, t)
        q = _stable_permutation(r, c)
        assert np.array_equal(spread_rows(c[q], t), base[q]), (c.tolist(), t)
        p = r.permutation(c.size)
        assert sorted(zip(c[p].tolist(), spread_rows(c[p], t).tolist())) == sorted(
            zip(c.tolist(), base.tolist())), (c.tolist(), t)


def test_a_tie_of_remainders_goes_by_position_not_by_rounding_noise():
    """Two parts with the same remainder of 19 rows under ``strict`` (``m = 20``), one unit
    left to give: it goes to the first part (the larger count), whatever ``x / m - floor(x /
    m)`` gives in floating point."""
    pol = resolve_policy("strict")
    m = count_minimum(pol)
    found = 0
    for q1 in range(2, 200):
        for q2 in range(1, q1):
            a, b = m * q1 + m - 1, m * q2 + m - 1
            if (b / m - q2) <= (a / m - q1):
                continue                               # floats agree with the tie rule
            found += 1
            got = stored_partition(np.array([a, b]), a + b, pol)
            want = [m * (q1 + 1) + (a + b) % m, m * q2]    # the total's remainder: the largest
            assert got.tolist() == want, (a, b, got.tolist())
            got = stored_partition(np.array([b, a]), a + b, pol)
            assert got.tolist() == want[::-1], (a, b, got.tolist())
    assert found, "no pair whose float remainders disagree with the tie: the case is not met"


def _column(name: str = "lab") -> ColumnSchema:
    return ColumnSchema(name=name, logical_type=LogicalType.CATEGORICAL, physical_dtype="String")


def _labels(counts: dict[str, int], seed: int = 5) -> pl.Series:
    lab = [k for k, v in counts.items() for _ in range(v)]
    perm = np.random.default_rng(seed).permutation(len(lab))
    return pl.Series("lab", [lab[i] for i in perm])


def _stored(model, rows: int) -> dict[str, float]:
    return {str(k): float(p) * rows for k, p in zip(model.labels, model.probs)}


def test_the_stored_labels_are_ordered_by_their_stored_counts():
    """The release review's case (part B's small-counts test, standard, k = 9): a 1652, b 1679,
    c 1660 and 9 rows of d (pooled, below the minimum, withheld). At the tip the partition in
    label order gave a 1660, b 1680, c 1660 and the stored a 1650, b 1680, c 1670."""
    pol = resolve_policy("standard")
    counts = {"a": 1652, "b": 1679, "c": 1660, "d": 9}
    model = fit_categorical(_labels(counts), _column(), pol)
    rows = stored_count(sum(counts.values()), sum(counts.values()), pol)
    in_label_order = stored_partition(np.array([1652, 1679, 1660]), rows, pol)
    stored = _stored(model, rows)
    assert list(stored) == sorted(stored, key=lambda k: (-round(stored[k]), k))
    for lab, want in zip("abc", in_label_order):
        assert round(stored[lab]) == want, (lab, stored, in_label_order.tolist())


@pytest.mark.parametrize("policy", POLICIES)
def test_the_stored_order_is_that_of_the_stored_counts_on_random_columns(policy):
    pol = resolve_policy(policy)
    m = count_minimum(pol)
    r = np.random.default_rng([41, m])
    for trial in range(30):
        k = int(r.integers(2, 7))
        sizes = r.choice(r.integers(1, 8 * m, size=3), size=k)
        counts = {f"l{i}": int(s) for i, s in enumerate(sizes)}
        n = sum(counts.values())
        if n < 2 * m:
            continue                   # no label count is stored below m rows
        model = fit_categorical(_labels(counts, seed=trial), _column(), pol)
        stored = _stored(model, stored_count(n, n, pol))
        named = [lab for lab in stored if lab != "__other__"]
        assert named == sorted(named, key=lambda lab: (-round(stored[lab]), lab)), (
            counts, stored)
        if "__other__" in stored:
            assert list(stored)[-1] == "__other__"


def test_research_keeps_the_partition_and_the_order():
    """Under ``research`` the partition is the counts and the order is by count, then label,
    as it was."""
    pol = resolve_policy("research")
    r = np.random.default_rng(43)
    for _ in range(200):
        c, t = _random_parts(r, 10)
        assert np.array_equal(stored_partition(c, t, pol), c.astype(np.float64))
    counts = {"a": 30, "b": 41, "c": 30, "d": 2}
    model = fit_categorical(_labels(counts), _column(), pol)
    assert [str(k) for k in model.labels] == ["b", "a", "c", "d"]


@pytest.mark.skipif("total" not in inspect.signature(pool_categories).parameters,
                    reason="for the merge of part B's pool_categories (04b1d7e, its total "
                           "keyword): fit_categorical then passes total=rows")
@pytest.mark.parametrize("policy", POLICIES)
def test_the_order_equals_that_of_pool_categories_with_the_total(policy):
    pol = resolve_policy(policy)
    m = count_minimum(pol)
    r = np.random.default_rng([47, m])
    for trial in range(30):
        sizes = r.choice(r.integers(1, 8 * m, size=3), size=int(r.integers(2, 7)))
        counts = {f"l{i}": int(s) for i, s in enumerate(sizes)}
        n = sum(counts.values())
        if n < 2 * m:
            continue                   # no label count is stored below m rows
        model = fit_categorical(_labels(counts, seed=trial), _column(), pol)
        lab = np.array(list(counts))
        kept, _, _ = pool_categories(lab, np.array(list(counts.values())), pol,
                                     total=stored_count(n, n, pol))
        assert [str(k) for k in model.labels] == [str(k) for k in kept]
