"""Protocol 0.4-F1: a remainder of suppressed cells below the minimum leaves no trace.

The rule: a remainder of suppressed cells that is itself below the minimum (``rare_cell_min``,
10 under ``standard``, 20 under ``strict``) is dropped, so what is stored for those cells is
exactly what is stored when no row holds them. A remainder at or above the minimum may be
stored as one pooled mass, spread without regard to which suppressed cell holds how many rows.
Nothing is rounded up. The step at the minimum itself (``m - 1`` rows out, ``m`` rows in) is the
nature of a minimum-support rule and is checked as such.

Two kinds of check, on the fabricated tables of ``remainder_tables``:

* **the fingerprint** (protocol part A.1): every stored number that describes the planted
  combination equals what the fit without the plant stores. Where the planted rows move the
  child column's own marginal (the reproduction's table), a conditional probability is
  compared as a multiple of that marginal; the other tables keep every marginal fixed and are
  compared exactly;
* **the output** (part A.2): in 100,000 generated rows for each of 5 seeds, the planted
  combination occurs no more often with ``k = 1 .. m - 1`` plants than without, beyond a
  one-sided exact binomial test at 0.001 (given the two counts' sum, the count with plants is
  Binomial(sum, 1/2) when both rates are equal).
"""

from __future__ import annotations

import functools

import numpy as np
import polars as pl
import pytest
from remainder_tables import (
    cells,
    chain_leaves,
    count,
    cpt_row,
    marginal_probs,
    numeric,
    pair,
    three,
)
from scipy import stats

import ectype
from ectype.fingerprint.disclosure import POLICIES
from ectype.models.chain import _pool
from ectype.profiling.conditional import fit_cpt

pytestmark = pytest.mark.slow

M = {"standard": 10, "strict": 20}
SEEDS = range(5)
ROWS = 100_000
ALPHA = 1e-3

ALL_JOINTS = ["chain_copula", "gaussian_copula", "forest_copula", "gaussian_mixture_copula",
              "vine_copula"]


@functools.cache
def _fit(builder: str, arg: object, policy: str, joint: str) -> ectype.Fingerprint:
    df = _table(builder, arg)
    return ectype.Profiler(policy=policy, seed=0, joint=joint).fit(df)


@functools.cache
def _table(builder: str, arg: object) -> pl.DataFrame:
    return {"pair": pair, "cells": cells, "three": three, "numeric": numeric}[builder](arg)


@functools.cache
def _generated(builder: str, arg: object, policy: str, joint: str,
               where: tuple[tuple[str, object], ...]) -> int:
    fp = _fit(builder, arg, policy, joint)
    gen = ectype.Generator(fp)
    return sum(count(gen.generate(ROWS, seed=s), **dict(where)) for s in SEEDS)


def _more_often(with_plant: int, without: int) -> bool:
    total = with_plant + without
    return total > 0 and float(stats.binom.sf(with_plant - 1, total, 0.5)) < ALPHA


def _ks(m: int) -> list[int]:
    return sorted({1, m // 2 - 1, m // 2, m - 1})


def _tol(policy: str) -> float:
    return 3.0 * 10.0 ** (1 - POLICIES[policy].significant_digits)


# -- the two stored objects, directly -------------------------------------------------------------

def _codes(level_rows: int, plant: tuple[int, ...], kc: int = 5) -> tuple[np.ndarray, ...]:
    """Parent level 0 of ``level_rows`` rows, all child code 0 except ``plant[i]`` rows of code
    ``i + 1``; level 1 holds every child code amply."""
    child0 = np.zeros(level_rows)
    start = 0
    for i, c in enumerate(plant):
        child0[start:start + c] = i + 1
        start += c
    child1 = np.repeat(np.arange(kc, dtype=float), 200)
    return np.r_[child0, child1], np.r_[np.zeros(level_rows), np.ones(child1.size)]


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_fit_cpt_drops_a_remainder_below_the_minimum(policy):
    pol, m = POLICIES[policy], M[policy]
    marg = np.array([.4, .2, .2, .1, .1])           # fixed: what the column's marginal carries
    child, parent = _codes(800, ())
    none, _ = fit_cpt(child, parent, marg, 2, pol)
    for plant in [(1,), (m - 1,), (1, 1, 1), (m // 2, m // 2 - 1), (m - 4, 1, 1, 1)]:
        child, parent = _codes(800, plant)
        probs, backed = fit_cpt(child, parent, marg, 2, pol)
        assert not backed.any()
        np.testing.assert_array_equal(probs[0], none[0], err_msg=str(plant))


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_fit_cpt_spreads_a_remainder_at_the_minimum_whoever_holds_it(policy):
    pol, m = POLICIES[policy], M[policy]
    marg = np.array([.4, .2, .2, .1, .1])
    for total in (m, m + 3, 2 * m - 1):
        rows = []
        for plant in [(total - 2 * (total // 3), total // 3, total // 3),
                      (0, total - m // 2, m // 2), (m - 1, total - m + 1)]:
            if max(plant) >= m:
                continue
            child, parent = _codes(800, plant)
            rows.append(fit_cpt(child, parent, marg, 2, pol)[0][0])
        for r in rows[1:]:
            np.testing.assert_array_equal(r, rows[0], err_msg=f"total {total}")
        # the pooled mass is never rounded up past its rows: under standard and strict it is
        # the pool's part of the level's stored partition, a multiple of m, as every share of
        # an own row is since place 10 (ADR-0031, R6; restated by detectors part B, listed for
        # the release review's review: before, the pool's exact rows, total * w; the level of 800
        # rows is a multiple of m, its stored count itself). Under research the code path is
        # the released one (no case here: every plant is below m = 1 only when empty).
        w = marg[1:] / marg[1:].sum()
        pooled = m * np.floor(total / m + 0.5)
        expected = (pooled * w + marg[1:]) / (800 + 1)
        np.testing.assert_allclose(rows[0][1:], expected, rtol=_tol(policy))


@pytest.mark.parametrize("cell_min", [5, 10, 20])
def test_pool_drops_a_rest_below_the_minimum_and_never_rounds_it_up(cell_min):
    kept = np.array([[50.0, 30.0, 0.0, 0.0, 0.0]])
    big0, share0, rest0 = _pool(kept, kept.sum(axis=1), cell_min)
    assert rest0[0] == 0.0
    for r in range(1, 3 * cell_min):
        counts = kept.copy()
        counts[0, 2:] = [r - 2 * (r // 3), r // 3, r // 3]    # each below cell_min
        if counts.max(initial=0, where=np.arange(5) >= 2) >= cell_min:
            continue
        big, share, rest = _pool(counts, counts.sum(axis=1), cell_min)
        np.testing.assert_array_equal(big, big0)
        if r < cell_min:
            assert rest[0] == 0.0, r
            np.testing.assert_array_equal(share, share0)
        else:
            assert rest[0] == pytest.approx(r / (80 + r)), r
            np.testing.assert_allclose(share[0, :2], [50 / (80 + r), 30 / (80 + r)])


# -- the reproduction's table -------------------------------------------------------------------

@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("joint", ["chain_copula", "gaussian_copula"])
def test_pair_fingerprint_stores_nothing_of_a_pair_below_the_minimum(policy, joint):
    m = M[policy]
    fp0 = _fit("pair", 0, policy, joint)
    r0 = cpt_row(fp0, "shift", "hr")
    leaves0 = chain_leaves(fp0, _table("pair", 0), "shift", "dept", "hr") \
        if joint == "chain_copula" else None
    for k in range(1, m):
        fp = _fit("pair", k, policy, joint)
        r = cpt_row(fp, "shift", "hr")
        assert (r is None) == (r0 is None)
        if r is not None:
            ratio0 = r0["night"] / marginal_probs(fp0, "shift")["night"]
            ratio = r["night"] / marginal_probs(fp, "shift")["night"]
            assert ratio == pytest.approx(ratio0, rel=_tol(policy)), (k, r, r0)
        if leaves0 is not None:
            leaves = chain_leaves(fp, _table("pair", k), "shift", "dept", "hr")
            for t, (a, b) in enumerate(zip(leaves, leaves0)):
                np.testing.assert_array_equal(a, b, err_msg=f"k={k} tree {t}")


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("joint", ALL_JOINTS)
def test_pair_below_the_minimum_is_not_generated(policy, joint):
    m = M[policy]
    where = (("dept", "hr"), ("shift", "night"))
    base = _generated("pair", 0, policy, joint, where)
    for k in _ks(m):
        got = _generated("pair", k, policy, joint, where)
        assert not _more_often(got, base), (joint, policy, k, got, base)


@pytest.mark.parametrize("joint", ["chain_copula", "gaussian_copula"])
def test_the_step_at_the_minimum_stays(joint):
    """At ``k = m`` the pair is a stored cell: it is generated (part A.3)."""
    where = (("dept", "hr"), ("shift", "night"))
    base = _generated("pair", 0, "standard", joint, where)
    got = _generated("pair", M["standard"], "standard", joint, where)
    assert _more_often(got, base)


# -- several suppressed cells in one parent level ----------------------------------------------

ARRANGEMENTS = {
    "standard": {"below": [(3, 3, 3), (9,), (5, 4), (1,)],
                 "at": [(4, 3, 3), (6, 4), (0, 4, 6)],
                 "above": [(8, 7, 6), (9, 9, 3), (3, 9, 9)]},
    "strict": {"below": [(6, 6, 7), (19,), (10, 9), (1,)],
               "at": [(7, 7, 6), (12, 8), (0, 8, 12)],
               "above": [(15, 14, 13), (19, 19, 4), (4, 19, 19)]},
}


def _stored_for_hr(policy: str, joint: str, plant: tuple[int, ...]) -> list[np.ndarray]:
    fp = _fit("cells", plant, policy, joint)
    out = []
    row = cpt_row(fp, "shift", "hr")
    if row is not None:
        out.append(np.array([row[s] for s in sorted(row)]))
    if joint == "chain_copula":
        out.extend(chain_leaves(fp, _table("cells", plant), "shift", "dept", "hr"))
    return out


def _assert_same(a: list[np.ndarray], b: list[np.ndarray], msg: str) -> None:
    assert len(a) == len(b), msg
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y, err_msg=msg)


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("joint", ["chain_copula", "gaussian_copula"])
def test_several_cells_below_the_minimum_are_dropped(policy, joint):
    none = _stored_for_hr(policy, joint, ())
    assert none, "nothing stored for the level: the test would not test"
    for plant in ARRANGEMENTS[policy]["below"]:
        _assert_same(_stored_for_hr(policy, joint, plant), none, f"{plant}")


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("joint", ["chain_copula", "gaussian_copula"])
@pytest.mark.parametrize("where", ["at", "above"])
def test_a_remainder_at_the_minimum_is_spread_whoever_holds_it(policy, joint, where):
    plants = ARRANGEMENTS[policy][where]
    first = _stored_for_hr(policy, joint, plants[0])
    for plant in plants[1:]:
        _assert_same(_stored_for_hr(policy, joint, plant), first, f"{plants[0]} vs {plant}")


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("joint", ["chain_copula", "gaussian_copula"])
def test_several_cells_below_the_minimum_are_not_generated(policy, joint):
    for label in ("night", "evening", "weekend"):
        where = (("dept", "hr"), ("shift", label))
        base = _generated("cells", (), policy, joint, where)
        for plant in ARRANGEMENTS[policy]["below"]:
            got = _generated("cells", plant, policy, joint, where)
            assert not _more_often(got, base), (label, plant, got, base)


# -- three and more columns; a numeric child with an atom --------------------------------------

@pytest.mark.parametrize("joint", ["chain_copula", "gaussian_copula"])
def test_three_columns(joint):
    m = M["standard"]
    where = (("dept", "hr"), ("shift", "night"))
    base = _generated("three", 0, "standard", joint, where)
    fp0 = _fit("three", 0, "standard", joint)
    r0 = cpt_row(fp0, "shift", "hr")
    for k in _ks(m):
        got = _generated("three", k, "standard", joint, where)
        assert not _more_often(got, base), (k, got, base)
        fp = _fit("three", k, "standard", joint)
        r = cpt_row(fp, "shift", "hr")
        if r0 is not None and r is not None:
            assert r["night"] == r0["night"], (k, r, r0)


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("joint", ["chain_copula", "gaussian_copula"])
def test_numeric_child_with_an_atom(policy, joint):
    m = M[policy]
    where = (("dept", "hr"), ("bonus", ">0"))
    base = _generated("numeric", 0, policy, joint, where)
    leaves0 = chain_leaves(_fit("numeric", 0, policy, joint), _table("numeric", 0), "bonus",
                           "dept", "hr") if joint == "chain_copula" else None
    for k in _ks(m):
        got = _generated("numeric", k, policy, joint, where)
        assert not _more_often(got, base), (k, got, base)
        if leaves0 is not None:
            leaves = chain_leaves(_fit("numeric", k, policy, joint), _table("numeric", k),
                                  "bonus", "dept", "hr")
            for t, (a, b) in enumerate(zip(leaves, leaves0)):
                np.testing.assert_array_equal(a, b, err_msg=f"k={k} tree {t}")
