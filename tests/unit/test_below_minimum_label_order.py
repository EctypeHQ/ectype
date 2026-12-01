"""The stored order of a categorical's labels (ADR-0031): by stored count, ties by the label.

``fingerprint.disclosure.pool_categories`` ordered the kept labels by their exact counts, so two
labels whose counts differ by fewer than ``m`` rows within one multiple of ``m`` were ordered by
counts finer than the minimum, and fewer than ``m`` rows swapped them in the stored label array,
the encoding and the generated rows (found by a probe of the release review,
``label_order.py``). Now (the release review's decision of 2026-11-29) the order is a function of the
stored counts and nothing else: the labels by the count the stored partition gives them,
descending, then by the label, the partition computed on the labels in label order.

The table of the end-to-end case is built so that the stored counts are the same in plant and
control: ``m`` large labels with a remainder of ``m - 1`` take every remainder the partition
gives out, ahead of the donor and of the two labels in question (``x`` and ``w``, both in
``[2m, 3m)``), so that the plant moves no stored count; only the exact counts of ``w`` and of
the donor differ.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum_b import (
    POLICIES,
    QUALITY,
    assert_plant_is_control,
    differences,
    fit,
    ks,
    minimum,
)

from ectype.fingerprint.disclosure import POLICIES as SPECS
from ectype.fingerprint.disclosure import pool_categories

#: the first multiple of the large labels: under ``strict`` the remainders of 19 / 20 are not
#: exact in floating point, and the partition breaks their ties by them; from 32 on the large
#: labels' remainders compare above the donor's (searched with the partition itself)
_Q0 = {"standard": 6, "strict": 32}


def _counts(policy: str, w_extra: int) -> dict[str, int]:
    """``m`` large labels ``d00``.. of ``m q + m - 1`` rows, the donor ``c`` of ``4 m - 1``
    rows less ``w_extra``, ``x`` of ``2 m + 1`` and ``w`` of ``2 m`` plus ``w_extra``."""
    m = minimum(policy)
    out = {f"d{i:02d}": m * (_Q0[policy] + i) + m - 1 for i in range(m)}
    out["c"] = 4 * m - 1 - w_extra
    out["x"] = 2 * m + 1
    out["w"] = 2 * m + w_extra
    return out


def _table(counts: dict[str, int]) -> pl.DataFrame:
    lab = [name for name, c in counts.items() for _ in range(c)]
    perm = np.random.default_rng(9).permutation(len(lab))
    return pl.DataFrame({"lab": [lab[i] for i in perm]})


def _stored_labels(fp) -> list[str]:
    spec = fp.manifest.model.marginals["lab"]
    return [str(v) for v in fp.arrays.get(spec.arrays["labels"])]


@pytest.mark.parametrize("policy", POLICIES)
def test_labels_within_one_multiple_are_ordered_by_their_value(policy):
    m = minimum(policy)
    spec = SPECS[policy]
    labels = np.array(["x", "w", "big"])
    for w in range(2 * m, 3 * m):
        out, _, _ = pool_categories(labels, np.array([2 * m + 1, w, 9 * m]), spec)
        assert list(out) == ["big", "w", "x"], (w, list(out))


def _expected(labels: np.ndarray, counts: np.ndarray, spec, total: int) -> list[str]:
    """The decision read literally: the kept labels in label order, ``__other__`` last when the
    pool is stored; their stored partition of ``total``; the labels by (stored count
    descending, label), ``__other__`` last."""
    from ectype.fingerprint.disclosure import OTHER, count_minimum, stored_partition

    order = np.argsort(labels, kind="stable")
    lab, cnt = labels[order], counts[order]
    keep = cnt >= spec.min_category_support
    pooled = int(cnt[~keep].sum())
    other = bool((~keep).any()) and not (pooled < count_minimum(spec) and keep.any())
    parts = np.append(cnt[keep], pooled) if other else cnt[keep]
    stored = stored_partition(parts, total, spec)
    kept = sorted(range(int(keep.sum())), key=lambda i: (-stored[i], lab[keep][i]))
    return [str(lab[keep][i]) for i in kept] + ([OTHER] if other else [])


@pytest.mark.parametrize("policy", POLICIES)
def test_the_order_is_by_the_stored_partition_in_label_order(policy):
    """The stored order is a function of the stored counts (the partition computed on the
    labels in label order) and of nothing else: the same whatever the order of the input, and
    with ``total`` the caller's stored count of filled rows."""
    m, spec = minimum(policy), SPECS[policy]
    rng = np.random.default_rng(11)
    for _ in range(200):
        k = int(rng.integers(2, 9))
        labels = np.array([f"l{i}" for i in rng.permutation(k)])
        counts = rng.integers(1, 12 * m, k)
        total = int(counts.sum()) + int(rng.integers(0, 2 * m))
        out, got, _ = pool_categories(labels, counts, spec, total=total)
        assert list(out) == _expected(labels, counts, spec, total), (labels, counts, total)
        p = rng.permutation(k)
        again, got_p, _ = pool_categories(labels[p], counts[p], spec, total=total)
        assert list(again) == list(out) and list(got_p) == list(got)


def test_the_ruling_case_where_the_floor_multiple_and_the_partition_disagree():
    """The control of ``test_small_counts``'s label case (strict): counts a 1655, b 1681,
    c 1664 of 5,000 rows. The floor multiple put c (83) ahead of a (82); the stored partition
    gives a and c 1660 each, so a is ahead of c by its label."""
    out, _, _ = pool_categories(np.array(["a", "b", "c"]), np.array([1655, 1681, 1664]),
                                SPECS["strict"])
    assert list(out) == ["b", "a", "c"]


def test_under_research_the_order_is_by_exact_count_as_before():
    out, _, _ = pool_categories(np.array(["x", "w", "big"]), np.array([21, 20, 90]),
                                SPECS["research"])
    assert list(out) == ["big", "x", "w"]
    out, _, _ = pool_categories(np.array(["x", "w", "big"]), np.array([21, 25, 90]),
                                SPECS["research"])
    assert list(out) == ["big", "w", "x"]


@pytest.mark.parametrize("policy", POLICIES)
def test_a_label_that_crosses_a_multiple_is_ordered_ahead(policy):
    """The counter-test: 2m rows more for ``w`` put it a multiple above ``x``, and it is
    stored ahead of it."""
    m = minimum(policy)
    out, counts, _ = pool_categories(np.array(["x", "w"]), np.array([2 * m + 1, 4 * m]),
                                     SPECS[policy])
    assert list(out) == ["w", "x"] and list(counts) == [4 * m, 2 * m + 1]
    fp = fit(policy, _table(_counts(policy, 2 * m)))
    stored = _stored_labels(fp)
    assert stored.index("w") < stored.index("x")


#: left out of the whole-file comparison, and compared below without their tolerance: the
#: calibration targets, whose bootstrap noise floor is a statistic over all rows
_TARGETS = ("calibration/targets",)
#: the chain copula's leaf shares (``cell_prob``) and tilts: shares of exact counts, not rounded
#: to multiples of the minimum (ADR-0031, open item "consistency of conditional tables and
#: chain leaf shares with rounded marginals"); compared in the default-joint case only by what
#: is not them
_CHAIN = ("arrays/arrays/jointcell_prob", "arrays/arrays/jointtilt")


def _targets_without_tolerance(fp) -> list[dict]:
    out = []
    for t in fp.calibration.model_dump(mode="json")["targets"]:
        t = dict(t)
        t.pop("tolerance", None)
        t["params"] = {k: v for k, v in (t.get("params") or {}).items() if k != "noise_floor"}
        out.append(t)
    return out


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_fewer_than_m_rows_do_not_swap_two_labels(policy, which):
    """The release review's probe as a test: ``k`` rows moved from the donor to ``w`` make ``w``
    the larger of ``x`` and ``w`` by exact count, within the same multiple of ``m``. With the
    marginals alone (``joint="independent"``) the whole file and the generated rows are equal;
    the calibration targets but for their bootstrap tolerance."""
    k = ks(policy)[0 if which == "one" else 1]
    plant, control = _table(_counts(policy, k)), _table(_counts(policy, 0))
    fc = assert_plant_is_control(policy, plant, control, ignore=QUALITY + _TARGETS,
                                 joint="independent")
    stored = _stored_labels(fc)
    assert stored.index("w") < stored.index("x")        # by the label's value
    fp = fit(policy, plant, joint="independent")
    assert _targets_without_tolerance(fp) == _targets_without_tolerance(fc)


@pytest.mark.parametrize("policy", POLICIES)
def test_with_the_chain_only_its_leaf_shares_differ(policy):
    """The default joint model: the label array, the encoding and everything else are equal;
    the chain's leaf shares are shares of the exact counts (the ADR's open item)."""
    k = ks(policy)[1]
    fp = fit(policy, _table(_counts(policy, k)))
    fc = fit(policy, _table(_counts(policy, 0)))
    assert not differences(fp, fc, ignore=QUALITY + _TARGETS + _CHAIN)
    assert _stored_labels(fp) == _stored_labels(fc)


# -- the granularity target's stored atoms (validation/metrics/univariate.py) --------------------
#
# The target stores the ``GRANULARITY_STORED_ATOMS`` (40) most frequent supported values and
# their stored shares. It picked them by exact count, so fewer than ``m`` rows decided which of
# two values of the same stored count was the 40th (stored) and which the 41st (not stored).
# Now they are picked by the count as the target stores it (``stored_count``), ties by value.


def _atoms_table(policy: str, k: int) -> pl.DataFrame:
    """38 values of ``5 m`` rows and the donor ``c`` of ``5 m + m/2 - 1`` (all stored as
    ``5 m``), then ``a`` of ``1.5 m + 1`` and ``b`` of ``1.5 m`` rows (both stored as ``2 m``)
    contest the 40th place; ``k`` rows move from the donor to ``b``. Every value is a whole
    number that is no multiple of 10, so the round shares do not move."""
    m = minimum(policy)
    vals = [v for v in range(1, 60) if v % 10][:41]
    counts = {v: 5 * m for v in vals[:38]}
    c, a, b = vals[38], vals[40], vals[39]          # b is the smaller value
    counts[c] = 5 * m + m // 2 - 1 - k
    counts[a] = 3 * m // 2 + 1
    counts[b] = 3 * m // 2 + k
    x = np.repeat(np.array(list(counts), dtype=np.float64), list(counts.values()))
    return pl.DataFrame({"x": np.random.default_rng(3).permutation(x)})


def _granularity(policy: str, df: pl.DataFrame) -> dict:
    from ectype.fingerprint.schema import ColumnSchema
    from ectype.types import LogicalType
    from ectype.validation.metrics.univariate import Granularity

    col = ColumnSchema(name="x", logical_type=LogicalType.DISCRETE, physical_dtype="Float64")
    out = Granularity().measure(df, [col], SPECS[policy])
    out.pop("distinct")                             # a rarefied share over all rows
    return out


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("which", ["one", "m-1"])
def test_the_stored_atoms_are_not_chosen_by_fewer_than_m_rows(policy, which):
    k = ks(policy)[0 if which == "one" else 1]
    plant, control = _granularity(policy, _atoms_table(policy, k)), \
        _granularity(policy, _atoms_table(policy, 0))
    assert plant == control
    assert len(control["atoms"]) == 40


@pytest.mark.parametrize("policy", POLICIES)
def test_a_value_a_multiple_above_takes_the_stored_place(policy):
    """The counter-test: 2m rows more for ``b`` (from the donor) put it a stored multiple
    above ``a``; ``b`` is stored and ``a`` is not, as before."""
    m = minimum(policy)
    vals = [v for v in range(1, 60) if v % 10][:41]
    c, a, b = float(vals[38]), float(vals[40]), float(vals[39])
    x = _atoms_table(policy, 0)["x"].to_numpy().copy()
    # b rises by 2m rows from the donor and is stored ahead of a
    x[np.flatnonzero(x == c)[: 2 * m]] = b
    out = _granularity(policy, pl.DataFrame({"x": x}))
    assert b in out["atoms"] and a not in out["atoms"]
    # and the other way round: a gains 2m rows from the donor and is stored ahead of b
    x = _atoms_table(policy, 0)["x"].to_numpy().copy()
    x[np.flatnonzero(x == c)[: 2 * m]] = a
    out = _granularity(policy, pl.DataFrame({"x": x}))
    assert a in out["atoms"] and b not in out["atoms"]
