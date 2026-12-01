"""The stored confidence of a column's type and the string category limit do not give back a
count of fewer than ``m`` rows (ADR-0031, R4 and R6; ``structural._numeric`` and
``structural._string``, readings 20, 21, 45, 46 and 49).

The confidences were ``_margin`` of the distinct values left with ``m - 1`` rows taken away
(one rare value more moved it by 0.05 or 0.025), and the string category limit was 5% of the
exact filled rows (one empty cell moved it, and the confidence with it, above 1,000 rows).
Now, under a minimum above 1, the confidences read the stored count of those distinct values
and the limit reads the stored count of the filled rows. All values are fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import POLICIES, assert_plant_is_control, fit, ks, minimum


def _col(fp, name: str = "v"):
    return [c for c in fp.manifest.columns if c.name == name][0]


# ----------------- integers: 15 common values and rare single-row values (readings 20, 21)

def _ints(rare: int, k: int, planted: bool) -> pl.DataFrame:
    """15 common values of 60 rows each, ``rare`` single-row values, and ``k`` rows of new
    single-row values (planted) or of a common value (control)."""
    vals = [v for v in range(15) for _ in range(60)]
    vals += [1000 + 7 * j for j in range(rare)]
    vals += [5000 + 7 * j if planted else 3 for j in range(k)]
    r = np.random.default_rng(3)
    order = r.permutation(len(vals))
    return pl.DataFrame({"v": pl.Series(np.asarray(vals, dtype=np.int64)[order]),
                         "x": r.normal(0, 1, len(vals))})


def _rare_for(policy: str, kk: int) -> int:
    """The rare values that leave ``kk`` distinct values with ``m - 1`` rows taken away."""
    return kk - 15 + minimum(policy) - 1


#: (policy, k, distinct values left in the control as the reading reads them): 19 is a
#: few-level integer (confidence ``min(_margin(kk, 20.5, 5), 0.7)``: 0.65 against 0.55 at
#: 20), 26 a many-level one (``_margin(kk, 20.5, 10)``: 0.775 against 0.825 at 27). With
#: k = m - 1 the plant's count of distinct values is m - 1 higher: a few-level column then
#: crosses the limit of 20 (R4's own reading, not planted), and a many-level one is planted
#: where both counts are stored as the same multiple of m (25 and 34 -> 30 standard; 30 and
#: 49 -> 40 strict), clear of the stored count's edge. Under ``strict`` the few-level
#: confidence moves only between 19 and 20 values, which is the stored count's own edge
#: there (19 is below m = 20): not planted.
CASES = [("standard", 1, 19), ("standard", 1, 26), ("strict", 1, 26),
         ("standard", 9, 25), ("strict", 19, 30)]


@pytest.mark.parametrize(("policy", "k", "kk"), CASES)
def test_k_rare_values_leave_the_confidence_of_an_integer_column(policy, k, kk):
    """``k`` rows of new single-row values store the confidence (and the type) that ``k``
    rows of a common value do; at k = 1 the whole column entry but its bounds. At k = m - 1
    the column's stored distinct count and its merge note follow the stored count of the
    rare values, which crosses a multiple of m with m - 1 values more (readings of their
    own): type, role and confidence are compared there."""
    rare = _rare_for(policy, kk)
    fp = fit(policy, _ints(rare, k, True))
    fc = fit(policy, _ints(rare, k, False))
    a, b = _col(fp).model_dump(mode="json"), _col(fc).model_dump(mode="json")
    for c in (a, b):
        c.pop("min_value")
        c.pop("max_value")
        if k > 1:
            for key in ("n_unique", "notes"):
                c.pop(key)
    assert a == b


# ----------------- strings: the category limit from the filled rows (readings 45, 46, 49)

def _labels(n: int, labels: int, k: int, empty: bool) -> pl.DataFrame:
    """``n`` rows of ``labels`` labels of at least ``n // labels`` rows each; ``k`` of them
    empty (plant) or as they are (control)."""
    vals: list[str | None] = [f"L{j % labels:04d}" for j in range(n)]
    if empty:
        for i in np.random.default_rng(4).permutation(n)[:k]:
            vals[int(i)] = None
    r = np.random.default_rng(5)
    order = r.permutation(n)
    return pl.DataFrame({"v": pl.Series([vals[int(i)] for i in order], dtype=pl.String),
                         "x": r.normal(0, 1, n)})


#: (rows, labels): 4,000 rows put the limit at 200 labels: 190 labels a categorical close to
#: it (the confidence moved with each empty cell), 200 exactly at it (one empty cell made it
#: an excluded string), 215 an excluded string close to it
@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
@pytest.mark.parametrize("labels", [190, 200, 215])
def test_k_empty_cells_leave_the_category_limit(policy, k, labels):
    """``k`` empty cells store what the filled column stores: the type, the role and the
    confidence (the limit reads the stored count of the filled rows). An excluded string (215
    labels) stores the same file; a categorical's labels here hold about ``m`` rows each, so
    its marginal, frequencies and joint cells follow the k rows taken from its labels
    (the categorical's own counts, not this reading): type, role and confidence are
    compared there."""
    plant, control = _labels(4_000, labels, k, True), _labels(4_000, labels, k, False)
    if labels > 200:
        assert_plant_is_control(policy, plant, control)
        return
    a, b = _col(fit(policy, plant)), _col(fit(policy, control))
    assert (a.logical_type, a.role, a.confidence) == (b.logical_type, b.role, b.confidence)


def _labels_rare(common: int, rare: int, k: int, planted: bool) -> pl.DataFrame:
    """``common`` labels of 20 rows, ``rare`` single-row labels, and ``k`` rows of new
    single-row labels (planted) or of a common label (control)."""
    vals = [f"C{j:04d}" for j in range(common) for _ in range(20)]
    vals += [f"R{j:04d}" for j in range(rare)]
    vals += [f"N{j:04d}" if planted else "C0000" for j in range(k)]
    r = np.random.default_rng(6)
    order = r.permutation(len(vals))
    return pl.DataFrame({"v": pl.Series([vals[int(i)] for i in order], dtype=pl.String),
                         "x": r.normal(0, 1, len(vals))})


#: (policy, k, labels left in the control as the reading reads them) beside the limit of 50
#: labels: 45 a categorical (``_margin(kk, 50.5, 10)``), 55 an excluded string
#: (``_margin(kk, 50, 10)``). With k = m - 1 the plant's count is m - 1 higher: planted
#: where both are stored as one multiple (55 and 64 -> 60, standard); under ``strict`` no
#: such pair lies within the confidence's width on one side of the limit.
LABEL_CASES = [("standard", 1, 45), ("standard", 1, 55), ("strict", 1, 45),
               ("strict", 1, 55), ("standard", 9, 55)]


@pytest.mark.parametrize(("policy", "k", "kk"), LABEL_CASES)
def test_k_rare_labels_leave_the_confidence_of_a_string_column(policy, k, kk):
    """40 common labels and rare single-row labels beside the limit of 50: ``k`` rows of new
    single-row labels store the column's type and confidence that ``k`` rows of a common
    label do."""
    rare = kk - 40 + minimum(policy) - 1
    fp = fit(policy, _labels_rare(40, rare, k, True))
    fc = fit(policy, _labels_rare(40, rare, k, False))
    a, b = _col(fp).model_dump(mode="json"), _col(fc).model_dump(mode="json")
    assert (a["logical_type"], a["role"], a["confidence"]) == \
        (b["logical_type"], b["role"], b["confidence"])


@pytest.mark.parametrize("policy", POLICIES)
def test_many_rows_more_change_the_limit(policy):
    """Counter-test: 2m more filled rows (in the same labels) move the limit, and with it a
    column of 200 labels at the edge (4,000 rows, a categorical) becomes an excluded string
    when 2m rows are taken away."""
    m = minimum(policy)
    at = _col(fit(policy, _labels(4_000, 200, 0, False)))
    below = _col(fit(policy, _labels(4_000, 200, 2 * m, True)))
    assert at.logical_type.value == "categorical"
    assert below.logical_type.value != "categorical"


def test_research_reads_the_exact_counts():
    """Under ``research`` the exact counts decide, as released: one empty cell makes the
    column of 200 labels in 4,000 rows an excluded string; one rare value more moves the
    confidence of an integer column."""
    assert _col(fit("research", _labels(4_000, 200, 1, True))).logical_type.value != \
        "categorical"
    assert _col(fit("research", _ints(11, 1, True))).confidence != \
        _col(fit("research", _ints(11, 1, False))).confidence
