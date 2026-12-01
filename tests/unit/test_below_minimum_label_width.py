"""The stored label arrays carry no width of a label held by fewer than ``m`` rows (ADR-0031,
R6: no text quotes a width that fewer than ``m`` rows decide).

A label array is stored as a fixed-width unicode ``.npy`` (``fingerprint.container``): its
dtype (``<U<width>``) is the length of the longest label the array was built from. Found by the
plant of ``test_below_minimum_bool_labels.py``: the labels of a boolean or a categorical are
built from every source label (``profiling.univariate.fit_categorical``, ``np.asarray(...,
dtype=str)``) and keep that width after the rare labels are dropped or pooled
(``disclosure.pool_categories``), so the length of one row's label is stored.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import POLICIES, assert_plant_is_control, ks

N = 1000


def _cat(k: int, rare: str) -> pl.DataFrame:
    """Five labels of 200 rows each, ``k`` of them (from the last label) replaced by ``rare``."""
    vals = [f"L{i % 5}" for i in range(N)]
    pos = [i for i in range(N) if vals[i] == "L4"][:k]
    for j, i in enumerate(pos):
        vals[i] = rare
    return pl.DataFrame({"grade": vals, "x": np.random.default_rng(3).normal(0, 1, N)})


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
def test_a_long_rare_label_leaves_no_width_in_the_labels(policy, k):
    """``k`` rows of a 60-character label store what ``k`` rows of a two-character label do."""
    assert_plant_is_control(policy, _cat(k, "Q" * 60), _cat(k, "QQ"))


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
def test_a_long_stray_spelling_of_a_boolean_leaves_no_width(policy, k):
    """``k`` rows of a stray value beside "Yes" and "No" (each of many rows)."""
    def frame(stray: str) -> pl.DataFrame:
        vals = ["Yes" if i % 2 else "No" for i in range(N)]
        for i in range(0, 2 * k, 2):
            vals[i] = stray
        return pl.DataFrame({"flag": vals, "x": np.random.default_rng(3).normal(0, 1, N)})

    assert_plant_is_control(policy, frame("maybe-not-at-all-really"), frame("nn"))
