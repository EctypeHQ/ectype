"""A small group that differs clearly in a continuous column is split off while it is whole."""

from __future__ import annotations

import numpy as np
import pytest

from ectype.models import chain


def _data(offset: float, size: int = 400, n: int = 40_000):
    """Two strong common predictors, and one that marks ``size`` rows shifted by ``offset``."""
    r = np.random.default_rng(0)
    a, b = r.integers(0, 40, n), r.integers(0, 40, n)
    mark = np.zeros(n, dtype=np.int64)
    mark[r.choice(n, size, replace=False)] = 1
    y = 0.05 * (a - 19.5) + 0.05 * (b - 19.5) + offset * mark + r.normal(0, 0.5, n)
    y = (y - y.mean()) / y.std()
    cls = np.searchsorted(np.quantile(y, np.arange(1, 8) / 8), y).astype(np.int64)
    xb = np.stack([a, b, mark], axis=1)
    return xb, np.array([40, 40, 2]), chain._Target(cls, 8, y, np.ones(n)), mark


def _leaf(tree, xb):
    out = np.zeros(len(xb), dtype=np.int64)
    for idx, node in chain._walk(tree, xb, np.arange(len(xb))):
        out[idx] = node
    return out


def test_the_group_is_split_off_first_and_never_mixed():
    xb, nv, target, mark = _data(2.0)
    tree = chain._grow_groups(xb, [0, 1, 2], nv, np.arange(len(xb)), target, groups=[2],
                              min_leaf=10, max_depth=24)
    assert tree.feature[0] == 2
    leaf = _leaf(tree, xb)
    assert not set(leaf[mark == 1]) & set(leaf[mark == 0])
    assert np.bincount(leaf)[np.unique(leaf)].min() >= 10
    assert chain._depths(tree).max() <= 24


@pytest.mark.parametrize("offset, size", [(0.0, 400), (2.0, 60)])
def test_without_a_clear_group_of_enough_rows_the_tree_is_the_same(offset, size):
    xb, nv, target, _ = _data(offset, size)
    args = (xb, [2], nv, np.arange(len(xb)), target)
    a = chain._grow_groups(*args, groups=[2], min_leaf=10, max_depth=24)
    b = chain._grow(*args, min_leaf=10, max_depth=24)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)
