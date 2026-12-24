"""The support audit reads a label the tree splits by the node it stands for (ADR-0031)."""

from __future__ import annotations

import numpy as np

from ectype.privacy.audit import _split_support

# a root with two inner nodes of two leaves each; a leaf holds its distribution row in ``left``
FEATURE = np.array([0, 1, 1, -1, -1, -1, -1])
LEFT = np.array([1, 3, 5, 0, 1, 2, 3])
RIGHT = np.array([2, 4, 6, -1, -1, -1, -1])
OFFSETS = np.array([0, 1, 2, 2, 2])           # rows 0 and 1 store cell 7, rows 2 and 3 nothing
ATOMS = np.array([7, 7])


def _support(at, probs, u_min=10):
    at = np.asarray(at)
    codes = np.arange(at.size)[:, None]
    return _split_support(FEATURE, LEFT, RIGHT, at, np.full(at.size, 7), codes, OFFSETS, ATOMS,
                          np.asarray(probs), u_min)


def test_a_split_label_counts_the_units_of_its_node():
    assert _support([0] * 6 + [1] * 5, [0.1, 0.1]) == {(0, 7): 11, (1, 7): 11}


def test_shares_that_tell_the_leaves_apart_are_not_excused():
    assert _support([0] * 6 + [1] * 5, [0.12, 0.10]) == {}


def test_a_label_below_the_minimum_everywhere_is_not_excused():
    assert _support([0] * 5 + [1] * 4, [0.1, 0.1]) == {}


def test_a_leaf_with_enough_units_of_its_own_counts_itself():
    assert _support([0] * 12 + [1] * 3, [0.1, 0.1]) == {(1, 7): 15}
