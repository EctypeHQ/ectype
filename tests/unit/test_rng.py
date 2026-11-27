"""Deterministic named random streams (ectype.rng)."""

from __future__ import annotations

import numpy as np

from ectype.rng import stream


def test_named_streams_are_stable_and_distinct():
    a = stream(42, "marginal", "age").random(4)
    np.testing.assert_array_equal(a, stream(42, "marginal", "age").random(4))
    assert not np.array_equal(a, stream(42, "marginal", "income").random(4))
    assert not np.array_equal(a, stream(43, "marginal", "age").random(4))


def test_root_seedsequence_matches_int_seed():
    np.testing.assert_array_equal(stream(np.random.SeedSequence(7), "x").random(3),
                                  stream(7, "x").random(3))


def test_spawned_seedsequence_children_give_distinct_streams():
    """Review finding 12: the spawn key must not be dropped."""
    c0, c1 = np.random.SeedSequence(123).spawn(2)
    a, b = stream(c0, "x").random(3), stream(c1, "x").random(3)
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(a, stream(c0, "x").random(3))
    # child 0 is not confused with the root sequence's stream ("x" keyed at index 0)
    assert not np.array_equal(a, stream(123, "x").random(3))
