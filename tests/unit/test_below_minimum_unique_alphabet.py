"""The uniqueness suggestion's alphabet takes no character from fewer than ``m`` values
(ADR-0031, R2; ``profiling.constraints._unique``).

The birthday bound of a text key read the alphabet of every character in the first 1,000
values: one key with a new character (an upper-case letter among lower-case keys) raised the
span from 26^3 to 27^3 and moved the stored chance probability. Under a minimum above 1 every
value is read and a character counts when at least ``m`` values hold it. All values are
fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import POLICIES, assert_plant_is_control, fit, ks, minimum

N = 2_000
_L = np.array(list("abcdefghijklmnopqrstuvwxyz"))


def _keys(k: int, letter: str) -> pl.DataFrame:
    """``N`` distinct 3-letter lower-case keys (room 17,576: the birthday bound is evidence)
    whose first letter is a to y; ``k`` of the first ones start with ``letter`` instead ("Z"
    or "z", which no other key starts with, so the keys stay distinct)."""
    r = np.random.default_rng(31)
    codes = r.permutation(25 * 26 * 26)[:N]
    keys = [_L[c // 676] + _L[(c // 26) % 26] + _L[c % 26] for c in codes]
    for i in range(k):
        keys[i] = letter + keys[i][1:]
    return pl.DataFrame({"key": keys, "x": np.random.default_rng(3).normal(0, 1, N)})


def _unique(fp) -> list:
    return [s.model_dump() for s in fp.manifest.constraints.suggested if s.family == "unique"]


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
def test_a_few_keys_with_a_new_character_leave_the_uniqueness_suggestion(policy, k):
    """``k`` keys with "Z" store what ``k`` keys with "z" store, the suggestion included."""
    fc = assert_plant_is_control(policy, _keys(k, "Z"), _keys(k, "z"))
    assert len(_unique(fc)) == 1


@pytest.mark.parametrize("policy", POLICIES)
def test_2m_keys_with_a_new_character_widen_the_alphabet(policy):
    """At least ``m`` keys (here ``2 m``) with "Z" change the suggestion (counter-test)."""
    m = minimum(policy)
    assert _unique(fit(policy, _keys(2 * m, "Z"))) != _unique(fit(policy, _keys(2 * m, "z")))
