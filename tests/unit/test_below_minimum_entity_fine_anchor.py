"""(value, key) pairs held by fewer than ``m`` rows do not choose an entity group's fine
anchor (ADR-0031, R2; ``profiling.entity``: ``keys_per_value`` and the fine anchor choice,
readings 125 and 134).

Where no attribute of a key has at most 64 values, the chain copula's anchor is the attribute
of at most 255 values whose value is shared by the fewest keys (``keys_per_value``), counted
over every (value, key) pair: one row of a shop written with another town added a pair, and
the town (4 shops a town) lost the anchor to the area (4 shops an area as well, after it in
the column order). Now, under a minimum above 1, only pairs held by at least ``m`` rows count,
and only their rows are averaged. All values are fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import count_minimum, resolve_policy
from ectype.profiling.entity import CHAIN_ANCHOR_LEVELS, plan_entities
from ectype.profiling.structural import profile_structure

N, K = 40_000, 400
CATS = {"shop_town": {"logical_type": "categorical"},
        "shop_area": {"logical_type": "categorical"}}


def _shops(k: int, planted: bool) -> pl.DataFrame:
    """Orders that repeat a shop (about 100 rows each, every pair well above ``m`` rows),
    its town (``i % 100``) and its area (``i // 4``): 100 values each, 4 shops each, so
    both are shared by exactly 4 keys and the town (first in the column order) is the
    anchor. ``k`` rows of shop 0 give the next town (plant: one pair of ``k`` rows) or their
    own (control)."""
    rng = np.random.default_rng(0)
    shop = rng.integers(0, K, N)
    town = shop % 100
    if planted:
        rows = np.flatnonzero(shop == 0)[:k]
        town = town.copy()
        town[rows] = 1
    return pl.DataFrame({"shop": [f"{7 * s:06d}" for s in shop],
                         "shop_town": [f"T{t:03d}" for t in town],
                         "shop_area": [f"A{a:03d}" for a in shop // 4],
                         "x": rng.normal(size=N)})


def _anchors(policy: str, df: pl.DataFrame) -> dict:
    plan = plan_entities(df, profile_structure(df, policy=policy, overrides=CATS),
                         resolve_policy(policy), anchor_levels=CHAIN_ANCHOR_LEVELS)
    return dict(plan.anchors)


@pytest.mark.parametrize(("policy", "k"), [("standard", 1), ("standard", 9), ("strict", 1),
                                           ("strict", 19)])
def test_a_pair_of_k_rows_leaves_the_fine_anchor(policy, k):
    """``k`` rows of a shop written with another town store the anchor the control has (the
    town)."""
    a, b = _anchors(policy, _shops(k, True)), _anchors(policy, _shops(k, False))
    assert b == {"shop": "shop_town"}
    assert a == b


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_pair_of_2m_rows_chooses_the_fine_anchor(policy):
    """Counter-test: ``2 m`` such rows are a pair of their own: the town is shared by more
    keys than the area, which becomes the anchor."""
    m = count_minimum(resolve_policy(policy))
    assert _anchors(policy, _shops(2 * m, True)) == {"shop": "shop_area"}


def test_research_counts_a_pair_of_one_row():
    """Under ``research`` one such row moves the anchor, as released."""
    assert _anchors("research", _shops(0, False)) == {"shop": "shop_town"}
    assert _anchors("research", _shops(1, True)) == {"shop": "shop_area"}
