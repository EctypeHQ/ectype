"""Values held by fewer than ``m`` rows do not choose an entity group's anchor (ADR-0031, R4;
``profiling.entity``: the anchor among the coarse attributes and the tie-breaks read the
number of distinct values, readings 120 and 133).

Of the attributes a key determines with at most 64 values, the one with the most values was
the anchor, counted with the rare values: one row with a new value of the second attribute
made it the anchor in place of the first (both 4 values otherwise). Now, under a minimum
above 1, the values left with ``m - 1`` rows taken away are counted. All values are
fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import resolve_policy
from ectype.profiling.entity import plan_entities
from ectype.profiling.structural import profile_structure

N, K = 6000, 150
CATS = {"shop_street": {"logical_type": "categorical"}}


def _shops(k: int, planted: bool, extra_zones: int = 0) -> pl.DataFrame:
    """Orders that repeat a shop: its street, a tier of 4 values and a zone of 4 values
    (one per shop); ``k`` rows whose zone is a new value each (plant) or their shop's zone
    (control); ``extra_zones`` shops with a fifth and further zone of their own (counter)."""
    rng = np.random.default_rng(0)
    pop = np.random.default_rng(99)
    street = np.array([f"{i} road {pop.integers(1, 900)}" for i in range(K)])
    tier = np.array([f"T{i % 4}" for i in range(K)])
    zone = np.array([f"Z{(i // 4) % 4}" for i in range(K)], dtype=object)
    for j in range(extra_zones):
        zone[j] = f"Y{j}"
    w = 1.0 / np.arange(1, K + 1) ** 0.8
    shop = rng.choice(K, N, p=w / w.sum())
    zones = zone[shop].copy()
    if planted:
        for j in range(k):
            zones[j] = f"N{j}"
    return pl.DataFrame({"shop": [f"{7 * s:06d}" for s in shop], "shop_street": street[shop],
                         "shop_tier": tier[shop], "shop_zone": zones.tolist(),
                         "x": rng.normal(size=N)})


def _anchors(policy: str, df: pl.DataFrame) -> dict:
    plan = plan_entities(df, profile_structure(df, policy=policy, overrides=CATS),
                         resolve_policy(policy))
    return {k: v for k, v in plan.anchors.items()}


@pytest.mark.parametrize(("policy", "k"), [("standard", 1), ("standard", 9), ("strict", 1),
                                           ("strict", 19)])
def test_k_rows_of_new_values_leave_the_anchor(policy, k):
    """``k`` rows with new zone values store the anchor the control has."""
    a, b = _anchors(policy, _shops(k, True)), _anchors(policy, _shops(k, False))
    assert b
    assert a == b


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_zones_of_many_rows_choose_the_anchor(policy):
    """Counter-test: 2 more zones held by whole shops (many rows each) make the zone the
    anchor (6 values against 4)."""
    base = _anchors(policy, _shops(0, False))
    more = _anchors(policy, _shops(0, False, extra_zones=2))
    assert base != more


def test_research_counts_every_value():
    """Under ``research`` one row with a new zone value moves the anchor, as released."""
    assert _anchors("research", _shops(1, True)) != _anchors("research", _shops(1, False))
