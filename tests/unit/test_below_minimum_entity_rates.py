"""The exception rates an entity group stores in its diagnostics read the stored count of the
exceptions (ADR-0031, R6; ``profiling.entity._Edge.record`` and the near misses of
``plan_entities``, readings 122 and 128).

``exception_rate`` was the exact exceptions over the rows with a key, coarsened, so ``k`` rows
more that break a shop's street moved it (0.0035 against 0.0037 at 21 / 22 of 6,000 rows).
Now, under a minimum above 1, it is the share of the stored count of the exceptions, as the
column notes already quote it (``tolerance.note``). All values are fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import resolve_policy
from ectype.profiling.entity import plan_entities
from ectype.profiling.structural import profile_structure

CATS = {"shop_street": {"logical_type": "categorical"}}


def _shops(dirty: int, n: int = 6000, k: int = 150) -> pl.DataFrame:
    """Orders that repeat a shop (code, street, tier); the first row of ``dirty`` different
    shops holds another shop's street (one stray row per shop: every shop stays consistent
    on its own)."""
    rng = np.random.default_rng(0)
    pop = np.random.default_rng(99)
    street = np.array([f"{i} road {pop.integers(1, 900)}" for i in range(k)])
    tier = pop.choice(["gold", "silver", "bronze"], k)
    w = 1.0 / np.arange(1, k + 1) ** 0.8
    shop = rng.choice(k, n, p=w / w.sum())
    streets = street[shop].copy()
    first = {}
    for i, s in enumerate(shop.tolist()):
        first.setdefault(s, i)
    for s in sorted(first)[:dirty]:
        streets[first[s]] = street[(s + 1) % k]
    return pl.DataFrame({"shop": [f"{7 * s:06d}" for s in shop], "shop_street": streets,
                         "shop_tier": tier[shop], "x": rng.normal(size=n)})


def _rates(policy: str, df: pl.DataFrame) -> list:
    pol = resolve_policy(policy)
    cols = profile_structure(df, policy=policy, overrides=CATS)
    plan = plan_entities(df, cols, pol)
    out = [(a["attribute"], a["exception_rate"], a["shuffled_exception_rate"],
            a["consistent_keys"]) for t in plan.diagnostics.get("applied", [])
           for a in t.get("attributes", [])]
    out += [(r["key"], r["attribute"], r["exception_rate"])
            for r in plan.diagnostics.get("not_selected", []) if "exception_rate" in r]
    return out


#: (policy, k, exceptions of the control): both counts stored as one multiple of m
CASES = [("standard", 1, 21), ("standard", 9, 15), ("strict", 1, 30), ("strict", 19, 30)]


@pytest.mark.parametrize(("policy", "k", "e"), CASES)
def test_k_more_stray_rows_store_the_same_exception_rate(policy, k, e):
    """``k`` more rows that break the shop's street store the rates that ``e`` do."""
    a, b = _rates(policy, _shops(e + k)), _rates(policy, _shops(e))
    assert a and a == b


#: above the dirty limit (120 of 6,000 rows): the edge is refused and reported as a near miss
NEAR_CASES = [("standard", 1, 135), ("standard", 9, 135), ("strict", 1, 130),
              ("strict", 19, 130)]


@pytest.mark.parametrize(("policy", "k", "e"), NEAR_CASES)
def test_k_more_stray_rows_store_the_same_near_miss(policy, k, e):
    """A refused edge's near miss quotes the rate ``e`` rows store, also with ``k`` more."""
    a, b = _rates(policy, _shops(e + k)), _rates(policy, _shops(e))
    assert any(len(r) == 3 for r in b)
    assert a == b


def test_research_quotes_the_exact_rate():
    """Under ``research`` the exact exceptions are read, as released."""
    assert _rates("research", _shops(22)) != _rates("research", _shops(21))
