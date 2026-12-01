"""Fewer than ``m`` stray rows do not make a key inconsistent or refuse the entry of the rows
without a key (ADR-0031, R1; ``profiling.entity`` ``edge`` and ``without_key``, readings 127
and 132).

A key was consistent on its own when at most ``max(1, 0.5% of its rows)`` rows held another
value than its usual one: two stray rows on a key of 60 rows made it inconsistent, and the
stored share of consistent keys moved (0.993 against 1.0). The rows without a key got a
stored entry when at most ``floor(0.5%)`` of them held another value: below 200 such rows one
stray row refused it. Now, under a minimum above 1: the entry of the rows without a key
allows the larger of that share and ``m - 1`` rows, and the usual value must hold at least
``m`` rows (the support side); a key keeps its released allowance, and the number of
inconsistent keys is a count, stored as ``stored_count(inconsistent keys, kept keys)``,
from which the share of consistent keys is formed, stored and decided (decisions F and F2,
2026-11-30). All values are fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import count_minimum, resolve_policy
from ectype.profiling.entity import plan_entities
from ectype.profiling.structural import profile_structure

CATS = {"shop_street": {"logical_type": "categorical"}}
#: a shop of about 60 rows (its own allowance: one stray row)
TARGET = 20


def _shops(base: int, on_target: int, spread: int, *, target: int = TARGET, n: int = 6000,
           k: int = 150, twice: int = 0) -> pl.DataFrame:
    """Orders that repeat a shop (code, street, tier). One stray row on each of ``base``
    shops (not the target), ``on_target`` stray rows on the target shop, one stray row
    on each of ``spread`` further shops, and two stray rows on each of ``twice`` further
    shops of 50 to 399 rows (each of them inconsistent on its own: its allowance is one
    row)."""
    rng = np.random.default_rng(0)
    pop = np.random.default_rng(99)
    street = np.array([f"{i} road {pop.integers(1, 900)}" for i in range(k)])
    tier = pop.choice(["gold", "silver", "bronze"], k)
    w = 1.0 / np.arange(1, k + 1) ** 0.8
    shop = rng.choice(k, n, p=w / w.sum())
    streets = street[shop].copy()
    rows: dict[int, list[int]] = {}
    for i, s in enumerate(shop.tolist()):
        rows.setdefault(s, []).append(i)
    others = [s for s in sorted(rows) if s != target]
    for s in others[:base] + others[base:base + spread]:
        streets[rows[s][0]] = street[(s + 1) % k]
    for i in rows[target][:on_target]:
        streets[i] = street[(target + 1) % k]
    used = set(others[:base + spread]) | {target}
    mid = [s for s in others if s not in used and 50 <= len(rows[s]) < 400]
    assert len(mid) >= twice
    for s in mid[:twice]:
        for i in rows[s][:2]:
            streets[i] = street[(s + 1) % k]
    return pl.DataFrame({"shop": [f"{7 * s:06d}" for s in shop], "shop_street": streets,
                         "shop_tier": tier[shop], "x": rng.normal(size=n)})


def _record(policy: str, df: pl.DataFrame) -> list:
    pol = resolve_policy(policy)
    plan = plan_entities(df, profile_structure(df, policy=policy, overrides=CATS), pol)
    return [(a["attribute"], a["exception_rate"], a["consistent_keys"], a.get("tolerance"))
            for t in plan.diagnostics.get("applied", []) for a in t.get("attributes", [])]


#: (policy, k, stray rows elsewhere): totals planted where both exception counts store one
#: multiple of m; at k = 1 the target already holds one stray row (two with the plant)
CASES = [("standard", 1, 20), ("standard", 9, 15), ("strict", 1, 30), ("strict", 19, 30)]


@pytest.mark.parametrize(("policy", "k", "base"), CASES)
def test_k_stray_rows_on_one_key_leave_it_consistent(policy, k, base):
    """``k`` stray rows on one key store what ``k`` stray rows on ``k`` keys do: the same
    share of consistent keys (and rate)."""
    s0 = 1 if k == 1 else 0
    plant = _shops(base, s0 + k, 0)
    control = _shops(base, s0, k)
    a, b = _record(policy, plant), _record(policy, control)
    assert a and a == b


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_2m_stray_rows_on_one_key_are_one_inconsistent_key(policy):
    """Counter-test: ``2 m`` stray rows on a key of about 150 rows (its usual value still held
    by most) make that key inconsistent; one inconsistent key is fewer than ``m`` keys and
    reads as none (decisions F and F2, 2026-11-30: the number of inconsistent keys is a count;
    this case asserted ``< 1.0`` under the per-key allowance it replaces)."""
    m = count_minimum(resolve_policy(policy))
    a = _record(policy, _shops(20, 2 * m, 0, target=5))
    assert a and a[0][2] == 1.0


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_m_inconsistent_keys_are_counted_and_m_minus_1_are_none(policy):
    """Decision F: the share of consistent keys is formed from ``stored_count(inconsistent
    keys, kept keys)``. ``m - 1`` keys with two stray rows each lie below the step (stored
    as none: share 1.0); ``m`` such keys lie on it (stored as ``m``: share below 1.0). 12,000
    rows keep the exceptions (``2 m``) within the stray limit, so the edge is accepted in
    both and its record is stored."""
    m = count_minimum(resolve_policy(policy))
    below = _record(policy, _shops(0, 0, 0, n=12000, twice=m - 1))
    at = _record(policy, _shops(0, 0, 0, n=12000, twice=m))
    assert below and below[0][2] == 1.0
    assert at and at[0][2] < 1.0


def test_research_counts_two_stray_rows_against_a_key():
    """Under ``research`` the released allowance (one row on a key of 60 rows)."""
    a = _record("research", _shops(20, 2, 0))
    assert a and a[0][2] < 1.0


# ----------------- the rows without a key (reading 132)

def _no_key(n_empty: int, k: int, planted: bool) -> pl.DataFrame:
    """The shops (with an opening year, so that the shop is the key) and ``n_empty`` further
    rows without a shop, street or year, all of tier "gold" but ``k`` of tier "silver"
    (plant) or "gold" too (control)."""
    df = _shops(0, 0, 0)
    codes = df["shop"].str.to_integer() // 7
    df = df.with_columns((1000 + 3 * codes).alias("shop_opened"))
    tiers = ["silver"] * k + ["gold"] * (n_empty - k) if planted else ["gold"] * n_empty
    extra = pl.DataFrame({
        "shop": pl.Series([None] * n_empty, dtype=pl.String),
        "shop_street": pl.Series([None] * n_empty, dtype=pl.String),
        "shop_tier": tiers,
        "x": np.random.default_rng(5).normal(size=n_empty),
        "shop_opened": pl.Series([None] * n_empty, dtype=df["shop_opened"].dtype)})
    return pl.concat([df, extra.select(df.columns)])


def _missing(policy: str, df: pl.DataFrame) -> list:
    pol = resolve_policy(policy)
    plan = plan_entities(df, profile_structure(df, policy=policy, overrides=CATS), pol)
    out = []
    for t in plan.tables:
        for a in [*t.attributes, *([t.anchor] if getattr(t, "anchor", None) else [])]:
            out.append((a.column, int(a.missing_state), a.missing_value))
    return out


@pytest.mark.parametrize(("policy", "k"), [("standard", 1), ("standard", 9), ("strict", 1),
                                           ("strict", 19)])
def test_k_stray_rows_without_a_key_leave_their_entry(policy, k):
    """150 rows without a key of tier "gold": ``k`` of them of tier "silver" store the entry
    that the 150 alike do."""
    a, b = _missing(policy, _no_key(150, k, True)), _missing(policy, _no_key(150, k, False))
    assert a and a == b
    assert any(v == "gold" for _, _, v in b)


def test_research_refuses_the_entry_for_one_stray_row():
    """Under ``research`` the released allowance (0 of 150 rows)."""
    a = _missing("research", _no_key(150, 1, True))
    assert a and not any(v == "gold" for _, _, v in a)
