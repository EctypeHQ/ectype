"""Entity groups (ADR-0013): detection, planning, tables and the step after decoding."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.errors import FingerprintError, ProfilingError
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import EntitySpec
from ectype.profiling.entity import (
    ANCHOR_MAX_LEVELS,
    MAX_DIRTY,
    MAX_EXCEPTIONS,
    MIN_CONSISTENT_KEYS,
    MIN_KEYS,
    EntityEncoder,
    EntityTable,
    _Attribute,
    array_refs,
    check_entities,
    plan_entities,
)
from ectype.profiling.structural import profile_structure

STANDARD = resolve_policy("standard")
SUPPORT = STANDARD.min_category_support


def _shops(n: int = 6000, k: int = 150, seed: int = 0, *, dirty: float = 0.0,
           empty: float = 0.0) -> pl.DataFrame:
    """Orders that repeat a shop: its code, its street, its tier and its opening year."""
    rng = np.random.default_rng(seed)
    pop = np.random.default_rng(99)
    street = np.array([f"{i} road {pop.integers(1, 900)}" for i in range(k)])
    tier = pop.choice(["gold", "silver", "bronze"], k)
    opened = 1000 + 3 * np.arange(k)                 # a whole number, one per shop
    w = 1.0 / np.arange(1, k + 1) ** 0.8
    shop = rng.choice(k, n, p=w / w.sum())
    df = pl.DataFrame({
        "shop": [f"{7 * s:06d}" for s in shop],        # a zero-padded code: always a category
        "shop_street": street[shop],
        "shop_tier": tier[shop],
        "shop_opened": opened[shop],
        "basket": np.round(rng.gamma(2.0, 20.0, n), 2),
        "channel": rng.choice(["web", "store", "phone"], n),
    })
    if dirty:
        wrong = pl.Series(rng.random(n) < dirty)
        df = df.with_columns(pl.when(wrong).then(pl.Series(street[rng.integers(0, k, n)]))
                             .otherwise(pl.col("shop_street")).alias("shop_street"))
    if empty:
        gone = pl.Series(rng.random(n) < empty)
        df = df.with_columns([pl.when(gone).then(None).otherwise(pl.col(c)).alias(c)
                              for c in ("shop", "shop_street", "shop_tier", "shop_opened")])
    return df


CATS = {"shop_street": {"logical_type": "categorical"}}


def _plan(df: pl.DataFrame, **kw):
    overrides = kw.pop("overrides", CATS if "shop_street" in df.columns else None)
    cols = profile_structure(df, policy="standard", overrides=overrides)
    return plan_entities(df, cols, STANDARD, **kw), cols


def _groups(plan) -> dict[str, list[str]]:
    return {t.key: [a.column for a in t.attributes] for t in plan.tables}


# -- detection -------------------------------------------------------------------------------


def test_a_repeated_entity_is_found_with_all_its_attributes():
    plan, _ = _plan(_shops())
    assert _groups(plan) == {"shop": ["shop_street", "shop_opened"]}
    assert plan.anchors == {"shop": "shop_tier"}          # the one with few values is followed
    assert plan.attributes == ["shop_street", "shop_opened"]
    assert set(plan.notes) == {"shop_street", "shop_tier", "shop_opened"}
    assert plan.notes["shop_tier"].startswith("anchor of")
    assert plan.diagnostics["applied"][0]["source"] == "detected"
    assert plan.diagnostics["applied"][0]["anchor"]["attribute"] == "shop_tier"


def test_a_few_dirty_rows_are_tolerated_and_counted():
    # 0.3% of 6,000 rows, 18: at least the policy minimum (fewer would be none, ADR-0031)
    plan, _ = _plan(_shops(dirty=0.003))
    assert "shop_street" in _groups(plan)["shop"]
    assert "hold another value" in plan.notes["shop_street"]
    rec = next(a for a in plan.diagnostics["applied"][0]["attributes"]
               if a["attribute"] == "shop_street")
    assert 0 < rec["exception_rate"] <= MAX_EXCEPTIONS
    assert rec["rows_changed"] > 0


def test_more_dirt_than_the_limit_is_not_a_function_and_is_reported():
    plan, _ = _plan(_shops(dirty=0.035))
    assert "shop_street" not in _groups(plan).get("shop", [])
    near = [r for r in plan.diagnostics["not_selected"]
            if (r["key"], r["attribute"]) == ("shop", "shop_street")]
    assert near and near[0]["exception_rate"] > MAX_DIRTY
    assert "more than 2%" in near[0]["reason"]


def _directory(n: int = 12_000, k: int = 150, seed: int = 0, *, shared: float = 0.0,
               leak: float = 0.0) -> pl.DataFrame:
    """Jobs that name a firm (a zero-padded code) and its phone. ``shared``: that share of
    the firms give a neighbour's number on a third of their rows (one switchboard for two
    firms). ``leak``: every row of every firm holds some other number with that
    probability."""
    rng = np.random.default_rng(seed)
    firm = rng.integers(0, k, n)
    phone = np.where((firm < shared * k) & (rng.random(n) < 0.33), firm + k // 2, firm)
    if leak:
        phone = np.where(rng.random(n) < leak, rng.integers(0, k, n), phone)
    return pl.DataFrame({"firm": [f"{f:05d}" for f in firm],
                         "firm_phone": [f"555-{p:04d}" for p in phone],
                         "x": rng.normal(size=n)})


PHONE = {"firm_phone": {"logical_type": "categorical", "role": "feature"}}


@pytest.mark.parametrize("policy", ["research", "standard", "strict"])
def test_dirt_confined_to_a_few_keys_is_tolerated_up_to_two_percent(policy):
    """A few firms that share a switchboard: more rows than the stray-row tolerance, but
    nearly every firm is consistent on its own."""
    df = _directory(shared=0.05)
    cols = profile_structure(df, policy=policy, overrides=PHONE)
    plan = plan_entities(df, cols, resolve_policy(policy))
    assert _groups(plan) == {"firm": ["firm_phone"]}
    rec = plan.diagnostics["applied"][0]["attributes"][0]
    assert MAX_EXCEPTIONS < rec["exception_rate"] <= MAX_DIRTY
    if policy == "research":
        assert MIN_CONSISTENT_KEYS <= rec["consistent_keys"] < 1.0
    else:
        # decision F2: the 8 firms that share a switchboard are fewer than m inconsistent keys
        assert rec["consistent_keys"] == 1.0
    # the table holds the own number of every firm, also of the firms that share one
    table = plan.tables[0]
    assert dict(zip(table.keys.tolist(), table.attributes[0].values.tolist())) == {
        f"{f:05d}": f"555-{f:04d}" for f in range(150)}
    assert "hold another value" in plan.notes["firm_phone"]


def test_a_relationship_that_leaks_in_most_keys_is_not_a_group():
    """The same share of rows off their key's value, spread over every firm: a statistical
    relationship, not an entity table with a few ambiguous entries."""
    df = _directory(k=40, leak=0.013)
    plan, _ = _plan(df, overrides=PHONE)
    assert not plan
    near = {(r["key"], r["attribute"]): r for r in plan.diagnostics["not_selected"]}
    rec = near["firm", "firm_phone"]
    assert MAX_EXCEPTIONS < rec["exception_rate"] <= MAX_DIRTY
    assert "not confined to a few keys" in rec["reason"]
    # and too many ambiguous firms are no function either
    assert not _plan(_directory(shared=0.3), overrides=PHONE)[0]


def test_a_key_that_is_empty_where_the_attribute_is_filled_does_not_own_it():
    """Two parties per row. The second is named on one row in ten, and is then the first:
    on those rows it determines the first party exactly, and that is no group."""
    rng = np.random.default_rng(0)
    n, k = 20_000, 150
    firm = rng.integers(0, k, n)
    present = rng.random(n) < 0.6
    same = present & (rng.random(n) < 0.15)
    first = pl.Series([f"{f:05d}" if ok else None for f, ok in zip(firm, present)])
    town = pl.Series([f"town{f % 70}x{f}" if ok else None for f, ok in zip(firm, present)])
    second = pl.Series([f"A{f:05d}" if ok else None for f, ok in zip(firm, same)])
    df = pl.DataFrame({"agent": second, "firm": first, "firm_town": town,
                       "x": rng.normal(size=n)})
    over = {"agent": {"logical_type": "categorical"},
            "firm_town": {"logical_type": "categorical"}}
    plan, _ = _plan(df, overrides=over)
    assert _groups(plan) == {"firm": ["firm_town"]}        # not agent -> firm, agent -> town
    assert plan.tables[0].attributes[0].missing_state == 2   # no firm, no town
    # where the second party is the only one named, it may own what is filled with it
    alone = df.with_columns(pl.Series("agent_desk", [None if a is None else f"desk{a[-2:]}{a}"
                                                     for a in second]))
    plan, _ = _plan(alone, overrides={**over, "agent_desk": {"logical_type": "categorical"}})
    assert _groups(plan) == {"firm": ["firm_town"], "agent": ["agent_desk"]}


def test_the_finer_of_two_columns_that_almost_determine_each_other_is_the_key():
    """Two branches share a name; each has its own street. The name comes first in the table
    and covers as many rows, but its table would get fewer rows right."""
    rng = np.random.default_rng(0)
    n, k = 12_000, 150
    branch = rng.integers(0, k, n)
    name = np.where(branch < 6, branch // 2, branch)          # three names shared by two
    df = pl.DataFrame({"label": [f"Branch {b:04d}" for b in name],
                       "street": [f"{b} high street" for b in branch],
                       "town": [f"town{b % 70}x{b}" for b in branch],
                       "x": rng.normal(size=n)})
    over = {c: {"logical_type": "categorical"} for c in ("label", "street", "town")}
    plan, _ = _plan(df, overrides=over)
    assert _groups(plan) == {"street": ["label", "town"]}


def test_a_nearly_constant_column_is_not_an_attribute():
    df = _shops().sort("shop")
    flag = np.zeros(df.height, dtype=np.int64)
    flag[:12] = 1                      # 12 rows of one shop: a function of anything
    plan, _ = _plan(df.with_columns(pl.Series("flagged", flag).cast(pl.String)))
    assert "flagged" not in {*plan.attributes, *plan.anchors.values()}


def test_too_few_keys_are_left_to_the_conditional_tables():
    plan, _ = _plan(_shops(k=MIN_KEYS - 6))
    assert not plan and plan.attributes == [] and plan.anchors == {}


def test_keys_that_cover_too_few_rows_are_no_group():
    """Most rows hold a key seen fewer times than the support minimum."""
    rng = np.random.default_rng(0)
    n, k = 6000, 2400
    code = np.r_[rng.integers(0, 60, 2000), rng.integers(60, k, n - 2000)]
    df = pl.DataFrame({"unit": [f"U{c:05d}" for c in code],
                       "unit_zone": [f"z{c % 17}" for c in code],
                       "x": rng.normal(size=n)})
    plan, _ = _plan(df, overrides={"unit": {"logical_type": "categorical"}})
    assert not plan


def test_unrelated_columns_and_measurements_are_never_attributes():
    plan, _ = _plan(_shops())
    taking_part = {*plan.attributes, *plan.anchors.values()}
    assert "channel" not in taking_part and "basket" not in taking_part


def test_off_and_confirmed_detect_nothing():
    df = _shops()
    assert not _plan(df, mode="off")[0]
    assert not _plan(df, mode="confirmed")[0]
    assert _plan(df, mode="off", declared={"shop": ["shop_street"]})[0].tables == []


def test_a_declared_group_is_used_as_stated():
    df = _shops(k=20, dirty=0.03)                     # too few keys and too dirty to detect
    assert not _plan(df)[0]
    plan, _ = _plan(df, mode="confirmed", declared={"shop": ["shop_street", "shop_opened"]})
    # (with 20 shops both columns have few values: one of them is the anchor)
    assert {*plan.attributes, *plan.anchors.values()} == {"shop_street", "shop_opened"}
    assert list(_groups(plan)) == ["shop"] and plan.tables[0].source == "declared"
    both, _ = _plan(_shops(), mode="auto", declared={"shop": ["shop_street"]})
    assert set(_groups(both)["shop"]) == {"shop_street", "shop_opened"}
    assert both.anchors == {"shop": "shop_tier"}


def test_declared_groups_are_checked():
    df = _shops()
    for declared, match in (
            ({"nope": ["shop_street"]}, "unknown column"),
            ({"basket": ["shop_street"]}, "must be a categorical"),
            ({"shop": []}, "no attributes"),
            ({"shop": ["shop"]}, "it is the key"),
            ({"shop": ["shop_tier"], "shop_street": ["shop_tier"]}, "more than one key"),
            ({"shop": ["shop_street"], "shop_street": ["shop"]}, "cycle")):
        with pytest.raises(ProfilingError, match=match):
            _plan(df, mode="confirmed", declared=declared)
    # a measured number may be declared as an attribute of a key that is not personal
    # (ADR-0023; it was refused as "not a whole number" before)
    plan, _ = _plan(df, mode="confirmed", declared={"shop": ["basket"]})
    assert _groups(plan) == {"shop": ["basket"]}


def test_excluded_columns_take_no_part():
    plan, _ = _plan(_shops(), exclude=["shop_opened"])
    assert _groups(plan) == {"shop": ["shop_street"]}
    assert not _plan(_shops(), exclude=["shop", "shop_street"])[0]


# -- planning --------------------------------------------------------------------------------


def _registry(n: int = 8000, k: int = 200, seed: int = 0, *, reg_empty: float = 0.0,
              swap: bool = False) -> pl.DataFrame:
    """A firm named by two columns that determine each other, and its town."""
    rng = np.random.default_rng(seed)
    firm = rng.integers(0, k, n)
    cols = {"firm_label": [f"Firm {f:04d} Ltd" for f in firm],
            "firm_reg": [f"{90_000 + 3 * f:07d}" for f in firm]}
    if swap:
        cols = dict(reversed(list(cols.items())))
    df = pl.DataFrame({**cols, "town": [f"town{f % 23}" for f in firm],
                       "x": rng.normal(size=n)})
    if reg_empty:                                    # some firms have no number at all
        none = pl.Series(firm < reg_empty * k)
        df = df.with_columns(pl.when(none).then(None).otherwise(pl.col("firm_reg"))
                             .alias("firm_reg"))
    return df


CAT = {"firm_label": {"logical_type": "categorical"},
       "firm_reg": {"logical_type": "categorical"}}


def test_of_two_columns_that_determine_each_other_the_first_is_the_key():
    plan, _ = _plan(_registry(), overrides=CAT)
    assert _groups(plan) == {"firm_label": ["firm_reg"]}
    assert plan.anchors == {"firm_label": "town"}
    plan, _ = _plan(_registry(swap=True), overrides=CAT)
    assert _groups(plan) == {"firm_reg": ["firm_label"]}


def test_the_column_with_fewer_empty_cells_is_the_key():
    plan, _ = _plan(_registry(swap=True, reg_empty=0.2), overrides=CAT)
    assert _groups(plan) == {"firm_label": ["firm_reg"]}


def _places(n: int = 30_000, seed: int = 0, n_city: int = 120) -> pl.DataFrame:
    """zip -> city -> state, with rare ZIP codes whose city is common."""
    rng = np.random.default_rng(seed)
    n_zip, n_state = 3000, 35
    city_of = np.random.default_rng(5).integers(0, n_city, n_zip)
    state_of = np.arange(n_city) % n_state
    w = 1.0 / np.arange(1, n_zip + 1) ** 1.3
    z = rng.choice(n_zip, n, p=w / w.sum())
    return pl.DataFrame({
        "zip": [f"{10_000 + 7 * v:05d}" for v in z],
        "city": [f"city{c:03d}" for c in city_of[z]],
        "state": [f"S{s:02d}" for s in state_of[city_of[z]]],
        "x": rng.normal(size=n),
    })


def test_a_chain_is_looked_up_link_by_link_and_its_coarse_end_is_the_anchor():
    df = _places()
    plan, _ = _plan(df)
    assert _groups(plan) == {"zip": ["city"]}
    assert plan.anchors == {"zip": "state"}            # followed by the root key, not by city
    # without an anchor (more states than an anchor may have) the chain is two groups
    wide = _places(n_city=400).with_columns(
        (pl.col("state") + "-" + pl.col("city").str.slice(4, 2)).alias("state"))
    assert wide["state"].n_unique() > ANCHOR_MAX_LEVELS
    plan, _ = _plan(wide)
    assert _groups(plan) == {"zip": ["city"], "city": ["state"]}
    assert [t.key for t in plan.tables] == ["zip", "city"]       # a key before its attributes
    assert plan.anchors == {}
    # a rare ZIP has no entry; its row still gets the state of its city
    counts = wide.group_by("zip").len()
    rare = counts.filter(pl.col("len") < SUPPORT)["zip"]
    assert rare.len() > 100
    assert not set(plan.tables[0].keys.tolist()) & set(rare.to_list())
    scrambled = wide.with_columns(pl.col("state").shuffle(seed=1))
    out = scrambled
    for table in plan.tables:
        out = table.apply(out)
    fixed = out.join(counts, on="zip").filter(pl.col("len") < SUPPORT)
    truth = wide.join(counts, on="zip").filter(pl.col("len") < SUPPORT)
    known = set(plan.tables[1].keys.tolist())
    agree = [(a == b) for a, b, c in zip(fixed["state"], truth["state"], fixed["city"])
             if c in known]
    assert len(agree) > 500 and all(agree)


def test_several_keys_in_one_table_get_a_group_each():
    a, b = _shops(seed=1), _registry(n=6000, seed=2)
    df = a.hstack(b.select("firm_label", "firm_reg", "town"))
    plan, _ = _plan(df, overrides={**CATS, **CAT})
    groups = _groups(plan)
    assert groups["shop"] == ["shop_street", "shop_opened"]
    assert groups["firm_label"] == ["firm_reg"]
    assert plan.anchors == {"shop": "shop_tier", "firm_label": "town"}


# -- tables and disclosure -------------------------------------------------------------------


def test_every_stored_tuple_is_backed_by_the_support_minimum():
    df = _shops(dirty=0.003)
    plan, _ = _plan(df)
    table = plan.tables[0]
    counts = dict(df.group_by("shop").len().iter_rows())
    assert all(counts[k] >= SUPPORT for k in table.keys.tolist())
    members = [*table.attributes, table.anchor]
    for i, key in enumerate(table.keys.tolist()):
        rows = df.filter(pl.col("shop") == key)
        agree = pl.lit(True)
        for attr in members:
            if attr.state[i] == 1:
                value = attr.values[i]
                pair = rows.filter(pl.col(attr.column).cast(pl.String) == value).height
                assert pair >= SUPPORT, (key, attr.column)
                agree = agree & (pl.col(attr.column).cast(pl.String) == value)
        assert rows.filter(agree).height >= SUPPORT, key
    rare = [k for k, c in counts.items() if c < SUPPORT]
    assert rare and not set(rare) & set(table.keys.tolist())


def test_a_key_whose_rows_disagree_has_no_entry_for_that_attribute():
    df = _shops(n=6000, k=100)
    top = df["shop"].value_counts(sort=True)["shop"][0]
    # 24 rows of the top shop, eight on each of three streets: none has the support
    mine = df.filter(pl.col("shop") == top).head(24).with_columns(
        pl.Series("shop_street", ["1 a street", "2 b street", "3 c street"] * 8))
    few = df.filter(pl.col("shop") != top).vstack(mine)
    plan, _ = _plan(few, mode="confirmed", declared={"shop": ["shop_street", "shop_opened"]})
    table = plan.tables[0]
    i = table.keys.tolist().index(top)
    street, opened = table.attributes
    assert street.state[i] == 0
    assert opened.state[i] == 1
    out = table.apply(few)
    assert out.filter(pl.col("shop") == top)["shop_street"].n_unique() == 3   # left as it was


def test_rows_without_a_key_get_one_entry_when_they_agree():
    df = _shops(empty=0.3)
    plan, _ = _plan(df)
    table = plan.tables[0]
    for attr in table.attributes:
        assert attr.missing_state == 2                 # empty key -> empty attribute
    filled = df.with_columns(pl.col("shop_street").fill_null("somewhere"),
                             pl.col("shop_opened").fill_null(1999))
    out = table.apply(filled)
    assert out["shop_street"].null_count() == df["shop"].null_count()
    assert out.filter(pl.col("shop").is_null())["shop_opened"].null_count() == \
        df["shop"].null_count()


def test_apply_overwrites_served_rows_and_keeps_the_others_in_their_dtype():
    df = _shops(n=3000, k=400)                         # many shops below the support minimum
    plan, _ = _plan(df, mode="confirmed", declared={"shop": ["shop_street", "shop_opened"]})
    table = plan.tables[0]
    counts = df.join(df.group_by("shop").len(), on="shop", maintain_order="left")["len"]
    served = (counts >= SUPPORT).to_numpy()
    assert 0.2 < served.mean() < 0.95
    wrong = df.with_columns(pl.lit("nowhere").alias("shop_street"),
                            pl.lit(1066).cast(pl.Int64).alias("shop_opened"))
    out = table.apply(wrong)
    assert out.schema == df.schema
    assert out.filter(pl.Series(served)).equals(df.filter(pl.Series(served)))
    rest = out.filter(pl.Series(~served))
    assert set(rest["shop_street"].to_list()) == {"nowhere"}
    assert set(rest["shop_opened"].to_list()) == {1066}
    assert table.apply(out).equals(out)                # idempotent
    # labels come back as the kind the decoded column has
    as_text = table.apply(wrong.with_columns(pl.col("shop_opened").cast(pl.String)))
    assert as_text["shop_opened"].dtype == pl.String
    assert as_text.filter(pl.Series(served))["shop_opened"].cast(pl.Int64).to_list() == \
        df.filter(pl.Series(served))["shop_opened"].to_list()
    flags = pl.DataFrame({"k": ["a", "b", "c"], "f": [True, True, True]})
    t = EntityTable("k", np.array(["a", "b"]), [_Attribute(
        "f", np.array(["False", ""]), np.array([1, 2], dtype=np.int8))])
    assert t.apply(flags)["f"].to_list() == [False, None, True]


# -- the anchor ------------------------------------------------------------------------------


def _weights(df: pl.DataFrame, key: str) -> dict[str, float]:
    counts = df.group_by(key).len()
    kept = counts.filter(pl.col("len") >= SUPPORT)
    out = {k: c / df.height for k, c in kept.iter_rows()}
    pooled = counts.filter(pl.col("len") < SUPPORT)["len"].sum()
    if pooled:
        out["__other__"] = pooled / df.height
    return out


def test_the_key_follows_the_anchor():
    df = _shops(n=8000, k=400)
    plan, _ = _plan(df)
    table = plan.tables[0]
    assert table.anchor is not None and table.anchor.column == "shop_tier"
    weights = _weights(df, "shop")
    # rows as a model might generate them: the key of one shop, the tier of another
    rng = np.random.default_rng(3)
    kept = [k for k in weights if k != "__other__"]
    mixed = df.with_columns(pl.Series("shop", rng.choice(kept + ["__other__"], df.height)))
    before = table.disagreeing(mixed)
    assert 0.4 < before.mean() < 0.8
    out = table.reconcile(mixed, weights, rng.random(df.height))
    assert not table.disagreeing(out).any()
    assert out["shop_tier"].to_list() == mixed["shop_tier"].to_list()      # never touched
    untouched = ~before
    assert out.filter(pl.Series(untouched))["shop"].to_list() == \
        mixed.filter(pl.Series(untouched))["shop"].to_list()
    # the new keys follow the frequencies of the keys of that tier
    tier_of = dict(zip(table.keys.tolist(), table.anchor.values.tolist()))
    moved = out.filter(pl.Series(before) & (pl.col("shop") != "__other__"))
    assert all(tier_of[k] == t for k, t in zip(moved["shop"], moved["shop_tier"]))
    gold = moved.filter(pl.col("shop_tier") == "gold")["shop"].value_counts(sort=True)
    best = max((k for k in kept if tier_of.get(k) == "gold"), key=lambda k: weights[k])
    assert gold["shop"][0] == best
    # a row on a kept key stays on a kept key: the pooled share is the model's
    assert (out["shop"] == "__other__").sum() == (mixed["shop"] == "__other__").sum()
    # the same numbers give the same rows
    again = table.reconcile(mixed, weights, np.random.default_rng(3).random(df.height))
    assert again.equals(table.reconcile(mixed, weights,
                                        np.random.default_rng(3).random(df.height)))


def test_an_anchor_value_no_key_has_sends_the_row_to_the_pooled_key():
    df = _shops(n=8000, k=400)
    plan, _ = _plan(df)
    table = plan.tables[0]
    key = table.keys.tolist()[0]
    tier = table.anchor.values[0]
    odd = pl.DataFrame({"shop": [key, key, None, "__other__"],
                        "shop_tier": ["platinum", None, "platinum", "platinum"]})
    out = table.reconcile(odd, {key: 0.5, "__other__": 0.5}, np.array([0.1, 0.9, 0.5, 0.5]))
    # an empty anchor says nothing about the entity: the key stays and fills it in
    assert out["shop"].to_list() == ["__other__", key, None, "__other__"]
    assert out["shop_tier"].to_list() == ["platinum", tier, "platinum", "platinum"]
    kept = table.reconcile(odd, {key: 1.0}, np.array([0.1, 0.9, 0.5, 0.5]))
    assert kept["shop"].to_list() == odd["shop"].to_list()      # no pooled level to go to


def test_rows_without_a_key_have_the_anchor_such_rows_have():
    df = _shops(n=8000, k=150, empty=0.3)              # no shop: no street, no tier
    plan, _ = _plan(df)
    table = plan.tables[0]
    assert table.anchor.column == "shop_tier" and table.anchor.missing_state == 2
    key = table.keys.tolist()[0]
    tier = table.anchor.values[0]
    rows = pl.DataFrame({"shop": [None, None, key, key],
                         "shop_tier": ["gold", None, None, tier]})
    out = table.reconcile(rows, {key: 1.0}, np.full(4, 0.5))
    assert out["shop_tier"].to_list() == [None, None, tier, tier]
    assert out["shop"].to_list() == rows["shop"].to_list()
    store = ArrayStore()
    again = EntityTable.from_spec(plan.specs(store)[0], store)
    assert again.anchor.missing_state == 2
    assert again.reconcile(rows, {key: 1.0}, np.full(4, 0.5)).equals(out)


class _Base:
    """A stand-in for the encoder beneath: decodes to a fixed frame."""

    def __init__(self, frame: pl.DataFrame, weights: dict[str, float]) -> None:
        self.frame = frame
        self.columns = frame.columns
        self.latent_columns = frame.columns
        self.conditional_parents: dict[str, str] = {}
        self.missing_rates: dict[str, float] = {}
        self.missing_columns: list[str] = []
        marginal = type("M", (), {"labels": np.array(list(weights)),
                                  "probs": np.array(list(weights.values()))})()
        self.marginals = {"shop": marginal}

    def decode(self, z, rng=None):
        return self.frame.head(len(z))


def test_the_encoder_view_reconciles_then_looks_up_and_is_deterministic():
    df = _shops(n=8000, k=400)
    plan, _ = _plan(df)
    weights = _weights(df, "shop")
    rng = np.random.default_rng(3)
    kept = [k for k in weights if k != "__other__"]
    mixed = df.with_columns(pl.Series("shop", rng.choice(kept, df.height)))
    view = plan.view(_Base(mixed, weights))
    assert isinstance(view, EntityEncoder) and view.columns == mixed.columns
    z = np.zeros((df.height, 1))
    out = view.decode(z, np.random.default_rng(7))
    assert out.columns == mixed.columns and out.schema == mixed.schema
    truth = df.unique(subset="shop").select("shop", "shop_street", "shop_tier", "shop_opened")
    joined = out.filter(pl.col("shop") != "__other__").join(truth, on="shop", suffix="_true")
    for col in ("shop_street", "shop_tier", "shop_opened"):
        assert (joined[col] == joined[f"{col}_true"]).all(), col
    assert out.equals(view.decode(z, np.random.default_rng(7)))
    assert not out.equals(view.decode(z, np.random.default_rng(8)))
    assert view.complete(out).equals(out)              # nothing left to do, nothing random
    assert plan_entities(df, [], STANDARD, mode="off").view("base") == "base"


# -- specs ------------------------------------------------------------------------------------


def test_tables_round_trip_through_the_array_store():
    df = _shops(empty=0.1)
    plan, _ = _plan(df)
    store = ArrayStore()
    specs = plan.specs(store)
    assert set(array_refs(specs)) <= set(store.as_dict())
    again = [EntityTable.from_spec(EntitySpec.model_validate(s.model_dump(mode="json")), store)
             for s in specs]
    scrambled = df.with_columns(pl.col("shop_street").shuffle(seed=1),
                                pl.col("shop_tier").shuffle(seed=2))
    u = np.random.default_rng(0).random(df.height)
    weights = _weights(df.filter(pl.col("shop").is_not_null()), "shop")
    a = plan.tables[0].apply(plan.tables[0].reconcile(scrambled, weights, u))
    b = again[0].apply(again[0].reconcile(scrambled, weights, u))
    assert a.equals(b)
    short = store.put("short", np.zeros(3, dtype=np.int8))
    with pytest.raises(FingerprintError, match="does not match its keys"):
        EntityTable.from_spec(specs[0].model_copy(update={"attributes": [
            specs[0].attributes[0].model_copy(update={"state": short})]}), store)


def test_check_entities_names_what_is_wrong():
    df = _shops()
    plan, cols = _plan(df)
    spec = plan.specs(ArrayStore())[0]
    schemas = {c.name: c for c in cols}
    decoded = list(df.columns)
    assert check_entities([spec], schemas, decoded) == []
    problems = check_entities([spec.model_copy(update={"method": "magic"})], schemas, decoded)
    assert any("unknown method" in p for p in problems)
    problems = check_entities([spec], schemas, ["basket"])
    assert any("the key is not a column decoding generates" in p for p in problems)
    assert any("'shop_street' is not a column decoding generates" in p for p in problems)
    problems = check_entities([spec, spec], schemas, decoded)
    assert any("looked up more than once" in p for p in problems)
    lonely = spec.model_copy(update={"attributes": [], "anchor": None})
    assert any("no attributes" in p for p in check_entities([lonely], schemas, decoded))
    nested = spec.model_copy(update={"key": "shop_street", "attributes": []})
    problems = check_entities([spec, nested], schemas, decoded)
    assert any("cannot follow an anchor" in p for p in problems)
    own = spec.model_copy(update={"key": "shop_tier"})
    assert any("its own key" in p for p in check_entities([own], schemas, decoded))


# -- rows without an entry -------------------------------------------------------------------


def test_a_row_without_an_entry_cannot_carry_the_value_of_an_entity_that_has_one():
    df = _shops(n=3000, k=400)                         # many shops below the support minimum
    df = df.with_columns((pl.col("shop").cast(pl.Int64) % 3 == 0).alias("shop_open"))
    plan, _ = _plan(df)
    table = plan.tables[0]
    assert table.anchor.column == "shop_tier"
    street = next(a for a in table.attributes if a.column == "shop_street")
    flag = next(a for a in table.attributes if a.column == "shop_open")
    number = next(a for a in table.attributes if a.column == "shop_opened")
    # the streets of the shops without an entry are all rare: their rest is the pooled level
    assert street.rest_levels.tolist() == ["__other__"] and street.rest_probs.tolist() == [1.0]
    assert sorted(flag.rest_levels.tolist()) == ["False", "True"]
    assert abs(float(flag.rest_probs.sum()) + flag.rest_null - 1.0) < 1e-6
    assert number.rest_levels is None                  # a number has no pooled level
    assert table.rest_columns() == ["shop_street", "shop_open"]
    # generated rows of pooled shops that carry the street of a shop with an entry
    n = 500
    known = street.values[street.state == 1]
    rows = pl.DataFrame({
        "shop": ["__other__"] * n,
        "shop_street": [known[i % known.size] for i in range(n)],
        "shop_tier": ["gold"] * n,
        "shop_opened": [1234] * n,
        "shop_open": [True] * n,
    })
    rng = np.random.default_rng(0)
    uniforms = {c: rng.random(n) for c in table.rest_columns()}
    out = table.apply(rows, uniforms)
    assert set(out["shop_street"].to_list()) == {"__other__"}
    assert out["shop_open"].to_list() == [True] * n    # a value pooled shops do have: kept
    assert out["shop_opened"].to_list() == [1234] * n
    assert out.schema == rows.schema
    # without uniform numbers nothing is drawn (the idempotent path)
    assert table.apply(rows).equals(rows)
    # a value no pooled shop has is drawn from the rest, in its shares
    odd = rows.with_columns(pl.lit("__other__").alias("shop_street"),
                            pl.lit(None, dtype=pl.Boolean).alias("shop_open"))
    drawn = table.apply(odd, uniforms)["shop_open"]
    assert drawn.null_count() == 0
    share = dict(zip(flag.rest_levels.tolist(), flag.rest_probs.tolist()))["True"]
    assert abs(drawn.mean() - share) < 0.08


def test_the_rest_stands_for_the_support_minimum_and_survives_the_store():
    df = _shops(n=3000, k=400)
    df = df.with_columns((pl.col("shop").cast(pl.Int64) % 3 == 0).alias("shop_open"))
    plan, _ = _plan(df)
    table = plan.tables[0]
    counts = df.join(df.group_by("shop").len(), on="shop", maintain_order="left")
    unserved = counts.filter(pl.col("len") < SUPPORT)
    flag = next(a for a in table.attributes if a.column == "shop_open")
    for level, p in zip(flag.rest_levels.tolist(), flag.rest_probs.tolist()):
        held = unserved.filter(pl.col("shop_open").cast(pl.String) == level.lower()).height
        assert held >= SUPPORT
        assert abs(p - held / unserved.height) < 1e-4
    store = ArrayStore()
    again = EntityTable.from_spec(plan.specs(store)[0], store)
    other = next(a for a in again.attributes if a.column == "shop_open")
    assert other.rest_levels.tolist() == flag.rest_levels.tolist()
    assert other.rest_probs.tolist() == flag.rest_probs.tolist()
    assert next(a for a in again.attributes if a.column == "shop_opened").rest_levels is None
