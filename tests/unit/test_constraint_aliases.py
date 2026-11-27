"""Readable aliases of constraint ids (``ectype.fingerprint.aliases``)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.cli import main
from ectype.errors import ConstraintError
from ectype.fingerprint.aliases import alias_for, constraint_aliases, resolve_constraint_id


def _c(cid: str, expression: str, description: str = "") -> dict:
    return {"id": cid, "expression": expression, "evidence": {"description": description}}


@pytest.mark.parametrize("expression,description,alias", [
    ("start <= end", "", "start_le_end"),
    ("qty < total", "", "qty_lt_total"),
    ("discount <= 0.25", "", "discount_le_0_25"),
    ("abs(total - price * qty) <= 0.01", "total == price * qty", "total_eq_price_times_qty"),
    ("channel == 'store' implies discount <= 0.2", "",
     "channel_eq_store_implies_discount_le_0_2"),
    ("`order date` >= '2020-01-01'", "", "order_date_ge_2020_01_01"),
    ("true", "zip -> city", "zip_determines_city"),
    ("true", "order id is unique", "order_id_unique"),
])
def test_alias_reads_as_the_rule(expression, description, alias):
    assert alias_for(_c("c_0123456789ab", expression, description)) == alias


def test_a_chosen_id_is_its_own_alias():
    assert alias_for(_c("max_discount", "discount <= 0.25")) == "max_discount"
    assert alias_for(_c("user_3", "discount <= 0.25")) == "discount_le_0_25"


def test_ties_are_broken_by_stored_id_and_never_collide():
    cons = [
        _c("user_2", "a <= b"),
        _c("c_bbbbbbbbbbbb", "a <= b"),
        _c("c_aaaaaaaaaaaa", "`a` <= `b`"),
        _c("a_le_b_2", "x > 0"),                 # a chosen id that a tie suffix would take
        _c("user_1", "`a b` < c"),
        _c("c_cccccccccccc", "a_b < c"),
    ]
    aliases = constraint_aliases(cons)
    assert aliases == {
        "c_aaaaaaaaaaaa": "a_le_b",                # first stored id of the tie
        "c_bbbbbbbbbbbb": "a_le_b_3",              # a_le_b_2 is someone's stored id
        "user_2": "a_le_b_4",
        "a_le_b_2": "a_le_b_2",
        "c_cccccccccccc": "a_b_lt_c",
        "user_1": "a_b_lt_c_2",
    }
    assert len(set(aliases.values())) == len(cons)
    # the same set in another order gives the same aliases (confirming moves a suggestion)
    assert constraint_aliases(list(reversed(cons))) == aliases
    assert resolve_constraint_id(cons, "a_le_b_4") == "user_2"
    assert resolve_constraint_id(cons, "user_2") == "user_2"
    assert resolve_constraint_id(cons, "nope") is None


@pytest.fixture(scope="module")
def fp_path(tmp_path_factory):
    rng = np.random.default_rng(5)
    n = 2000
    price = np.round(rng.uniform(1, 50, n), 2)
    qty = rng.integers(1, 10, n)
    df = pl.DataFrame({"price": price, "qty": qty, "total": np.round(price * qty, 2),
                       "discount": np.round(rng.uniform(0, 0.25, n), 3)})
    fp = ectype.fit(df, name="shop", constraints=["discount <= 0.25"])
    path = tmp_path_factory.mktemp("alias") / "shop.dfp"
    fp.save(path)
    return path


def test_stored_ids_are_unchanged(fp_path):
    fp = ectype.load(str(fp_path))
    c = fp.manifest.constraints
    assert [x.id for x in c.confirmed] == ["user_1"]
    assert all(s.id.startswith("c_") for s in c.suggested)
    assert fp.constraint_aliases()["user_1"] == "discount_le_0_25"


def test_python_confirm_by_alias(fp_path):
    fp = ectype.load(str(fp_path))
    sid = fp.constraint_id("price_le_total")
    assert sid.startswith("c_")
    by_alias = fp.confirm_constraint("price_le_total")
    by_id = fp.confirm_constraint(sid)
    assert by_alias.content_hash() == by_id.content_hash()
    assert by_alias.manifest.constraints.confirmed[-1].id == sid
    assert by_alias.constraint_aliases()[sid] == "price_le_total"
    with pytest.raises(ConstraintError, match="alias"):
        fp.confirm_constraint("price_le_nothing")


def test_cli_lists_aliases_and_confirms_by_alias(fp_path, tmp_path, capsys):
    assert main(["constraints", str(fp_path), "--list"]) == 0
    out = capsys.readouterr().out
    assert "discount_le_0_25" in out and "(user_1)" in out and "price_le_total" in out
    target = tmp_path / "confirmed.dfp"
    assert main(["constraints", str(fp_path), "--confirm", "price_le_total",
                 "-o", str(target)]) == 0
    confirmed = ectype.load(str(target)).manifest.constraints.confirmed
    assert confirmed[-1].expression == "price <= total"


def test_report_and_validation_show_aliases(fp_path):
    fp = ectype.load(str(fp_path))
    html = ectype.report(fp).to_html_string()
    assert "price_le_total" in html
    bad = ectype.Generator(fp).generate(500, seed=1).with_columns(pl.lit(0.9).alias("discount"))
    rep = ectype.validate(fp, bad, include_multivariate=False)
    assert "hard constraint discount_le_0_25 (user_1) violated" in rep.summary()
    assert rep.failure_reasons()[0].startswith("hard constraint user_1 violated")  # JSON as before
