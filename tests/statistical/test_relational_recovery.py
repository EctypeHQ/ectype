"""Relational recovery (M30): two- and three-level schemas with known parent -> child structure.

Ground truth: the order count depends on the customer segment (Poisson means 1 / 3 / 6), the
order amount depends on the customer's income (log-linear), and the number of items per order
depends on the order amount. Synthetic tables must have 100% referential integrity, the
child-count distribution within tolerance and the parent-child associations recovered.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.relational import (
    RelationalFingerprint,
    RelationalGenerator,
    RelationalProfiler,
    RelationalSchema,
    Relationship,
    validate_relational,
)
from ectype.relational.fit import child_counts, child_means, spearman

SEG_RATE = {"basic": 1.0, "plus": 3.0, "premium": 6.0}


def make_tables(n: int = 800, seed: int = 3) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    seg = rng.choice(list(SEG_RATE), size=n, p=[0.5, 0.3, 0.2])
    income = np.exp(rng.normal(10.5, 0.5, n))
    signup = rng.integers(0, 1000, n)
    customers = pl.DataFrame({"customer_id": np.arange(1, n + 1), "segment": seg,
                              "income": np.round(income, 2), "signup_day": signup})
    k = rng.poisson([SEG_RATE[s] for s in seg])
    cid = np.repeat(np.arange(1, n + 1), k)
    m = cid.size
    amount = np.exp(0.8 * (np.log(income)[cid - 1] - 10.5) + rng.normal(3.5, 0.4, m))
    orders = pl.DataFrame({"order_id": np.arange(1, m + 1), "customer_id": cid,
                           "amount": np.round(amount, 2),
                           "order_day": signup[cid - 1] + rng.gamma(2.0, 30.0, m).astype(int),
                           "channel": rng.choice(["web", "store"], size=m, p=[0.6, 0.4])})
    ki = 1 + rng.poisson(np.clip(amount / 40.0, 0.2, 6.0))
    oid = np.repeat(np.arange(1, m + 1), ki)
    items = pl.DataFrame({"item_id": np.arange(1, oid.size + 1), "order_id": oid,
                          "qty": rng.integers(1, 5, oid.size),
                          "price": np.round(amount[oid - 1] / ki[oid - 1]
                                            * rng.uniform(0.7, 1.3, oid.size), 2)})
    return {"customers": customers, "orders": orders, "items": items}


C_O = Relationship(parent="customers", parent_key="customer_id", child="orders",
                   child_fk="customer_id")
O_I = Relationship(parent="orders", parent_key="order_id", child="items", child_fk="order_id")


@pytest.fixture(scope="module")
def data() -> dict[str, pl.DataFrame]:
    return make_tables()


@pytest.fixture(scope="module")
def rfp3(data: dict[str, pl.DataFrame]) -> RelationalFingerprint:
    schema = RelationalSchema(tables={"customers": "customer_id", "orders": "order_id",
                                      "items": "item_id"}, relationships=[C_O, O_I])
    return RelationalProfiler(schema, seed=0, cross_constraints=[
        {"child": "orders", "expression": "order_day >= parent.signup_day"}]).fit(data)


def _segment_means(customers: pl.DataFrame, orders: pl.DataFrame) -> dict[str, float]:
    n = child_counts(customers["customer_id"], orders["customer_id"])
    df = customers.with_columns(pl.Series("n", n))
    return dict(df.group_by("segment").agg(pl.col("n").mean()).iter_rows())


def _income_amount(customers: pl.DataFrame, orders: pl.DataFrame) -> float:
    from ectype.fingerprint.schema import ColumnSchema

    col = ColumnSchema(name="amount", logical_type="continuous", physical_dtype="Float64")
    mean = child_means(customers["customer_id"], orders, "customer_id", {"amount": col})
    return spearman(customers["income"].to_numpy(), mean["amount"])


def test_two_level_recovery(data: dict[str, pl.DataFrame]) -> None:
    schema = RelationalSchema(tables={"customers": "customer_id", "orders": "order_id"},
                              relationships=[C_O])
    two = {k: data[k] for k in ("customers", "orders")}
    rfp = RelationalProfiler(schema, seed=1).fit(two)
    syn = RelationalGenerator(rfp).generate(n_root=2000, seed=21)
    rep = validate_relational(rfp, syn, per_table=False)
    print(rep.summary())
    assert rep.referential_integrity == 1.0
    assert rep.relational_passed, rep.summary()
    cnt = rep.counts[0]
    assert cnt.relative <= 0.15
    assert abs(cnt.synthetic_mean - cnt.stored_mean) / cnt.stored_mean < 0.1

    # segment -> count: per-segment mean counts within 15% of the truth and ordered
    true_m = _segment_means(two["customers"], two["orders"])
    syn_m = _segment_means(syn["customers"], syn["orders"])
    assert syn_m["basic"] < syn_m["plus"] < syn_m["premium"]
    for s, v in true_m.items():
        assert abs(syn_m[s] - v) / v < 0.15, (s, syn_m[s], v)
    eta = next(a for a in rep.associations
               if a.parent_column == "segment" and a.aggregate == "count")
    assert eta.error < 0.1

    # income -> mean order amount: Spearman within 0.1 of the truth
    truth = _income_amount(two["customers"], two["orders"])
    got = _income_amount(syn["customers"], syn["orders"])
    assert truth > 0.6
    assert abs(got - truth) < 0.1, (got, truth)


def test_three_level_recovery(rfp3: RelationalFingerprint,
                              data: dict[str, pl.DataFrame]) -> None:
    gen = RelationalGenerator(rfp3)
    syn = gen.generate(n_root=1500, seed=5)
    # the declared ``order_day >= parent.signup_day`` is kept like a confirmed ordering
    # (ADR-0031): the child rows still violating it after the rejection rounds take the
    # parent's value (13 of 3,636 at this seed; a customer whose signup day is among the m - 1
    # latest is generated as for the m-th, so its orders may come before it)
    diag = gen.last_diagnostics["orders"]
    assert diag["cross_constraint_rows_set"] <= 0.005 * diag["child_rows"], diag
    rep = validate_relational(rfp3, syn, per_table=True)
    print(rep.summary())
    assert rep.referential_integrity == 1.0
    assert len(rep.integrity) == 2 and all(r.passed for r in rep.integrity)
    assert all(c.relative <= 0.15 for c in rep.counts), [c.to_dict() for c in rep.counts]
    assert all(a.passed for a in rep.associations), rep.summary()
    assert all(c.passed for c in rep.cross_constraints)
    for name, tr in rep.tables.items():
        assert tr.structural_passed, name
        assert not tr.hard_violations, name
    # order amount -> number of items (grandchild counts conditioned through the middle level)
    amt = next(a for a in rep.associations
               if a.parent_column == "amount" and a.aggregate == "count")
    assert amt.stored > 0.3 and amt.error < 0.1
    truth = _income_amount(data["customers"], data["orders"])
    assert abs(_income_amount(syn["customers"], syn["orders"]) - truth) < 0.1


def test_three_level_determinism_and_round_trip(rfp3: RelationalFingerprint, tmp_path) -> None:
    a = RelationalGenerator(rfp3).generate(n_root=300, seed=9)
    back = RelationalFingerprint.load(rfp3.save(tmp_path / "shop3.dfpr"))
    b = RelationalGenerator(back).generate(n_root=300, seed=9)
    for name in a:
        assert a[name].equals(b[name]), name
    items, orders = b["items"], b["orders"]
    assert items["order_id"].is_in(orders["order_id"].implode()).all()
    assert orders["customer_id"].is_in(b["customers"]["customer_id"].implode()).all()
