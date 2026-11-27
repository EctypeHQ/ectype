from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
import pytest

from ectype.authoring import AuthoringError, FingerprintBuilder, build_from_spec
from ectype.errors import ScenarioError
from ectype.fingerprint.core import Fingerprint
from ectype.generation.generator import Generator
from ectype.validation.validator import validate

N_REF = 4000
N_GEN = 20000


def _builder() -> FingerprintBuilder:
    return (FingerprintBuilder("customers")
            .numeric("income", dist="lognormal", mu=10.0, sigma=0.5)
            .numeric("age", dist="normal", mean=45, sd=10)
            .numeric("orders", dist="poisson", lam=3)
            .numeric("tenure", dist="gamma", shape=2.0, scale=3.0, decimals=1)
            .categorical("segment", probs={"a": 0.5, "b": 0.3, "c": 0.2})
            .boolean("vip", p=0.1)
            .datetime("joined", dt.date(2020, 1, 1), dt.date(2023, 12, 31))
            .identifier("customer_id")
            .correlation("income", "tenure", 0.6)
            .constraint("orders >= 0")
            .derived("income_k", "income / 1000")
            .missing("age", 0.1))


@pytest.fixture(scope="module")
def fp() -> Fingerprint:
    return _builder().build(policy="standard", n_reference=N_REF, seed=0)


@pytest.fixture(scope="module")
def out(fp) -> pl.DataFrame:
    return Generator(fp).generate(N_GEN, seed=11)


def test_generated_statistics_match_stated_targets(out):
    assert out.columns == ["income", "age", "orders", "tenure", "segment", "vip", "joined",
                           "customer_id", "income_k"]
    inc = out["income"].to_numpy()
    assert inc.mean() == pytest.approx(math.exp(10 + 0.125), rel=0.02)
    assert float(out["age"].mean()) == pytest.approx(45, abs=0.3)
    assert float(out["age"].drop_nulls().std()) == pytest.approx(10, rel=0.03)
    assert out["age"].null_count() / N_GEN == pytest.approx(0.1, abs=0.01)
    assert out["income"].null_count() == 0
    assert float(out["orders"].mean()) == pytest.approx(3.0, abs=0.06)
    assert out["orders"].dtype == pl.Int64
    assert float(out["tenure"].mean()) == pytest.approx(6.0, rel=0.03)
    freq = out["segment"].value_counts(normalize=True)
    got = dict(zip(freq["segment"], freq["proportion"]))
    for lab, p in {"a": 0.5, "b": 0.3, "c": 0.2}.items():
        assert got[lab] == pytest.approx(p, abs=0.015)
    assert float(out["vip"].mean()) == pytest.approx(0.1, abs=0.01)
    assert out["joined"].dtype == pl.Date
    assert out["joined"].min() >= dt.date(2020, 1, 1)
    assert out["joined"].max() <= dt.date(2023, 12, 31)
    rho = out.select(pl.corr("income", "tenure", method="spearman")).item()
    assert rho == pytest.approx(0.6, abs=0.03)
    rho0 = out.select(pl.corr("income", "age", method="spearman")).item()
    assert abs(rho0) < 0.03
    np.testing.assert_allclose(out["income_k"].to_numpy(), inc / 1000)
    assert out["customer_id"].n_unique() == N_GEN


def test_marked_authored_and_targets_from_reference(fp, out):
    cfg = fp.manifest.provenance.config
    assert cfg["mode"] == "schema_driven"
    assert cfg["spec"]["name"] == "customers"
    src = fp.manifest.diagnostics["targets_source"]
    assert src["kind"] == "generated_sample" and src["n"] == N_REF
    assert fp.manifest.targets.n_calibration > 0 and fp.manifest.targets.n_sealed > 0
    assert fp.manifest.model.joint.kind == "gaussian_copula"
    assert fp.manifest.model.missingness["age"].params["rate"] == 0.1
    rep = validate(fp, out)
    assert rep.sealed.n > 0
    assert rep.sealed.pass_rate >= 0.9


def test_build_from_spec_matches_builder(fp):
    spec = _builder().to_spec()
    spec["build"] = {"policy": "standard", "n_reference": N_REF, "seed": 0}
    same = build_from_spec(spec)
    assert same.content_hash() == fp.content_hash()


def test_dict_spec_forms():
    spec = {
        "name": "mini",
        "columns": {"x": {"type": "numeric", "dist": "normal", "params": {"mu": 1, "sigma": 2}},
                    "y": {"type": "numeric", "dist": "uniform", "low": 0, "high": 10},
                    "ts": {"type": "datetime", "start": "2021-01-01T00:00:00",
                           "end": "2021-06-01T00:00:00"},
                    "g": {"type": "categorical", "probs": {"u": 0.25, "v": 0.75}}},
        "correlations": [["x", "y", 0.5, "latent"]],
        "derived": {"z": "x + y"},
        "missing": {"g": 0.05},
    }
    f = build_from_spec(spec, n_reference=1000, seed=3)
    assert f.manifest.column("ts").physical_dtype.startswith("Datetime")
    df = Generator(f).generate(3000, seed=1)
    assert df["ts"].dtype == pl.Datetime("us")
    assert float(df["x"].mean()) == pytest.approx(1.0, abs=0.15)
    assert df["g"].null_count() / 3000 == pytest.approx(0.05, abs=0.015)
    np.testing.assert_allclose(df["z"].to_numpy(), (df["x"] + df["y"]).to_numpy())


def test_contradictory_correlations_name_the_pairs():
    b = (FingerprintBuilder("bad")
         .numeric("a", dist="normal", mu=0, sigma=1)
         .numeric("b", dist="normal", mu=0, sigma=1)
         .numeric("c", dist="normal", mu=0, sigma=1)
         .correlation("a", "b", 0.9).correlation("b", "c", 0.9).correlation("a", "c", -0.9))
    with pytest.raises(AuthoringError) as ei:
        b.build(n_reference=500)
    msg = str(ei.value)
    assert "not positive definite" in msg
    for pair in ("(a, b)", "(b, c)", "(a, c)"):
        assert pair in msg
    assert isinstance(ei.value, ScenarioError)


@pytest.mark.parametrize("make, match", [
    (lambda b: b.numeric("x", dist="weibull", k=1), "unknown distribution"),
    (lambda b: b.numeric("x", dist="normal", mu=0, sigma=-1), "must be > 0"),
    (lambda b: b.numeric("x", dist="normal", mu=0), "needs parameters"),
    (lambda b: b.numeric("x", dist="normal", mu=0, sigma=1, nu=3), "no parameter"),
    (lambda b: b.categorical("x", probs={"a": 0.5, "b": 0.2}), "sum to"),
    (lambda b: b.boolean("x", p=1.5), r"\[0, 1\]"),
    (lambda b: b.datetime("x", "2021-01-01", "2020-01-01"), "after start"),
    (lambda b: b.numeric("x", dist="normal", mu=0, sigma=1).missing("x", 1.0), r"\[0, 1\)"),
    (lambda b: b.numeric("x", dist="normal", mu=0, sigma=1).correlation("x", "q", 0.1),
     "not a modeled column"),
    (lambda b: b.numeric("x", dist="normal", mu=0, sigma=1).numeric("y", dist="normal", mu=0,
                                                                     sigma=1)
     .correlation("x", "y", 1.0), "strictly inside"),
    (lambda b: b.numeric("x", dist="normal", mu=0, sigma=1).numeric("x", dist="normal", mu=0,
                                                                     sigma=1), "twice"),
])
def test_invalid_specs(make, match):
    with pytest.raises(AuthoringError, match=match):
        make(FingerprintBuilder("bad"))


def test_invalid_expression_reports_constraint():
    b = (FingerprintBuilder("bad").numeric("x", dist="normal", mu=0, sigma=1)
         .constraint("missing_col > 0"))
    with pytest.raises(AuthoringError, match="user_1"):
        b.build(n_reference=500)


def test_authored_round_trip(fp, tmp_path):
    p = fp.save(tmp_path / "authored.dfp")
    back = Fingerprint.load(p)
    assert back.content_hash() == fp.content_hash()
    assert back.manifest.provenance.config["mode"] == "schema_driven"
    assert Generator(back).generate(400, seed=5).equals(Generator(fp).generate(400, seed=5))


def test_hybrid_authored_then_mutated(fp):
    from ectype.scenarios import mutate

    r = mutate(fp, mean_multiplier={"income": 1.1}, n_sample=3000)
    assert r.checks["mean_multiplier[income]"]["within_tolerance"]
    assert r.fingerprint.manifest.provenance.config["mode"] == "schema_driven"
    assert r.fingerprint.manifest.provenance.lineage[-1]["op"] == "mutate"


# -- computed columns without float noise ----------------------------------------------------

_SHOP = {"name": "shop", "columns": [
    {"name": "price", "type": "numeric", "dist": "uniform", "low": 1, "high": 50, "decimals": 2},
    {"name": "quantity", "type": "numeric", "dist": "poisson", "lam": 3},
    {"name": "weight", "type": "numeric", "dist": "uniform", "low": 0, "high": 5},
]}


def _shop(derived) -> pl.DataFrame:
    fp = build_from_spec({**_SHOP, "derived": derived})
    return Generator(fp).generate(3000, seed=1)


def test_computed_column_has_the_decimals_of_its_exact_result():
    df = _shop({"total": "price * quantity", "plus_fee": "price + 0.5",
                "fee_share": "price * 0.125"})
    for col, dec in (("total", 2), ("plus_fee", 2), ("fee_share", 5)):
        values = df[col].drop_nulls().to_list()
        assert all(float(f"{v:.{dec}f}") == v for v in values), col
    # what the old engine wrote, with float noise in many rows (19.31 * 3 = 57.92999999999999)
    raw = (df["price"] * df["quantity"]).to_list()
    noisy = [r != float(f"{r:.2f}") for r in raw]
    assert any(noisy)
    # a product that was already exact is unchanged
    total = df["total"].to_list()
    assert all(t == r for t, r, n in zip(total, raw, noisy) if not n)


def test_computed_column_left_alone_without_bounded_decimals():
    fp = build_from_spec({**_SHOP, "derived": {"unit": "price / quantity", "w2": "weight * 2",
                                               "n2": "quantity * 2",
                                               "r": "round(price * quantity, 1)"}})
    exprs = {d.column: d.expression for d in fp.manifest.model.derived}
    assert exprs == {"unit": "price / quantity", "w2": "weight * 2", "n2": "quantity * 2",
                     "r": "round(price * quantity, 1)"}


def test_computed_column_decimals_can_be_given():
    fp = build_from_spec({**_SHOP, "derived": [
        {"column": "w1", "expression": "weight * 2", "decimals": 1}]})
    assert fp.manifest.model.derived[0].expression == "round(weight * 2, 1)"
    with pytest.raises(AuthoringError, match="decimals"):
        build_from_spec({**_SHOP, "derived": [
            {"column": "w1", "expression": "weight * 2", "decimals": -1}]})
