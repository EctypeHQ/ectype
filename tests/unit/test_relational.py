"""Unit tests for the relational layer (M30): schema, inference, fit/generate, container."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import polars as pl
import pytest

from ectype.errors import (
    FingerprintError,
    GenerationError,
    IntegrityError,
    ProfilingError,
)
from ectype.relational import (
    CrossTableConstraint,
    RelationalFingerprint,
    RelationalGenerator,
    RelationalProfiler,
    RelationalSchema,
    Relationship,
    infer_relationships,
    validate_relational,
)
from ectype.relational.fit import (
    child_counts,
    correlation_ratio,
    mutual_information,
    rewrite_parent_refs,
    spearman,
)
from ectype.relational.generate import _ChildSampler


def make_shop(n: int = 300, seed: int = 1) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    seg = rng.choice(["basic", "plus", "premium"], size=n, p=[0.5, 0.3, 0.2])
    lam = np.select([seg == "basic", seg == "plus"], [1.0, 3.0], 6.0)
    income = np.exp(rng.normal(10.5, 0.5, n))
    signup = rng.integers(0, 1000, n)
    customers = pl.DataFrame({"customer_id": np.arange(1, n + 1), "segment": seg,
                              "income": np.round(income, 2), "signup_day": signup})
    k = rng.poisson(lam)
    cid = np.repeat(np.arange(1, n + 1), k)
    m = cid.size
    amount = np.exp(0.8 * (np.log(income)[cid - 1] - 10.5) + rng.normal(3.5, 0.4, m))
    orders = pl.DataFrame({"order_id": np.arange(1, m + 1), "customer_id": cid,
                           "amount": np.round(amount, 2),
                           "order_day": signup[cid - 1] + rng.gamma(2.0, 30.0, m).astype(int),
                           "channel": rng.choice(["web", "store"], size=m, p=[0.6, 0.4])})
    return {"customers": customers, "orders": orders}


SCHEMA = RelationalSchema(
    tables={"customers": "customer_id", "orders": "order_id"},
    relationships=[Relationship(parent="customers", parent_key="customer_id",
                                child="orders", child_fk="customer_id")])


@pytest.fixture(scope="module")
def shop() -> dict[str, pl.DataFrame]:
    return make_shop()


@pytest.fixture(scope="module")
def rfp(shop: dict[str, pl.DataFrame]) -> RelationalFingerprint:
    return RelationalProfiler(SCHEMA, seed=0, cross_constraints=[
        {"child": "orders", "expression": "order_day >= parent.signup_day"}]).fit(shop)


# -- schema ---------------------------------------------------------------------------------


def test_schema_validation_errors() -> None:
    with pytest.raises(ValueError, match="unknown table"):
        RelationalSchema(tables={"a": "id"}, relationships=[
            Relationship(parent="a", parent_key="id", child="b", child_fk="a_id")])
    with pytest.raises(ValueError, match="primary key"):
        RelationalSchema(tables={"a": "id", "b": "id"}, relationships=[
            Relationship(parent="a", parent_key="x", child="b", child_fk="a_id")])
    with pytest.raises(ValueError, match="cycle"):
        RelationalSchema(tables={"a": "id", "b": "id"}, relationships=[
            Relationship(parent="a", parent_key="id", child="b", child_fk="a_id"),
            Relationship(parent="b", parent_key="id", child="a", child_fk="b_id")])
    with pytest.raises(ValueError, match="invalid table name"):
        RelationalSchema(tables={"../x": "id"})
    with pytest.raises(ValueError, match="foreign key cannot"):
        RelationalSchema(tables={"a": "id", "b": "id"}, relationships=[
            Relationship(parent="a", parent_key="id", child="b", child_fk="id")])


def test_schema_graph_helpers() -> None:
    s = RelationalSchema(tables={"items": "item_id", "orders": "order_id", "c": "cid"},
                         relationships=[
                             Relationship(parent="orders", parent_key="order_id",
                                          child="items", child_fk="order_id"),
                             Relationship(parent="c", parent_key="cid", child="orders",
                                          child_fk="cid")])
    assert s.topological_order() == ["c", "orders", "items"]
    assert s.roots == ["c"]
    assert [r.child for r in s.children_of("orders")] == ["items"]


def test_check_tables_detects_bad_keys(shop: dict[str, pl.DataFrame]) -> None:
    bad = dict(shop)
    bad["customers"] = shop["customers"].with_columns(pl.lit(1).alias("customer_id"))
    with pytest.raises(ProfilingError, match="not unique"):
        SCHEMA.check_tables(bad)
    with pytest.raises(ProfilingError, match="missing"):
        SCHEMA.check_tables({"customers": shop["customers"]})


def test_infer_relationships(shop: dict[str, pl.DataFrame]) -> None:
    sugg = infer_relationships(shop)
    keys = [s.relationship.key for s in sugg]
    assert "customers.customer_id->orders.customer_id" in keys
    top = sugg[0]
    assert top.inclusion >= 0.99 and top.name_match == "same_name"
    assert any("values found" in e for e in top.evidence)
    # inclusion below threshold -> no suggestion
    broken = dict(shop)
    broken["orders"] = shop["orders"].with_columns((pl.col("customer_id") + 10_000)
                                                  .alias("customer_id"))
    assert not [s for s in infer_relationships(broken) if s.relationship.child == "orders"
                and s.relationship.child_fk == "customer_id"]


# -- statistics helpers ---------------------------------------------------------------------


def test_helpers() -> None:
    assert child_counts(pl.Series([1, 2, 3]), pl.Series([1, 1, 3, None])).tolist() == [2, 0, 1]
    x = np.arange(50.0)
    assert spearman(x, x ** 3) == pytest.approx(1.0)
    lab = np.array(["a"] * 30 + ["b"] * 30)
    assert correlation_ratio(lab, np.r_[np.zeros(30), np.ones(30)], 10) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    a = rng.integers(0, 5, 2000)
    assert mutual_information(a, a) > 1.0
    assert abs(mutual_information(a, rng.integers(0, 5, 2000))) < 0.01
    assert rewrite_parent_refs("d >= parent.x and `parent.y` > 0") == \
        "d >= `parent.x` and `parent.y` > 0"


# -- fit / generate -------------------------------------------------------------------------


def test_fit_structure(rfp: RelationalFingerprint) -> None:
    sec = rfp.section
    cust = rfp.fingerprints["customers"].manifest
    orders = rfp.fingerprints["orders"].manifest
    assert "__n_orders" in [c.name for c in cust.columns]
    roles = {c.name: c.role.value for c in orders.columns}
    assert roles["order_id"] == "identifier" and roles["customer_id"] == "excluded"
    fit = sec.relationships[0]
    helpers = [c.helper_column for c in fit.conditioning]
    assert "__parent_income" in helpers and len(helpers) <= 3
    assert all(h in roles for h in helpers)
    assert fit.count_strata is not None and fit.count_strata.column == "segment"
    assert cust.relational is not None and cust.relational.enabled
    assert sec.tables["orders"].foreign_keys == {"customer_id": "customers"}


def test_generate_integrity_and_schema(rfp: RelationalFingerprint,
                                       shop: dict[str, pl.DataFrame]) -> None:
    out = RelationalGenerator(rfp).generate(n_root=200, seed=7)
    assert out["customers"].height == 200
    for name, df in out.items():
        assert df.columns == shop[name].columns
        assert df.schema == shop[name].schema
        assert not [c for c in df.columns if c.startswith("__")]
    pk = out["customers"]["customer_id"]
    assert pk.n_unique() == pk.len()
    assert out["orders"]["order_id"].n_unique() == out["orders"].height
    assert out["orders"]["customer_id"].is_in(pk.implode()).all()
    # cross-table constraint enforced per child row
    j = out["orders"].join(out["customers"], on="customer_id")
    assert (j["order_day"] >= j["signup_day"]).all()
    rep = validate_relational(rfp, out, per_table=False)
    assert rep.referential_integrity == 1.0
    assert all(c.passed for c in rep.cross_constraints)
    d = rep.to_dict()
    assert d["referential_integrity"] == 1.0 and "Referential integrity" in rep.summary()


def test_generation_is_deterministic(rfp: RelationalFingerprint) -> None:
    a = RelationalGenerator(rfp).generate(n_root=150, seed=11)
    b = RelationalGenerator(rfp).generate(n_root=150, seed=11)
    c = RelationalGenerator(rfp).generate(n_root=150, seed=12)
    for name in a:
        assert a[name].equals(b[name])
    assert not a["orders"].equals(c["orders"])


def test_n_root_forms(rfp: RelationalFingerprint) -> None:
    g = RelationalGenerator(rfp)
    assert g.generate({"customers": 10}, seed=1)["customers"].height == 10
    assert g.generate(None, seed=1)["customers"].height == 300
    empty = g.generate(0, seed=1)
    assert empty["customers"].height == 0 and empty["orders"].height == 0
    with pytest.raises(ValueError, match="non-root"):
        g.generate({"orders": 5}, seed=1)


def test_conditional_sampler_matches_gaussian_conditioning(rfp: RelationalFingerprint) -> None:
    g = RelationalGenerator(rfp)
    s: _ChildSampler = g.samplers["orders"]
    assert s.p_idx.size >= 1 and s.c_idx.size >= 1
    zp = np.tile(np.full((1, s.p_idx.size), 1.5), (20_000, 1))
    z = s.sample_latent(zp, np.random.default_rng(0))
    assert np.allclose(z[:, s.p_idx], 1.5)
    r = np.asarray(g.generators["orders"].joint.corr)
    lat = list(g.generators["orders"].joint.columns)
    perm = [lat.index(c) for c in s.latent]
    r = r[np.ix_(perm, perm)]
    rpp = r[np.ix_(s.p_idx, s.p_idx)]
    rpc = r[np.ix_(s.p_idx, s.c_idx)]
    mean = (np.linalg.solve(rpp, rpc).T @ zp[0])
    assert np.allclose(z[:, s.c_idx].mean(axis=0), mean, atol=0.03)


def test_infeasible_cross_constraint_raises(shop: dict[str, pl.DataFrame]) -> None:
    rfp = RelationalProfiler(SCHEMA, seed=0, per_table_kwargs={
        "orders": {"suggest_constraints": False}}).fit(shop)
    rfp.section.cross_constraints.append(CrossTableConstraint(
        id="never", child="orders", expression="order_day < parent.signup_day - 100000"))
    rfp.fingerprints["orders"].manifest.generation.max_rejection_rounds = 3
    with pytest.raises(GenerationError, match="rejection rounds"):
        RelationalGenerator(rfp).generate(n_root=50, seed=1)


@pytest.mark.parametrize("op", [">=", ">", "<=", "<"])
def test_a_simple_cross_constraint_is_kept_like_a_confirmed_ordering(
        shop: dict[str, pl.DataFrame], op: str) -> None:
    """``child_col op parent.col``: rows still violating it after the rejection rounds take the
    parent's value (one step beyond it for a strict inequality), and the number of rows set so
    is in the generation's diagnostics, not in the file (ADR-0031, review item 8)."""
    rfp = RelationalProfiler(SCHEMA, seed=0, per_table_kwargs={
        "orders": {"suggest_constraints": False}}).fit(shop)
    rfp.section.cross_constraints.append(CrossTableConstraint(
        id="c", child="orders", expression=f"order_day {op} parent.signup_day"))
    rfp.fingerprints["orders"].manifest.generation.max_rejection_rounds = 1
    gen = RelationalGenerator(rfp)
    out = gen.generate(n_root=200, seed=1)
    diag = gen.last_diagnostics["orders"]
    assert diag["child_rows"] == out["orders"].height
    j = out["orders"].join(out["customers"], on="customer_id", how="left")
    od, sd = j["order_day"].to_numpy(), j["signup_day"].to_numpy()
    held = {">=": od >= sd, ">": od > sd, "<=": od <= sd, "<": od < sd}[op]
    assert held.all()
    step = {">=": 0, ">": 1, "<=": 0, "<": -1}[op]
    assert 0 < diag["cross_constraint_rows_set"] <= int((od == sd + step).sum())
    assert "cross_constraint_rows_set" not in json.dumps(rfp.section.model_dump(mode="json"))


def test_multi_parent_and_reserved_names_rejected(shop: dict[str, pl.DataFrame]) -> None:
    s = RelationalSchema(tables={"a": "id", "b": "id", "c": "id"}, relationships=[
        Relationship(parent="a", parent_key="id", child="c", child_fk="a_id"),
        Relationship(parent="b", parent_key="id", child="c", child_fk="b_id")])
    with pytest.raises(ProfilingError, match="several parents"):
        RelationalProfiler(s)
    bad = dict(shop)
    bad["orders"] = shop["orders"].with_columns(pl.lit(1).alias("__n_x"))
    with pytest.raises(ProfilingError, match="reserved"):
        RelationalProfiler(SCHEMA).fit(bad)


# -- container ------------------------------------------------------------------------------


def test_dfpr_round_trip(rfp: RelationalFingerprint, tmp_path) -> None:
    p = rfp.save(tmp_path / "shop.dfpr")
    with zipfile.ZipFile(p) as zf:
        assert sorted(zf.namelist()) == ["checksums.sha256", "relational.json",
                                         "tables/customers.dfp", "tables/orders.dfp"]
    back = RelationalFingerprint.load(p)
    assert back.section == rfp.section.model_copy(update={"tables": back.section.tables})
    for n in rfp.fingerprints:
        assert back.fingerprints[n].content_hash() == rfp.fingerprints[n].content_hash()
    a = RelationalGenerator(rfp).generate(n_root=80, seed=5)
    b = RelationalGenerator(back).generate(n_root=80, seed=5)
    for n in a:
        assert a[n].equals(b[n])
    # deterministic bytes
    p2 = back.save(tmp_path / "again.dfpr")
    assert p.read_bytes() == p2.read_bytes()


def _rewrite(src, dst, mutate) -> None:
    with zipfile.ZipFile(src) as zf:
        files = {n: zf.read(n) for n in zf.namelist()}
    files = mutate(files)
    with zipfile.ZipFile(dst, "w") as zf:
        for n, b in files.items():
            zf.writestr(n, b)


def _checksums(files: dict[str, bytes]) -> bytes:
    import hashlib

    lines = [f"{hashlib.sha256(b).hexdigest()}  {n}" for n, b in sorted(files.items())
             if n != "checksums.sha256"]
    return ("\n".join(lines) + "\n").encode()


def test_dfpr_tamper_detection(rfp: RelationalFingerprint, tmp_path) -> None:
    src = rfp.save(tmp_path / "ok.dfpr")

    def edit_json(files):
        files["relational.json"] = files["relational.json"].replace(b'"seed":0', b'"seed":1')
        return files

    bad = tmp_path / "t1.dfpr"
    _rewrite(src, bad, edit_json)
    with pytest.raises(IntegrityError, match="checksum mismatch"):
        RelationalFingerprint.load(bad)

    def extra_member(files):
        files["evil.py"] = b"print('x')"
        return files

    _rewrite(src, bad, extra_member)
    with pytest.raises(IntegrityError, match="unexpected file"):
        RelationalFingerprint.load(bad)

    def traversal(files):
        files["tables/../x.dfp"] = b""
        return files

    _rewrite(src, bad, traversal)
    with pytest.raises(IntegrityError, match="unsafe path"):
        RelationalFingerprint.load(bad)

    def swap_table(files):
        # a valid .dfp from another fit, with recomputed outer checksums: caught by the
        # content hash committed in relational.json
        other = RelationalProfiler(SCHEMA, seed=99).fit(make_shop(n=120, seed=5))
        buf = tmp_path / "o.dfpr"
        other.save(buf)
        with zipfile.ZipFile(buf) as zf:
            files["tables/orders.dfp"] = zf.read("tables/orders.dfp")
        files["checksums.sha256"] = _checksums(files)
        return files

    _rewrite(src, bad, swap_table)
    with pytest.raises(IntegrityError, match="content does not match"):
        RelationalFingerprint.load(bad)

    def corrupt_inner(files):
        inner = io.BytesIO(files["tables/customers.dfp"])
        with zipfile.ZipFile(inner) as zf:
            members = {n: zf.read(n) for n in zf.namelist()}
        members["manifest.json"] = members["manifest.json"].replace(b"customers", b"customerz")
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as zf:
            for n, b in members.items():
                zf.writestr(n, b)
        files["tables/customers.dfp"] = out.getvalue()
        files["checksums.sha256"] = _checksums(files)
        return files

    _rewrite(src, bad, corrupt_inner)
    with pytest.raises(IntegrityError):
        RelationalFingerprint.load(bad)

    def drop_table(files):
        del files["tables/orders.dfp"]
        files["checksums.sha256"] = _checksums(files)
        return files

    _rewrite(src, bad, drop_table)
    with pytest.raises(IntegrityError, match="do not match the schema"):
        RelationalFingerprint.load(bad)

    def bad_version(files):
        files["relational.json"] = files["relational.json"].replace(b'"version":"1.0"',
                                                                    b'"version":"9.0"')
        files["checksums.sha256"] = _checksums(files)
        return files

    _rewrite(src, bad, bad_version)
    with pytest.raises(FingerprintError):
        RelationalFingerprint.load(bad)

    (tmp_path / "junk.dfpr").write_bytes(b"not a zip")
    with pytest.raises(IntegrityError):
        RelationalFingerprint.load(tmp_path / "junk.dfpr")


def test_dfpr_inconsistent_section_rejected(rfp: RelationalFingerprint, tmp_path) -> None:
    """Regression: a re-signed relational.json whose parts disagree must not load."""
    import json

    from ectype.fingerprint.container import canonical_json

    src = rfp.save(tmp_path / "ok.dfpr")
    bad = tmp_path / "bad.dfpr"

    def resign(edit):
        def mutate(files):
            rel = json.loads(files["relational.json"])
            edit(rel)
            files["relational.json"] = canonical_json(rel)
            files["checksums.sha256"] = _checksums(files)
            return files
        return mutate

    def schema_fk(rel):          # schema FK differs from the FK the child was fitted with
        rel["schema"]["relationships"][0]["child_fk"] = "channel"

    def table_fks(rel):
        rel["tables"]["orders"]["foreign_keys"] = {}

    def fitted_rel(rel):
        rel["relationships"] = []

    def count_col(rel):
        rel["tables"]["customers"]["count_columns"] = []

    for edit, match in ((schema_fk, "foreign keys"), (table_fks, "foreign keys"),
                        (fitted_rel, "fitted relationships"), (count_col, "count columns")):
        _rewrite(src, bad, resign(edit))
        with pytest.raises(IntegrityError, match=match):
            RelationalFingerprint.load(bad)
    _rewrite(src, bad, resign(lambda rel: None))          # untouched content still loads
    RelationalFingerprint.load(bad)
