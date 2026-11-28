"""Identifier formats, e-mail identifiers and fresh stand-ins end to end (ADR-0019), on the
fabricated customer table of ``identifier_shapes_table.py`` (every value made up)."""

from __future__ import annotations

import io
import re
import zipfile

import numpy as np
import polars as pl
import pytest
from identifier_shapes_table import COMMON_PROVIDERS, make_table

from ectype.fingerprint.core import Fingerprint
from ectype.generation.generator import Generator
from ectype.generation.stand_ins import pool_tokens
from ectype.profiler import Profiler
from ectype.profiling.pseudonym import pool_size
from ectype.types import Role
from ectype.validation.validator import carries_tokens, pseudonym_labels, validate

PERSONAL = ("company_name", "company_phone", "sales_rep_name")
N = 20_000


@pytest.fixture(scope="module")
def table() -> pl.DataFrame:
    return make_table(N, seed=7)


@pytest.fixture(scope="module")
def fitted(table, tmp_path_factory):
    fp = Profiler(seed=1).fit(table)
    path = tmp_path_factory.mktemp("fp") / "customers.dfp"
    fp.save(path)
    return fp, path, Generator(fp).generate(N, seed=3)


@pytest.fixture(scope="module")
def fitted_providers(table, tmp_path_factory):
    """The same fit with ``email_domains="providers"``: public mail providers are kept."""
    fp = Profiler(seed=1, email_domains="providers").fit(table)
    path = tmp_path_factory.mktemp("fp") / "customers_providers.dfp"
    fp.save(path)
    return fp, path, Generator(fp).generate(N, seed=3)


def _strings_of(path) -> str:
    """Every member name, JSON text and text array element of a saved fingerprint."""
    parts = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            parts.append(name)
            data = z.read(name)
            if name.endswith(".npy"):
                arr = np.load(io.BytesIO(data), allow_pickle=False)
                if arr.dtype.kind in "US":
                    parts.extend(map(str, arr.ravel().tolist()))
            else:
                parts.append(data.decode("utf-8", "replace"))
    return "\x00".join(parts)


def test_roles(fitted):
    fp, _, _ = fitted
    roles = {c.name: c.role for c in fp.manifest.columns}
    assert roles["customer_id"] == roles["email"] == Role.IDENTIFIER
    assert all(roles[c] == Role.PSEUDONYM for c in PERSONAL)


@pytest.mark.parametrize("which", ["fitted", "fitted_providers"])
def test_no_generated_identifier_equals_a_real_one(table, which, request):
    _, _, out = request.getfixturevalue(which)
    for c in ("customer_id", "email"):
        assert not set(out[c].to_list()) & set(table[c].to_list())
        assert out[c].n_unique() == out.height


@pytest.mark.parametrize("which", ["fitted", "fitted_providers"])
def test_identifier_and_email_shapes(which, request):
    _, _, out = request.getfixturevalue(which)
    ids = out["customer_id"]
    assert bool(ids.str.contains(r"^CUST-[0-9]{6}$").all())
    em = out["email"]
    assert bool(em.str.contains(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$").all())
    assert bool((em == em.str.to_lowercase()).all())


def test_default_fit_writes_every_address_at_one_reserved_domain(fitted):
    fp, _, out = fitted
    assert set(out["email"].str.split("@").list.last().to_list()) == {"example.com"}
    assert "email_domains" not in fp.manifest.provenance.config


def test_providers_keep_the_share_of_public_providers(table, fitted_providers):
    _, _, out = fitted_providers
    em = out["email"]
    real_dom = table["email"].str.split("@").list.last()
    dom = em.str.split("@").list.last()
    providers = [d for d, _ in COMMON_PROVIDERS]
    real_share = float(real_dom.is_in(providers).mean())
    assert abs(float(dom.is_in(providers).mean()) - real_share) < 0.03


@pytest.mark.parametrize("which", ["fitted", "fitted_providers"])
def test_rare_and_employer_domains_do_not_survive(table, which, request):
    _, _, out = request.getfixturevalue(which)
    providers = {d for d, _ in COMMON_PROVIDERS}
    dom = set(out["email"].str.split("@").list.last().to_list())
    real = set(table["email"].str.split("@").list.last().to_list())
    assert not (dom & real) - providers
    assert all(d in providers or d == "example.com" or d.endswith(".example.com") for d in dom)


@pytest.mark.parametrize("which", ["fitted", "fitted_providers"])
def test_no_real_personal_value_in_output_or_fingerprint(table, which, request):
    _, path, out = request.getfixturevalue(which)
    for c in PERSONAL:
        assert not out[c].is_in(table[c].unique().to_list()).any(), c
    text = _strings_of(path)
    for c in (*PERSONAL, "customer_id"):
        found = [v for v in table[c].unique().to_list() if v in text]
        assert not found, (c, len(found))
    locals_ = {a.split("@")[0] for a in table["email"].to_list()}
    assert not [x for x in locals_ if len(x) >= 6 and x in text]
    providers = {d for d, _ in COMMON_PROVIDERS}
    domains = {a.split("@")[1] for a in table["email"].to_list()}
    assert not [d for d in domains - providers if d in text]
    if which == "fitted":                   # the default stores no source domain at all
        assert not [d for d in domains if d in text]


def test_no_other_block_and_consistent_entities(table, fitted):
    fp, _, out = fitted
    assert set(fp.manifest.model.stand_ins) == {"company_name", "company_phone"}
    assert fp.manifest.model.stand_ins["company_phone"].params["follows"] == "company_name"
    for c in PERSONAL:
        assert float((out[c] == "__other__").mean()) == 0.0
    per_company = out.group_by("company_name").agg(pl.col("company_phone").n_unique())
    assert int((per_company["company_phone"] > 1).sum()) == 0
    # and the other way round: two stand-in companies never share a phone stand-in
    pool = set(pool_tokens(fp.manifest.model.stand_ins["company_name"], fp.arrays))
    stand = out.filter(pl.col("company_name").is_in(sorted(pool)))
    per_phone = stand.group_by("company_phone").agg(pl.col("company_name").n_unique())
    assert int((per_phone["company_name"] > 1).sum()) == 0
    # the pooled share is kept: rows on a stand-in seen fewer than 10 times
    vc = out["company_name"].value_counts()
    rare_out = float(vc.filter(pl.col("count") < 10)["count"].sum()) / out.height
    vr = table["company_name"].value_counts()
    rare_src = float(vr.filter(pl.col("count") < 10)["count"].sum()) / table.height
    assert abs(rare_out - rare_src) < 0.06


def test_pool_size_depends_on_the_pooled_share_only():
    r = np.random.default_rng(0)
    common = [f"Firm {i}" for i in range(20) for _ in range(200)]
    # 900 pooled rows either as 900 values seen once or as 100 values seen nine times
    many = common + [f"Solo {i}" for i in range(900)]
    few = common + [f"Nine {i}" for i in range(100) for _ in range(9)]
    specs = []
    for names in (many, few):
        names = [names[i] for i in r.permutation(len(names))]
        df = pl.DataFrame({"company_name": names, "x": r.normal(size=len(names))})
        fp = Profiler(seed=2).fit(df)
        specs.append(fp.manifest.model.stand_ins["company_name"].params)
    assert specs[0]["count"] == specs[1]["count"] == pool_size(900, 10)
    assert specs[0]["max_size"] == specs[1]["max_size"] == 9
    assert specs[0]["first"] == specs[1]["first"] == 21
    assert specs[0]["width"] == specs[1]["width"]


def test_pool_option_keeps_the_old_block(table):
    fp = Profiler(seed=1, rare_stand_ins="pool").fit(table.head(8000))
    assert not fp.manifest.model.stand_ins
    assert fp.manifest.provenance.config["rare_stand_ins"] == "pool"
    out = Generator(fp).generate(4000, seed=3)
    assert float((out["company_name"] == "__other__").mean()) > 0.1
    default = Profiler(seed=1).fit(table.head(8000))
    assert "rare_stand_ins" not in default.manifest.provenance.config
    with pytest.raises(ValueError, match="rare_stand_ins"):
        Profiler(rare_stand_ins="split")


def test_strict_policy_pool(table):
    fp = Profiler("strict", seed=1).fit(table.head(10000))
    spec = fp.manifest.model.stand_ins["company_name"]
    assert spec.params["max_size"] == 19
    out = Generator(fp).generate(5000, seed=3)
    assert float((out["company_name"] == "__other__").mean()) == 0.0
    assert not out["company_name"].is_in(table["company_name"].unique().to_list()).any()


def test_validation_recognises_stand_ins_as_tokens(fitted):
    fp, _, out = fitted
    labels = pseudonym_labels(fp)
    for c in ("company_name", "company_phone"):
        assert carries_tokens(out, c, labels[c])
        stored_only = set(labels[c]) - {t for t in labels[c] if t in set(
            fp.arrays.get(fp.manifest.model.marginals[c].arrays["labels"]).tolist())}
        assert stored_only                                 # the pool's tokens are included
    report = validate(fp, out)
    assert report.calibration is not None


def test_reader_without_stand_ins_pools_as_before(fitted, tmp_path):
    fp, _, _ = fitted
    m = fp.manifest.model_copy(deep=True)
    m.model.stand_ins = {}
    old = Fingerprint.build(m, fp.arrays, fp.calibration, fp.open_seal(),
                            diagnostics=fp.diagnostics)
    out = Generator(old).generate(5000, seed=3)
    assert float((out["company_name"] == "__other__").mean()) > 0.2


def test_integer_pseudonym_pool_gives_codes_not_nulls():
    r = np.random.default_rng(4)
    big = [5550100000 + i for i in range(30) for _ in range(150)]
    rare = [5559000000 + i for i in range(600)]
    phones = np.array(big + rare, dtype=np.int64)[r.permutation(len(big) + len(rare))]
    df = pl.DataFrame({"contact_phone": phones, "x": r.normal(size=phones.size)})
    fp = Profiler(seed=1).fit(df)
    assert fp.manifest.column("contact_phone").role == Role.PSEUDONYM
    assert "contact_phone" in fp.manifest.model.stand_ins
    out = Generator(fp).generate(df.height, seed=2)
    assert out["contact_phone"].dtype == pl.Int64
    assert out["contact_phone"].null_count() == 0
    assert not out["contact_phone"].is_in(df["contact_phone"].to_list()).any()


def test_generation_is_deterministic_and_seed_dependent(fitted):
    fp, _, _ = fitted
    gen = Generator(fp)
    a = gen.generate(3000, seed=9)
    b = gen.generate(3000, seed=9)
    c = gen.generate(3000, seed=10)
    assert a.equals(b)
    assert a["email"].to_list() != c["email"].to_list()
    assert re.match(r"^CUST-[0-9]{6}$", a["customer_id"][0])


# --- stand-in entities across chunks and workers ----------------------------------------------


def _entity_table(n: int) -> pl.DataFrame:
    """Companies with one phone, contact and city each; power-law sizes, so a third of the
    rows name a company seen fewer than ten times."""
    r = np.random.default_rng(11)
    k = 6000
    w = 1.0 / np.arange(1, k + 1) ** 1.05
    who = r.choice(k, n, p=w / w.sum())
    cities = np.array(["Avon", "Brill", "Corfe", "Dorn", "Elm", "Fenn"])
    home = np.random.default_rng(3).integers(0, cities.size, k)
    return pl.DataFrame({
        "company_name": [f"Firm {i:05d} Holdings" for i in who],
        "company_phone": [f"(555) {200 + i // 100:03d}-{i % 10000:04d}" for i in who],
        "contact_name": [f"Contact Person {i:05d}" for i in who],
        "company_city": cities[home[who]],
        "amount": np.round(r.lognormal(5, 1, n), 2),
    })


@pytest.fixture(scope="module")
def entity_fp():
    return Profiler(seed=4).fit(_entity_table(24_000))


@pytest.mark.parametrize("chunk", [1_500, 24_000])
def test_stand_in_entities_are_consistent_whatever_the_chunk_size(entity_fp, chunk):
    fp = entity_fp
    assert "company_name" in fp.manifest.model.stand_ins
    pool = set(pool_tokens(fp.manifest.model.stand_ins["company_name"], fp.arrays))
    out = Generator(fp).generate(24_000, seed=6, chunk_size=chunk)
    stand = out.filter(pl.col("company_name").is_in(sorted(pool)))
    assert stand.height > 0.15 * out.height
    assert stand["company_name"].n_unique() < stand.height        # stand-ins repeat
    per = stand.group_by("company_name").agg(
        [pl.col(c).n_unique() for c in ("company_phone", "contact_name", "company_city")])
    for c in ("company_phone", "contact_name", "company_city"):
        assert int(per[c].max()) == 1, (chunk, c)
    phones = stand.group_by("company_phone").agg(pl.col("company_name").n_unique())
    assert int(phones["company_name"].max()) == 1


def test_parallel_generation_equals_sequential_with_stand_ins(entity_fp, fitted, tmp_path):
    import hashlib

    from ectype.generation.parallel import generate_parallel

    for fp in (entity_fp, fitted[0]):
        seq, par = tmp_path / "seq.parquet", tmp_path / "par.parquet"
        Generator(fp).generate_to(seq, 9_000, 8, chunk_size=1_000)
        generate_parallel(fp, 9_000, seed=8, chunk_size=1_000, workers=2, path=par)
        assert hashlib.sha256(seq.read_bytes()).digest() == hashlib.sha256(
            par.read_bytes()).digest()


def test_merge_returns_to_pooling_and_says_so():
    from ectype.scenarios import merge

    r = np.random.default_rng(12)
    frames = []
    for shift in (0.0, 1.0):
        n = 6000
        k = 1500
        w = 1.0 / np.arange(1, k + 1)
        who = r.choice(k, n, p=w / w.sum())
        frames.append(pl.DataFrame({
            "company_name": [f"Firm {i:05d} Holdings" for i in who],
            "amount": np.round(r.lognormal(5 + shift, 1, n), 2)}))
    fps = [Profiler(seed=1, structure="off").fit(f) for f in frames]
    assert all("company_name" in fp.manifest.model.stand_ins for fp in fps)
    merged = merge(fps, n_sample=2000)
    assert not merged.manifest.model.stand_ins
    notes = merged.diagnostics["scenario"]["notes"]
    assert any("generated as '__other__' in the mixture" in n and "company_name" in n
               for n in notes)
    out = Generator(merged).generate(4000, seed=1)
    assert float((out["company_name"] == "__other__").mean()) > 0.1


def test_linked_tables_write_stand_ins_and_keep_entities_within_each_table():
    """Each table of a multi-table fit is pseudonymised on its own (ADR-0010, item 21): a
    company named in two tables gets unrelated tokens there, so a stand-in entity is consistent
    within a table and has no counterpart in another. Child tables, which the relational
    generator decodes itself, get stand-ins as root tables do."""
    from ectype.relational import (
        RelationalGenerator,
        RelationalProfiler,
        RelationalSchema,
        Relationship,
    )

    r = np.random.default_rng(21)
    n_acc = 2000
    accounts = pl.DataFrame({
        "account_id": np.arange(1, n_acc + 1),
        "tier": r.choice(["a", "b", "c"], n_acc)})
    orders = _entity_table(16_000).with_columns(
        pl.Series("order_id", np.arange(1, 16_001)),
        pl.Series("account_id", r.integers(1, n_acc + 1, 16_000)))
    schema = RelationalSchema(
        tables={"accounts": "account_id", "orders": "order_id"},
        relationships=[Relationship(parent="accounts", parent_key="account_id",
                                    child="orders", child_fk="account_id")])
    rfp = RelationalProfiler(schema, seed=0).fit({"accounts": accounts, "orders": orders})
    child_fp = rfp.fingerprints["orders"]
    assert "company_name" in child_fp.manifest.model.stand_ins
    out = RelationalGenerator(rfp).generate(n_root=n_acc, seed=3)["orders"]
    assert float((out["company_name"] == "__other__").mean()) == 0.0
    real = set(orders["company_name"].to_list()) | set(orders["company_phone"].to_list())
    assert not (set(out["company_name"].to_list()) | set(out["company_phone"].to_list())) & real
    per = out.group_by("company_name").agg(pl.col("company_phone").n_unique(),
                                           pl.col("company_city").n_unique())
    assert int(per["company_phone"].max()) == 1 and int(per["company_city"].max()) == 1
