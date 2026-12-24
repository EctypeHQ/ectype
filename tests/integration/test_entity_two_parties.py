"""Entity groups on a table with two parties per row (ADR-0013), fabricated.

A permit names a contractor on half of its rows (company, contact, phone, two address lines,
city, ZIP code, trade) and an applicant on one row in ten (name, organisation, phone, address,
city, ZIP code). Where both are named the applicant is usually the contractor. The directory is
dirty the way real ones are: a few contractors have a second phone line or a second contact,
a few pairs of sister companies share one phone number, and some cities are mistyped; about
0.6% of the contractor rows hold another phone than their company's usual one. Names, phones
and address lines are personal data and are pseudonymised (ADR-0010); cities and ZIP codes are
plain categories. Every name and number is made up.
"""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.core import Fingerprint
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.types import Role
from ectype.validation.validator import validate

N = 40_000
N_CONTRACTORS = 3000
KEY = "contractor_company"
CONTRACTOR = ["contractor_company", "contractor_name", "contractor_phone",
              "contractor_address1", "contractor_address2", "contractor_city",
              "contractor_zip", "contractor_trade"]
APPLICANT = ["applicant_name", "applicant_org", "applicant_phone", "applicant_address1",
             "applicant_address2", "applicant_city", "applicant_zip"]
PSEUDONYMS = ["contractor_company", "contractor_name", "contractor_phone",
              "contractor_address1", "contractor_address2", "applicant_name", "applicant_org",
              "applicant_phone", "applicant_address1", "applicant_address2"]
_SYLLABLES = ["an", "bar", "cor", "del", "ex", "for", "gal", "hor", "in", "jor", "kel", "lum",
              "mar", "nor", "or", "pel", "qua", "ros", "sol", "tor"]
_TRADES = ["electrical", "plumbing", "roofing", "general", "mechanical"]


def _word(r: np.random.Generator) -> str:
    return "".join(_SYLLABLES[i] for i in r.integers(0, 20, r.integers(2, 4))).capitalize()


def directory() -> dict[str, np.ndarray]:
    """The contractors: the same ones whatever sample of permits is drawn from them."""
    r = np.random.default_rng(2468)
    k = N_CONTRACTORS
    zips = r.integers(0, 600, k)
    out = {
        "company": np.array([f"{_word(r)} {_word(r)} Builders {i}" for i in range(k)]),
        "name": np.array([f"{_word(r)} {_word(r)}son {i % 89}" for i in range(k)]),
        "name2": np.array([f"{_word(r)} {_word(r)}sen {i % 83}" for i in range(k)]),
        "phone": np.array([f"({r.integers(200, 990)}) {r.integers(200, 999)}-{i:04d}"
                           for i in range(k)]),
        "phone2": np.array([f"({r.integers(200, 990)}) {r.integers(200, 999)}-{i + 5000:04d}"
                            for i in range(k)]),
        "address1": np.array([f"{r.integers(1, 9999)} {_word(r)} Road" for _ in range(k)]),
        "address2": np.array([f"Suite {r.integers(1, 900)}-{i}" if r.random() < 0.3 else ""
                              for i in range(k)]),
        "zip": np.array([f"{10_000 + 7 * z:05d}" for z in zips]),
        "city": np.array([f"Port {_SYLLABLES[z % 20].capitalize()} {z % 150}" for z in zips]),
        "trade": np.array(_TRADES)[r.integers(0, 5, k)],
        # dirt: a second phone line, a second contact, a sister company's number
        "two_lines": r.random(k) < 0.03,
        "two_contacts": r.random(k) < 0.03,
        "sister": np.where(r.random(k) < 0.02, np.roll(np.arange(k), 1), np.arange(k)),
    }
    return out


def permits(n: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    d = directory()
    k = N_CONTRACTORS
    w = 1.0 / np.arange(1, k + 1) ** 1.1
    c = rng.choice(k, n, p=w / w.sum())
    has_contractor = rng.random(n) < 0.5
    phone = np.where(d["two_lines"][c] & (rng.random(n) < 0.2), d["phone2"][c],
                     d["phone"][d["sister"][c]])
    name = np.where(d["two_contacts"][c] & (rng.random(n) < 0.2), d["name2"][c], d["name"][c])
    city = np.where(rng.random(n) < 0.002, d["city"][rng.integers(0, k, n)], d["city"][c])
    # the applicant: one row in ten; the contractor itself on most rows that name both
    has_applicant = rng.random(n) < 0.1
    same = has_applicant & has_contractor & (rng.random(n) < 0.7)
    other = rng.integers(0, 4000, n)                   # private applicants, each seen rarely
    a_name = np.where(same, name, np.array([f"{_SYLLABLES[o % 20].capitalize()} Applicant {o}"
                                            for o in other]))
    a_phone = np.where(same, phone, np.array([f"(555) 01{o % 10}-{o:04d}" for o in other]))
    a_addr = np.where(same, d["address1"][c], np.array([f"{o} Garden Lane" for o in other]))
    a_zip = np.where(same, d["zip"][c], np.array([f"{20_000 + 3 * (o % 500):05d}"
                                                  for o in other]))
    a_city = np.where(same, city, np.array([f"Lake {o % 120}" for o in other]))

    def col(values: np.ndarray, mask: np.ndarray, blank_is_null: bool = False) -> pl.Series:
        out = [v if m and not (blank_is_null and v == "") else None
               for v, m in zip(values.tolist(), mask.tolist())]
        return pl.Series(out, dtype=pl.String)

    return pl.DataFrame({
        "permit_id": [f"P{seed:02d}-{i:07d}" for i in range(n)],
        "contractor_company": col(d["company"][c], has_contractor),
        "contractor_name": col(name, has_contractor),
        "contractor_phone": col(phone, has_contractor),
        "contractor_address1": col(d["address1"][c], has_contractor),
        "contractor_address2": col(d["address2"][c], has_contractor, True),
        "contractor_city": col(city, has_contractor),
        "contractor_zip": col(d["zip"][c], has_contractor),
        "contractor_trade": col(d["trade"][c], has_contractor),
        "applicant_name": col(a_name, has_applicant),
        "applicant_org": col(d["company"][c], same),
        "applicant_phone": col(a_phone, has_applicant),
        "applicant_address1": col(a_addr, has_applicant),
        "applicant_address2": col(d["address2"][c], same, True),
        "applicant_city": col(a_city, has_applicant),
        "applicant_zip": col(a_zip, has_applicant),
        "job_cost": np.round(np.exp(8.0 + 0.3 * (c % 7) + rng.normal(0, 0.5, n)), 2),
        "floors": rng.integers(1, 6, n),
    })


def off_usual(frame: pl.DataFrame, key: str, attribute: str) -> float:
    """Share of the rows with a key whose attribute is not the usual value of that key. Rows
    on the pooled key ``__other__`` are left out: they are many entities, not one."""
    rows = frame.filter(pl.col(key).is_not_null() & (pl.col(key) != "__other__")).select(
        pl.col(key), pl.col(attribute).fill_null("<empty>"))
    pairs = rows.group_by([key, attribute]).len()
    usual = pairs.group_by(key).agg(pl.col("len").max().alias("usual"))
    return 1.0 - usual["usual"].sum() / max(rows.height, 1)


def archive_strings(path) -> set[str]:
    """Every string a ``.dfp`` holds (JSON keys and values, text arrays, member names)."""
    out: set[str] = set()

    def walk(o) -> None:
        if isinstance(o, dict):
            for key, v in o.items():
                out.add(str(key))
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            out.add(o)

    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            data = zf.read(name)
            out.add(name)
            if name.endswith(".json"):
                walk(json.loads(data))
            elif name.endswith(".npy"):
                arr = np.load(io.BytesIO(data), allow_pickle=False)
                if arr.dtype.kind in "US":
                    out.update(str(x) for x in arr.ravel().tolist())
            else:
                out.update(data.decode("utf-8").split())
    return out


@pytest.fixture(scope="module")
def source() -> pl.DataFrame:
    return permits(N, seed=0)


@pytest.fixture(scope="module")
def fp(source) -> Fingerprint:
    return Profiler(seed=1).fit(source)


@pytest.fixture(scope="module")
def synthetic(fp) -> pl.DataFrame:
    return Generator(fp).generate(N, seed=3)


def _members(fp: Fingerprint) -> dict[str, set[str]]:
    """Root key -> every column its groups tie to it (looked up, anchors, through chains)."""
    groups = fp.manifest.model.entities
    parent = {a.column: g.key for g in groups for a in g.attributes}
    parent.update({g.anchor.column: g.key for g in groups if g.anchor is not None})
    out: dict[str, set[str]] = {}
    for column in parent:
        root = column
        while root in parent:
            root = parent[root]
        out.setdefault(root, set()).add(column)
    return out


def test_the_table_is_as_dirty_as_a_real_directory(source):
    assert 0.005 < off_usual(source, KEY, "contractor_phone") < 0.02
    assert 0.005 < off_usual(source, KEY, "contractor_name") < 0.02
    assert 0.0 < off_usual(source, KEY, "contractor_city") < 0.005
    assert abs(source[KEY].null_count() / N - 0.5) < 0.02
    assert abs(source["applicant_name"].null_count() / N - 0.9) < 0.02
    both = source.filter(pl.col("applicant_org").is_not_null())
    assert (both["applicant_org"] == both[KEY]).all()


def test_the_contractor_is_the_entity(fp):
    schemas = {c.name: c for c in fp.manifest.columns}
    for name in PSEUDONYMS:
        assert schemas[name].role == Role.PSEUDONYM, name
    for name in ("contractor_city", "contractor_zip", "contractor_trade"):
        assert schemas[name].role == Role.FEATURE, name
    members = _members(fp)
    assert KEY in members, members
    assert members[KEY] == set(CONTRACTOR) - {KEY}
    # no group ties a column of one party to a key of the other
    for root, columns in members.items():
        party = "contractor" if root.startswith("contractor") else "applicant"
        assert all(c.startswith(party) for c in columns), (root, columns)
    # the dirty edges were taken on the second rule: confined to a few keys
    applied = {g["key"]: g for g in fp.manifest.diagnostics["entities"]["applied"]}
    phone = next(a for a in applied[KEY]["attributes"] if a["attribute"] == "contractor_phone")
    assert 0.005 < phone["exception_rate"] <= 0.02 and phone["consistent_keys"] >= 0.9


def test_generated_contractors_keep_their_attributes(fp, source, synthetic):
    plain = Generator(Profiler(seed=1, structure="off").fit(source)).generate(N, seed=3)
    for attribute in ("contractor_phone", "contractor_name", "contractor_address1",
                      "contractor_city", "contractor_zip", "contractor_trade"):
        real = off_usual(source, KEY, attribute)
        before = off_usual(plain, KEY, attribute)
        after = off_usual(synthetic, KEY, attribute)
        # (0.09914 for the trade on 0.4, whose plain model is a little better)
        assert before > 0.09, (attribute, before)
        assert after <= real + 0.005, (attribute, real, after)
    # empty where there is no contractor, as in the source
    none = synthetic.filter(pl.col(KEY).is_null())
    assert none.height > 0.45 * N
    for attribute in CONTRACTOR[1:]:
        assert none[attribute].null_count() == none.height, attribute
    assert abs(synthetic[KEY].null_count() - source[KEY].null_count()) < 0.02 * N


def test_tokens_are_consistent_across_the_group(fp, synthetic):
    """One company token always with the same phone, contact and address tokens."""
    keys = set(fp.arrays.get(next(g for g in fp.manifest.model.entities
                                  if g.key == KEY).keys).tolist())
    kept = synthetic.filter(pl.col(KEY).is_in(sorted(keys)))
    assert kept.height > 0.25 * N
    per = kept.group_by(KEY).agg([pl.col(c).n_unique() for c in CONTRACTOR[1:]])
    for column in CONTRACTOR[1:]:
        assert per[column].max() == 1, column
    # a pooled company is written as a fresh stand-in (ADR-0019) and keeps one phone, contact
    # and address on every row, none of them a kept token (the exception, as in the source, is
    # a small firm on its sister company's number)
    stored = set(fp.arrays.get(fp.manifest.model.marginals[KEY].arrays["labels"]).tolist())
    pooled = synthetic.filter(pl.col(KEY).is_not_null() & ~pl.col(KEY).is_in(sorted(stored)))
    assert pooled.height > 0.05 * N
    assert float((synthetic[KEY] == "__other__").mean()) == 0.0
    per = pooled.group_by(KEY).agg([pl.col(c).n_unique() for c in CONTRACTOR[1:]])
    for column in CONTRACTOR[1:]:
        assert per[column].max() == 1, column
    for column in ("contractor_phone", "contractor_name", "contractor_address1"):
        kept_c = set(fp.arrays.get(fp.manifest.model.marginals[column].arrays["labels"])
                     .tolist())
        assert (~pooled[column].is_in(sorted(kept_c))).mean() > 0.97, column


def test_no_real_name_phone_or_address_is_stored_or_generated(fp, source, synthetic, tmp_path):
    real: set[str] = set()
    for column in PSEUDONYMS:
        real |= set(source[column].drop_nulls().to_list())
    assert len(real) > 5000
    strings = archive_strings(fp.save(tmp_path / "permits.dfp"))
    blob = "\x00".join(strings)
    assert [v for v in real if v in blob] == []
    cells: set[str] = set()
    for column in PSEUDONYMS:
        cells |= set(synthetic[column].drop_nulls().to_list())
    assert not cells & real
    # the search works: plain city labels of the group are in the file
    assert [v for v in source["contractor_city"].drop_nulls().unique().to_list()[:50]
            if v in blob]


def test_validation_and_reproducibility(fp, source, synthetic, tmp_path):
    report = validate(fp, synthetic)
    assert report.structural_passed
    plain_fp = Profiler(seed=1, structure="off").fit(source)
    plain = validate(plain_fp, Generator(plain_fp).generate(N, seed=3))
    assert report.sealed.n_passed > plain.sealed.n_passed
    loaded = Fingerprint.load(fp.save(tmp_path / "permits.dfp"))
    assert Generator(loaded).generate(N, seed=3).equals(synthetic)
    assert Generator(fp).generate(5000, seed=3, chunk_size=1500).schema == synthetic.schema
