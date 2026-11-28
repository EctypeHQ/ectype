"""Pseudonymised categoricals: tokens, structural defaults, overrides and the format (ADR-0010).

All values are fabricated.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile

import numpy as np
import polars as pl
import pytest

from ectype._version import FORMAT_VERSION
from ectype.errors import FingerprintError, ProfilingError
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ColumnSchema, Manifest
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.profiling.pseudonym import (
    EMAIL_DOMAIN,
    pool_size,
    pseudonymise,
    repeat_share,
    token_style,
)
from ectype.profiling.structural import PSEUDONYM_MIN_REPEAT_SHARE, profile_structure
from ectype.types import LogicalType, Role
from ectype.validation.metrics.univariate import rank_profiles

STANDARD = resolve_policy("standard")
PHONE = re.compile(r"^\(\d{3}\) \d{3}-\d{4}$")


def _zipf(k: int, n: int, seed: int = 0, s: float = 1.1) -> np.ndarray:
    w = 1.0 / np.arange(1, k + 1) ** s
    return np.random.default_rng(seed).choice(k, n, p=w / w.sum())


def _firms(k: int) -> list[str]:
    return [f"Firm {i:04d} Builders" for i in range(k)]


def _phones(k: int) -> list[str]:
    return [f"({200 + (37 * i) % 700}) {300 + (11 * i) % 600}-{i:04d}" for i in range(k)]


def _column(name: str, role: Role = Role.PSEUDONYM, dtype: str = "String") -> ColumnSchema:
    return ColumnSchema(name=name, logical_type=LogicalType.CATEGORICAL, role=role,
                        physical_dtype=dtype)


def _mapping(before: pl.Series, after: pl.Series) -> dict[str, str]:
    pairs = pl.DataFrame({"a": before.cast(pl.String), "b": after.cast(pl.String)}) \
        .drop_nulls().unique()
    out = dict(zip(pairs["a"].to_list(), pairs["b"].to_list()))
    assert len(out) == pairs.height, "one value mapped to two tokens"
    return out


def _table(n: int = 4000, k: int = 300, seed: int = 0) -> pl.DataFrame:
    idx = _zipf(k, n, seed)
    rng = np.random.default_rng(seed + 1)
    firms, phones = _firms(k), _phones(k)
    return pl.DataFrame({
        "company_name": [firms[i] for i in idx],
        "phone": [phones[i] for i in idx],
        "trade_code": [f"T-{i % 7}" for i in idx],
        "amount": np.round(np.exp(rng.normal(5 + (idx % 5) * 0.3, 0.4)), 2),
    })


# ---------------------------------------------------------------------------------------------
# tokens
# ---------------------------------------------------------------------------------------------


def test_tokens_are_distinct_stable_and_never_a_source_value():
    df = _table()
    cols = [_column("company_name"), _column("phone"), _column("trade_code", Role.FEATURE)]
    out, schemas, diag = pseudonymise(df, cols, STANDARD, seed=3)
    assert diag == {"company_name": {"token_style": "indexed"},
                    "phone": {"token_style": "shape"}}
    assert out["trade_code"].equals(df["trade_code"])            # other roles are untouched
    assert out["amount"].equals(df["amount"])
    for name in ("company_name", "phone"):
        m = _mapping(df[name], out[name])
        assert len(m) == df[name].n_unique()                     # every value has a token
        assert len(set(m.values())) == len(m)                    # tokens are distinct
        assert not set(m.values()) & set(df[name].to_list())     # and never a source value
        assert all(k != v for k, v in m.items())
    again, _, _ = pseudonymise(df, cols, STANDARD, seed=3)
    assert again.equals(out)                                     # same table and seed
    assert any("no source value" in n for n in schemas[0].notes)
    assert not any(v in " ".join(schemas[0].notes) for v in df["company_name"].to_list())


def test_indexed_tokens_number_kept_levels_first_and_in_no_order_of_the_data():
    df = _table()
    out, _, _ = pseudonymise(df, [_column("company_name")], STANDARD, seed=3)
    m = _mapping(df["company_name"], out["company_name"])
    assert all(re.fullmatch(r"company_name_[a-z0-9]{4}_\d{3}", t) for t in m.values())
    assert len({t.rsplit("_", 1)[0] for t in m.values()}) == 1     # one tag per column
    counts = dict(df["company_name"].value_counts().iter_rows())
    kept = [v for v in m if counts[v] >= STANDARD.min_category_support]
    numbers = {v: int(t.rsplit("_", 1)[1]) for v, t in m.items()}
    # levels the model keeps get 1..K: the generated tokens do not show how many rare ones exist
    assert sorted(numbers[v] for v in kept) == list(range(1, len(kept) + 1))
    # the rare levels come after the numbers left free for the stand-ins of pooled rows
    # (ADR-0019), whose count depends on the pooled rows only
    pooled = sum(c for c in counts.values() if c < STANDARD.min_category_support)
    free = pool_size(pooled, STANDARD.min_category_support)
    assert min(numbers[v] for v in m if v not in kept) == len(kept) + free + 1
    pooled_only, _, _ = pseudonymise(df, [_column("company_name")], STANDARD, seed=3,
                                     rare_stand_ins="pool")
    m_pool = _mapping(df["company_name"], pooled_only["company_name"])
    assert min(int(m_pool[v].rsplit("_", 1)[1]) for v in m if v not in kept) == len(kept) + 1
    # the numbering follows neither the frequency rank nor the alphabetical order
    by_count = sorted(kept, key=lambda v: (-counts[v], v))
    rank = np.array([numbers[v] for v in by_count], dtype=float)
    for order in (np.arange(len(kept), dtype=float),
                  np.argsort(np.argsort(by_count)).astype(float)):
        assert abs(np.corrcoef(rank, order)[0, 1]) < 0.25


def test_assignment_is_unrelated_across_seeds_columns_and_tables():
    df = _table()
    base, _, _ = pseudonymise(df, [_column("company_name")], STANDARD, seed=3)
    m0 = _mapping(df["company_name"], base["company_name"])

    def number(token: str) -> str:
        return token.rsplit("_", 1)[1]

    def tag(m: dict[str, str]) -> str:
        return next(iter(m.values())).rsplit("_", 2)[1]

    def share_equal(m1: dict[str, str]) -> float:
        """Share of the values that got the same number in both assignments."""
        return float(np.mean([number(m0[k]) == number(v) for k, v in m1.items() if k in m0]))

    other_seed, _, _ = pseudonymise(df, [_column("company_name")], STANDARD, seed=4)
    m1 = _mapping(df["company_name"], other_seed["company_name"])
    assert share_equal(m1) < 0.1 and tag(m1) != tag(m0)
    assert not set(m0.values()) & set(m1.values())           # no token in common
    renamed = df.rename({"company_name": "firm"})
    other_col, _, _ = pseudonymise(renamed, [_column("firm")], STANDARD, seed=3)
    m2 = _mapping(renamed["firm"], other_col["firm"])
    assert share_equal(m2) < 0.1 and tag(m2) != tag(m0)
    # one more row of an existing value: an unrelated assignment (nothing links fingerprints)
    grown = pl.concat([df, df.head(1)])
    other_table, _, _ = pseudonymise(grown, [_column("company_name")], STANDARD, seed=3)
    m3 = _mapping(grown["company_name"], other_table["company_name"])
    assert share_equal(m3) < 0.1 and tag(m3) != tag(m0)
    assert not set(m0.values()) & set(m3.values())


def test_shape_tokens_keep_the_format_of_code_like_values():
    df = _table()
    out, schemas, _ = pseudonymise(df, [_column("phone")], STANDARD, seed=1)
    tokens = out["phone"].unique().to_list()
    assert all(PHONE.fullmatch(t) for t in tokens)
    assert "(999) 999-9999" in " ".join(schemas[0].notes)
    # a mix of formats: tokens use the common ones, drawn independently of the value replaced
    n = 3000
    idx = _zipf(400, n, 2)
    mixed = [f"555-{i:04d}-{(7 * i) % 1000:03d}" if i % 3 else f"({200 + i}) 555-{i:04d}"
             for i in range(400)]
    odd = "+1 (800) 555-0199 ext 12"
    s = pl.Series("phone", [mixed[i] for i in idx] + [odd] * 12)
    out, _, _ = pseudonymise(pl.DataFrame({"phone": s}), [_column("phone")], STANDARD, seed=1)
    m = _mapping(s, out["phone"])
    shapes = {re.sub(r"\d", "9", t) for t in m.values()}
    assert shapes == {"999-9999-999", "(999) 999-9999"}          # the one-off shape is not used
    own = [re.sub(r"\d", "9", k) == re.sub(r"\d", "9", v) for k, v in m.items()]
    assert 0.3 < np.mean(own) < 0.8                              # shape is not copied per value


def test_email_and_fallback_styles():
    emails = pl.Series("e", [f"user{i}@mail.example.org" for i in range(50)])
    assert token_style(emails) == "email"
    df = pl.DataFrame({"contact_email": [f"user{i % 40}@mail.example.org" for i in range(800)]})
    out, _, diag = pseudonymise(df, [_column("contact_email")], STANDARD, seed=0)
    assert diag["contact_email"]["token_style"] == "email"
    assert all(re.fullmatch(rf"contact_email_[a-z0-9]{{4}}_\d+@{re.escape(EMAIL_DOMAIN)}", t)
               for t in out["contact_email"].unique().to_list())
    assert token_style(pl.Series("n", ["Ann Lee", "Bo Chan", "12 Main St"])) == "indexed"
    assert token_style(pl.Series("n", ["C10-123456", "A-99", "555-0100"])) == "shape"
    # codes with too little room for distinct stand-ins fall back to numbered tokens
    tiny = pl.DataFrame({"unit": [f"{i % 60:02d}" for i in range(600)]})
    out, _, diag = pseudonymise(tiny, [_column("unit")], STANDARD, seed=0)
    assert diag["unit"]["token_style"] == "indexed"
    assert not set(out["unit"].to_list()) & set(tiny["unit"].to_list())


def test_a_token_that_would_equal_a_source_value_is_skipped():
    values = ["firm_01", "firm_02", "firm_03", "Acme"]
    df = pl.DataFrame({"firm": [values[i % 4] for i in range(80)]})
    out, _, _ = pseudonymise(df, [_column("firm")], STANDARD, seed=0)
    assert not set(out["firm"].to_list()) & set(values)
    assert out["firm"].n_unique() == 4


def test_blank_values_other_and_nulls_pass_through():
    vals = ["Ann Lee", "", "  ", "__other__", None, "Bo Chan"]
    df = pl.DataFrame({"owner_name": [vals[i % 6] for i in range(120)]})
    out, _, _ = pseudonymise(df, [_column("owner_name")], STANDARD, seed=0)
    m = _mapping(df["owner_name"], out["owner_name"])
    assert m[""] == "" and m["  "] == "  " and m["__other__"] == "__other__"
    assert m["Ann Lee"].startswith("owner_name_") and m["Bo Chan"].startswith("owner_name_")
    assert out["owner_name"].null_count() == df["owner_name"].null_count() == 20


def test_integer_codes_stay_integers():
    rng = np.random.default_rng(0)
    real = (5_550_000_000 + rng.choice(2_000_000, 200, replace=False)).astype(np.int64)
    s = pl.Series("phone", real[_zipf(200, 5000, 1)])
    df = pl.DataFrame({"phone": s, "x": rng.normal(size=5000)})
    out, schemas, diag = pseudonymise(df, [_column("phone", dtype="Int64")], STANDARD, seed=0)
    assert out["phone"].dtype == pl.Int64 and diag["phone"]["token_style"] == "shape"
    m = _mapping(s, out["phone"])
    assert len(set(m.values())) == len(m) == s.n_unique()
    assert not set(m.values()) & {str(v) for v in real}
    assert all(len(t) == 10 and t[0] != "0" for t in m.values())
    assert schemas[0].min_value is None and schemas[0].max_value is None
    # small codes: no common width has room, so a wider one is used
    small = pl.DataFrame({"code": pl.Series((np.arange(3000) % 40).astype(np.int64))})
    out, _, _ = pseudonymise(small, [_column("code", dtype="Int64")], STANDARD, seed=0)
    assert out["code"].dtype == pl.Int64 and out["code"].n_unique() == 40
    assert not set(out["code"].to_list()) & set(range(40))
    with pytest.raises(ProfilingError, match="no room"):
        pseudonymise(small.cast(pl.Int8), [_column("code", dtype="Int8")], STANDARD, seed=0)


def test_categorical_and_enum_dtypes():
    firms = _firms(30)
    vals = [firms[i % 30] for i in range(900)]
    cat = pl.DataFrame({"owner": pl.Series(vals, dtype=pl.Categorical)})
    out, schemas, _ = pseudonymise(cat, [_column("owner", dtype="Categorical")], STANDARD, 0)
    assert out["owner"].dtype == pl.Categorical and schemas[0].physical_dtype == "Categorical"
    enum = pl.DataFrame({"owner": pl.Series(vals, dtype=pl.Enum(firms))})
    col = _column("owner", dtype=str(enum["owner"].dtype))
    assert firms[0] in col.physical_dtype                     # an Enum dtype lists its labels
    out, schemas, _ = pseudonymise(enum, [col], STANDARD, 0)
    assert out["owner"].dtype == pl.String and schemas[0].physical_dtype == "String"
    assert not set(out["owner"].to_list()) & set(firms)


def test_unsupported_dtypes_are_refused():
    df = pl.DataFrame({"x": [0.5, 1.25, 2.0] * 10, "flag": [True, False, True] * 10})
    with pytest.raises(ProfilingError, match="text or integer codes"):
        pseudonymise(df, [_column("x", dtype="Float64")], STANDARD, 0)
    with pytest.raises(ProfilingError, match="text or integer codes"):
        pseudonymise(df, [_column("flag", dtype="Boolean")], STANDARD, 0)
    with pytest.raises(ProfilingError, match="cannot have the role 'pseudonym'"):
        profile_structure(df, policy="standard", overrides={"x": {"role": "pseudonym"}})
    with pytest.raises(ProfilingError, match="cannot have the role 'pseudonym'"):
        profile_structure(df, policy="standard", overrides={"flag": {"role": "pseudonym"}})


def test_repeat_share():
    s = pl.Series("v", ["a"] * 30 + ["b"] * 10 + [f"r{i}" for i in range(60)] + [None] * 5)
    assert repeat_share(s, STANDARD) == pytest.approx(0.4)
    assert repeat_share(s, resolve_policy("strict")) == pytest.approx(0.3)
    assert repeat_share(pl.Series("v", [None, None], dtype=pl.String), STANDARD) == 0.0


def test_rank_profiles_compare_frequencies_without_labels():
    a = {"labels": ["x", "y", "z", "__other__"], "probs": [0.5, 0.3, 0.1, 0.1]}
    b = {"labels": ["t9", "t2", "__other__"], "probs": [0.3, 0.5, 0.2]}
    pa, pb = rank_profiles(a, b)
    assert pa["labels"] == pb["labels"] == ["#1", "#2", "__other__"]
    assert pa["probs"] == pytest.approx([0.5, 0.3, 0.2])       # z joins the pooled bucket
    assert pb["probs"] == pytest.approx([0.5, 0.3, 0.2])
    c = {"labels": ["q"], "probs": [1.0]}
    pa, pc = rank_profiles(a, c)
    assert pa["probs"] == pytest.approx([0.5, 0.5]) and pc["probs"] == pytest.approx([1.0, 0.0])


def test_carries_tokens_ignores_blank_and_pooled_values():
    from ectype.validation.validator import carries_tokens

    labels = {"owner_x2k9_01", "owner_x2k9_02", "", "__other__"}
    synthetic = pl.DataFrame({"owner": ["owner_x2k9_01", "__other__", "", None, "owner_x2k9_02"]})
    real = pl.DataFrame({"owner": ["Ann Lee", "", "", "", "__other__", "Bo Chan", None]})
    assert carries_tokens(synthetic, "owner", labels)
    assert not carries_tokens(real, "owner", labels)       # blanks do not make it "tokens"
    assert carries_tokens(pl.DataFrame({"owner": ["", None, "__other__"]}), "owner", labels)
    assert carries_tokens(real, "absent", labels)
    numeric = pl.DataFrame({"code": [7001, 7002, None]})
    assert carries_tokens(numeric, "code", {"7001", "7002"})
    assert not carries_tokens(numeric, "code", {"9001"})


# ---------------------------------------------------------------------------------------------
# structural defaults and overrides
# ---------------------------------------------------------------------------------------------


def _by_name(df: pl.DataFrame, policy: str = "standard", overrides=None):
    return {c.name: c for c in profile_structure(df, policy=policy, overrides=overrides)}


def test_detected_categoricals_default_to_pseudonym_except_under_research():
    df = _table(n=8000)               # 300 values: within the categorical limit of 5% of rows
    for policy in ("strict", "standard"):
        cols = _by_name(df, policy)
        for name in ("company_name", "phone"):
            assert cols[name].role == Role.PSEUDONYM, (policy, name)
            assert cols[name].logical_type == LogicalType.CATEGORICAL
            assert any("looks like personal data" in n and "role 'pseudonym' by default" in n
                       and "override role to 'feature'" in n for n in cols[name].notes)
        assert cols["trade_code"].role == Role.FEATURE and cols["trade_code"].notes == []
        assert cols["amount"].role == Role.FEATURE
    cols = _by_name(df, "research")
    for name in ("company_name", "phone"):
        assert cols[name].role == Role.FEATURE
        assert any("real values are kept under the research policy" in n
                   and "override role to 'pseudonym'" in n for n in cols[name].notes)
    custom = resolve_policy({"profile": "custom", "min_category_support": 5})
    assert custom.profile == "custom"
    cols = {c.name: c for c in profile_structure(df, policy=custom)}
    assert cols["company_name"].role == Role.PSEUDONYM


def test_overrides_decide_either_way():
    df = _table()
    cols = _by_name(df, overrides={"company_name": {"role": "feature"},
                                   "trade_code": {"role": "pseudonym"},
                                   "phone": {"role": "excluded"}})
    assert cols["company_name"].role == Role.FEATURE and cols["company_name"].overridden
    assert any("real values kept" in n for n in cols["company_name"].notes)
    assert cols["trade_code"].role == Role.PSEUDONYM
    assert cols["trade_code"].logical_type == LogicalType.CATEGORICAL
    assert any("set by override" in n for n in cols["trade_code"].notes)
    assert cols["phone"].role == Role.EXCLUDED
    # opting in under research, and a redundant opt-in on a detected column
    assert _by_name(df, "research", {"phone": {"role": "pseudonym"}})["phone"].role \
        == Role.PSEUDONYM
    assert _by_name(df, overrides={"phone": {"role": "pseudonym"}})["phone"].role \
        == Role.PSEUDONYM
    # a type-only override: categorical keeps the protection, anything else drops it
    assert _by_name(df, overrides={"phone": {"logical_type": "categorical"}})["phone"].role \
        == Role.PSEUDONYM
    text = _by_name(df, overrides={"phone": {"logical_type": "text"}})["phone"]
    assert text.role == Role.EXCLUDED and any("default dropped" in n for n in text.notes)
    with pytest.raises(ProfilingError, match="is a categorical"):
        _by_name(df, overrides={"phone": {"role": "pseudonym", "logical_type": "text"}})


def test_integer_column_can_be_opted_in_and_keeps_its_dtype():
    df = pl.DataFrame({"badge": (np.arange(3000) % 50 + 1000).astype(np.int64),
                       "x": np.random.default_rng(0).normal(size=3000)})
    assert _by_name(df)["badge"].role == Role.FEATURE          # a number unless told otherwise
    fp = Profiler(seed=0, overrides={"badge": {"role": "pseudonym"}}).fit(df)
    col = fp.manifest.column("badge")
    assert (col.role, col.logical_type, col.physical_dtype) == (
        Role.PSEUDONYM, LogicalType.CATEGORICAL, "Int64")
    out = Generator(fp).generate(2000, seed=1)
    assert out["badge"].dtype == pl.Int64 and out["badge"].null_count() == 0
    assert not set(out["badge"].to_list()) & set(df["badge"].to_list())
    assert out["badge"].n_unique() == 50


def test_detected_integer_phone_numbers_are_pseudonymised():
    rng = np.random.default_rng(1)
    real = 5_550_000_000 + rng.choice(5_000_000, 150, replace=False)
    df = pl.DataFrame({"phone": real[_zipf(150, 4000, 2)].astype(np.int64),
                       "phone_calls": rng.integers(0, 40, 4000),
                       "x": rng.normal(size=4000)})
    cols = _by_name(df)
    assert cols["phone"].role == Role.PSEUDONYM
    assert cols["phone"].min_value is None and cols["phone"].integer_valued is False
    assert cols["phone_calls"].role == Role.FEATURE
    assert cols["phone_calls"].logical_type == LogicalType.DISCRETE
    assert _by_name(df, "research")["phone"].logical_type == LogicalType.DISCRETE


def test_decision_does_not_flip_with_the_categorical_limit():
    # 600 values over 3000 rows: above the 5% limit, so an ordinary column is excluded as text
    idx = _zipf(600, 3000, 3)
    firms = _firms(600)
    df = pl.DataFrame({"company_name": [firms[i] for i in idx],
                       "label": [firms[i] for i in idx]})
    cols = _by_name(df)
    assert cols["label"].role == Role.EXCLUDED and cols["label"].logical_type == LogicalType.TEXT
    assert cols["company_name"].role == Role.PSEUDONYM
    note = " ".join(cols["company_name"].notes)
    assert "at any table size" in note and "would be excluded as text" in note
    assert "free text" not in note                 # the superseded decision is not repeated
    assert repeat_share(df["company_name"], STANDARD) >= PSEUDONYM_MIN_REPEAT_SHARE
    # under research the profiler's own decision stands, with a note
    research = _by_name(df, "research")["company_name"]
    assert research.role == Role.EXCLUDED
    assert any("looks like personal data" in n for n in research.notes)


def test_personal_column_whose_values_hardly_repeat_is_excluded_or_an_identifier():
    n = 2000
    rng = np.random.default_rng(0)
    # 1500 names over 2000 rows: neither unique enough for an identifier nor repeating
    names = [f"Person {i} Surname{i % 53}" for i in rng.integers(0, 1500, n)]
    phones = [f"{200 + i % 700}-555-{i:04d}" for i in range(n)]          # every one distinct
    digits = [str(5_550_000_000 + int(i)) for i in rng.integers(0, 1500, n)]
    df = pl.DataFrame({"applicant_name": names, "contact_phone": phones, "phone": digits})
    cols = _by_name(df)
    assert cols["applicant_name"].role == Role.EXCLUDED
    assert any("hardly repeat" in x for x in cols["applicant_name"].notes)
    # digit strings would otherwise be parsed and modeled as numbers
    assert cols["phone"].role == Role.EXCLUDED
    assert _by_name(df.rename({"phone": "reading"}))["reading"].role == Role.FEATURE
    # unique values are an identifier, as before, with a note
    assert cols["contact_phone"].role == Role.IDENTIFIER
    assert any("identifiers are regenerated" in x for x in cols["contact_phone"].notes)
    # opting in: by role, or by making the column categorical (the default then applies)
    assert _by_name(df, overrides={"applicant_name": {"role": "pseudonym"}})[
        "applicant_name"].role == Role.PSEUDONYM
    assert _by_name(df, overrides={"applicant_name": {"logical_type": "categorical"}})[
        "applicant_name"].role == Role.PSEUDONYM
    assert _by_name(df, overrides={"applicant_name": {"logical_type": "categorical",
                                                      "role": "feature"}})[
        "applicant_name"].role == Role.FEATURE


# ---------------------------------------------------------------------------------------------
# format 0.3 -> 0.4
# ---------------------------------------------------------------------------------------------


def _members(path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as zf:
        return {n: zf.read(n) for n in zf.namelist()}


def _edit_manifest(src, dst, edit):
    files = {k: v for k, v in _members(src).items() if k != "checksums.sha256"}
    m = json.loads(files["manifest.json"])
    edit(m)
    files["manifest.json"] = json.dumps(m).encode()
    lines = [f"{hashlib.sha256(d).hexdigest()}  {n}" for n, d in sorted(files.items())]
    files["checksums.sha256"] = ("\n".join(lines) + "\n").encode()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zf:
        for n in sorted(files):
            zf.writestr(n, files[n])
    return dst


def test_format_version_is_0_5():
    assert FORMAT_VERSION == "0.5.0"


def test_a_0_3_file_loads_and_generates_the_same(tmp_path):
    import warnings

    df = _table().select("trade_code", "amount")
    fp = Profiler(seed=0).fit(df)
    assert not any(c.role == Role.PSEUDONYM for c in fp.manifest.columns)
    assert "pseudonymised_columns" not in fp.diagnostics
    src = fp.save(tmp_path / "new.dfp")
    old = _edit_manifest(src, tmp_path / "old.dfp",
                         lambda m: m.__setitem__("fingerprint_version", "0.3.0"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = Fingerprint.load(old)
    assert loaded.manifest.fingerprint_version == "0.3.0"
    assert Generator(loaded).generate(500, seed=4).equals(Generator(fp).generate(500, seed=4))


def test_a_0_3_manifest_cannot_carry_the_pseudonym_role(tmp_path):
    fp = Profiler(seed=0).fit(_table())
    assert fp.manifest.fingerprint_version == "0.5.0"
    src = fp.save(tmp_path / "x.dfp")
    # (without the stand-ins and requires of format 0.5, which a 0.3 manifest may not carry)
    bad = _edit_manifest(src, tmp_path / "bad.dfp",
                         lambda m: (m.__setitem__("fingerprint_version", "0.3.0"),
                                    m["model"].pop("stand_ins", None),
                                    m.pop("requires", None)))
    with pytest.raises(FingerprintError, match=r"'pseudonym' column role .* requires "
                                               r"fingerprint_version >= 0\.4"):
        Fingerprint.load(bad)
    dumped = fp.manifest.model_dump(mode="json")
    with pytest.raises(ValueError, match="requires fingerprint_version"):
        Manifest.model_validate({**dumped, "fingerprint_version": "0.3.9"})
    # a pseudonym is a categorical by definition
    for c in dumped["columns"]:
        if c["role"] == "pseudonym":
            c["logical_type"] = "text"
    with pytest.raises(ValueError, match="must have logical_type 'categorical'"):
        Manifest.model_validate(dumped)
