"""Identifier formats and e-mail identifiers (ADR-0019), on fabricated values."""

from __future__ import annotations

import json
import re

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import resolve_policy
from ectype.generation.generator import Generator
from ectype.generation.identifiers import (
    Layout,
    format_capacity,
    format_values,
    keyed_permutation,
    keyed_permutation_inverse,
    run_alphabets,
)
from ectype.generation.parallel import generate_parallel
from ectype.profiler import Profiler
from ectype.profiling.shapes import PUBLIC_MAIL_PROVIDERS, identifier_spec, learn_formats
from ectype.types import Role

STANDARD = resolve_policy("standard")
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")


def _fit(df: pl.DataFrame, policy: str = "standard",
         email_domains: str | None = None) -> tuple[object, pl.DataFrame]:
    """Fit and generate; ``email_domains=None`` leaves the Profiler's default."""
    extra = {} if email_domains is None else {"email_domains": email_domains}
    fp = Profiler(policy, seed=3, suggest_constraints=False, **extra).fit(df)
    return fp, Generator(fp).generate(df.height, seed=5)


def _frame(ids: list[str], seed: int = 0) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    return pl.DataFrame({"record_id": ids, "x": r.normal(size=len(ids))})


def _shape(s: str) -> str:
    return re.sub(r"[0-9]", "9", re.sub(r"[a-z]", "a", re.sub(r"[A-Z]", "A", s)))


# --- the permutation and the layout -----------------------------------------------------------


def test_inverse_permutation_undoes_the_permutation():
    keys = np.array([11, 22, 33, 44, 55, 66], dtype=np.uint64)
    for space in (7, 1000, 36**5, 2**40 + 3):
        idx = np.arange(min(space, 5000), dtype=np.uint64)
        v = keyed_permutation(idx, space, keys)
        assert (v < space).all() and len(set(v.tolist())) == idx.size
        assert (keyed_permutation_inverse(v, space, keys) == idx).all()


def test_layout_round_trip_with_positions_beyond_the_permutation():
    runs = [{"literal": "K-"}, {"class": "alnum", "length": 14}]     # 62^14 > 2^60
    layout = Layout(run_alphabets(runs))
    assert layout.extra
    v = np.arange(1000, 1200, dtype=np.uint64)
    strings = layout.decode(v, extra_key=9)
    ok, num, match = layout.encode(strings, extra_key=9)
    assert ok.all() and match.all() and (num == v).all()
    assert not layout.encode(strings, extra_key=10)[2].all()


def test_sequence_keeps_counting_with_one_more_digit():
    fmt = {"runs": [{"literal": "CUST-"}, {"class": "digit", "length": 6}],
           "mode": "sequence", "start": 999_998}
    out = format_values(fmt, np.arange(3, dtype=np.uint64), np.zeros(0, np.uint64))
    assert out == ["CUST-999998", "CUST-999999", "CUST-1000000"]
    assert format_capacity(fmt) is None


# --- formats --------------------------------------------------------------------------------


def test_constant_prefix_is_kept_and_sequence_continues_above_the_source():
    ids = [f"CUST-{i:06d}" for i in range(100, 3100)]
    fp, out = _fit(_frame(ids))
    spec = fp.manifest.model.identifiers["record_id"]
    (fmt,) = spec.params["formats"]
    assert fmt["runs"] == [{"literal": "CUST-"}, {"class": "digit", "length": 6}]
    # the smallest power of ten above the largest source value (ADR-0031; was 3,100)
    assert fmt["mode"] == "sequence" and fmt["start"] == 10_000
    s = out["record_id"]
    assert bool(s.str.starts_with("CUST-").all())
    assert {_shape(v) for v in s.to_list()} == {"AAAA-999999"}
    assert not set(s.to_list()) & set(ids)
    assert s.n_unique() == s.len()
    assert "'CUST-' then 6 digits" in fp.manifest.column("record_id").notes[-1]


def test_constant_inner_run_and_case_are_kept():
    ids = [f"inv-2023-{i:05d}" for i in range(500)]
    fp, out = _fit(_frame(ids))
    (fmt,) = fp.manifest.model.identifiers["record_id"].params["formats"]
    assert fmt["runs"][0] == {"literal": "inv-2023-"}
    assert bool(out["record_id"].str.contains(r"^inv-2023-[0-9]{5}$").all())


def test_random_codes_keep_their_classes_and_never_equal_a_source_value():
    r = np.random.default_rng(1)
    hexes = sorted({"".join(r.choice(list("0123456789abcdef"), 12)) for _ in range(4000)})
    fp, out = _fit(_frame(hexes))
    (fmt,) = fp.manifest.model.identifiers["record_id"].params["formats"]
    assert fmt["mode"] == "random" and fmt["runs"] == [{"class": "hex", "length": 12}]
    s = out["record_id"]
    assert bool(s.str.contains(r"^[0-9a-f]{12}$").all())
    assert not set(s.to_list()) & set(hexes)


def test_tight_random_space_is_widened_rather_than_risk_a_source_value():
    r = np.random.default_rng(2)
    codes = sorted({"".join(r.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), 4))
                    for _ in range(6000)})
    formats, _, described = learn_formats(codes, STANDARD, len(codes), np.random.default_rng(0))
    (fmt,) = formats
    assert fmt["runs"] == [{"class": "upper", "length": 5}]
    assert "longer than the source" in described[0]
    out = format_values(fmt, np.arange(len(codes) * 3, dtype=np.uint64),
                        np.arange(6, dtype=np.uint64))
    assert not set(out) & set(codes)


def test_a_verified_random_format_has_no_source_value_among_its_positions():
    # a space small enough to enumerate: every position generation may use is checked
    r = np.random.default_rng(3)
    codes = sorted({f"Q{''.join(r.choice(list('0123456789'), 7))}" for _ in range(3000)})
    formats, _, _ = learn_formats(codes, STANDARD, len(codes), np.random.default_rng(4))
    (fmt,) = formats
    if fmt["mode"] == "random":
        everything = format_values(fmt, np.arange(int(fmt["limit"]), dtype=np.uint64),
                                   np.arange(6, dtype=np.uint64))
        assert len(set(everything)) == len(everything)
        assert not set(everything) & set(codes)


def test_two_formats_with_their_shares_and_rare_formats_are_not_stored():
    main = [f"CUST-{i:06d}" for i in range(2000)]
    legacy = [f"LEG{i:04d}" for i in range(300)]
    rare = ["SMITHJ-01", "SMITHJ-02", "SMITHJ-03"]      # three values: information, not format
    fp, out = _fit(_frame(main + legacy + rare))
    spec = fp.manifest.model.identifiers["record_id"]
    formats = spec.params["formats"]
    assert [f["runs"][0]["literal"] for f in formats] == ["CUST-", "LEG"]
    assert "SMITH" not in json.dumps(fp.manifest.model_dump(mode="json"))
    s = out["record_id"]
    assert not bool(s.str.starts_with("SMITH").any())
    share = float(s.str.starts_with("LEG").mean())
    assert 0.08 < share < 0.18                           # 300 of 2,303 values
    assert not set(s.to_list()) & set(main + legacy + rare)
    # three values with a rare format are fewer than the minimum: none, so the note does not
    # mention them either (ADR-0031)
    assert "had a format held by too few values" not in fp.manifest.column("record_id").notes[-1]


def test_format_support_follows_the_policy():
    # 15 values of a second format: a format under standard (10), not under strict (20)
    ids = [f"A-{i:05d}" for i in range(150)] + [f"ZZ{i:03d}" for i in range(15)]
    std = learn_formats(ids, resolve_policy("standard"), len(ids), np.random.default_rng(0))
    strict = learn_formats(ids, resolve_policy("strict"), len(ids), np.random.default_rng(0))
    assert len(std[0]) == 2 and len(strict[0]) == 1


def test_formats_are_chunk_invariant_and_parallel_equals_sequential(tmp_path):
    r = np.random.default_rng(6)
    ids = [f"CUST-{i:06d}" for i in range(4000)]
    ids += sorted({"".join(r.choice(list("0123456789ABCDEF"), 10)) for _ in range(1000)})
    fp = Profiler(seed=1).fit(_frame(ids))
    assert len(fp.manifest.model.identifiers["record_id"].params["formats"]) == 2
    gen = Generator(fp)
    a = gen.generate(5000, seed=2, chunk_size=700)["record_id"]
    b = gen.generate(5000, seed=2, chunk_size=5000)["record_id"]
    assert a.to_list() == b.to_list()
    assert gen.generate(5000, seed=3)["record_id"].to_list() != a.to_list()
    path = tmp_path / "par.parquet"
    generate_parallel(fp, 5000, seed=2, chunk_size=700, workers=2, path=path)
    assert pl.read_parquet(path)["record_id"].to_list() == a.to_list()


def test_old_parameters_remain_for_readers_without_formats():
    ids = [f"CUST-{i:06d}" for i in range(500)]
    spec, _ = identifier_spec(pl.Series("record_id", ids), _col("record_id"), STANDARD, 0)
    # the shape in the 0.1.0 pattern language, with the literal prefix written as its class:
    # an engine before 0.2 fills every position at random, and with the prefix kept it drew
    # from the space the source keys are in (146 of 12,000 generated keys were source keys)
    assert spec.params["pattern"] == "AAAA-999999" and spec.params["length"] == 11
    from ectype.fingerprint.schema import ModelSpec
    legacy = ModelSpec(kind="string_token", params={
        k: v for k, v in spec.params.items() if k not in ("formats", "email")})
    from ectype.generation.identifiers import generate_identifier
    from ectype.rng import stream
    old = generate_identifier(legacy, _col("record_id"), 5000, 0,
                              stream(1, "identifier", "key"), stream(1, "chunk"))
    assert not set(old.to_list()) & set(ids)
    assert old.str.contains(r"^[A-Z]{4}-[0-9]{6}$").all()


def _col(name: str):
    from ectype.fingerprint.schema import ColumnSchema
    from ectype.types import LogicalType
    return ColumnSchema(name=name, physical_dtype="String", logical_type=LogicalType.STRING,
                        role=Role.IDENTIFIER, nullable=False)


# --- e-mail addresses ---------------------------------------------------------------------


def _addresses(n: int, seed: int = 0) -> list[str]:
    r = np.random.default_rng(seed)
    syl = ["ka", "lo", "mi", "ne", "ru", "sa", "to", "vi", "ze", "dar"]
    employers = [f"{''.join(r.choice(syl, 3))}corp.com" for _ in range(8)]
    out, seen = [], set()
    for i in range(n):
        u = r.random()
        dom = ("gmail.com" if u < 0.45 else "yahoo.com" if u < 0.6
               else employers[int(r.integers(0, 8))] if u < 0.85
               else f"tiny{i}.org")                     # one address per small domain
        local = f"{''.join(r.choice(syl, 2))}.{''.join(r.choice(syl, 3))}"
        if r.random() < 0.3:
            local += str(r.integers(1, 99))
        a = f"{local}@{dom}"
        while a in seen:
            a = f"{local}{r.integers(100, 999)}@{dom}"
        seen.add(a)
        out.append(a)
    return out


def test_email_identifier_looks_like_email_and_never_equals_a_source_address():
    real = _addresses(6000)
    fp, out = _fit(_frame(real), email_domains="providers")
    col = fp.manifest.column("record_id")
    assert col.role == Role.IDENTIFIER
    s = out["record_id"]
    assert bool(s.str.contains(EMAIL.pattern).all())
    assert bool((s == s.str.to_lowercase()).all())
    assert not set(s.to_list()) & set(real)
    real_locals = {a.split("@")[0] for a in real}
    assert not {a.split("@")[0] for a in s.to_list()} & real_locals
    domains = s.str.split("@").list.last()
    real_domains = {a.split("@")[1] for a in real}
    kept = set(domains.to_list()) & real_domains
    assert kept <= PUBLIC_MAIL_PROVIDERS and kept == {"gmail.com", "yahoo.com"}
    # employers (frequent or rare) never survive; their rows go to stand-in domains
    assert bool(domains.filter(~domains.is_in(list(kept))).str.ends_with(".example.com").all())
    share = float(domains.is_in(["gmail.com", "yahoo.com"]).mean())
    assert 0.55 < share < 0.65
    assert "e-mail addresses generated" in col.notes[-1]


@pytest.mark.parametrize("email_domains", ["providers", None])
def test_email_identifier_stores_no_local_part_and_no_private_domain(email_domains):
    real = _addresses(4000, seed=1)
    fp, _ = _fit(_frame(real), email_domains=email_domains)
    text = json.dumps(fp.manifest.model_dump(mode="json"))
    private = {a.split("@")[1] for a in real} - PUBLIC_MAIL_PROVIDERS
    assert not [d for d in private if d in text]
    locals_ = {a.split("@")[0] for a in real}
    assert not [x for x in locals_ if len(x) >= 5 and f'"{x}' in text]


def test_email_case_is_kept():
    real = [a.split("@")[0].upper() + "@" + a.split("@")[1] for a in _addresses(3000, seed=2)]
    _, out = _fit(_frame(real))
    local = out["record_id"].str.split("@").list.first()
    assert bool((local == local.str.to_uppercase()).all())


def test_strict_keeps_fewer_provider_domains():
    real = _addresses(2000, seed=4)
    # 15 addresses at a third provider: kept under standard (10), replaced under strict (20)
    real += [f"zeta.kaloru{i}@icloud.com" for i in range(15)]
    fp_std, _ = _fit(_frame(real), "standard", "providers")
    fp_str, _ = _fit(_frame(real), "strict", "providers")

    def kept(fp):
        email = fp.manifest.model.identifiers["record_id"].params["email"]
        return {d["name"] for d in email["domains"]}

    assert "icloud.com" in kept(fp_std) and "icloud.com" not in kept(fp_str)


@pytest.mark.parametrize("email_domains", ["providers", None])
@pytest.mark.parametrize("policy", ["strict", "standard", "research"])
def test_rare_domains_never_survive_under_any_policy(policy, email_domains):
    real = _addresses(3000, seed=5)
    fp, out = _fit(_frame(real), policy, email_domains)
    rare = {a.split("@")[1] for a in real if a.split("@")[1].startswith("tiny")}
    assert not set(out["record_id"].str.split("@").list.last().to_list()) & rare


def _archive_text(fp, tmp_path) -> str:
    import io
    import zipfile

    path = tmp_path / "fp.dfp"
    fp.save(path)
    parts = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            data = z.read(name)
            parts.append(name)
            if name.endswith(".npy"):
                arr = np.load(io.BytesIO(data), allow_pickle=False)
                if arr.dtype.kind in "US":
                    parts.extend(map(str, arr.ravel().tolist()))
            else:
                parts.append(data.decode("utf-8", "replace"))
    return "\x00".join(parts)


@pytest.mark.parametrize("policy", ["standard", "strict",
                                    {"profile": "standard", "min_category_support": 30}])
def test_provider_below_the_policy_minimum_is_never_written(policy, tmp_path):
    support = resolve_policy(policy).min_category_support
    real = _addresses(3000, seed=7)
    # one fewer address than the minimum at a public provider that is otherwise absent
    real += [f"vala.moru{i}@icloud.com" for i in range(support - 1)]
    fp, out = _fit(_frame(real), policy, "providers")
    assert "icloud.com" not in _archive_text(fp, tmp_path)
    assert not bool(out["record_id"].str.ends_with("@icloud.com").any())
    # the same provider at the minimum is kept (the rule is the support minimum, nothing else)
    real += [f"vala.moru{support}@icloud.com"]
    fp2, _ = _fit(_frame(real), policy, "providers")
    kept = {d["name"] for d in fp2.manifest.model.identifiers["record_id"].params["email"][
        "domains"]}
    assert "icloud.com" in kept


def test_research_keeps_providers_but_never_a_private_domain(tmp_path):
    # research has a support minimum of 1: no provider can be below it, and a provider held
    # by one address is kept; private domains are replaced under research too
    real = _addresses(3000, seed=8) + ["solo.person@icloud.com"]
    fp, out = _fit(_frame(real), "research", "providers")
    text = _archive_text(fp, tmp_path)
    assert "icloud.com" in text
    private = {a.split("@")[1] for a in real} - PUBLIC_MAIL_PROVIDERS
    assert not [d for d in private if d in text]
    assert not set(out["record_id"].str.split("@").list.last().to_list()) & private


def _archive_bytes(fp, tmp_path) -> list[bytes]:
    """The saved fingerprint's bytes: the file itself and every member, decompressed."""
    import zipfile

    path = tmp_path / "fp_bytes.dfp"
    fp.save(path)
    out = [path.read_bytes()]
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            out += [name.encode("utf-8"), z.read(name)]
    return out


def _domain_in_bytes(domain: str, blobs: list[bytes]) -> bool:
    # JSON members are UTF-8; text arrays in .npy members are UTF-32 (little-endian)
    needles = (domain.encode("utf-8"), domain.encode("utf-32-le"))
    return any(n in b for b in blobs for n in needles)


@pytest.mark.parametrize("email_domains", [None, "replace"])
def test_default_fit_stores_no_source_domain(email_domains, tmp_path):
    # the default (ADR-0019 addendum): no domain of the source, public provider or not, is in
    # the saved fingerprint, and every generated address is at one reserved domain
    real = _addresses(3000, seed=9)
    extra = {} if email_domains is None else {"email_domains": email_domains}
    fp = Profiler(seed=3, **extra).fit(_frame(real))
    assert "email_domains" not in fp.manifest.provenance.config
    source_domains = {a.split("@")[1] for a in real}
    assert {"gmail.com", "yahoo.com"} <= source_domains
    blobs = _archive_bytes(fp, tmp_path)
    assert not [d for d in source_domains if _domain_in_bytes(d, blobs)]
    assert not [d for d in source_domains if d in _archive_text(fp, tmp_path)]
    email = fp.manifest.model.identifiers["record_id"].params["email"]
    assert email["domains"] == [{"name": "example.com", "weight": 1.0}]
    assert email["stand_in_domains"] == [] and "pool" not in email
    assert "email_domains='replace'" in fp.manifest.column("record_id").notes[-1]
    out = Generator(fp).generate(3000, seed=5)["record_id"]
    assert bool(out.str.contains(EMAIL.pattern).all())
    assert set(out.str.split("@").list.last().to_list()) == {"example.com"}
    assert not set(out.to_list()) & set(real)
    # the same check on the explicit choice finds the providers it keeps
    fp_prov = Profiler(seed=3, email_domains="providers").fit(_frame(real))
    assert _domain_in_bytes("gmail.com", _archive_bytes(fp_prov, tmp_path))


def test_email_domains_is_recorded_only_when_not_the_default():
    assert Profiler().email_domains == "replace"
    assert "email_domains" not in Profiler(seed=3).config()
    assert "email_domains" not in Profiler(seed=3, email_domains="replace").config()
    assert Profiler(seed=3, email_domains="providers").config()["email_domains"] == "providers"
    with pytest.raises(ValueError, match="email_domains"):
        Profiler(email_domains="all")
