"""Structural relationship modeling (format 0.3, ADR-0005): expression forms, planning,
compilation, generation and the 0.2 -> 0.3 format path."""

from __future__ import annotations

import hashlib
import json
import zipfile

import numpy as np
import polars as pl
import pytest

from ectype._version import FORMAT_VERSION
from ectype.compiler.plan import compile_plan
from ectype.errors import FingerprintError
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.schema import (
    ConstraintSpec,
    Manifest,
    SuggestedConstraint,
    TransformSpec,
)
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.profiling.structural import profile_structure
from ectype.profiling.structure import (
    LATENT_PREFIX,
    StructuredEncoder,
    check_transforms,
    identity_form,
    ordering_form,
    plan_transforms,
)

N = 2000


def _ordered(seed: int = 0, n: int = N) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    start = r.uniform(0, 100, n)
    return pl.DataFrame({"start": start, "end": start + r.gamma(2.0, 3.0, n),
                         "x": r.normal(size=n)})


def _plan(df: pl.DataFrame, confirmed=(), suggestions=None, mode="auto"):
    cols = profile_structure(df, policy="standard")
    specs = [c if isinstance(c, ConstraintSpec) else
             ConstraintSpec(id=f"user_{i}", expression=c) for i, c in enumerate(confirmed)]
    return plan_transforms(df, cols, "standard", specs, suggestions or [], mode=mode)


def _sugg(expr: str, family: str = "ordering", confidence: float = 1.0,
          violations: int = 0) -> SuggestedConstraint:
    return SuggestedConstraint(id=f"c_{abs(hash(expr)) % 10**12:012d}", expression=expr,
                               family=family, support=N, violations=violations,
                               confidence=confidence, confidence_label="high")


# ---------------------------------------------------------------------------------------------
# expression forms
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, expected", [
    ("a <= b", ("a", "b", False)),
    ("a < b", ("a", "b", True)),
    ("b >= a", ("a", "b", False)),
    ("b > a", ("a", "b", True)),
    ("b - a >= 0", ("a", "b", False)),
    ("b - a > 0", ("a", "b", True)),
    ("a - b <= 0", ("a", "b", False)),
    ("0 <= b - a", ("a", "b", False)),
    ("0 > a - b", ("a", "b", True)),
    ("a <= 5", None),
    ("a + b <= c", None),
    ("a <= a", None),
    ("a == b", None),
])
def test_ordering_form(text, expected):
    assert ordering_form(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("total == qty * price", ("total", "*", "qty", "price")),
    ("qty * price == total", ("total", "*", "qty", "price")),
    ("net == gross - tax", ("net", "-", "gross", "tax")),
    ("abs(total - qty * price) <= 0.01", ("total", "*", "qty", "price")),
    ("abs(c - (a + b)) <= 0.01", ("c", "+", "a", "b")),
    ("abs(c - a * b) <= 1e-06 * abs(c) + 1e-09", ("c", "*", "a", "b")),
    ("c == a / b", None),
    ("c == a + 1", None),
    ("abs(c - a * b) <= d", None),
    ("c == c * b", None),
    ("a <= b", None),
])
def test_identity_form(text, expected):
    assert identity_form(text) == expected


# ---------------------------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------------------------


def test_confirmed_ordering_is_always_applied_even_without_correlation():
    r = np.random.default_rng(1)
    df = pl.DataFrame({"a": r.uniform(0, 1, N), "b": r.uniform(1, 2, N)})   # independent
    for mode in ("auto", "confirmed"):
        transforms, diag = _plan(df, ["a <= b"], mode=mode)
        assert [(t.kind, t.target, t.inputs) for t in transforms] == [("difference", "b",
                                                                        ["a"])]
        p = transforms[0].params
        assert p["latent"] == f"{LATENT_PREFIX}b" and p["sign"] == 1 and p["unit"] == "num"
        assert p["source"] == "confirmed" and p["constraint"] == "user_0"
        assert diag["applied"][0]["target"] == "b"


def test_off_mode_plans_nothing():
    transforms, diag = _plan(_ordered(), ["start <= end"], [_sugg("start <= end")], mode="off")
    assert transforms == [] and diag == {"mode": "off", "applied": [], "enforced": [],
                                         "implied": [], "skipped": []}


def test_auto_criteria_for_suggested_orderings():
    df = _ordered()
    # meets every criterion
    t, _ = _plan(df, suggestions=[_sugg("start < end")])
    assert [(x.target, x.params["source"], x.params["strict"]) for x in t] == [
        ("end", "suggested", True)]
    # confirmed mode ignores suggestions
    assert _plan(df, suggestions=[_sugg("start < end")], mode="confirmed")[0] == []
    # a confidence below 0.99 disqualifies it
    t, diag = _plan(df, suggestions=[_sugg("start < end", confidence=0.95)])
    assert t == [] and "0 violations" in diag["not_selected"][0]["reason"]
    # a suggestion with violations is measured on the data (ADR-0009). Ties are all that can
    # break ``start < end`` here: ``start <= end`` holds on every row and is modeled as such
    [x], _ = _plan(df, suggestions=[_sugg("start < end", violations=1)])
    assert (x.target, x.params["strict"], x.params["source"]) == ("end", False, "suggested")
    assert "signed" not in x.params


def test_auto_skips_uncorrelated_and_barely_overlapping_orderings():
    r = np.random.default_rng(2)
    a = np.exp(r.normal(10.6, 0.4, N))
    df = pl.DataFrame({
        "a": a,
        "b": a.max() + r.uniform(0, 1000, N),   # always above a, but unrelated (|Spearman| ~ 0)
        "debt": a * r.beta(2, 6, N),           # a quarter of a: correlated, barely overlapping
    })
    t, diag = _plan(df, suggestions=[_sugg("a <= b"), _sugg("debt <= a")])
    assert t == []
    reasons = {d["expression"]: d["reason"] for d in diag["not_selected"]}
    assert "Spearman" in reasons["a <= b"]
    assert "barely overlap" in reasons["debt <= a"]
    # confirmed, both are guaranteed all the same; how is chosen by dependence (ADR-0009):
    # the gap to the unrelated ``b`` is ``a`` itself up to a constant, so ``b = a + delta``
    # would smear ``b`` over the range of ``a``, while ``a = b - delta`` keeps both columns;
    # ``debt`` then keeps its own marginal and is redrawn where it exceeds ``a``
    t, diag = _plan(df, ["a <= b", "debt <= a"])
    assert [(x.target, x.inputs, x.params["sign"]) for x in t] == [("a", ["b"], -1)]
    assert [(e["target"], e["upper"]) for e in diag["enforced"]] == [("debt", ["a"])]
    assert "would distort" in diag["enforced"][0]["no_transform"]
    assert diag["skipped"] == []


def test_chain_becomes_adjacent_differences_in_topological_order():
    r = np.random.default_rng(3)
    a = r.uniform(0, 100, N)
    b = a + r.gamma(2.0, 3.0, N)
    c = b + r.gamma(2.0, 3.0, N)
    df = pl.DataFrame({"a": a, "b": b, "c": c})
    # the long edge first: planning must still pick the transitive reduction
    sugg = [_sugg("a < c"), _sugg("b < c"), _sugg("a < b")]
    t, diag = _plan(df, suggestions=sugg)
    assert [(x.target, x.inputs) for x in t] == [("b", ["a"]), ("c", ["b"])]
    assert diag["implied"][0]["expression"] == "a < c"
    assert "a <= b <= c" in diag["implied"][0]["reason"]


def test_shared_target_reverses_the_second_ordering():
    r = np.random.default_rng(4)
    end = r.uniform(0, 100, N)
    df = pl.DataFrame({"start": end - r.gamma(2, 2, N), "created": end - r.gamma(2, 5, N),
                       "end": end})
    t, _ = _plan(df, ["start <= end", "created <= end"])
    by = {x.target: x for x in t}
    assert by["end"].inputs == ["start"] and by["end"].params["sign"] == 1
    assert by["created"].inputs == ["end"] and by["created"].params["sign"] == -1


def test_cyclic_orderings_and_cycles_are_skipped():
    r = np.random.default_rng(5)
    a = r.uniform(0, 1, N)
    t, diag = _plan(pl.DataFrame({"a": a, "b": a.copy()}), ["a <= b", "b <= a"])
    assert t == [] and all("cyclic" in s["reason"] for s in diag["skipped"])


def test_identity_wins_over_an_ordering_on_its_target():
    r = np.random.default_rng(6)
    qty = r.integers(1, 5, N)
    price = np.round(r.gamma(3, 8, N), 2)
    df = pl.DataFrame({"qty": qty, "price": price, "total": np.round(qty * price, 2)})
    t, diag = _plan(df, ["price <= total"],
                    [_sugg("abs(total - qty * price) <= 0.01", family="identity")])
    assert [(x.kind, x.target, x.inputs, x.params["op"], x.params["decimals"]) for x in t] == [
        ("identity", "total", ["qty", "price"], "*", 2)]
    assert "cycle" in diag["skipped"][0]["reason"]


def test_null_patterns_decide_the_direction_or_skip():
    df = _ordered()
    r = np.random.default_rng(7)
    start = df["start"].to_numpy().copy()
    start[r.random(N) < 0.05] = np.nan            # start missing while end is present
    one_sided = df.with_columns(pl.Series("start", start).fill_nan(None))
    # end = start + d cannot reproduce those rows, start = end - d can (d is missing there)
    t, diag = _plan(one_sided, ["start <= end"])
    assert [(x.target, x.inputs, x.params["sign"]) for x in t] == [("start", ["end"], -1)]
    # missing on both sides: no direction fits
    end = df["end"].to_numpy().copy()
    end[r.random(N) < 0.05] = np.nan
    both = one_sided.with_columns(pl.Series("end", end).fill_nan(None))
    # (a confirmed ordering is then enforced by redrawing ``end`` from its own marginal)
    t, diag = _plan(both, ["start <= end"])
    assert t == [] and diag["skipped"] == []
    assert diag["enforced"][0]["no_transform"].count("incompatible nulls") == 2
    assert (diag["enforced"][0]["target"], diag["enforced"][0]["lower"]) == ("end", ["start"])
    # below 1% of such rows the natural direction is kept (the rate is recorded)
    start = df["start"].to_numpy().copy()
    start[:10] = np.nan
    ok = df.with_columns(pl.Series("start", start).fill_nan(None))
    t, diag = _plan(ok, ["start <= end"])
    assert [x.target for x in t] == ["end"] and diag["applied"][0]["null_mismatch_rate"] > 0


def test_identity_with_its_own_missingness_is_skipped():
    r = np.random.default_rng(8)
    a, b = r.normal(10, 1, N), r.normal(5, 1, N)
    c = np.where(r.random(N) < 0.05, np.nan, a + b)
    df = pl.DataFrame({"a": a, "b": b, "c": c}).with_columns(pl.col("c").fill_nan(None))
    t, diag = _plan(df, ["c == a + b"])
    assert t == [] and "'c' is null in" in diag["skipped"][0]["reason"]


def test_ineligible_columns_and_value_domains():
    r = np.random.default_rng(9)
    days = r.integers(0, 100, N)
    df = pl.DataFrame({
        "d": pl.Series(np.datetime64("2024-01-01") + days.astype("timedelta64[D]")),
        "ts": pl.Series(np.datetime64("2024-01-01T00:00:00")
                        + ((days + 1) * 86_400_000_000).astype("timedelta64[us]")),
        "n": days.astype(float),
        "cat": r.choice(["x", "y"], N),
    })
    t, diag = _plan(df, ["d <= ts", "n <= d"])
    assert t == []
    assert all("incompatible value domains" in s["reason"] for s in diag["skipped"])


# ---------------------------------------------------------------------------------------------
# compilation and validation of recorded transforms
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fp() -> Fingerprint:
    return Profiler(seed=0, constraints=["start <= end"]).fit(_ordered())


def test_plan_hides_the_latent_and_produces_the_target(fp):
    plan = compile_plan(fp)
    assert [t.target for t in plan.transforms] == ["end"]
    assert plan.hidden_columns == ["__delta__end"]
    assert plan.feature_columns == ["start", "__delta__end", "x"]
    assert plan.decoded_columns == ["start", "x", "end"]
    assert plan.output_columns == ["start", "end", "x"]
    assert "end" not in fp.manifest.model.marginals
    assert {"__delta__end", "start", "x"} <= set(fp.manifest.model.marginals)
    assert any("holds by construction" in n for n in plan.notes)
    assert plan.describe()["transforms"] == [{"kind": "difference", "target": "end",
                                              "inputs": ["start"]}]


def test_expressions_may_not_reference_the_latent(fp):
    bad = fp.copy()
    bad.manifest.constraints.confirmed.append(
        ConstraintSpec(id="peek", expression="__delta__end >= 0"))
    with pytest.raises(Exception, match="not generated"):
        compile_plan(bad)


@pytest.mark.parametrize("edit, match", [
    (lambda t: t.update(kind="ratio"), "unknown kind 'ratio'"),
    (lambda t: t["params"].update(scale=2.0), r"\['scale'\] are not understood"),
    (lambda t: t["params"].pop("sign"), r"missing parameter\(s\) \['sign'\]"),
    (lambda t: t.update(inputs=["start", "x"]), "needs 1 distinct input"),
    (lambda t: t["params"].update(latent="x"), "must be unique"),
    (lambda t: t["params"].update(unit="d"), "does not match"),
])
def test_transforms_this_engine_does_not_understand_are_rejected(fp, edit, match):
    bad = fp.copy()
    raw = bad.manifest.model.transforms[0].model_dump()
    edit(raw)
    bad.manifest.model.transforms = [TransformSpec.model_validate(raw)]
    with pytest.raises(FingerprintError, match=match):
        Generator(bad)


def test_a_latent_without_its_transform_is_rejected(fp):
    """What an older reader sees after dropping ``model.transforms`` as an unknown field."""
    stripped = fp.copy()
    stripped.manifest.model.transforms = []
    with pytest.raises(FingerprintError, match=r"\['__delta__end'\] are neither source columns"):
        Generator(stripped)


def test_check_transforms_detects_cycles_and_double_targets(fp):
    schemas = {c.name: c for c in fp.manifest.columns}
    base = fp.manifest.model.transforms[0]
    back = TransformSpec(kind="difference", target="start", inputs=["end"],
                         params={**base.params, "latent": "__delta__start", "sign": -1})
    assert any("cycle" in p for p in check_transforms([base, back], schemas))
    twice = base.model_copy(update={"inputs": ["x"]})
    assert any("more than one" in p for p in check_transforms([base, twice], schemas))


# ---------------------------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------------------------


def test_generation_holds_by_construction_and_never_shows_the_latent(fp):
    gen = Generator(fp)
    assert isinstance(gen.encoder, StructuredEncoder)
    out = gen.generate(3000, seed=1)
    assert out.columns == ["start", "end", "x"]
    assert (out["start"] <= out["end"]).all()
    assert gen.last_manifest.constraints["user_1"].violations == 0
    assert gen.last_manifest.acceptance_rate == 1.0
    # the same fingerprint, saved and loaded, generates the same rows
    assert out.equals(Generator(fp.copy()).generate(3000, seed=1))


def test_rejection_mask_accepts_source_or_latent_columns(fp):
    gen = Generator(fp)
    src = pl.DataFrame({"start": [1.0, 5.0], "end": [2.0, 4.0], "x": [0.0, 0.0]})
    assert gen.rejection_mask(src).tolist() == [False, True]
    lat = pl.DataFrame({"start": [1.0, 5.0], "__delta__end": [1.0, 0.5], "x": [0.0, 0.0]})
    assert gen.rejection_mask(lat).tolist() == [False, False]


def test_structured_encoder_round_trips_source_columns(fp):
    gen = Generator(fp)
    enc = gen.encoder
    assert enc.columns == ["start", "end", "x"]
    assert enc.latent_columns == list(gen.joint.columns)
    rows = _ordered(seed=11, n=200)
    z = enc.encode(rows, np.random.default_rng(0))
    back = enc.decode(z)
    assert back.columns == ["start", "end", "x"]
    np.testing.assert_allclose(back["end"].to_numpy(), rows["end"].to_numpy(), rtol=1e-3)


def test_mode_off_keeps_every_column_modeled_and_enforces_by_rejection():
    df = _ordered()
    fp_off = Profiler(seed=0, constraints=["start <= end"], structure="off").fit(df)
    model = fp_off.manifest.model
    assert model.transforms == [] and set(model.marginals) == {"start", "end", "x"}
    assert not any(k.startswith(LATENT_PREFIX) for k in model.encodings)
    assert fp_off.manifest.diagnostics["structure"]["mode"] == "off"
    gen = Generator(fp_off)
    assert not isinstance(gen.encoder, StructuredEncoder)
    out = gen.generate(3000, seed=1)
    assert (out["start"] <= out["end"]).all()                 # enforced ...
    assert gen.last_manifest.constraints["user_1"].violations > 0   # ... by rejecting rows
    assert gen.last_manifest.acceptance_rate < 1.0


def test_off_mode_matches_auto_when_nothing_is_detected():
    r = np.random.default_rng(12)
    df = pl.DataFrame({"a": r.normal(size=800), "b": r.gamma(2.0, size=800),
                       "c": r.choice(["u", "v"], 800)})
    a = Profiler(seed=3).fit(df)
    b = Profiler(seed=3, structure="off").fit(df)
    assert a.manifest.model == b.manifest.model
    assert Generator(a).generate(500, seed=2).equals(Generator(b).generate(500, seed=2))


def test_invalid_structure_mode():
    with pytest.raises(ValueError, match="structure must be one of"):
        Profiler(structure="sometimes")


def test_unsigned_and_mirrored_constraint_forms_are_modeled():
    r = np.random.default_rng(13)
    start = r.integers(0, 50, N)
    df = pl.DataFrame({"start": pl.Series(start, dtype=pl.UInt8),
                       "end": pl.Series(start + r.integers(0, 50, N), dtype=pl.UInt8)})
    fp_u = Profiler(seed=0, constraints=["end - start >= 0"]).fit(df)
    assert [t.target for t in fp_u.manifest.model.transforms] == ["end"]
    assert fp_u.manifest.model.transforms[0].params["latent_type"] == "discrete"
    gen = Generator(fp_u)
    out = gen.generate(3000, seed=1)
    assert out.schema == df.schema
    assert (out["end"].cast(pl.Int64) >= out["start"].cast(pl.Int64)).all()
    assert gen.last_manifest.acceptance_rate == 1.0


def test_timezone_aware_timestamps():
    r = np.random.default_rng(14)
    base = np.datetime64("2024-01-01T00:00:00")
    s = (r.uniform(0, 365 * 86400, N) * 1e6).astype("timedelta64[us]")
    d = (r.gamma(2, 3600, N) * 1e6).astype("timedelta64[us]")
    df = pl.DataFrame({"opened": pl.Series(base + s), "closed": pl.Series(base + s + d)})
    df = df.with_columns(pl.all().dt.replace_time_zone("UTC")
                         .dt.convert_time_zone("Europe/Berlin"))
    fp_t = Profiler(seed=0, constraints=["opened <= closed"]).fit(df)
    t = fp_t.manifest.model.transforms[0]
    assert (t.target, t.params["unit"], t.params["latent_type"]) == ("closed", "us",
                                                                     "continuous")
    gen = Generator(fp_t)
    out = gen.generate(2000, seed=1)
    assert out.schema == df.schema
    assert (out["opened"] <= out["closed"]).all() and gen.last_manifest.acceptance_rate == 1.0


def test_mutating_the_base_moves_the_target():
    fp_m = Profiler(seed=0, constraints=["start <= end"]).fit(_ordered())
    moved = fp_m.mutate(column="start", shift=10.0)
    a = Generator(fp_m).generate(2000, seed=1)
    b = Generator(moved).generate(2000, seed=1)
    gap_a = (a["end"] - a["start"]).mean()
    gap_b = (b["end"] - b["start"]).mean()
    assert b["start"].mean() == pytest.approx(a["start"].mean() + 10.0, abs=0.5)
    assert gap_b == pytest.approx(gap_a, rel=0.02)            # durations are preserved


# ---------------------------------------------------------------------------------------------
# format 0.2 -> 0.3
# ---------------------------------------------------------------------------------------------


def _members(path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as zf:
        return {n: zf.read(n) for n in zf.namelist()}


def _write(path, files: dict[str, bytes]):
    files = {k: v for k, v in files.items() if k != "checksums.sha256"}
    lines = [f"{hashlib.sha256(d).hexdigest()}  {n}" for n, d in sorted(files.items())]
    files["checksums.sha256"] = ("\n".join(lines) + "\n").encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for n in sorted(files):
            zf.writestr(n, files[n])
    return path


def _edit_manifest(src, dst, edit):
    files = _members(src)
    m = json.loads(files["manifest.json"])
    edit(m)
    files["manifest.json"] = json.dumps(m).encode()
    return _write(dst, files)


def test_format_version_is_0_4():
    assert FORMAT_VERSION == "0.4.0"


def test_a_0_2_file_loads_with_no_transforms(tmp_path):
    import warnings

    fp_off = Profiler(seed=0, constraints=["start <= end"], structure="off").fit(_ordered())
    src = fp_off.save(tmp_path / "new.dfp")

    def as_0_2(m):
        m["fingerprint_version"] = "0.2.0"
        del m["model"]["transforms"]                      # 0.2 had no such fields
        del m["model"]["orderings"]
        m["model"]["generation_order"] = ["joint", "conditional", "identifiers", "derived",
                                          "missingness", "constraints"]
        del m["diagnostics"]["structure"]
        m["provenance"]["config"].pop("structure")

    old = _edit_manifest(src, tmp_path / "old.dfp", as_0_2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = Fingerprint.load(old)
    assert loaded.manifest.fingerprint_version == "0.2.0"
    assert loaded.manifest.model.transforms == []
    out = Generator(loaded).generate(1000, seed=4)
    assert out.equals(Generator(fp_off).generate(1000, seed=4))


def test_a_0_2_manifest_cannot_carry_transforms(tmp_path, fp):
    src = fp.save(tmp_path / "x.dfp")
    bad = _edit_manifest(src, tmp_path / "bad.dfp",
                         lambda m: m.__setitem__("fingerprint_version", "0.2.0"))
    with pytest.raises(FingerprintError, match=r"requires fingerprint_version >= 0\.3"):
        Fingerprint.load(bad)
    with pytest.raises(ValueError, match="requires fingerprint_version"):
        Manifest.model_validate({**fp.manifest.model_dump(mode="json"),
                                 "fingerprint_version": "0.2.1"})


def test_newer_minor_with_unknown_transform_semantics_fails_at_compile(tmp_path, fp):
    src = fp.save(tmp_path / "x.dfp")

    def newer(m):
        m["fingerprint_version"] = "0.5.0"
        m["model"]["transforms"][0]["kind"] = "ratio"

    loaded = Fingerprint.load(_edit_manifest(src, tmp_path / "newer.dfp", newer))
    assert loaded.manifest.model.transforms[0].kind == "ratio"     # loads (compare, inspect)
    with pytest.raises(FingerprintError, match="unknown kind 'ratio'"):
        Generator(loaded)                                          # but never mis-generates

    def new_param(m):
        m["fingerprint_version"] = "0.5.0"
        m["model"]["transforms"][0]["params"]["scale"] = 2.0

    loaded = Fingerprint.load(_edit_manifest(src, tmp_path / "param.dfp", new_param))
    with pytest.raises(FingerprintError, match="not understood"):
        Generator(loaded)


def test_transformed_fingerprint_round_trips_through_the_container(tmp_path, fp):
    p = fp.save(tmp_path / "t.dfp")
    loaded = Fingerprint.load(p)
    assert loaded.manifest.fingerprint_version == FORMAT_VERSION
    assert loaded.manifest.model.transforms == fp.manifest.model.transforms
    assert loaded.content_hash() == fp.content_hash()
    assert Generator(loaded).generate(500, seed=9).equals(Generator(fp).generate(500, seed=9))
