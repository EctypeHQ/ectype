from __future__ import annotations

import json
import re
import time

import numpy as np
import polars as pl
import pytest

from ectype.errors import GenerationError
from ectype.fingerprint.schema import ConstraintSpec, DerivedSpec, ModelSpec
from ectype.generation.generator import Generator
from ectype.generation.identifiers import keyed_permutation
from ectype.profiler import Profiler
from ectype.types import Enforcement

CHUNK = 64


def _source(n: int = 400) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    a = rng.normal(10, 2, size=n)
    a_null = np.where(rng.random(n) < 0.1, np.nan, a)
    return pl.DataFrame({
        "id": np.arange(100, 100 + n),
        "code": [f"AB-{i:04d}" for i in range(n)],
        "a": pl.Series(a_null).fill_nan(None),
        "b": rng.poisson(3, size=n).astype(np.int64),
        "c": rng.choice(["x", "y", "z"], n),
        "d": rng.random(n) > 0.5,
        "dt": pl.date_range(pl.date(2020, 1, 1), pl.date(2021, 2, 4), eager=True)[:n],
        "k": ["const"] * n,
        "e": a_null * 2,
    }).with_columns(pl.col("e").fill_nan(None))


@pytest.fixture(scope="module")
def source() -> pl.DataFrame:
    return _source()


@pytest.fixture(scope="module")
def fp(source):
    return Profiler(seed=1, derived={"e": "a * 2"}).fit(source)


@pytest.fixture(scope="module")
def gen(fp):
    return Generator.from_fingerprint(fp)


def _with_constraints(fp, *specs):
    f = fp.copy()
    f.manifest.constraints.confirmed = list(specs)
    return Generator.from_fingerprint(f)


# -- exact N and schema ----------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 3 * CHUNK + 5])
def test_exact_n_and_schema(gen, source, n):
    out = gen.generate(n, seed=5, chunk_size=CHUNK)
    assert out.height == n
    assert out.columns == source.columns
    assert out.schema == source.schema
    assert gen.last_manifest is not None and gen.last_manifest.n_rows == n


def test_exact_n_large_small_chunks(gen):
    n = 100_000
    out = gen.generate(n, seed=2, chunk_size=997)
    assert out.height == n
    assert out["id"].n_unique() == n
    assert gen.last_manifest.n_chunks == 101


def test_invalid_arguments(gen):
    with pytest.raises(ValueError):
        gen.generate(-1)
    with pytest.raises(ValueError):
        gen.generate(10, chunk_size=0)


# -- determinism -----------------------------------------------------------------------------


def test_determinism(fp, gen):
    a = gen.generate(500, seed=11, chunk_size=CHUNK)
    b = Generator.from_fingerprint(fp).generate(500, seed=11, chunk_size=CHUNK)
    assert a.equals(b)
    c = gen.generate(500, seed=12, chunk_size=CHUNK)
    assert not a.equals(c)


def test_not_chunk_size_invariant(gen):
    """Documented contract: streams are per chunk, so chunk size changes the rows."""
    a = gen.generate(300, seed=11, chunk_size=CHUNK)
    b = gen.generate(300, seed=11, chunk_size=100)
    assert not a.equals(b)
    assert a["id"].equals(b["id"])          # int_sequence depends only on the row index
    assert a["code"].equals(b["code"])      # string_token too
    assert gen.last_manifest.chunk_size_invariant is False


def test_default_seed_used(gen, fp):
    a = gen.generate(50)
    assert gen.last_manifest.seed == fp.manifest.generation.default_seed
    assert a.equals(gen.generate(50, seed=fp.manifest.generation.default_seed))


@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_generate_to_byte_identical(gen, tmp_path, fmt):
    p1, p2 = tmp_path / f"a.{fmt}", tmp_path / f"b.{fmt}"
    m1 = gen.generate_to(p1, 300, seed=4, chunk_size=CHUNK)
    gen.generate_to(p2, 300, seed=4, chunk_size=CHUNK)
    assert p1.read_bytes() == p2.read_bytes()
    assert m1.n_rows == 300 and m1.n_chunks == 5 and m1.format == fmt
    expected = gen.generate(300, seed=4, chunk_size=CHUNK)
    back = pl.read_parquet(p1) if fmt == "parquet" else pl.read_csv(p1, try_parse_dates=True)
    assert back.height == 300
    if fmt == "parquet":
        assert back.equals(expected)
    else:
        assert back["id"].equals(expected["id"])


@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_generate_to_empty(gen, source, tmp_path, fmt):
    p = tmp_path / f"empty.{fmt}"
    gen.generate_to(p, 0, seed=1)
    back = pl.read_parquet(p) if fmt == "parquet" else pl.read_csv(p)
    assert back.height == 0 and back.columns == source.columns
    if fmt == "parquet":
        assert back.schema == source.schema


def test_generate_to_bad_format(gen, tmp_path):
    with pytest.raises(ValueError, match="format"):
        gen.generate_to(tmp_path / "x.xlsx", 10)


def test_manifest_contents(fp, gen, tmp_path):
    m = gen.generate_to(tmp_path / "o.parquet", 100, seed=3, chunk_size=CHUNK)
    d = m.to_dict()
    assert d["fingerprint_hash"] == fp.content_hash()
    assert d["seed"] == 3 and d["chunk_size"] == CHUNK
    assert d["engine_version"] and "numpy" in d["dependencies"]
    assert re.fullmatch(r"[0-9a-f]{64}", d["config_hash"])
    assert d["wall_time_s"] >= 0
    path = tmp_path / "m.json"
    m.to_json(path)
    assert json.loads(path.read_text())["n_rows"] == 100
    assert gen.last_manifest is m


# -- constraints -----------------------------------------------------------------------------


def test_rejection_holds_on_all_rows(fp):
    g = _with_constraints(fp, ConstraintSpec(id="lo", expression="a >= 10"),
                          ConstraintSpec(id="cat", expression="c != 'z' or b > 2"))
    out = g.generate(2000, seed=1, chunk_size=500)
    assert out.height == 2000
    a = out["a"].drop_nulls()
    assert (a >= 10).all()
    assert out.filter((pl.col("c") == "z") & (pl.col("b") <= 2)).height == 0
    m = g.last_manifest
    assert m.constraints["lo"].violations > 0
    assert m.constraints["lo"].enforcement == "rejection"
    assert 0 < m.acceptance_rate < 1
    assert m.rows_sampled > 2000


def test_null_counts_as_satisfied(fp):
    g = _with_constraints(fp, ConstraintSpec(id="lo", expression="a >= 10"))
    out = g.generate(2000, seed=1)
    assert out["a"].null_count() > 0     # null rows were not rejected (SQL CHECK semantics)


def test_infeasible_raises_not_hangs(fp):
    g = _with_constraints(fp, ConstraintSpec(id="impossible", expression="coalesce(a, 0) > 1000000"))
    t0 = time.perf_counter()
    with pytest.raises(GenerationError) as err:
        g.generate(1000, seed=1, chunk_size=500)
    assert time.perf_counter() - t0 < 10
    msg = str(err.value)
    assert "impossible" in msg and "acceptance rate" in msg


def test_contradictory_constraints_raise(fp):
    g = _with_constraints(fp, ConstraintSpec(id="lo", expression="coalesce(b, 0) > 3"),
                          ConstraintSpec(id="hi", expression="coalesce(b, 0) < 2"))
    with pytest.raises(GenerationError, match="acceptance rate"):
        g.generate(100, seed=1)


def test_low_acceptance_hits_round_limit(fp):
    f = fp.copy()
    f.manifest.generation.max_rejection_rounds = 1
    f.manifest.constraints.confirmed = [ConstraintSpec(id="lo", expression="a >= 10")]
    with pytest.raises(GenerationError, match="1 rejection rounds"):
        Generator.from_fingerprint(f).generate(500, seed=1)


def test_repair_clamps(fp):
    g = _with_constraints(fp, ConstraintSpec(id="r", expression="a >= 9 and a <= 11",
                                             enforcement=Enforcement.REPAIR))
    out = g.generate(1000, seed=1)
    a = out["a"].drop_nulls()
    assert ((a >= 9) & (a <= 11)).all()
    assert (a == 9).sum() > 0 and (a == 11).sum() > 0
    m = g.last_manifest
    assert m.constraints["r"].enforcement == "repair"
    assert m.constraints["r"].repaired > 0
    assert m.constraints["r"].violations == 0
    assert m.acceptance_rate == 1.0
    # derived columns are computed from the repaired values
    ok = out.filter(pl.col("a").is_not_null())
    assert (ok["e"] == ok["a"] * 2).all()


def test_repair_strict_integer_bound(fp):
    g = _with_constraints(fp, ConstraintSpec(id="r", expression="b > 2",
                                             enforcement=Enforcement.REPAIR))
    out = g.generate(500, seed=1)
    assert g.plan.enforcement["r"] == "repair"
    assert (out["b"].drop_nulls() >= 3).all()


def test_derived_exact(gen):
    out = gen.generate(1000, seed=9, chunk_size=CHUNK)
    ok = out.filter(pl.col("a").is_not_null())
    assert (ok["e"] == ok["a"] * 2).all()
    assert out.filter(pl.col("a").is_null())["e"].null_count() == out["a"].null_count()


def test_derived_chain(fp):
    f = fp.copy()
    f.manifest.model.derived = [DerivedSpec(column="g", expression="e + b"),
                                DerivedSpec(column="e", expression="a * 2")]
    g = Generator.from_fingerprint(f)
    out = g.generate(200, seed=1)
    assert out.columns[-1] == "g"
    ok = out.drop_nulls(["a"])
    assert (ok["g"] == ok["a"] * 2 + ok["b"]).all()


def test_constants(gen):
    out = gen.generate(100, seed=1)
    assert out["k"].to_list() == ["const"] * 100


# -- identifiers -----------------------------------------------------------------------------


def test_identifier_uniqueness(fp):
    f = fp.copy()
    f.manifest.model.identifiers["u"] = ModelSpec(kind="uuid4")
    f.manifest.model.column_order.append("u")
    g = Generator.from_fingerprint(f)
    n = 5000
    out = g.generate(n, seed=1, chunk_size=CHUNK * 3)
    start = fp.manifest.model.identifiers["id"].params["start"]
    assert out["id"].to_list() == list(range(start, start + n))
    assert out["code"].n_unique() == n
    assert out["code"].str.contains(r"^[A-Z]{2}-[0-9]{4}$").all()
    assert out["u"].n_unique() == n
    assert out["u"].str.contains(
        r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$").all()
    # identifiers are assigned after rejection, so they stay contiguous with constraints
    f.manifest.constraints.confirmed = [ConstraintSpec(id="lo", expression="a >= 10")]
    out2 = Generator.from_fingerprint(f).generate(n, seed=1, chunk_size=CHUNK * 3)
    assert out2["id"].to_list() == list(range(start, start + n))
    assert out2["code"].n_unique() == n


def test_token_space_too_small(fp):
    f = fp.copy()
    f.manifest.model.identifiers["code"] = ModelSpec(
        kind="string_token", params={"length": 2, "pattern": "9-9"})
    g = Generator.from_fingerprint(f)
    assert g.generate(100, seed=1)["code"].n_unique() == 100
    with pytest.raises(GenerationError, match="unique"):
        g.generate(101, seed=1)


def test_keyed_permutation_is_bijection():
    keys = np.array([1, 2, 3, 4, 5, 6], dtype=np.uint64)
    for space in (1, 2, 7, 100, 1000, 4097):
        idx = np.arange(space, dtype=np.uint64)
        out = keyed_permutation(idx, space, keys)
        assert sorted(out.tolist()) == list(range(space))


def test_a_candidate_with_a_non_finite_score_is_dropped_not_turned_into_a_null():
    """A NaN score decodes to a null, also in a column that is never missing and in the hidden
    gap of a difference target. Such a candidate is replaced and counted in the manifest."""
    r = np.random.default_rng(0)
    n = 3000
    a = r.integers(1000, 5000, n)
    gap = np.where(r.random(n) < 0.4, 0, r.integers(1, 200, n))
    gap[:6] = -5                                          # modeled as a signed difference
    df = pl.DataFrame({"a": a, "b": a + gap, "x": r.normal(size=n)})
    fp = Profiler(seed=0).fit(df)
    assert [(t.target, t.inputs) for t in fp.manifest.model.transforms] == [("b", ["a"])]
    gen = Generator(fp)
    clean = gen.generate(2000, seed=1)
    assert not any("not a finite number" in note for note in gen.last_manifest.notes)
    sample, calls = gen.joint.sample, []

    def faulty(b, rng):
        z = sample(b, rng)
        if not calls:
            z[5, :] = np.nan
            z[17, 0] = np.nan
        calls.append(b)
        return z

    gen.joint.sample = faulty
    out = gen.generate(2000, seed=1)
    assert out.height == 2000 and sum(out.null_count().row(0)) == 0
    assert out.schema == clean.schema and len(calls) > 1          # topped up
    assert any("2 candidate row(s) were dropped" in note for note in gen.last_manifest.notes)
    assert gen.last_manifest.acceptance_rate < 1.0
    # the rows before the first dropped one are the same rows
    assert out.head(5).equals(clean.head(5))
