"""Reference keys end to end (ADR-0013), on a fabricated cases table.

``master_ref`` points to a parent record. Two thirds of the rows have one; most parents have
one to three rows and a few have dozens. The kind of a case and its cost depend on how many
rows share its parent, and standalone cases have none. Every number is made up.
"""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import polars as pl
import pytest

from ectype.errors import ConstraintError
from ectype.fingerprint.comparison import compare
from ectype.fingerprint.core import Fingerprint
from ectype.generation.generator import Generator
from ectype.generation.parallel import generate_parallel
from ectype.privacy import run_privacy_suite
from ectype.profiler import Profiler
from ectype.profiling.reference import KIND_SEQUENCE, KIND_TOKEN, group_sizes
from ectype.profiling.structural import profile_structure
from ectype.scenarios import merge, mutate
from ectype.types import LogicalType, Role
from ectype.validation.validator import validate

N = 20_000
REF = "master_ref"


def cases(n: int, seed: int = 0, *, text: bool = False) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    filled = int(n * 0.66)
    sizes = np.where(rng.random(filled) < 0.97, np.minimum(rng.geometric(0.45, filled), 40),
                     rng.integers(8, 40, filled))
    sizes = sizes[: int(np.searchsorted(np.cumsum(sizes), filled)) + 1]
    keys = rng.permutation(np.arange(5_000_000, 5_000_000 + sizes.size * 3))[: sizes.size]
    ref = np.repeat(keys, sizes)[:filled]
    size_of = np.repeat(sizes, sizes)[:filled]
    kind = np.where(size_of >= 3, "family", np.where(size_of == 2, "pair", "single"))
    kind = np.where(rng.random(filled) < 0.1, "other", kind)
    cost = np.round(np.exp(rng.normal(7 + 0.15 * np.minimum(size_of, 10), 0.5)), 2)
    m = n - filled
    key_col = (pl.Series([f"M-{k:08d}" for k in ref] + [None] * m, dtype=pl.String) if text
               else pl.Series(np.r_[ref.astype(np.float64), np.full(m, np.nan)]).fill_nan(None))
    df = pl.DataFrame({
        REF: key_col,
        "kind": np.r_[kind, np.full(m, "standalone")],
        "cost": np.r_[cost, np.round(np.exp(rng.normal(6.5, 0.5, m)), 2)],
        "floors": rng.integers(1, 9, n),
    })
    return df.sample(fraction=1.0, shuffle=True, seed=seed)


def archive_values(path) -> tuple[set[str], set[float]]:
    """Every string and every number a ``.dfp`` holds (JSON members, arrays, member names)."""
    strings: set[str] = set()
    numbers: set[float] = set()

    def walk(o) -> None:
        if isinstance(o, dict):
            for key, v in o.items():
                strings.add(str(key))
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            strings.add(o)
        elif isinstance(o, int | float) and not isinstance(o, bool):
            numbers.add(float(o))

    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            data = zf.read(name)
            strings.add(name)
            if name.endswith(".json"):
                walk(json.loads(data))
            elif name.endswith(".npy"):
                arr = np.load(io.BytesIO(data), allow_pickle=False)
                if arr.dtype.kind in "US":
                    strings.update(str(x) for x in arr.ravel().tolist())
                else:
                    numbers.update(float(x) for x in arr.ravel().tolist())
            else:
                strings.update(data.decode("utf-8").split())
    return strings, numbers


def _size_shares(keys: pl.Series, top: int = 8) -> np.ndarray:
    """Share of the keyed rows by group size 1..top-1, and ``top`` or more."""
    s = group_sizes(keys).drop_nulls().to_numpy()
    out = np.array([(s == k).mean() for k in range(1, top)] + [(s >= top).mean()])
    return out


@pytest.fixture(scope="module")
def source() -> pl.DataFrame:
    return cases(N, seed=0)


@pytest.fixture(scope="module")
def fp(source) -> Fingerprint:
    return Profiler(seed=1, joint="chain_copula").fit(source)


@pytest.fixture(scope="module")
def synthetic(fp) -> pl.DataFrame:
    return Generator(fp).generate(N, seed=3)


# -- detection and what is stored -------------------------------------------------------------


def test_the_column_is_a_reference_modeled_by_group_sizes(fp, source):
    col = fp.manifest.column(REF)
    assert col.role == Role.REFERENCE and col.logical_type == LogicalType.DISCRETE
    assert col.physical_dtype == "Float64"                  # generated as the source has it
    assert abs(col.null_fraction - 0.34) < 1e-9
    assert col.min_value == 1.0
    assert any("looks like a reference key" in n for n in col.notes)
    spec = fp.manifest.model.references[REF]
    assert spec.kind == KIND_SEQUENCE
    assert spec.params["start"] > source[REF].max()
    assert REF in fp.manifest.model.marginals and REF not in fp.manifest.model.identifiers
    assert fp.manifest.model.entities == []


def test_the_decision_is_the_same_at_20_000_and_200_000_rows():
    for text in (False, True):
        roles = [profile_structure(cases(n, seed=2, text=text), policy="standard")[0].role
                 for n in (20_000, 200_000)]
        assert roles == [Role.REFERENCE, Role.REFERENCE], text


def test_no_source_key_is_in_the_fingerprint_or_the_output(fp, source, synthetic, tmp_path):
    keys = {float(k) for k in source[REF].drop_nulls().to_list()}
    strings, numbers = archive_values(fp.save(tmp_path / "cases.dfp"))
    assert not keys & numbers
    as_text = {str(int(k)) for k in keys}
    assert not as_text & strings
    blob = "\x00".join(strings)
    assert not [k for k in list(as_text)[:2000] if k in blob]
    out = {float(k) for k in synthetic[REF].drop_nulls().to_list()}
    assert out and not out & keys
    assert min(out) > max(keys)


# -- what is generated ------------------------------------------------------------------------


def test_repeat_structure_and_empty_cells_are_kept(fp, source, synthetic):
    assert synthetic[REF].dtype == source[REF].dtype
    assert abs(synthetic[REF].null_count() / N - 0.34) < 0.01
    real, made = _size_shares(source[REF]), _size_shares(synthetic[REF])
    assert np.abs(real - made).max() < 0.02, (real, made)
    assert 0.5 * np.abs(real - made).sum() < 0.03
    a = source[REF].drop_nulls()
    b = synthetic[REF].drop_nulls()
    assert abs(a.n_unique() / a.len() - b.n_unique() / b.len()) < 0.02
    assert abs(group_sizes(source[REF]).max() - group_sizes(synthetic[REF]).max()) <= 8


def test_dependence_on_other_columns_is_kept_by_the_joint_model(fp, source, synthetic):
    def by_kind(frame: pl.DataFrame) -> dict[str, tuple[float, float]]:
        x = frame.with_columns(group_sizes(frame[REF]).alias("s"))
        g = x.group_by("kind").agg(pl.col("s").is_null().mean().alias("empty"),
                                   pl.col("s").mean().alias("size"))
        return {k: (e, s) for k, e, s in g.iter_rows()}

    real, made = by_kind(source), by_kind(synthetic)
    assert real["standalone"][0] == 1.0 and made["standalone"][0] > 0.97
    for kind in ("single", "pair", "family"):
        assert made[kind][0] < 0.03, kind
    assert abs(made["single"][1] - 1.0) < 0.1 and abs(made["pair"][1] - 2.0) < 0.15
    assert abs(made["family"][1] - real["family"][1]) < 0.25 * real["family"][1]


def test_keys_are_fresh_in_every_chunk_and_generation_is_deterministic(fp, synthetic, tmp_path):
    path = fp.save(tmp_path / "cases.dfp")
    loaded = Fingerprint.load(path)
    assert loaded.content_hash() == fp.content_hash()
    assert Generator(loaded).generate(N, seed=3).equals(synthetic)
    chunked = Generator(fp).generate(9000, seed=5, chunk_size=2500)
    out = tmp_path / "parallel.parquet"
    generate_parallel(path, 9000, 5, chunk_size=2500, workers=2, path=out)
    assert pl.read_parquet(out).equals(chunked)
    # a key never spans two chunks, and no key of one chunk is reused in another
    keys = chunked.with_row_index("row").filter(pl.col(REF).is_not_null())
    spans = keys.group_by(REF).agg((pl.col("row") // 2500).n_unique().alias("chunks"))
    assert spans["chunks"].max() == 1
    assert np.abs(_size_shares(chunked[REF]) - _size_shares(synthetic[REF])).max() < 0.06
    assert Generator(fp).generate(0, seed=1).schema == synthetic.schema
    refit = Profiler(seed=1, joint="chain_copula").fit(cases(N, seed=0))
    assert refit.content_hash() == fp.content_hash()


def test_text_keys_get_tokens(tmp_path):
    source = cases(6000, seed=1, text=True)
    fp = Profiler(seed=1).fit(source)
    spec = fp.manifest.model.references[REF]
    assert spec.kind == KIND_TOKEN and fp.manifest.column(REF).physical_dtype == "String"
    out = Generator(fp).generate(6000, seed=2)
    assert out[REF].dtype == pl.String
    made = out[REF].drop_nulls()
    assert made.str.starts_with(spec.params["prefix"]).all()
    assert not set(made.to_list()) & set(source[REF].drop_nulls().to_list())
    assert np.abs(_size_shares(source[REF]) - _size_shares(out[REF])).max() < 0.04
    strings, _ = archive_values(fp.save(tmp_path / "text.dfp"))
    assert not set(source[REF].drop_nulls().to_list()) & strings


# -- validation, drift, scenarios, privacy ----------------------------------------------------


def test_validation_compares_group_sizes_never_keys(fp, source, synthetic):
    report = validate(fp, synthetic, holdout=cases(N, seed=9))
    assert report.structural_passed
    assert report.header["reference_columns"] == [REF]
    assert any("group size" in n for n in report.sealed.notes)
    on_ref = [r for r in report.sealed.results if REF in r.columns]
    assert on_ref and all(r.passed for r in on_ref), [r.id for r in on_ref if not r.passed]
    assert report.sealed.n_passed >= report.sealed.n - 1
    held = [r for r in report.holdout.results if REF in r.columns]
    assert held and sum(r.passed for r in held) >= len(held) - 2
    assert "reference keys" in report.summary()
    # the source itself validates: its keys are read as sizes too
    assert validate(fp, source).sealed_passed
    # a much smaller holdout has smaller groups: only the empty share is compared
    small = validate(fp, synthetic, holdout=cases(3000, seed=9))
    assert any("group sizes depend on the size of a table" in n for n in small.holdout.notes)
    assert {r.metric for r in small.holdout.results if REF in r.columns} <= {
        "univariate.missing_rate"}
    # the repeat structure is what is validated: unique keys fail
    unique = synthetic.with_columns(
        pl.when(pl.col(REF).is_null()).then(None)
        .otherwise(pl.int_range(pl.len()).cast(pl.Float64) + 9e6).alias(REF))
    assert not validate(fp, unique).sealed_passed


def test_drift_between_fingerprints_is_on_group_sizes(fp):
    same = Profiler(seed=2, joint="chain_copula").fit(cases(N, seed=7))
    drift = compare(fp, same)
    assert not drift.schema_changed and not drift.errors
    assert REF not in drift.drifted_columns, drift.summary()
    # every group split in three: the same keyed rows, another repeat structure
    split = cases(N, seed=7).with_columns(
        (pl.col(REF) * 3 + pl.int_range(pl.len()) % 3).alias(REF))
    other = Profiler(seed=2, joint="chain_copula").fit(split)
    assert other.manifest.column(REF).role == Role.REFERENCE
    assert REF in compare(fp, other).drifted_columns


def test_scenarios_and_privacy_tools_handle_the_column(fp, source):
    moved = mutate(fp, shift={"cost": 100.0}).fingerprint
    assert list(moved.manifest.model.references) == [REF]
    out = Generator(moved).generate(4000, seed=1)
    assert not set(out[REF].drop_nulls().to_list()) & set(source[REF].drop_nulls().to_list())
    assert np.abs(_size_shares(out[REF], 4) - _size_shares(source[REF], 4)).max() < 0.05
    assert validate(moved, Generator(moved).generate(N, seed=2)).sealed.pass_rate > 0.9
    both = merge([fp, Profiler(seed=2, joint="chain_copula").fit(cases(N, seed=7))])
    spec = both.manifest.model.references[REF]
    assert spec.params["start"] >= fp.manifest.model.references[REF].params["start"]
    mixed = Generator(both).generate(4000, seed=1)
    assert mixed[REF].null_count() / 4000 == pytest.approx(0.34, abs=0.03)
    assert not set(mixed[REF].drop_nulls().to_list()) & set(source[REF].drop_nulls().to_list())
    report = run_privacy_suite(fp, source.head(4000), cases(4000, seed=5), n_synthetic=4000,
                               n_bootstrap=20)
    assert any("reference-key" in n and REF in n for n in report.notes)


def test_a_reference_cannot_be_an_input_of_a_constraint_or_a_derived_column(source):
    with pytest.raises(ConstraintError, match="regenerated"):
        Generator(Profiler(seed=1, constraints=[f"{REF} > 0"]).fit(source.head(3000)))
    with pytest.raises(ConstraintError, match="reference-key"):
        Generator(Profiler(seed=1, derived={"twice": f"{REF} * 2"}).fit(source.head(3000)))


def test_overrides_and_research_keep_the_values(source):
    small = source.head(5000)
    kept = Profiler(seed=1, overrides={REF: {"role": "feature"}}).fit(small)
    assert kept.manifest.column(REF).role == Role.FEATURE
    assert kept.manifest.model.references == {}
    research = Profiler(policy="research", seed=1).fit(small)
    assert research.manifest.column(REF).role == Role.FEATURE
    assert any("looks like a reference key" in n for n in research.manifest.column(REF).notes)
