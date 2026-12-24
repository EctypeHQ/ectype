"""Entity groups and reference keys with the rest of the engine (ADR-0013): the format rules,
the compiler, the command line, calibration, automatic joint selection, multi-table fits and
the stricter policies. Small fabricated tables; every name and number is made up."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError

from ectype.calibration.calibrator import calibrate
from ectype.cli import main
from ectype.compiler.plan import compile_plan
from ectype.errors import FingerprintError, GenerationError
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.schema import Manifest, ModelSpec
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.profiling.reference import KIND_SEQUENCE, group_sizes
from ectype.types import Role
from ectype.validation.validator import validate

N = 6000


#: these tests are about entity groups and reference keys as ADR-0013 describes them, with
#: support counted in rows; with the default (ADR-0029) the reference key ``batch_id`` is the
#: privacy unit, see test_the_default_counts_batches

def depots(n: int = N, k: int = 150, seed: int = 0, *, typed: bool = False) -> pl.DataFrame:
    """Shipments that repeat a depot (code, yard, zone, dock count), and a batch key."""
    rng = np.random.default_rng(seed)
    pop = np.random.default_rng(42)
    yard = np.array([f"Yard {i} / {pop.integers(100, 999)}" for i in range(k)])
    zone = np.array(["north", "south", "east", "west", "centre"])[pop.integers(0, 5, k)]
    docks = 100 + 3 * np.arange(k)
    w = 1.0 / np.arange(1, k + 1) ** 0.7
    depot = rng.choice(k, n, p=w / w.sum())
    sizes = rng.choice([1, 2, 3, 5], n, p=[0.45, 0.3, 0.15, 0.1])
    sizes = sizes[: int(np.searchsorted(np.cumsum(sizes), n)) + 1]
    batch = np.repeat(rng.permutation(np.arange(40_000, 40_000 + sizes.size)), sizes)[:n]
    df = pl.DataFrame({
        "depot": [f"{11 * d:05d}" for d in depot],
        "depot_yard": yard[depot],
        "depot_zone": zone[depot],
        "depot_docks": docks[depot],
        "batch_id": rng.permutation(batch),
        "weight": np.round(rng.gamma(2.0, 40.0, n), 1),
    })
    if typed:
        df = df.with_columns(pl.col("depot").cast(pl.Categorical),
                             pl.col("depot_zone").cast(pl.Enum(sorted(set(zone)))))
    return df


OVERRIDES = {"depot_yard": {"logical_type": "categorical"}}
TRUTH = ["depot_yard", "depot_zone", "depot_docks"]


def _mixed(frame: pl.DataFrame, source: pl.DataFrame) -> float:
    """Share of the rows with a kept depot whose yard, zone or dock count is not the depot's."""
    cols = ["depot", *TRUTH]
    real = source.select([pl.col(c).cast(pl.String) for c in cols]).unique()
    rows = frame.select([pl.col(c).cast(pl.String) for c in cols]).filter(
        (pl.col("depot") != "__other__") & (pl.col("depot_yard") != "__other__"))
    return rows.join(real, on=cols, how="anti").height / max(rows.height, 1)


@pytest.fixture(scope="module")
def source() -> pl.DataFrame:
    return depots()


@pytest.fixture(scope="module")
def fp(source) -> Fingerprint:
    return Profiler(seed=1, overrides=OVERRIDES).fit(source)


def test_both_features_in_one_table(fp, source):
    group = fp.manifest.model.entities[0]
    assert group.key == "depot" and group.anchor.column == "depot_zone"
    assert [a.column for a in group.attributes] == ["depot_yard", "depot_docks"]
    assert list(fp.manifest.model.references) == ["batch_id"]
    out = Generator(fp).generate(N, seed=2)
    assert out.schema == source.schema
    assert _mixed(out, source) == 0.0
    assert out["depot_docks"].null_count() == 0
    assert not set(out["batch_id"].to_list()) & set(source["batch_id"].to_list())
    report = validate(fp, out)
    assert report.structural_passed and report.sealed_passed, report.summary()


# -- the format ------------------------------------------------------------------------------


def test_the_manifest_rules(fp):
    raw = fp.manifest.model_dump(mode="json")
    assert Manifest.model_validate(raw).model.entities[0].key == "depot"
    # a file written before the fields existed loads, with both empty
    older = fp.manifest.model_dump(mode="json")
    del older["model"]["entities"], older["model"]["references"]
    older["columns"] = [c for c in older["columns"] if c["role"] != "reference"]
    loaded = Manifest.model_validate(older)
    assert loaded.model.entities == [] and loaded.model.references == {}
    # a manifest may not use them under an older version label
    for strip in ("entities", "references"):
        bad = fp.manifest.model_dump(mode="json")
        bad["fingerprint_version"] = "0.3.0"
        bad["model"]["calendars"], bad["model"]["orderings"] = [], []
        bad["model"][strip] = [] if strip == "entities" else {}
        if strip == "references":
            bad["columns"] = [c for c in bad["columns"] if c["role"] != "reference"]
        with pytest.raises(ValidationError, match="0.4"):
            Manifest.model_validate(bad)
    # a reference is a discrete column, and model.references names reference columns only
    bad = fp.manifest.model_dump(mode="json")
    next(c for c in bad["columns"] if c["name"] == "batch_id")["logical_type"] = "categorical"
    with pytest.raises(ValidationError, match="must have logical_type 'discrete'"):
        Manifest.model_validate(bad)
    bad = fp.manifest.model_dump(mode="json")
    bad["model"]["references"]["weight"] = bad["model"]["references"]["batch_id"]
    with pytest.raises(ValidationError, match="do not have the role 'reference'"):
        Manifest.model_validate(bad)


def test_the_compiler_fails_closed(fp):
    def broken(change) -> Fingerprint:
        other = fp.copy()
        change(other.manifest.model)
        return other

    plan = compile_plan(fp)
    assert [g.key for g in plan.entities] == ["depot"]
    assert plan.describe()["entities"][0]["anchor"] == "depot_zone"
    assert plan.describe()["references"] == {"batch_id": KIND_SEQUENCE}
    with pytest.raises(FingerprintError, match="unknown method"):
        compile_plan(broken(lambda m: setattr(m.entities[0], "method", "guess")))
    with pytest.raises(FingerprintError, match="unknown key column"):
        compile_plan(broken(lambda m: setattr(m.entities[0], "key", "nowhere")))
    with pytest.raises(FingerprintError, match="'batch_id' is not a column decoding generates"
                                               "|its own key"):
        compile_plan(broken(lambda m: setattr(m.entities[0].attributes[0], "column", "depot")))
    with pytest.raises(FingerprintError, match="missing array"):
        compile_plan(broken(lambda m: setattr(m.entities[0], "keys", "arrays/gone.npy")))
    with pytest.raises(FingerprintError, match="has no entry in model.references"):
        compile_plan(broken(lambda m: m.references.clear()))
    with pytest.raises(FingerprintError, match="unknown kind"):
        compile_plan(broken(lambda m: m.references.update(
            batch_id=ModelSpec(kind="uuid", params={}))))
    with pytest.raises(FingerprintError, match="unknown parameter"):
        compile_plan(broken(lambda m: m.references.update(
            batch_id=ModelSpec(kind=KIND_SEQUENCE, params={"start": 5, "step": 2}))))


def test_an_older_reader_drops_the_groups_and_says_so(fp, tmp_path):
    """What a reader of an older minor version does with a file it only partly knows: unknown
    fields are dropped with a warning (here simulated by a newer version label)."""
    from ectype.fingerprint.schema import validate_lenient

    raw = fp.manifest.model_dump(mode="json")
    raw["model"]["entities"][0]["future_field"] = 1
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        m = validate_lenient(Manifest, raw, lenient=True, what="manifest")
    assert m.model.entities[0].key == "depot"
    assert any("future_field" in str(w.message) for w in seen)


def test_capacity_of_the_key_dtype_is_checked_before_generating(source):
    small = source.with_columns(pl.col("batch_id").cast(pl.Int32))
    fp = Profiler(seed=1, overrides=OVERRIDES).fit(small)
    assert fp.manifest.column("batch_id").physical_dtype == "Int32"
    assert Generator(fp).generate(500, seed=1)["batch_id"].dtype == pl.Int32
    fp.manifest.model.references["batch_id"].params["start"] = 2_147_483_000
    with pytest.raises(GenerationError, match="room for 647 fresh keys"):
        Generator(fp).generate(5000, seed=1)


# -- the rest of the engine -------------------------------------------------------------------


def test_command_line(source, tmp_path, capsys):
    data = tmp_path / "depots.parquet"
    source.write_parquet(data)
    out = tmp_path / "depots.dfp"
    assert main(["profile", str(data), "-o", str(out), "--override", "depot_yard=categorical",
                 "--seed", "1"]) == 0
    text = capsys.readouterr().out
    assert "entity group: depot -> depot_yard, depot_docks (anchor: depot_zone)" in text
    assert "reference keys (repeat structure kept, fresh key values): batch_id" in text
    assert main(["inspect", str(out)]) == 0
    text = capsys.readouterr().out
    assert "attribute of depot" in text and "anchor of depot" in text
    assert "group sizes" in text and "Entity groups" in text
    declared = tmp_path / "declared.dfp"
    assert main(["profile", str(data), "-o", str(declared), "--structure", "confirmed",
                 "--override", "depot_yard=categorical", "--override", "batch_id=:feature",
                 "--entity", "depot=depot_yard,depot_docks"]) == 0
    fp = Fingerprint.load(declared)
    assert [a.column for a in fp.manifest.model.entities[0].attributes] == ["depot_yard",
                                                                           "depot_docks"]
    assert fp.manifest.model.entities[0].anchor is None
    assert fp.manifest.column("batch_id").role == Role.FEATURE
    assert main(["profile", str(data), "-o", str(tmp_path / "x.dfp"), "--structure", "off",
                 "--entity", "depot=depot_yard"]) != 0
    assert main(["profile", str(data), "-o", str(tmp_path / "x.dfp"),
                 "--entity", "depot="]) != 0
    generated = tmp_path / "out.parquet"
    assert main(["generate", str(out), "-o", str(generated), "--rows", "3000", "--seed",
                 "4"]) == 0
    assert main(["validate", str(out), str(generated)]) in (0, 1)
    assert "reference keys" in capsys.readouterr().out


def test_calibration_measures_the_reference_column_by_group_sizes(fp, source):
    result = calibrate(fp, budget_iterations=1, n_samples=3000, seed=1)
    after = result.fingerprint
    assert list(after.manifest.model.references) == ["batch_id"]
    assert [g.key for g in after.manifest.model.entities] == ["depot"]
    out = Generator(after).generate(N, seed=2)
    assert _mixed(out, source) == 0.0
    real = group_sizes(source["batch_id"]).value_counts(normalize=True).sort("batch_id")
    made = group_sizes(out["batch_id"]).value_counts(normalize=True).sort("batch_id")
    both = real.join(made, on="batch_id", how="full", coalesce=True).fill_null(0.0)
    assert 0.5 * (both["proportion"] - both["proportion_right"]).abs().sum() < 0.05


def test_automatic_joint_selection_scores_rows_as_they_are_generated(source):
    fp = Profiler(seed=1, overrides=OVERRIDES, joint="auto").fit(source.head(4000))
    assert [g.key for g in fp.manifest.model.entities] == ["depot"]
    out = Generator(fp).generate(4000, seed=2)
    assert _mixed(out, source.head(4000)) == 0.0


def test_source_dtypes_survive_the_lookup():
    source = depots(typed=True)
    fp = Profiler(seed=1, overrides=OVERRIDES).fit(source)
    assert fp.manifest.model.entities[0].anchor.column == "depot_zone"
    out = Generator(fp).generate(N, seed=2)
    assert out["depot"].dtype == pl.Categorical
    assert out["depot_docks"].dtype == pl.Int64
    assert out["depot_zone"].dtype in (pl.String, source["depot_zone"].dtype)
    assert _mixed(out, source) == 0.0


@pytest.mark.parametrize("policy", ["strict", "research"])
def test_other_policies(policy, source):
    fp = Profiler(policy=policy, seed=1, overrides=OVERRIDES).fit(source)
    if policy == "strict":
        # (ADR-0029: strict counts the reference key as the privacy unit, so the entity group
        # runs under the bounded minimum of 20 * c rows: on this table that removes the group,
        # and the depots' attributes are generated without it, the measured cost of the level)
        assert fp.manifest.diagnostics["privacy_unit"]["columns"] == ["batch_id"]
        if not fp.manifest.model.entities:
            assert fp.manifest.diagnostics["privacy_unit"]["bounded_minimum"] >= 20
            return
    group = fp.manifest.model.entities[0]
    keys = fp.arrays.get(group.keys).tolist()
    support = fp.manifest.disclosure_policy.min_category_support
    counts = dict(source.group_by("depot").len().iter_rows())
    assert keys and all(counts[k] >= support for k in keys)
    if policy == "research":
        assert len(keys) == source["depot"].n_unique()        # every depot, like every label
        assert fp.manifest.column("batch_id").role == Role.FEATURE
    else:
        assert len(keys) < source["depot"].n_unique()
        assert fp.manifest.column("batch_id").role == Role.REFERENCE
    assert _mixed(Generator(fp).generate(N, seed=2), source) == 0.0


def test_a_reference_key_in_a_child_table_of_a_multi_table_fit():
    from ectype.relational import RelationalProfiler, RelationalSchema, Relationship
    from ectype.relational.generate import RelationalGenerator

    rng = np.random.default_rng(1)
    n = 500
    customers = pl.DataFrame({"customer_id": np.arange(1, n + 1),
                              "segment": rng.choice(["a", "b", "c"], n)})
    cid = np.repeat(np.arange(1, n + 1), rng.poisson(4.0, n) + 1)
    sizes = rng.choice([1, 2, 4], cid.size, p=[0.5, 0.3, 0.2])
    sizes = sizes[: int(np.searchsorted(np.cumsum(sizes), cid.size)) + 1]
    parcel = np.repeat(900_000 + rng.permutation(sizes.size), sizes)[: cid.size]
    orders = pl.DataFrame({"order_id": np.arange(1, cid.size + 1), "customer_id": cid,
                           "parcel_ref": rng.permutation(parcel),
                           "amount": np.round(np.exp(rng.normal(3.5, 0.4, cid.size)), 2)})
    schema = RelationalSchema(
        tables={"customers": "customer_id", "orders": "order_id"},
        relationships=[Relationship(parent="customers", parent_key="customer_id",
                                    child="orders", child_fk="customer_id")])
    rfp = RelationalProfiler(schema, seed=0).fit({"customers": customers, "orders": orders})
    child = rfp.fingerprints["orders"].manifest
    assert child.column("parcel_ref").role == Role.REFERENCE
    assert child.column("customer_id").role != Role.REFERENCE      # the declared foreign key
    out = RelationalGenerator(rfp).generate(n_root=300, seed=5)["orders"]
    made = out["parcel_ref"]
    assert made.dtype == orders["parcel_ref"].dtype
    assert not set(made.to_list()) & set(orders["parcel_ref"].to_list())
    shares = group_sizes(made).value_counts(normalize=True).sort("parcel_ref")
    assert set(shares["parcel_ref"].to_list()) <= {1, 2, 3, 4}
    assert shares.filter(pl.col("parcel_ref") == 1)["proportion"][0] > 0.1


def test_the_entity_level_counts_batches(source):
    """ADR-0029, the twin at the entity level: the reference key is the privacy unit, so the
    record names it, the warnings say that units are counted, and the entity group's tables
    run under the bounded minimum of m * c rows (c: the rows of the 10th largest batch)."""
    from ectype.fingerprint.schema import ENTITY_LEVEL

    fp = Profiler(seed=1, policy=ENTITY_LEVEL, overrides=OVERRIDES).fit(source)
    rec = fp.manifest.diagnostics["privacy_unit"]
    assert rec["columns"] == ["batch_id"] and rec["source"] == "reference key"
    assert 0 < rec["bounded_minimum"] <= 10 * rec["largest_unit_rows"]
    assert any("support counts privacy units" in w
               for w in fp.manifest.disclosure_diagnostics.warnings)
    base = Profiler(seed=1, overrides=OVERRIDES).fit(source)
    assert "privacy_unit" not in base.manifest.diagnostics       # standard counts rows
    n_base = sum(len(g.attributes) for g in base.manifest.model.entities)
    n_unit = sum(len(g.attributes) for g in fp.manifest.model.entities)
    assert n_unit <= n_base
