"""Entity groups label a value the same way on both sides (ADR-0013, ADR-0022 addendum).

The fit stores the label of every key and anchor value; at generation the decoded rows are
labelled again and looked up in that table. The profiler's frame holds a column as the source
does (a 0/1 number), the decoded frame as the codec writes it (a Boolean), so a label made from
the dtype differed between the two, every generated row missed its key and went to the pooled
key. Labels are now made from the value, for every type that can be a key or an anchor, and
the labels of a fingerprint written before are read as the values they name."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from entity_label_tables import ANCHOR_KINDS, KEY_KINDS, anchor_table, key_table

from ectype.fingerprint.core import Fingerprint
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.profiling.entity import entity_labels, stored_labels

FIXTURE = Path(__file__).parent / "fixtures" / "entity-labels-0.4.0.dfp"


def _pooled(fp: Fingerprint, key: str) -> float:
    spec = fp.manifest.model.marginals[key]
    labels = np.asarray(fp.arrays.get(spec.arrays["labels"])).astype(str)
    probs = np.asarray(fp.arrays.get(spec.arrays["probs"]), dtype=np.float64)
    return float(probs[labels == "__other__"].sum() / probs.sum())


def _same(a: object, b: object) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) and isinstance(b, str):
        return a.strip() == b.strip()
    return bool(a == b)


def _agreement(src: pl.DataFrame, syn: pl.DataFrame, key: str, column: str) -> float:
    """Share of generated rows with a key of the source whose ``column`` is the source's
    value for that key."""
    truth = dict(zip(src[key].to_list(), src[column].to_list(), strict=True))
    pairs = [(k, v) for k, v in zip(syn[key].to_list(), syn[column].to_list(), strict=True)
             if k is not None and k in truth and k != "__other__"]
    assert pairs, "no generated row has a key of the source"
    return float(np.mean([_same(truth[k], v) for k, v in pairs]))


@pytest.mark.parametrize("kind", ANCHOR_KINDS)
def test_anchor_of_every_type_keeps_its_keys(kind):
    """Anchors of each type (a Boolean, 0/1 integers, 0.0/1.0 floats, integers stored as
    floats, whole numbers kept as text; with empty anchor cells): generated
    rows go to the pooled key as often as the key's marginal says, not all of them, and
    every row's key belongs to its anchor value."""
    src = anchor_table(kind)
    fp = Profiler(seed=0, entities={"code": ["flag"]}).fit(src)
    (group,) = fp.manifest.model.entities
    assert group.anchor is not None and group.anchor.column == "flag"
    syn = Generator(fp).generate(6_000, seed=1)
    assert syn["flag"].dtype == src["flag"].dtype
    pooled = float((syn["code"] == "__other__").mean())
    assert abs(pooled - _pooled(fp, "code")) < 0.03, (kind, pooled, _pooled(fp, "code"))
    assert _agreement(src, syn, "code", "flag") > 0.97


@pytest.mark.parametrize("kind", KEY_KINDS)
def test_key_of_every_type_finds_its_entries(kind):
    """Keys of each type (text, zero-padded codes, integer codes and the same codes stored as
    floats, both declared categorical; with empty keys): a generated row with a key takes
    that key's attributes, written in the attribute's own form."""
    src, overrides = key_table(kind)
    fp = Profiler(seed=0, overrides=overrides or None,
                  entities={"key": ["region", "rank"]}).fit(src)
    assert [g.key for g in fp.manifest.model.entities] == ["key"]
    syn = Generator(fp).generate(6_000, seed=1)
    assert syn["region"].dtype == src["region"].dtype and syn["rank"].dtype == pl.Int64
    for column in ("region", "rank"):
        assert _agreement(src, syn, "key", column) > 0.97, (kind, column)


def test_labels_are_the_same_in_the_fit_frame_and_the_decoded_frame():
    from ectype.fingerprint.schema import ColumnSchema
    from ectype.types import LogicalType

    flag = ColumnSchema(name="f", physical_dtype="Float64", logical_type=LogicalType.BOOLEAN)
    as_source = pl.Series("f", [1.0, 0.0, None])
    as_decoded = pl.Series("f", [True, False, None])
    assert entity_labels(as_source, flag).to_list() == entity_labels(as_decoded, flag).to_list() \
        == ["True", "False", None]
    num = ColumnSchema(name="v", physical_dtype="Float64", logical_type=LogicalType.CONTINUOUS)
    assert entity_labels(pl.Series("v", [1.0, 2.5]), num).to_list() == ["1", "2.5"]
    assert entity_labels(pl.Series("v", [1.0, 2.0]), num).to_list() == ["1", "2"]
    # labels of a fingerprint written before: "0"/"1" of a 0/1 boolean, "1.0" of a float
    assert stored_labels(np.array(["0", "1", ""]), flag).tolist() == ["False", "True", ""]
    assert stored_labels(np.array(["1.0", "2.5"]), num).tolist() == ["1", "2.5"]


def test_fingerprint_written_before_canonical_labels_still_generates():
    """``fixtures/entity-labels-0.4.0.dfp`` was written by the engine before this change
    (`anchor_table("float01")`, the group of ``code`` anchored on ``flag``): its anchor table
    holds ``"0"``/``"1"``. That engine sent 91% of the generated rows to the pooled key; this
    one finds the stored labels and pools as many rows as the key's marginal says."""
    fp = Fingerprint.load(str(FIXTURE))
    syn = Generator(fp).generate(6_000, seed=1)
    pooled = float((syn["code"] == "__other__").mean())
    assert abs(pooled - _pooled(fp, "code")) < 0.03
    assert _agreement(anchor_table("float01"), syn, "code", "flag") > 0.97


def test_parallel_generation_is_byte_identical(tmp_path):
    from ectype.generation.parallel import generate_parallel

    fp = Profiler(seed=0, entities={"code": ["flag"]}).fit(anchor_table("int01"))
    path = tmp_path / "t.dfp"
    fp.save(str(path))
    seq, par = tmp_path / "seq.parquet", tmp_path / "par.parquet"
    Generator.from_fingerprint(path).generate_to(seq, 5_000, 4, chunk_size=1_300)
    generate_parallel(path, 5_000, 4, chunk_size=1_300, workers=2, path=par)
    assert par.read_bytes() == seq.read_bytes()


def _model_rows(fp: Fingerprint, n: int = 4_000) -> pl.DataFrame:
    """Rows drawn from the fitted model, decoded before the entity groups run."""
    from ectype.rng import stream

    gen = Generator(fp)
    z = np.asarray(gen.joint.sample(n, stream(3, "check")), dtype=np.float64)
    if gen._perm is not None:
        z = z[:, gen._perm]
    return gen.encoder.base.decode(z, stream(3, "decode"))


def test_the_guard_catches_labels_that_do_not_match():
    """The fit's check of its groups: with the stored labels read as the engine before this
    change read them, generated rows almost never agree with their key's anchor and the check
    fails; with canonical labels it passes. A normal fit records a passing check."""
    from ectype.profiling.entity import check_tables, load_tables

    fp = Fingerprint.load(str(FIXTURE))
    schemas = {c.name: c for c in fp.manifest.columns}
    rows = _model_rows(fp)
    source = anchor_table("float01")
    raw = load_tables(fp.manifest.model.entities, fp.arrays)
    canonical = load_tables(fp.manifest.model.entities, fp.arrays, schemas)
    (before,) = check_tables(raw, source, rows, "standard")
    (after,) = check_tables(canonical, source, rows, "standard")
    assert not before["ok"] and before["disagree_model"] > 0.8   # (empty anchors agree)
    assert after["ok"] and after["disagree_model"] < 0.1

    fitted = Profiler(seed=0, entities={"code": ["flag"]}).fit(source)
    (check,) = fitted.manifest.diagnostics["entities"]["checks"]
    assert check["ok"] and check["key"] == "code" and check["anchor"] == "flag"
    code = next(c for c in fitted.manifest.columns if c.name == "code")
    assert not any(note.startswith("entity group check") for note in code.notes)


def test_canonical_labels_store_nothing_new():
    """The canonical form changes how a label is written, not which entries are kept: on the
    fixture written before it, the tables have the same keys, the same states and a
    one-to-one map from old to new labels; and a fresh fit of the same table keeps the same
    number of entries."""
    from ectype.profiling.entity import load_tables

    fp = Fingerprint.load(str(FIXTURE))
    schemas = {c.name: c for c in fp.manifest.columns}
    (raw,) = load_tables(fp.manifest.model.entities, fp.arrays)
    (canon,) = load_tables(fp.manifest.model.entities, fp.arrays, schemas)
    assert raw.keys.tolist() == canon.keys.tolist()             # text keys are unchanged
    assert canon.anchor is not None and raw.anchor is not None
    np.testing.assert_array_equal(raw.anchor.state, canon.anchor.state)
    pairs = set(zip(raw.anchor.values.tolist(), canon.anchor.values.tolist(), strict=True))
    assert len({a for a, _ in pairs}) == len(pairs) == len({b for _, b in pairs})
    assert {b for _, b in pairs} <= {"True", "False", ""}
    fresh = Profiler(seed=0, entities={"code": ["flag"]}).fit(anchor_table("float01"))
    (spec,) = fresh.manifest.model.entities
    assert np.asarray(fresh.arrays.get(spec.keys)).size == raw.keys.size
