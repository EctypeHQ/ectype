"""Reference keys (ADR-0013): detection, group sizes and fresh keys."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.errors import ProfilingError
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import ModelSpec
from ectype.profiling.reference import (
    KIND_SEQUENCE,
    KIND_TOKEN,
    _round_up,
    assign_keys,
    check_references,
    group_sizes,
    reference_capacity,
    rewrite_references,
    size_view,
)
from ectype.profiling.structural import profile_structure
from ectype.types import LogicalType, Role

STANDARD = resolve_policy("standard")


def _keys(n: int, seed: int = 0, mean: float = 2.0, low: int = 400_000) -> np.ndarray:
    """``n`` rows of a repeating integer key with small groups."""
    rng = np.random.default_rng(seed)
    sizes = rng.geometric(1.0 / mean, n)
    sizes = sizes[: int(np.searchsorted(np.cumsum(sizes), n)) + 1]
    values = rng.permutation(np.arange(low, low + 3 * sizes.size))[: sizes.size]
    return rng.permutation(np.repeat(values, sizes)[:n])


def _role(name: str, values, **kw) -> tuple[Role, LogicalType, list[str]]:
    df = pl.DataFrame({name: values, "x": np.arange(len(values), dtype=np.float64)})
    col = profile_structure(df, policy=kw.pop("policy", "standard"), **kw)[0]
    return col.role, col.logical_type, col.notes


# -- group sizes -----------------------------------------------------------------------------


def test_group_sizes_counts_rows_per_value_and_keeps_empty_cells():
    s = pl.Series("k", [7, 7, None, 3, 7, 3, 9])
    assert group_sizes(s).to_list() == [3, 3, None, 2, 3, 2, 1]
    f = pl.Series("k", [1.0, float("nan"), 1.0, None])
    assert group_sizes(f).to_list() == [2, None, 2, None]
    t = pl.Series("k", ["a", "b", "a", None], dtype=pl.Categorical)
    assert group_sizes(t).to_list() == [2, 1, 2, None]


def test_size_view_replaces_only_the_named_columns():
    df = pl.DataFrame({"k": [1, 1, 2], "v": [5, 5, 5]})
    out = size_view(df, ["k", "absent"])
    assert out["k"].to_list() == [2, 2, 1]
    assert out["v"].to_list() == [5, 5, 5]


# -- fresh keys ------------------------------------------------------------------------------


@pytest.mark.parametrize("spec", [
    ModelSpec(kind=KIND_SEQUENCE, params={"start": 1000}),
    ModelSpec(kind=KIND_TOKEN, params={"prefix": "ref_ab12_"}),
])
def test_assign_keys_forms_groups_of_the_drawn_sizes(spec):
    rng = np.random.default_rng(0)
    sizes = pl.Series("k", rng.choice([1, 2, 3, 6], 6000, p=[0.4, 0.3, 0.2, 0.1])).cast(pl.Int64)
    sizes = pl.select(pl.when(pl.Series(rng.random(6000) < 0.3)).then(None).otherwise(sizes)
                      .alias("k")).to_series()
    keys = assign_keys(sizes, spec, 0, np.random.default_rng(1))
    assert keys.null_count() == sizes.null_count()
    assert (keys.is_null() == sizes.is_null()).all()
    got = group_sizes(keys)
    # every group has the size its rows drew, apart from one remainder group per size
    off = int((got != sizes).sum())
    assert off <= 1 + 2 + 5
    assert (got <= sizes).fill_null(True).all()


def test_assign_keys_is_deterministic_and_unique_across_chunks():
    spec = ModelSpec(kind=KIND_SEQUENCE, params={"start": 10_000})
    sizes = pl.Series("k", [2, 2, 1, 3, 3, 3, None, 2, 2])
    a = assign_keys(sizes, spec, 0, np.random.default_rng(5))
    b = assign_keys(sizes, spec, 0, np.random.default_rng(5))
    assert a.to_list() == b.to_list()
    c = assign_keys(sizes, spec, sizes.len(), np.random.default_rng(6))
    assert not set(a.drop_nulls().to_list()) & set(c.drop_nulls().to_list())
    assert min(a.drop_nulls().to_list() + c.drop_nulls().to_list()) > 10_000


def test_assign_keys_reads_sizes_of_any_dtype_and_handles_no_rows():
    spec = ModelSpec(kind=KIND_TOKEN, params={"prefix": "k_x_"})
    keys = assign_keys(pl.Series("k", ["2", "2.0", None, "0", "junk"]), spec, 0,
                       np.random.default_rng(0))
    assert keys.dtype == pl.String and keys.null_count() == 2
    assert keys[0] == keys[1] and keys[3] != keys[0]
    empty = assign_keys(pl.Series("k", [], dtype=pl.Int64), spec, 0, np.random.default_rng(0))
    assert empty.len() == 0 and empty.dtype == pl.String
    ints = assign_keys(pl.Series("k", [], dtype=pl.Int64),
                       ModelSpec(kind=KIND_SEQUENCE, params={"start": 5}), 0,
                       np.random.default_rng(0))
    assert ints.len() == 0 and ints.dtype == pl.Int64


def test_round_up_is_above_the_value_with_two_significant_digits():
    assert _round_up(0) == 1
    assert _round_up(98) == 99
    assert _round_up(99) == 100
    assert _round_up(5_012_345) == 5_100_000
    assert _round_up(999_999) == 1_000_000
    for v in (7, 1234, 86_000, 1_987_654_321):
        assert _round_up(v) > v


# -- rewriting -------------------------------------------------------------------------------


def test_rewrite_replaces_keys_by_sizes_and_stores_no_key():
    keys = _keys(4000)
    df = pl.DataFrame({"parent_id": keys, "x": np.arange(4000.0)})
    cols = profile_structure(df, policy="standard")
    assert cols[0].role == Role.REFERENCE
    out, schemas, specs = rewrite_references(df, cols, STANDARD, seed=0)
    assert out["parent_id"].to_list() == group_sizes(df["parent_id"]).to_list()
    assert out["x"].to_list() == df["x"].to_list()
    col = schemas[0]
    assert col.logical_type == LogicalType.DISCRETE and col.integer_valued
    assert col.min_value is not None and col.min_value >= 1
    spec = specs["parent_id"]
    assert spec.kind == KIND_SEQUENCE
    assert spec.params["start"] > int(keys.max())
    assert not check_references(specs, {c.name: c for c in schemas})


def test_text_keys_get_a_prefix_no_source_value_starts_with():
    rng = np.random.default_rng(3)
    keys = np.array([f"ORD-{k:06d}-{'ABCDEFG'[k % 7]}" for k in _keys(3000, 1)])
    df = pl.DataFrame({"order_ref": keys, "x": rng.normal(size=3000)})
    cols = profile_structure(df, policy="standard")
    assert cols[0].role == Role.REFERENCE, cols[0].notes
    _, schemas, specs = rewrite_references(df, cols, STANDARD, seed=0)
    spec = specs["order_ref"]
    assert spec.kind == KIND_TOKEN
    prefix = spec.params["prefix"]
    assert prefix.startswith("order_ref_")
    assert not any(k.startswith(prefix) for k in keys)
    assert schemas[0].physical_dtype == "String"


def test_digit_string_keys_stay_digit_strings_above_the_source():
    keys = np.array([str(k) for k in _keys(3000, 2, low=100_000)])
    df = pl.DataFrame({"case_id": keys, "x": np.arange(3000.0)})
    cols = profile_structure(df, policy="standard", overrides={"case_id": {"role": "reference"}})
    _, _, specs = rewrite_references(df, cols, STANDARD, seed=0)
    assert specs["case_id"].kind == KIND_SEQUENCE
    assert specs["case_id"].params["start"] > max(int(k) for k in keys)


def test_a_dtype_without_room_is_refused_on_request_and_left_alone_by_default():
    keys = _keys(3000, 4, low=2_140_000_000).astype(np.int32)
    df = pl.DataFrame({"parent_id": pl.Series(keys, dtype=pl.Int32), "x": np.arange(3000.0)})
    col = profile_structure(df, policy="standard")[0]
    assert col.role == Role.FEATURE
    assert any("no room" in n for n in col.notes)
    cols = profile_structure(df, policy="standard",
                             overrides={"parent_id": {"role": "reference"}})
    with pytest.raises(ProfilingError, match="no room"):
        rewrite_references(df, cols, STANDARD, seed=0)
    assert reference_capacity(ModelSpec(kind=KIND_SEQUENCE, params={"start": 2_147_483_000}),
                              pl.Int32()) == 647


def test_check_references_names_what_is_wrong():
    df = pl.DataFrame({"parent_id": _keys(2000), "x": np.arange(2000.0)})
    cols = {c.name: c for c in profile_structure(df, policy="standard")}
    bad = {"parent_id": ModelSpec(kind="mystery", params={}),
           "x": ModelSpec(kind=KIND_SEQUENCE, params={"start": 1})}
    problems = check_references(bad, cols)
    assert any("unknown kind" in p for p in problems)
    assert any("'x'" in p and "role 'reference'" in p for p in problems)
    worse = {"parent_id": ModelSpec(kind=KIND_SEQUENCE, params={"start": -1, "step": 2})}
    problems = check_references(worse, cols)
    assert any("non-negative" in p for p in problems)
    assert any("unknown parameter" in p for p in problems)


# -- detection -------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["master_ref", "parent_id", "orderKey", "household_fk",
                                  "ParentRecordID", "master_no"])
def test_keys_with_small_groups_and_a_key_name_are_references(name):
    role, ltype, notes = _role(name, _keys(5000))
    assert role == Role.REFERENCE, notes
    assert ltype == LogicalType.DISCRETE
    assert "reference key" in notes[-1]


def test_empty_cells_do_not_change_the_decision():
    keys = pl.Series(_keys(5000)).cast(pl.Float64)
    keys = pl.select(pl.when(pl.int_range(5000) % 3 == 0).then(None).otherwise(keys)).to_series()
    role, _, _ = _role("master_ref", keys)
    assert role == Role.REFERENCE


@pytest.mark.parametrize("name", ["zip", "zip_code", "product_code", "naics", "store",
                                  "amount", "parent_income", "master_bedrooms", "refund"])
def test_a_name_that_does_not_say_key_is_never_a_reference(name):
    role, _, notes = _role(name, _keys(5000))
    assert role != Role.REFERENCE, notes


@pytest.mark.parametrize("name", ["ref_type", "id_count", "parent_id_status", "key_value",
                                  "ref_amount"])
def test_a_name_that_describes_a_property_is_never_a_reference(name):
    role, _, _ = _role(name, _keys(5000))
    assert role != Role.REFERENCE


def test_a_code_with_levels_worth_keeping_is_not_a_reference():
    """A product or store number: every value on many rows."""
    rng = np.random.default_rng(0)
    role, _, _ = _role("product_id", rng.integers(1000, 1400, 20_000))
    assert role == Role.FEATURE
    role, _, _ = _role("store_key", [f"S{v:04d}" for v in rng.integers(0, 300, 20_000)])
    assert role == Role.FEATURE


def test_a_unique_key_stays_an_identifier_and_few_levels_stay_a_number():
    role, _, _ = _role("record_id", np.arange(1, 5001))
    assert role == Role.IDENTIFIER
    role, _, _ = _role("group_id", np.arange(5000) % 12)
    assert role == Role.FEATURE


def test_the_decision_is_the_same_at_20_000_and_200_000_rows():
    for name, mean in (("master_ref", 2.0), ("claim_id", 4.0)):
        small = _role(name, _keys(20_000, 1, mean))[0]
        large = _role(name, _keys(200_000, 1, mean))[0]
        assert small == large == Role.REFERENCE
    rng = np.random.default_rng(1)
    for n in (20_000, 200_000):
        # a product code keeps its levels at both sizes (the catalogue grows with the table)
        assert _role("product_id", rng.integers(0, n // 50, n) + 10_000)[0] == Role.FEATURE


def test_research_policy_leaves_the_column_as_detected_with_a_note():
    role, ltype, notes = _role("master_ref", _keys(5000), policy="research")
    assert role == Role.FEATURE and ltype == LogicalType.DISCRETE
    assert any("looks like a reference key" in n and "'reference'" in n for n in notes)


def test_overrides_decide_either_way():
    keys = _keys(5000)
    role, ltype, notes = _role("master_ref", keys, overrides={"master_ref": {"role": "feature"}})
    assert role == Role.FEATURE and ltype == LogicalType.DISCRETE
    role, _, _ = _role("master_ref", keys,
                       overrides={"master_ref": {"logical_type": "categorical"}})
    assert role == Role.FEATURE
    role, ltype, notes = _role("batch", keys, overrides={"batch": {"role": "reference"}})
    assert role == Role.REFERENCE and ltype == LogicalType.DISCRETE
    assert "set by override" in notes[-1]
    role, _, _ = _role("master_ref", keys, policy="research",
                       overrides={"master_ref": {"role": "reference"}})
    assert role == Role.REFERENCE
    assert _role("master_ref", keys, references=False)[0] == Role.FEATURE


def test_a_reference_cannot_be_a_measurement_or_a_date():
    df = pl.DataFrame({"v": np.random.default_rng(0).normal(size=500), "x": np.arange(500.0)})
    with pytest.raises(ProfilingError, match="text or integer keys"):
        profile_structure(df, policy="standard", overrides={"v": {"role": "reference"}})
    with pytest.raises(ProfilingError, match="group sizes"):
        profile_structure(pl.DataFrame({"k": _keys(500), "x": np.arange(500.0)}),
                          policy="standard",
                          overrides={"k": {"role": "reference", "logical_type": "categorical"}})
