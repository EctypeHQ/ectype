from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.compiler.plan import Bound, _bounds, compile_plan
from ectype.errors import ConstraintError, FingerprintError
from ectype.fingerprint import expressions as ex
from ectype.fingerprint.schema import ConstraintSpec, DerivedSpec, ModelSpec
from ectype.profiler import Profiler
from ectype.types import Enforcement, Severity


def _source(n: int = 300) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    a = rng.normal(10, 2, size=n)
    return pl.DataFrame({
        "id": np.arange(n),
        "a": a,
        "b": rng.normal(0, 1, size=n),
        "c": rng.choice(["x", "y", "z"], n),
        "e": a * 2,
    })


@pytest.fixture(scope="module")
def base_fp():
    return Profiler(seed=1, joint="independent", derived={"e": "a * 2"}).fit(_source())


def test_plan_basics(base_fp):
    plan = compile_plan(base_fp)
    assert plan.output_columns == ["id", "a", "b", "c", "e"]
    assert plan.feature_columns == ["a", "b", "c"]
    assert list(plan.identifiers) == ["id"]
    assert [d.column for d in plan.derived] == ["e"]
    assert plan.fingerprint_hash == base_fp.content_hash()
    assert plan.describe()["derived_order"] == ["e"]


def test_classification(base_fp):
    fp = base_fp.copy()
    fp.manifest.constraints.confirmed = [
        ConstraintSpec(id="rej", expression="a >= 5"),
        ConstraintSpec(id="rep", expression="a >= 5 and 20 >= a",
                       enforcement=Enforcement.REPAIR),
        ConstraintSpec(id="rep_fallback", expression="a >= b",
                       enforcement=Enforcement.REPAIR),
        ConstraintSpec(id="der", expression="e == a * 2", enforcement=Enforcement.DERIVATION),
        ConstraintSpec(id="der_fallback", expression="a > b - 100",
                       enforcement=Enforcement.DERIVATION),
        ConstraintSpec(id="soft", expression="b > 0", severity=Severity.SOFT),
        ConstraintSpec(id="none", expression="b > 0", enforcement=Enforcement.NONE),
    ]
    plan = compile_plan(fp)
    assert plan.enforcement == {
        "rej": "rejection", "rep": "repair", "rep_fallback": "rejection",
        "der": "derivation", "der_fallback": "rejection", "soft": "none", "none": "none"}
    rep = [c for c in plan.constraints if c.id == "rep"][0]
    assert rep.bounds == [Bound("a", ">=", 5.0), Bound("a", "<=", 20.0)]
    assert len(plan.notes) == 2


def test_bounds_parser():
    assert _bounds(ex.parse("x > -1")) == [Bound("x", ">", -1.0)]
    assert _bounds(ex.parse("3 < x")) == [Bound("x", ">", 3.0)]
    assert _bounds(ex.parse("x >= 0 or x <= 1")) is None
    assert _bounds(ex.parse("x == 1")) is None
    assert _bounds(ex.parse("x >= y")) is None


def test_unknown_model_kind(base_fp):
    fp = base_fp.copy()
    fp.manifest.model.marginals["a"] = ModelSpec(kind="no_such_model")
    with pytest.raises(FingerprintError, match="no_such_model"):
        compile_plan(fp)
    fp = base_fp.copy()
    fp.manifest.model.identifiers["id"] = ModelSpec(kind="nope")
    with pytest.raises(FingerprintError, match="identifier"):
        compile_plan(fp)


def test_derived_topological_order(base_fp):
    fp = base_fp.copy()
    fp.manifest.model.derived = [DerivedSpec(column="g", expression="f + 1"),
                                 DerivedSpec(column="f", expression="e + a"),
                                 DerivedSpec(column="e", expression="a * 2")]
    plan = compile_plan(fp)
    assert [d.column for d in plan.derived] == ["e", "f", "g"]
    # unknown derived columns are appended after the source order
    assert plan.output_columns[:5] == ["id", "a", "b", "c", "e"]
    assert set(plan.output_columns[5:]) == {"f", "g"}


@pytest.mark.parametrize("derived", [
    [("e", "f + 1"), ("f", "e * 2")],
    [("e", "e + 1")],
    [("e", "f"), ("f", "g"), ("g", "e")],
])
def test_derived_cycle_fails(base_fp, derived):
    fp = base_fp.copy()
    fp.manifest.model.derived = [DerivedSpec(column=c, expression=e) for c, e in derived]
    with pytest.raises(ConstraintError, match="cycle"):
        compile_plan(fp)


@pytest.mark.parametrize("expr,match", [
    ("c + 1 > 2", "invalid"),
    ("nope > 1", "not generated"),
    ("id > 3", "identifier"),
    ("a >", "invalid"),
])
def test_bad_constraints(base_fp, expr, match):
    fp = base_fp.copy()
    fp.manifest.constraints.confirmed = [ConstraintSpec(id="x", expression=expr)]
    with pytest.raises(ConstraintError, match=match):
        compile_plan(fp)


def test_derived_reference_checks(base_fp):
    fp = base_fp.copy()
    fp.manifest.model.derived = [DerivedSpec(column="e", expression="missing_col * 2")]
    with pytest.raises(ConstraintError, match="not generated"):
        compile_plan(fp)
    fp.manifest.model.derived = [DerivedSpec(column="e", expression="id * 2")]
    with pytest.raises(ConstraintError, match="identifier"):
        compile_plan(fp)


def test_duplicate_constraint_ids(base_fp):
    fp = base_fp.copy()
    fp.manifest.constraints.confirmed = [ConstraintSpec(id="x", expression="a > 0"),
                                         ConstraintSpec(id="x", expression="b > 0")]
    with pytest.raises(ConstraintError, match="duplicate"):
        compile_plan(fp)


def test_tolerance_rewrites_equality(base_fp):
    fp = base_fp.copy()
    fp.manifest.constraints.confirmed = [
        ConstraintSpec(id="t", expression="e == a * 2 + 0.05", tolerance=0.1,
                       enforcement=Enforcement.DERIVATION)]
    plan = compile_plan(fp)
    df = pl.DataFrame({"a": [1.0, 1.0], "e": [2.0, 2.5]})
    assert df.select(plan.constraints[0].expr).to_series().to_list() == [True, False]
