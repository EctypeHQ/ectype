"""Unit tests for the validator (M12) with hand-built fingerprints and targets."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from ectype.errors import IntegrityError
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.disclosure import POLICIES
from ectype.fingerprint.schema import (
    ColumnSchema,
    ConstraintSpec,
    DatasetInfo,
    Manifest,
    Target,
    TargetSet,
    TargetsSection,
)
from ectype.types import LogicalType as LT
from ectype.types import Role, Severity
from ectype.validation.metrics import bivariate, univariate  # noqa: F401
from ectype.validation.metrics.base import METRICS
from ectype.validation.report import ValidationReport
from ectype.validation.validator import validate

POL = POLICIES["standard"]

COLS = [
    ColumnSchema(name="x", logical_type=LT.CONTINUOUS, physical_dtype="Float64"),
    ColumnSchema(name="y", logical_type=LT.CONTINUOUS, physical_dtype="Float64"),
    ColumnSchema(name="g", logical_type=LT.CATEGORICAL, physical_dtype="String"),
    ColumnSchema(name="note", logical_type=LT.TEXT, role=Role.EXCLUDED, physical_dtype="String"),
]
BY = {c.name: c for c in COLS}


def data(n: int = 3000, seed: int = 0, shift: float = 0.0, decor: bool = False) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    y = r.normal(size=n) if decor else 0.8 * x + 0.6 * r.normal(size=n)
    g = np.array(["a", "b", "c"])[r.integers(0, 3, n)]
    return pl.DataFrame({"x": x + shift, "y": y, "g": g})


def tgt(kind: str, cols: list[str], df: pl.DataFrame, tol: float = 0.1) -> Target:
    m = METRICS.get(kind)()
    return Target(id=f"{kind}:{'|'.join(cols)}", metric=kind, columns=cols,
                  value=m.measure(df, [BY[c] for c in cols], POL), tolerance=tol,
                  family=m.family, params={"n": df.height, "sample_size": df.height})


def make_fp(ref: pl.DataFrame | None = None, constraints: list[ConstraintSpec] | None = None
            ) -> Fingerprint:
    ref = data() if ref is None else ref
    calib = TargetSet(kind="calibration", targets=[
        tgt("univariate.wasserstein", ["x"], ref),
        tgt("univariate.frequencies", ["g"], ref),
        tgt("bivariate.spearman", ["x", "y"], ref),
    ])
    sealed = TargetSet(kind="sealed", targets=[
        tgt("univariate.tail", ["x"], ref),
        tgt("bivariate.kendall", ["x", "y"], ref),
        tgt("univariate.mean_std", ["y"], ref),
    ])
    manifest = Manifest(
        dataset=DatasetInfo(name="unit", source_records=ref.height, source_columns=4),
        columns=COLS, disclosure_policy=POL, targets=TargetsSection(seal_hash="0" * 64))
    manifest.model.column_order = ["x", "y", "g"]
    manifest.constraints.confirmed = list(constraints or [])
    return Fingerprint.build(manifest, ArrayStore(), calib, sealed)


@pytest.fixture(scope="module")
def fp() -> Fingerprint:
    return make_fp()


def test_fresh_sample_passes_everything(fp):
    rep = validate(fp, data(seed=1))
    assert isinstance(rep, ValidationReport)
    assert rep.structural_passed
    assert rep.sealed.n == 3 and rep.calibration.n == 3
    assert rep.sealed.pass_rate == 1.0
    assert rep.calibration.pass_rate == 1.0
    assert rep.passed
    assert rep.holdout is None
    d = rep.to_dict()
    assert d["merged_score"] is None
    assert set(d["sections"]) == {"calibration", "sealed"}
    assert d["sections"]["calibration"]["evidence"] == "optimizer evidence only"


def test_sealed_failure_fails_report(fp):
    rep = validate(fp, data(seed=1, shift=1.5))
    assert not rep.sealed.results[0].passed or rep.sealed.n_failed > 0
    assert not rep.passed
    assert any("sealed" in r for r in rep.failure_reasons())
    # worst first
    worst = rep.sealed.worst()
    assert not worst[0].passed
    ratios = [r.ratio for r in worst if not r.passed]
    assert ratios == sorted(ratios, reverse=True)


def test_calibration_failure_alone_does_not_fail():
    ref = data()
    calib = TargetSet(kind="calibration", targets=[tgt("bivariate.spearman", ["x", "y"], ref)])
    sealed = TargetSet(kind="sealed", targets=[tgt("univariate.mean_std", ["y"], ref, 0.2)])
    m = Manifest(dataset=DatasetInfo(name="u", source_records=ref.height, source_columns=3),
                 columns=COLS[:3], disclosure_policy=POL,
                 targets=TargetsSection(seal_hash="0" * 64))
    fp2 = Fingerprint.build(m, ArrayStore(), calib, sealed)
    rep = validate(fp2, data(seed=2, decor=True))   # correlation gone, marginals intact
    assert rep.calibration.n_failed == 1
    assert rep.sealed.n_failed == 0
    assert rep.passed
    assert "used in tuning, so not part of the result" in rep.summary()


def test_structural_checks(fp):
    syn = data(seed=1)
    by = {c.name: c for c in validate(fp, syn).structural}
    assert all(c.passed for c in by.values())          # excluded "note" absent is fine

    rep = validate(fp, syn.drop("g"))
    assert not rep.passed
    names = {c.name: c for c in rep.structural}
    assert not names["column_names"].passed and "g" in names["column_names"].details["missing"]
    assert any(r.error and "missing" in r.error for r in rep.calibration.results)

    rep = validate(fp, syn.with_columns(pl.lit("t").alias("note")))
    names = {c.name: c for c in rep.structural}
    assert not names["column_names"].passed
    assert names["column_names"].details["excluded_present"] == ["note"]

    rep = validate(fp, syn.select(["y", "x", "g"]))
    names = {c.name: c for c in rep.structural}
    assert not names["column_order"].passed and names["column_names"].passed
    assert not rep.passed

    rep = validate(fp, syn.with_columns(pl.col("x").cast(pl.Float32)))
    names = {c.name: c for c in rep.structural}
    assert not names["dtypes"].passed and "x" in names["dtypes"].details

    rep = validate(fp, syn.head(0))
    names = {c.name: c for c in rep.structural}
    assert not names["row_count"].passed

    rep = validate(fp, syn, expected_rows=10)
    assert not {c.name: c for c in rep.structural}["row_count"].passed


def test_constraints_nulls_satisfy_and_hard_fails():
    cons = [
        ConstraintSpec(id="c1", expression="x < 100"),
        ConstraintSpec(id="c2", expression="y > -100"),
        ConstraintSpec(id="soft", expression="x > 0", severity=Severity.SOFT, tolerance=0.6),
    ]
    fp2 = make_fp(constraints=cons)
    syn = data(seed=1).with_columns(
        pl.when(pl.int_range(pl.len()) < 5).then(None).otherwise(pl.col("y")).alias("y"))
    rep = validate(fp2, syn)
    res = {c.id: c for c in rep.constraints}
    assert res["c1"].passed and res["c2"].passed and res["c2"].violations == 0  # nulls ok
    assert res["soft"].violations > 0 and res["soft"].passed    # soft within tolerance
    assert not rep.hard_violations

    bad = syn.with_columns(pl.when(pl.int_range(pl.len()) == 7).then(500.0)
                           .otherwise(pl.col("x")).alias("x"))
    rep = validate(fp2, bad)
    res = {c.id: c for c in rep.constraints}
    assert not res["c1"].passed and res["c1"].violations == 1
    assert not rep.passed

    fp3 = make_fp(constraints=[ConstraintSpec(id="bad", expression="nope > 1")])
    rep = validate(fp3, data(seed=1))
    assert not rep.constraints[0].passed and rep.constraints[0].error
    assert not rep.passed


def test_holdout_section(fp):
    hold = data(n=2000, seed=5)
    rep = validate(fp, data(seed=1), holdout=hold, seed=3)
    assert rep.holdout is not None
    stored = [r for r in rep.holdout.results if not r.metric.startswith("multivariate.")]
    multi = [r for r in rep.holdout.results if r.metric.startswith("multivariate.")]
    assert len(stored) == 6
    assert {r.metric for r in multi} == {"multivariate.energy", "multivariate.c2st"}
    assert rep.holdout.pass_rate >= 0.8
    assert rep.passed

    rep2 = validate(fp, data(seed=1), holdout=hold, include_multivariate=False)
    assert all(not r.metric.startswith("multivariate.") for r in rep2.holdout.results)

    # a shifted synthetic table is caught by both multivariate metrics on holdout
    rep3 = validate(fp, data(seed=1, shift=1.0), holdout=hold, seed=3)
    m3 = {r.metric: r for r in rep3.holdout.results}
    assert not m3["multivariate.energy"].passed and not m3["multivariate.c2st"].passed
    assert set(rep3.to_dict()["sections"]) == {"calibration", "sealed", "holdout"}


def test_serialisation(fp, tmp_path):
    rep = validate(fp, data(seed=1).drop("g"))   # produces inf distances
    d = rep.to_dict()
    r0 = d["sections"]["calibration"]["results"][0]
    assert "reference" not in r0 and "candidate" not in r0
    v = rep.to_dict(verbose=True)
    assert "reference" in v["sections"]["sealed"]["results"][0]
    p = rep.to_json(tmp_path / "r.json")
    loaded = json.loads(p.read_text(encoding="utf-8"))
    assert loaded["passed"] is False
    assert any(r["distance"] is None for r in loaded["sections"]["calibration"]["results"])

    h = rep.to_html(tmp_path / "r.html").read_text(encoding="utf-8")
    assert h.startswith("<!doctype html>")
    assert "prefers-color-scheme" in h
    assert fp.content_hash() in h
    assert "<script" not in h and "<link" not in h and "http://" not in h
    for title in ("Calibration targets", "Sealed targets", "Row-level holdout",
                  "Calibration vs sealed fidelity", "optimizer evidence only"):
        assert title in h
    s = rep.summary()
    assert "FAILED" in s and "sealed" in s and "calibration" in s


def test_coerces_inputs(fp, tmp_path):
    syn = data(seed=1)
    path = tmp_path / "syn.parquet"
    syn.write_parquet(path)
    assert validate(fp, path).passed
    assert validate(fp, syn.lazy()).passed


def test_tampered_seal_raises(fp):
    bad = fp.copy()
    bad._sealed_bytes = bad._sealed_bytes.replace(b"kendall", b"kendalL")
    with pytest.raises(IntegrityError):
        validate(bad, data(seed=1))
