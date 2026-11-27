"""The multiplicity-controlled sealed verdict of ``validate`` (hand-built fingerprints)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ectype.cli import main
from ectype.fingerprint.comparison import KAPPA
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
from ectype.types import Severity
from ectype.validation.report import TargetResult, ValidationReport
from ectype.validation.validator import sealed_decision, validate

POL = POLICIES["standard"]
N_COLS = 40


def _cols() -> list[ColumnSchema]:
    return [ColumnSchema(name=f"c{i}", logical_type=LT.CONTINUOUS, physical_dtype="Float64")
            for i in range(N_COLS)]


def _fp(n: int = 1000, constraints: list[ConstraintSpec] | None = None) -> Fingerprint:
    """``N_COLS`` sealed mean_std targets (mean 0, std 1) with noise floor 0.1 at n rows."""
    sealed = [Target(id=f"univariate.mean_std:c{i}", metric="univariate.mean_std",
                     columns=[f"c{i}"], value={"mean": 0.0, "std": 1.0}, tolerance=0.1,
                     family="univariate.mean_std",
                     params={"n": n, "sample_size": n, "noise_floor": 0.1})
              for i in range(N_COLS)]
    manifest = Manifest(dataset=DatasetInfo(name="u", source_records=n, source_columns=N_COLS),
                        columns=_cols(), disclosure_policy=POL,
                        targets=TargetsSection(seal_hash="0" * 64))
    manifest.model.column_order = [f"c{i}" for i in range(N_COLS)]
    manifest.constraints.confirmed = list(constraints or [])
    return Fingerprint.build(manifest, ArrayStore(), TargetSet(kind="calibration", targets=[]),
                             TargetSet(kind="sealed", targets=sealed))


def _synthetic(n: int = 1000, shifts: dict[int, float] | None = None) -> pl.DataFrame:
    """Columns with exactly mean ``shift`` and std 1 (so the distance is the shift)."""
    base = np.tile([-1.0, 1.0], n // 2)
    return pl.DataFrame({f"c{i}": base + (shifts or {}).get(i, 0.0) for i in range(N_COLS)})


def test_one_marginal_failure_among_many_is_noise():
    # c0 just past its own tolerance: a failed target, but not beyond sampling noise
    rep = validate(_fp(), _synthetic(shifts={0: 0.12}), include_multivariate=False)
    first = next(r for r in rep.sealed.results if r.id == "univariate.mean_std:c0")
    assert not first.passed and rep.sealed.n_failed == 1     # per-target detail kept
    assert rep.sealed_failures == [] and rep.sealed_passed and rep.passed
    d = rep.sealed_decision
    assert d is not None and d["rule"] == "benjamini-hochberg" and d["n_tests"] == N_COLS
    assert d["sensitivity"] == "standard" and d["q"] == 0.05
    assert 0 < d["p_values"]["univariate.mean_std:c0"] < 1
    assert d["p_values"]["univariate.mean_std:c1"] == 1.0
    assert "0 fail beyond sampling noise" in rep.summary()
    assert rep.to_dict()["sealed_decision"]["n_rejected"] == 0


def test_summary_is_plain_and_names_the_rate_once():
    rep = validate(_fp(), _synthetic(shifts={3: 0.6}), include_multivariate=False)
    text = rep.summary()
    for jargon in ("FDR", "q=", "optimizer evidence", "primary evidence", "pass-rate gap",
                   " pts", "d=", "tol="):
        assert jargon not in text, jargon
    assert "false-discovery rate 0.05" in text
    assert "statistics within tolerance" in text
    assert (f"1 of {rep.sealed.n} sealed statistics fail beyond sampling noise: "
            "univariate.mean_std:c3") in text
    # the JSON report keeps its keys and its failure reasons
    d = rep.to_dict()
    assert set(d["sealed_decision"]) == {"rule", "sensitivity", "q", "n_tests", "n_rejected",
                                         "p_cut", "failed", "p_values"}
    assert d["failure_reasons"] == rep.failure_reasons()
    assert "FDR q=0.05" in rep.failure_reasons()[0]


def test_large_failure_fails_and_is_named():
    rep = validate(_fp(), _synthetic(shifts={3: 0.6}), include_multivariate=False)
    assert not rep.passed
    assert [r.id for r in rep.sealed_failures] == ["univariate.mean_std:c3"]
    reason = next(r for r in rep.failure_reasons() if "sealed" in r)
    assert "beyond sampling noise" in reason and "univariate.mean_std:c3" in reason


def test_sensitivity_and_row_counts():
    # p of a 3.0-sigma (calibrated) exceedance sits between the strict and lenient BH cuts
    shift = 0.1 * KAPPA * 3.0 / 1.959964     # noise95 = 0.1 at 1000 vs 1000 rows
    syn = _synthetic(shifts={5: shift})
    assert not validate(_fp(), syn, include_multivariate=False,
                        sensitivity="strict").passed
    assert validate(_fp(), syn, include_multivariate=False, sensitivity="lenient").passed
    rep = validate(_fp(), syn, include_multivariate=False, sensitivity=0.2)
    assert rep.sealed_decision is not None and rep.sealed_decision["sensitivity"] == "q=0.2"
    with pytest.raises(ValueError):
        validate(_fp(), syn, sensitivity="nope")
    # the same distance is noise against a small source sample, not against a large one
    shift = 0.1 * KAPPA * 2.5 / 1.959964
    big = _fp(n=1000)
    small = _fp(n=250)
    syn = _synthetic(n=1000, shifts={5: shift})
    assert validate(small, syn, include_multivariate=False).passed
    assert not validate(big, _synthetic(n=100_000, shifts={5: shift}),
                        include_multivariate=False).passed


def test_errors_and_absolute_failures_are_never_discounted():
    # a missing column is an error target: p = 0, always fails
    syn = _synthetic().drop("c7")
    rep = validate(_fp(), syn, include_multivariate=False)
    assert "univariate.mean_std:c7" in {r.id for r in rep.sealed_failures}
    assert not rep.passed
    # a single hard-constraint violation fails whatever the targets say
    hard = ConstraintSpec(id="pos", expression="c0 > -100", severity=Severity.HARD)
    syn = _synthetic().with_columns(pl.Series("c0", [-1000.0] + [0.0] * 999))
    rep = validate(_fp(constraints=[hard]), syn, include_multivariate=False)
    assert rep.hard_violations and not rep.passed
    assert rep.structural_passed


def test_report_without_decision_keeps_all_must_pass():
    rep = validate(_fp(), _synthetic(shifts={0: 0.12}), include_multivariate=False)
    legacy = ValidationReport(header=rep.header, structural=rep.structural,
                              constraints=rep.constraints, calibration=rep.calibration,
                              sealed=rep.sealed)
    assert legacy.sealed_decision is None and not legacy.passed


def test_sealed_decision_direct():
    t = Target(id="t", metric="univariate.mean_std", columns=["c0"], value=None,
               tolerance=0.1, params={"n": 1000, "sample_size": 1000, "noise_floor": 0.1})
    ok = TargetResult("t", "univariate.mean_std", "univariate.mean_std", ["c0"], 0.05, 0.1,
                      True)
    d = sealed_decision([t], [ok], source_rows=1000, synthetic_rows=1000)
    assert d["failed"] == [] and d["p_values"] == {"t": 1.0}
    bad = TargetResult("t", "univariate.mean_std", "univariate.mean_std", ["c0"], math.inf,
                       0.1, False, error="boom")
    assert sealed_decision([t], [bad], source_rows=1000, synthetic_rows=1000)["failed"] == ["t"]
    assert sealed_decision([], [], source_rows=None, synthetic_rows=0)["p_cut"] is None


def test_cli_validate_sensitivity(tmp_path):
    fp = _fp()
    fp_path = tmp_path / "u.dfp"
    fp.save(fp_path)
    syn_path = tmp_path / "s.parquet"
    shift = 0.1 * KAPPA * 3.0 / 1.959964
    _synthetic(shifts={5: shift}).write_parquet(syn_path)
    assert main(["validate", str(fp_path), str(syn_path), "--sensitivity", "strict"]) == 1
    assert main(["validate", str(fp_path), str(syn_path), "--sensitivity", "lenient"]) == 0
    assert main(["validate", str(fp_path), str(syn_path), "--sensitivity", "bogus"]) == 2
