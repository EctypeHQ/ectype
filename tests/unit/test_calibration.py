"""Unit tests for the calibration engine (M25)."""

from __future__ import annotations

from functools import partial

import numpy as np
import polars as pl
import pytest

from ectype.calibration import CalibratedMarginal, calibrate
from ectype.calibration.adjustments import (
    KIND_CALIBRATED,
    State,
    adjust_correlation,
    adjust_marginal_affine,
    adjust_missing_rate,
    inner_spec,
    secant_step,
    wrap_spec,
)
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.disclosure import POLICIES
from ectype.fingerprint.schema import ColumnSchema
from ectype.generation.generator import Generator
from ectype.models.base import MARGINALS, marginal_from_spec
from ectype.models.marginals import EmpiricalMarginal, NormalMarginal
from ectype.profiler import Profiler as _Profiler
from ectype.types import LogicalType as LT

#: These tests are about calibration of pairwise dependence, which act on the
#: correlation matrix of a Gaussian copula: they fit that model by name (the default
#: joint model is the chain copula, ADR-0015).
Profiler = partial(_Profiler, joint="gaussian_copula")

POL = POLICIES["standard"]


def source(n: int = 2000, seed: int = 1) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    start = r.normal(50, 10, n)
    end = start + r.gamma(0.3, 3.0, n)
    x = r.normal(0, 1, n)
    y = 0.6 * x + 0.8 * r.normal(size=n)
    y = np.where(r.random(n) < 1 / (1 + np.exp(-(1.5 * x - 1.9))), np.nan, y)
    return pl.DataFrame({"start": start, "end": end, "x": x, "y": y}).with_columns(
        pl.col("y").fill_nan(None))


@pytest.fixture(scope="module")
def fp() -> Fingerprint:
    # structure="off": enforce the ordering by rejection (the distortion calibration corrects);
    # by default the profiler models it structurally and nothing is rejected
    return Profiler(constraints=["start <= end"], seed=0, structure="off").fit(source())


@pytest.fixture(scope="module")
def result(fp: Fingerprint):
    return calibrate(fp, seed=0, n_samples=3000)


def _no_runtime(d: dict) -> dict:
    d = dict(d)
    d.pop("runtime_s")
    d["history"] = [{k: v for k, v in h.items() if k != "elapsed_s"} for h in d["history"]]
    return d


# ---------------------------------------------------------------------------------------------
# calibrate()
# ---------------------------------------------------------------------------------------------


def test_never_touches_sealed_bytes(fp, result):
    new = result.fingerprint
    assert new.manifest.targets.seal_hash == fp.manifest.targets.seal_hash
    assert new._sealed_bytes == fp._sealed_bytes
    assert new.open_seal() == fp.open_seal()
    assert new.calibration == fp.calibration


def test_calibrator_never_opens_the_seal(fp, monkeypatch):
    def boom(self):
        raise AssertionError("calibrate must not open the seal")

    monkeypatch.setattr(Fingerprint, "open_seal", boom)
    calibrate(fp, seed=0, n_samples=1000, budget_iterations=2)


def test_lineage_and_input_untouched(fp, result):
    parent = fp.content_hash()
    lineage = fp.manifest.provenance.lineage
    assert not any(e.get("op") == "calibrate" for e in lineage)
    entry = result.fingerprint.manifest.provenance.lineage[-1]
    assert entry["op"] == "calibrate"
    assert entry["parent"] == parent == result.parent_hash
    assert entry["adjustments"] == [a.to_dict() for a in result.adjustments]
    assert result.adjustments, "the rejection-distorted fixture should need an adjustment"
    assert result.fingerprint.content_hash() != parent
    for a in result.adjustments:
        assert a.targets and a.kind in {"marginal_affine", "missing_rate",
                                        "latent_correlation"}
    # the input fingerprint is unchanged
    assert fp.content_hash() == parent
    assert all(s.kind != KIND_CALIBRATED for s in fp.manifest.model.marginals.values())


def test_result_report(result):
    d = result.to_dict()
    assert d["history"][0]["iteration"] == 0
    assert len(d["history"]) == len(result.history)
    assert result.objective_after <= result.objective_before
    assert len(result.failing_after) <= len(result.failing_before)
    assert d["stopped_reason"] in {"converged", "iteration_budget", "time_budget", "stalled",
                                   "no_adjustable_parameters"}
    assert d["converged"] == (d["stopped_reason"] == "converged")
    table = result.convergence_table()
    assert table.startswith("| Iteration |") and table.count("\n") == len(result.history) + 1
    assert "Calibration:" in result.summary()


def test_deterministic(fp, result):
    again = calibrate(fp, seed=0, n_samples=3000)
    assert again.fingerprint.content_hash() == result.fingerprint.content_hash()
    assert _no_runtime(again.to_dict()) == _no_runtime(result.to_dict())


def test_calibrated_fingerprint_saves_loads_and_generates(result, tmp_path):
    new = result.fingerprint
    path = new.save(tmp_path / "cal.dfp")
    loaded = Fingerprint.load(path)
    assert loaded.content_hash() == new.content_hash()
    a = Generator.from_fingerprint(new).generate(500, seed=5)
    b = Generator.from_fingerprint(loaded).generate(500, seed=5)
    assert a.equals(b)
    assert (a["start"] <= a["end"]).all()


def test_zero_budget_and_bad_args(fp):
    res = calibrate(fp, seed=0, n_samples=1000, budget_iterations=0)
    assert not res.adjustments and len(res.history) == 1
    assert res.fingerprint.manifest.model == fp.manifest.model
    with pytest.raises(ValueError):
        calibrate(fp, tolerance_scale=0)
    with pytest.raises(ValueError):
        calibrate(fp, n_samples=0)


def test_converges_immediately_without_drift():
    r = np.random.default_rng(3)
    df = pl.DataFrame({"a": r.normal(size=3000), "b": r.gamma(2.0, size=3000)})
    fp = Profiler(seed=0).fit(df)
    res = calibrate(fp, seed=0, tolerance_scale=3.0)
    assert res.converged and res.stopped_reason == "converged"
    assert res.adjustments == [] and len(res.history) == 1


# ---------------------------------------------------------------------------------------------
# The "calibrated" marginal
# ---------------------------------------------------------------------------------------------


def _col(name: str = "v") -> ColumnSchema:
    return ColumnSchema(name=name, logical_type=LT.CONTINUOUS, physical_dtype="Float64")


@pytest.mark.parametrize("inner_cls", [NormalMarginal, EmpiricalMarginal])
def test_calibrated_marginal_round_trip(inner_cls):
    assert MARGINALS.get(KIND_CALIBRATED) is CalibratedMarginal
    x = np.random.default_rng(0).gamma(2.0, 3.0, 3000)
    inner = inner_cls.fit(x, column=_col(), policy=POL, rng=np.random.default_rng(1))
    m = CalibratedMarginal(inner, center=6.0, scale=0.9, shift=-0.5)
    store = ArrayStore()
    spec = m.to_spec(store, "marginal.v.")
    assert spec.kind == KIND_CALIBRATED
    assert all(k.startswith("inner.") for k in spec.arrays)
    assert all(ref in store for ref in spec.arrays.values())
    back = marginal_from_spec(spec, store)
    assert isinstance(back, CalibratedMarginal)
    assert back.to_spec(ArrayStore(), "marginal.v.") == spec
    u = np.linspace(0.01, 0.99, 99)
    np.testing.assert_allclose(back.ppf(u), m.ppf(u))
    np.testing.assert_allclose(back.ppf(u), 6.0 + 0.9 * (inner.ppf(u) - 6.0) - 0.5)
    np.testing.assert_allclose(back.cdf(back.ppf(u)), inner.cdf(inner.ppf(u)), atol=1e-9)
    assert inner_spec(spec) == inner.to_spec(ArrayStore(), "marginal.v.")


def test_wrap_spec_refuses_nesting():
    spec = wrap_spec(NormalMarginal(mu=0.0, sigma=1.0).to_spec(ArrayStore(), "p."), center=0.0)
    with pytest.raises(ValueError):
        wrap_spec(spec, center=0.0)
    with pytest.raises(ValueError):
        CalibratedMarginal(NormalMarginal(mu=0.0, sigma=1.0), scale=0.0)


# ---------------------------------------------------------------------------------------------
# Adjustment rules
# ---------------------------------------------------------------------------------------------


def _state(fp: Fingerprint) -> State:
    v = fp.calibration_view()
    return State(v.manifest, ArrayStore(v.arrays.as_dict()))


def test_affine_adjustment_hits_target_and_updates_in_place(fp):
    s = _state(fp)
    adj = adjust_marginal_affine(s, "end", {"mean": 52.0, "std": 9.0},
                                 {"mean": 51.0, "std": 10.0}, POL)
    assert adj is not None and adj.kind == "marginal_affine"
    spec = s.manifest.model.marginals["end"]
    assert spec.kind == KIND_CALIBRATED
    p = spec.params
    # mean moves by -1 and the scale by 10/9 under the first-order model
    assert p["scale"] == pytest.approx(10 / 9, rel=1e-5)
    m_inner = (52.0 - p["center"]) / 1.0
    assert p["center"] + p["scale"] * m_inner + p["shift"] == pytest.approx(51.0, abs=1e-3)
    # a second adjustment updates the existing wrapper instead of nesting
    adj2 = adjust_marginal_affine(s, "end", {"mean": 51.5, "std": 10.0},
                                  {"mean": 51.0, "std": 10.0}, POL)
    assert adj2 is not None
    assert s.manifest.model.marginals["end"].params["inner_kind"] != KIND_CALIBRATED
    # the original fingerprint is not modified
    assert fp.manifest.model.marginals["end"].kind != KIND_CALIBRATED


def test_missing_rate_adjustment(fp):
    s = _state(fp)
    old = float(s.manifest.model.missingness["y"].params["rate"])
    adj = adjust_missing_rate(s, "y", measured=old * 0.8, target=old, history=[], policy=POL)
    assert adj is not None and adj.method == "multiplicative"
    assert s.manifest.model.missingness["y"].params["rate"] == pytest.approx(old / 0.8, rel=1e-4)
    assert adjust_missing_rate(s, "start", 0.1, 0.2, [], POL) is None  # no indicator


def test_correlation_adjustment_stays_positive_definite(fp):
    s = _state(fp)
    joint = s.manifest.model.joint
    cols = joint.params["columns"]
    ref = joint.arrays["correlation"]
    before = np.array(fp.arrays.get(ref))
    adj = adjust_correlation(s, "x", "y", measured=0.3, target=0.6, history=[], policy=POL)
    assert adj is not None and adj.kind == "latent_correlation"
    r = s.arrays.get(ref)
    i, j = cols.index("x"), cols.index("y")
    assert r[i, j] > before[i, j]
    assert np.allclose(r, r.T) and np.allclose(np.diag(r), 1.0)
    assert np.linalg.eigvalsh(r).min() > 0
    np.testing.assert_array_equal(fp.arrays.get(ref), before)   # input store not mutated


def test_secant_step():
    # slope 2: from (0.5, 1.0) to (0.6, 1.2); target 1.4 -> 0.7
    new, method = secant_step([(0.5, 1.0)], 0.6, 1.2, 1.4, fallback=-1.0)
    assert method == "secant" and new == pytest.approx(0.7)
    new, method = secant_step([], 0.6, 1.2, 1.4, fallback=-1.0)
    assert method == "multiplicative" and new == -1.0
