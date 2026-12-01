"""Calibration of fingerprints with structural transforms (format 0.3, ADR-0005).

Calibration targets are measured on source columns, but a column computed by a transform has no
marginal, missingness indicator or copula column of its own. A failing target on it is mapped
to the hidden latent that stands for it (the ``delta`` of a ``difference`` transform) where
that is well-defined, and skipped with a diagnostic otherwise.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import polars as pl
import pytest

from ectype.calibration import calibrate
from ectype.calibration.adjustments import (
    KIND_CALIBRATED,
    State,
    adjust_correlation,
    adjust_delta_affine,
    latent_slot,
    transform_of,
)
from ectype.calibration.calibrator import _gap_moments
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.disclosure import POLICIES
from ectype.generation.generator import Generator
from ectype.models.base import marginal_from_spec
from ectype.profiler import Profiler as _Profiler
from ectype.validation.validator import validate

#: These tests are about calibration of pairwise dependence, which act on the
#: correlation matrix of a Gaussian copula: they fit that model by name (the default
#: joint model is the chain copula, ADR-0015).
Profiler = partial(_Profiler, joint="gaussian_copula")

POL = POLICIES["standard"]


def projects(n: int = 3000, seed: int = 1) -> pl.DataFrame:
    """Projects with a start, an end and a budget. ``start <= end`` is modeled structurally
    (``end = start + delta``). The second rule, ``end - start <= budget * 1.25``, is not an
    ordering of two columns, so it is enforced by rejection: it discards the generated rows
    with a long duration and a small budget, which pulls ``end`` down."""
    r = np.random.default_rng(seed)
    start = r.normal(50, 3, n)
    duration = r.gamma(2.0, 3.0, n)
    budget = 0.8 * duration + r.gamma(1.0, 2.0, n)
    return pl.DataFrame({"start": start, "end": start + duration, "budget": budget})


RULES = ["start <= end", "end - start <= budget * 1.25"]


@pytest.fixture(scope="module")
def fp() -> Fingerprint:
    return Profiler(constraints=RULES, seed=0).fit(projects())


@pytest.fixture(scope="module")
def result(fp: Fingerprint):
    return calibrate(fp, seed=0, n_samples=3000)


def _state(fp: Fingerprint) -> State:
    v = fp.calibration_view()
    return State(v.manifest, ArrayStore(v.arrays.as_dict()))


# ---------------------------------------------------------------------------------------------
# calibrate()
# ---------------------------------------------------------------------------------------------


def test_fixture_has_a_transform_and_a_rejection_enforced_rule(fp):
    assert [(t.kind, t.target, t.inputs) for t in fp.manifest.model.transforms] == [
        ("difference", "end", ["start"])]
    assert "end" not in fp.manifest.model.marginals
    gen = Generator(fp)
    gen.generate(4000, seed=1)
    stats = gen.last_manifest.constraints
    assert stats["user_1"].violations == 0                 # holds by construction
    assert stats["user_2"].violations > 300                # enforced by rejecting rows
    assert gen.last_manifest.acceptance_rate < 0.9


def test_calibrate_adjusts_a_transform_target_through_its_delta(fp, result):
    before = {t.id for t in result.failing_before}
    assert "univariate.mean_std:end" in before             # there is something to calibrate
    kinds = {a.kind for a in result.adjustments}
    assert "delta_affine" in kinds
    for a in result.adjustments:
        if a.kind == "delta_affine":
            assert a.columns == ["end"] and a.parameter == "model.marginals.__delta__end"
            assert a.key() == "delta_affine:end"
            assert "univariate.mean_std:end" in a.targets
            assert a.after["scale"] > 0
    # (restated as ruled, review item 10: one evaluation seed is noise in the judge.) The
    # calibrated file fails no calibration target by its median distance over a fixed set of
    # evaluation samples: the calibrator's own evaluation seed and the seeds 101 to 103, of the
    # calibrator's size. Measured: mean_std:end 1.008 times its tolerance on the evaluation
    # seed (55.61 against 55.869), 0.029, 0.014 and 0.042 on the fresh seeds (tolerance
    # 0.0507).
    from ectype.fingerprint.targets import evaluate_target
    from ectype.profiling.reference import model_view

    new_fp = result.fingerprint
    cols = {c.name: c for c in new_fp.manifest.columns}
    config = new_fp.manifest.provenance.lineage[-1]["config"]
    seeds = [int(config["evaluation_seed"]), 101, 102, 103]
    samples = [model_view(Generator(new_fp).generate(int(config["n_samples"]), seed=s),
                          new_fp.manifest) for s in seeds]
    pol = new_fp.manifest.disclosure_policy
    failing = [t.id for t in new_fp.calibration.targets
               if float(np.median([evaluate_target(t, s, cols, pol)[0] for s in samples]))
               > float(t.tolerance) + 1e-12]
    assert failing == []
    assert result.objective_after < result.objective_before
    new = result.fingerprint
    # the model's structure is intact: the target is still computed, its latent recalibrated
    assert new.manifest.model.transforms == fp.manifest.model.transforms
    assert "end" not in new.manifest.model.marginals
    assert new.manifest.model.marginals["__delta__end"].kind == KIND_CALIBRATED
    assert fp.manifest.model.marginals["__delta__end"].kind != KIND_CALIBRATED   # input intact
    # ... and its lower end is still non-negative: the ordering holds by construction
    latent = marginal_from_spec(new.manifest.model.marginals["__delta__end"], new.arrays)
    assert float(latent.ppf(np.array([1e-9]))[0]) >= 0.0
    assert "delta_affine:end" in result.summary()
    entry = new.manifest.provenance.lineage[-1]
    assert entry["op"] == "calibrate" and entry["parent"] == fp.content_hash()


def test_calibrated_output_keeps_the_ordering_and_improves_on_a_fresh_seed(fp, result):
    counts = []
    for f in (fp, result.fingerprint):
        gen = Generator(f)
        out = gen.generate(4000, seed=101)                 # a seed the calibrator never used
        assert (out["start"] <= out["end"]).all()
        assert gen.last_manifest.constraints["user_1"].violations == 0
        assert out.columns == ["start", "end", "budget"]
        rep = validate(f, out, include_multivariate=False)
        counts.append((rep.sections["calibration"].n_passed, rep.sections["sealed"].n_passed))
    (cal_before, sealed_before), (cal_after, sealed_after) = counts
    assert cal_after > cal_before and sealed_after >= sealed_before


def test_calibration_of_a_transformed_fingerprint_is_sealed_and_deterministic(fp, result,
                                                                               tmp_path):
    new = result.fingerprint
    assert new._sealed_bytes == fp._sealed_bytes and new.calibration == fp.calibration
    again = calibrate(fp, seed=0, n_samples=3000)
    assert again.fingerprint.content_hash() == new.content_hash()
    loaded = Fingerprint.load(new.save(tmp_path / "cal.dfp"))
    assert loaded.content_hash() == new.content_hash()
    assert Generator(loaded).generate(500, seed=5).equals(Generator(new).generate(500, seed=5))


def test_calibrate_skips_an_identity_target_with_a_diagnostic():
    """A derived column has no parameter of its own: its failing targets are reported, the
    inputs are calibrated through their own targets, and nothing crashes."""
    r = np.random.default_rng(3)
    n = 3000
    qty = r.poisson(2.5, 4 * n) + 1
    price = np.round(r.gamma(3.0, 8.0, 4 * n), 2)
    total = np.round(qty * price, 2)
    keep = total <= 120
    df = pl.DataFrame({"qty": qty[keep][:n], "price": price[keep][:n], "total": total[keep][:n]})
    fp_o = Profiler(seed=0, constraints=["total <= 120"]).fit(df)
    assert [(t.kind, t.target) for t in fp_o.manifest.model.transforms] == [("identity",
                                                                             "total")]
    res = calibrate(fp_o, seed=0, n_samples=3000, time_budget_s=60)
    assert any(t.columns == ["total"] for t in res.failing_before)
    assert not any(a.columns == ["total"] for a in res.adjustments)
    notes = [d for d in res.diagnostics if d["kind"] == "transform target not adjustable"]
    assert notes and {d["target"] for d in notes} <= {t.id for t in res.failing_after}
    assert any(d["target"] == "univariate.mean_std:total" for d in notes)
    assert all("'total' is derived (total = " in d["detail"] for d in notes)
    assert "transform target not adjustable" in res.summary()
    assert res.fingerprint.manifest.provenance.lineage[-1]["diagnostics"]
    out = Generator(res.fingerprint).generate(2000, seed=5)
    assert (out["total"] - (out["qty"] * out["price"]).round(2)).abs().max() == 0.0


def test_calibrate_runs_on_date_and_merged_transforms():
    """Nothing to adjust for a discrete (day) latent or a mixture joint: calibration runs,
    reports, and returns a fingerprint that still generates."""
    from ectype.scenarios import merge

    r = np.random.default_rng(4)
    n = 2500
    epoch = np.datetime64("2021-01-01")
    days = r.integers(0, 400, 4 * n)
    dur = np.round(r.gamma(1.5, 30.0, 4 * n)).astype(np.int64)
    keep = (days + dur) <= 420
    days, dur = days[keep][:n], dur[keep][:n]
    dates = pl.DataFrame({"start": pl.Series(epoch + days.astype("timedelta64[D]")),
                          "end": pl.Series(epoch + (days + dur).astype("timedelta64[D]"))})
    fp_d = Profiler(seed=0, constraints=["start <= end", "end <= '2022-02-25'"]).fit(dates)
    assert fp_d.manifest.model.transforms[0].params["latent_type"] == "discrete"
    res = calibrate(fp_d, seed=0, n_samples=2000, budget_iterations=3)
    assert not any(a.kind == "delta_affine" for a in res.adjustments)
    for d in res.diagnostics:
        if d["kind"] == "transform target not adjustable":
            assert "continuous columns" in d["detail"]
    out = Generator(res.fingerprint).generate(1000, seed=2)
    assert out.schema == dates.schema and (out["start"] <= out["end"]).all()

    a = Profiler(constraints=RULES, seed=0).fit(projects(1500, seed=1))
    b = Profiler(constraints=RULES, seed=0).fit(projects(1500, seed=2))
    merged = merge([a, b], n_sample=2000)
    assert [t.target for t in merged.manifest.model.transforms] == ["end"]
    res = calibrate(merged, seed=0, n_samples=2000, budget_iterations=2)
    out = Generator(res.fingerprint).generate(1000, seed=2)
    assert (out["start"] <= out["end"]).all()


def test_proposals_map_targets_on_a_computed_column_to_its_latent():
    """A failing missing rate or correlation of a computed column is addressed through the
    hidden delta: its missingness indicator and its column of the copula."""
    from collections import defaultdict

    from ectype.calibration.calibrator import Evaluation, TargetEval, _proposals

    r = np.random.default_rng(5)
    n = 3000
    start = r.normal(100, 20, n)
    x = r.normal(size=n)
    end = start + r.gamma(2.0, 2.0, n) * np.exp(0.3 * x)
    no_start, no_end = r.random(n) < 0.10, r.random(n) < 0.05
    fp_n = Profiler(seed=0, constraints=["start <= end"]).fit(pl.DataFrame({
        "start": np.where(no_start, np.nan, start),
        "end": np.where(no_start | no_end, np.nan, end), "x": x,
    }).with_columns(pl.all().fill_nan(None)))
    model = fp_n.manifest.model
    assert set(model.missingness) == {"start", "__delta__end"} and "end" not in model.marginals
    targets = {t.id: t for t in fp_n.calibration.targets}
    pair = next(t for t in targets.values()
                if t.metric == "bivariate.spearman" and "end" in t.columns)
    other = next(c for c in pair.columns if c != "end")
    rate = targets["univariate.missing_rate:end"]
    # as if the generated sample had too many missing ends and too weak a correlation
    measured = {rate.id: float(rate.value) + 0.06, pair.id: float(pair.value) - 0.2}
    cal = Evaluation(
        {t.id: TargetEval(t.id, t.metric, list(t.columns), 0.1, 0.02, 5.0, measured[t.id])
         for t in (rate, pair)},
        structure={"end": {"n": 2500.0, "null_base": 0.10}})
    state, skipped = _state(fp_n), {}
    props = {p.key: p for p in _proposals(state, cal, cal, targets, defaultdict(list), POL,
                                          1.0, skipped)}
    assert set(props) == {"missing_rate:end", f"latent_correlation:{pair.columns[0]}|"
                                              f"{pair.columns[1]}"}
    assert skipped == {}

    # the missing rate: the indicator of the delta, which only supplies what the base does not
    before = float(model.missingness["__delta__end"].params["rate"])
    s = state.clone()
    adj = props["missing_rate:end"].apply(s, 1.0)
    assert adj is not None and adj.kind == "missing_rate" and adj.columns == ["end"]
    assert adj.parameter == "model.missingness.__delta__end.rate"
    assert adj.after["rate"] < before == adj.before["rate"]
    assert s.manifest.model.missingness["__delta__end"].params["rate"] == adj.after["rate"]
    assert s.manifest.model.missingness["start"] == model.missingness["start"]

    # the correlation: the copula entry of the delta with the other column
    slot = {"start": "start", "x": "x"}[other]
    s = state.clone()
    adj = props[f"latent_correlation:{pair.columns[0]}|{pair.columns[1]}"].apply(s, 1.0)
    assert adj is not None and adj.kind == "latent_correlation"
    assert adj.columns == list(pair.columns)                     # the measured columns
    assert "__delta__end" in adj.parameter and slot in adj.parameter
    assert adj.after["latent"] > adj.before["latent"]            # towards the higher target
    assert adj.method.startswith("additive")

    # a target missing rate below the base's cannot come from the delta's indicator
    cal_low = Evaluation(
        {rate.id: TargetEval(rate.id, rate.metric, ["end"], 0.1, 0.02, 5.0, 0.10)},
        structure={"end": {"n": 2500.0, "null_base": 0.20}})
    assert _proposals(state, cal_low, cal_low, targets, defaultdict(list), POL, 1.0,
                      skipped) == []
    assert "inherits" in skipped[rate.id]


# ---------------------------------------------------------------------------------------------
# the mapping to the hidden latent
# ---------------------------------------------------------------------------------------------


def test_latent_slot(fp):
    m = fp.manifest
    assert latent_slot(m, "start") == ("start", 1.0)
    assert latent_slot(m, "end") == ("__delta__end", 1.0)
    assert transform_of(m, "end").target == "end" and transform_of(m, "start") is None
    flipped = m.model_copy(deep=True)
    flipped.model.transforms[0].params["sign"] = -1
    assert latent_slot(flipped, "end") == ("__delta__end", -1.0)
    orders = Profiler(seed=0).fit(pl.DataFrame({
        "qty": np.arange(1, 601) % 5 + 1, "price": np.round(np.linspace(1, 50, 600), 2),
    }).with_columns((pl.col("qty") * pl.col("price")).round(2).alias("total")))
    assert latent_slot(orders.manifest, "total") is None        # derived: nothing stands for it


def test_gap_moments(fp):
    out = Generator(fp).generate(3000, seed=1)
    columns = {c.name: c for c in fp.manifest.columns}
    mo = _gap_moments(out, fp.manifest, columns)["end"]
    gap = (out["end"] - out["start"]).to_numpy()
    assert mo["mean_delta"] == pytest.approx(gap.mean())
    assert mo["var_delta"] == pytest.approx(gap.var())
    assert mo["mean_base"] == pytest.approx(out["start"].mean())
    assert mo["null_base"] == 0.0 and mo["n"] == 3000
    # mean and variance of the computed column follow from them
    assert mo["mean_base"] + mo["mean_delta"] == pytest.approx(out["end"].mean())
    assert mo["var_base"] + mo["var_delta"] + 2 * mo["cov"] == pytest.approx(
        out["end"].to_numpy().var())


MOMENTS = {"mean_base": 50.0, "mean_delta": 6.0, "var_base": 9.0, "var_delta": 16.0, "cov": 0.0}


def test_delta_affine_hits_the_target_mean_and_std(fp):
    s = _state(fp)
    t = fp.manifest.model.transforms[0]
    # measured: mean 56, std 5. Wanted: mean 57.5, std sqrt(9 + 1.2^2 * 16)
    target = {"mean": 57.5, "std": float(np.sqrt(9.0 + 1.44 * 16.0))}
    adj = adjust_delta_affine(s, t, target, MOMENTS, POL)
    assert adj is not None and adj.kind == "delta_affine" and adj.method == "affine_ppf"
    assert adj.columns == ["end"] and adj.parameter == "model.marginals.__delta__end"
    assert adj.drift["measured_mean"] == pytest.approx(56.0)
    assert adj.drift["measured_std"] == pytest.approx(5.0)
    p = s.manifest.model.marginals["__delta__end"].params
    assert p["scale"] == pytest.approx(1.2, rel=1e-5)             # from the variance
    assert p["center"] == 0.0 and p["shift"] == pytest.approx(0.3, abs=1e-4)
    # delta' = shift + scale * delta: 50 + (shift + 1.2 * 6) = 57.5
    assert p["shift"] + p["scale"] * 6.0 == pytest.approx(7.5, abs=1e-4)
    assert fp.manifest.model.marginals["__delta__end"].kind != KIND_CALIBRATED
    # a second adjustment updates the wrapper, it does not nest
    again = adjust_delta_affine(s, t, {"mean": 58.0, "std": target["std"]},
                                {**MOMENTS, "mean_delta": 7.5, "var_delta": 1.44 * 16.0}, POL)
    assert again is not None
    assert s.manifest.model.marginals["__delta__end"].params["inner_kind"] != KIND_CALIBRATED


def test_delta_affine_keeps_the_latent_non_negative(fp):
    """A lower mean with the same spread would need a negative shift of delta, which would
    let the target fall below its base: the gap is rescaled instead."""
    s = _state(fp)
    t = fp.manifest.model.transforms[0]
    why: list[str] = []
    adj = adjust_delta_affine(s, t, {"mean": 55.0, "std": 5.0}, MOMENTS, POL, why=why)
    assert adj is not None and adj.method == "scale_ppf" and why == []
    p = s.manifest.model.marginals["__delta__end"].params
    assert p["shift"] == 0.0 and p["scale"] == pytest.approx(5.0 / 6.0, rel=1e-5)
    latent = marginal_from_spec(s.manifest.model.marginals["__delta__end"], s.arrays)
    assert float(latent.ppf(np.array([1e-9]))[0]) >= 0.0
    # a mean below the base's cannot be reached by any non-negative gap: skipped, with a reason
    s2 = _state(fp)
    adj = adjust_delta_affine(s2, t, {"mean": 49.0, "std": 5.0}, MOMENTS, POL, why=why)
    assert adj is None and "lies below the mean of its base 'start'" in why[-1]
    assert s2.manifest.model.marginals["__delta__end"].kind != KIND_CALIBRATED
    # unusable moments are a reason too, never an exception
    assert adjust_delta_affine(_state(fp), t, {"mean": 57.0, "std": 5.0},
                               {"n": 1.0, "null_base": 0.0}, POL, why=why) is None
    assert "too few rows" in why[-1]
    assert adjust_delta_affine(_state(fp), t, {"mean": 57.0, "std": 5.0},
                               {**MOMENTS, "var_delta": 0.0}, POL, why=why) is None
    assert "does not vary" in why[-1]


def test_correlation_adjustment_through_a_latent_respects_the_sign(fp):
    joint = fp.manifest.model.joint
    cols, ref = joint.params["columns"], joint.arrays["correlation"]
    i, j = cols.index("__delta__end"), cols.index("budget")
    before = float(fp.arrays.get(ref)[i, j])
    up = _state(fp)       # the measured correlation has to rise by 0.1
    adj = adjust_correlation(up, "__delta__end", "budget", 0.3, 0.4, [], POL,
                             sign=1.0, proportional=False, columns=["end", "budget"])
    assert adj is not None and adj.columns == ["end", "budget"]
    assert adj.method.startswith("additive")
    assert adj.before == {"latent": before} and adj.after["latent"] == pytest.approx(
        before + 0.1, abs=1e-4)
    down = _state(fp)     # with the opposite sign the latent entry has to fall
    adj = adjust_correlation(down, "__delta__end", "budget", 0.3, 0.4, [], POL,
                             sign=-1.0, proportional=False)
    assert adj is not None and adj.after["latent"] == pytest.approx(before - 0.1, abs=1e-4)
    assert adj.columns == ["__delta__end", "budget"]
    # the secant history is read in the signed parameter too
    hist = [(before, 0.3)]
    adj = adjust_correlation(_state(fp), "__delta__end", "budget", 0.32, 0.4, hist, POL,
                             sign=-1.0, proportional=False)
    assert adj is not None and adj.method.startswith("additive")
