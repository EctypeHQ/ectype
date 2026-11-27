"""Regression tests for reviewer findings in generation, validation, scenarios, temporal and
calibration (one test per finding; repro scripts reduced to small, fast cases)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

import ectype as ts
from ectype.errors import GenerationError, ScenarioError
from ectype.fingerprint.schema import ColumnSchema, ConstraintSpec, DerivedSpec
from ectype.generation.identifiers import identifier_capacity
from ectype.types import Enforcement, LogicalType

# --------------------------------------------------------------------------------------------
# 1. merge: component-specific hard constraints
# --------------------------------------------------------------------------------------------


def _two_populations(n: int = 2000, sd_a: float = 2.0) -> tuple[ts.Fingerprint, ts.Fingerprint]:
    rng = np.random.default_rng(0)
    a = pl.DataFrame({"x": rng.normal(10, sd_a, n), "y": rng.normal(0, 1, n)})
    b = pl.DataFrame({"x": rng.normal(30, 2, n), "y": rng.normal(0, 1, n)})
    return ts.Profiler(seed=0).fit(a), ts.Profiler(seed=0).fit(b)


def test_merge_scopes_component_specific_constraint_and_keeps_weights():
    from ectype.scenarios import merge

    fa, fb = _two_populations()
    fa = fa.copy()
    fa.manifest.constraints.confirmed = [ConstraintSpec(id="a_cap", expression="x < 25")]
    fm = merge([fa, fb], [0.5, 0.5], n_sample=2000)
    assert [c.id for c in fm.manifest.constraints.confirmed] == []
    assert fm.manifest.diagnostics["merge_dropped_constraints"] == []
    scoped = fm.manifest.diagnostics["merge_scoped_constraints"]
    assert [(d["id"], d["components"]) for d in scoped] == [("a_cap", [0])]
    assert scoped[0]["violated_by"][0]["component"] == 1
    shares = fm.manifest.diagnostics["merge_component_shares"]
    assert shares["achieved"] == pytest.approx([0.5, 0.5], abs=0.02)
    out = ts.Generator.from_fingerprint(fm).generate(4000, seed=1)
    assert float((out["x"] > 20).mean()) == pytest.approx(0.5, abs=0.03)


def test_merge_raises_when_shared_constraint_distorts_shares():
    from ectype.scenarios import merge

    # x > 8 holds on both components' (constrained) samples, so it is kept, but it rejects
    # ~30% of component A's raw draws: A's achieved share would be ~0.41, not 0.5.
    fa, fb = _two_populations(sd_a=4.0)
    fa = fa.copy()
    fa.manifest.constraints.confirmed = [ConstraintSpec(id="a_floor", expression="x > 8")]
    with pytest.raises(ScenarioError, match="component shares"):
        merge([fa, fb], [0.5, 0.5], n_sample=2000)


# --------------------------------------------------------------------------------------------
# 2. int_sequence identifiers on narrow dtypes
# --------------------------------------------------------------------------------------------


def _int16_id_fp() -> ts.Fingerprint:
    rng = np.random.default_rng(0)
    n = 2000
    df = pl.DataFrame({"id": pl.Series(np.arange(1, n + 1), dtype=pl.Int16),
                       "v": rng.normal(0, 1, n)})
    return ts.Profiler(seed=0).fit(df)


def test_int_sequence_capacity_respects_dtype_range():
    fp = _int16_id_fp()
    spec = fp.manifest.model.identifiers["id"]
    assert spec.kind == "int_sequence"
    col = next(c for c in fp.manifest.columns if c.name == "id")
    assert identifier_capacity(spec, col) == 2**15 - 1 - int(spec.params.get("start", 1)) + 1
    gen = ts.Generator.from_fingerprint(fp)
    with pytest.raises(GenerationError, match="at most"):
        gen.generate(40_000, seed=1)
    out = gen.generate(1000, seed=1)
    assert out["id"].dtype == pl.Int16 and out["id"].null_count() == 0


def test_validator_checks_identifier_uniqueness_and_nulls():
    fp = _int16_id_fp()
    out = ts.Generator.from_fingerprint(fp).generate(500, seed=1)
    ok = {c.name: c.passed for c in ts.validate(fp, out).structural}
    assert ok["identifiers"]
    bad = out.with_columns(pl.when(pl.int_range(pl.len()) < 3).then(None)
                           .otherwise(pl.col("id")).alias("id"))
    r = ts.validate(fp, bad)
    check = next(c for c in r.structural if c.name == "identifiers")
    assert not check.passed and check.details["id"]["nulls"] == 3
    assert not r.passed
    dup = out.with_columns(pl.lit(7, dtype=pl.Int16).alias("id"))
    assert not next(c for c in ts.validate(fp, dup).structural if c.name == "identifiers").passed


# --------------------------------------------------------------------------------------------
# 3. / 4. validator shares the generator's constraint predicate and output columns
# --------------------------------------------------------------------------------------------


def _source(n: int = 2000) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    return pl.DataFrame({"b": rng.poisson(3, size=n).astype(np.int64),
                         "x": rng.gamma(2, 3, size=n)})


def test_validator_applies_equality_tolerance_like_the_generator():
    fp = ts.Profiler(seed=1).fit(_source())
    fp.manifest.constraints.confirmed = [ConstraintSpec(id="b_near_3", expression="b == 3",
                                                        tolerance=1.0)]
    syn = ts.Generator.from_fingerprint(fp).generate(2000, seed=1)
    assert set(syn["b"].unique().to_list()) == {2, 3, 4}
    res = {c.id: c for c in ts.validate(fp, syn).constraints}["b_near_3"]
    assert res.passed and res.violations == 0


def test_validator_expects_derived_column_new_to_the_source():
    fp = ts.Profiler(seed=1).fit(_source())
    fp.manifest.model.derived = [*fp.manifest.model.derived,
                                 DerivedSpec(column="z", expression="x * 2")]
    out = ts.Generator.from_fingerprint(fp).generate(500, seed=1)
    assert out.columns[-1] == "z"
    structural = {c.name: c for c in ts.validate(fp, out).structural}
    assert structural["column_names"].passed, structural["column_names"].message
    assert structural["column_order"].passed


# --------------------------------------------------------------------------------------------
# 5. Enum dtypes
# --------------------------------------------------------------------------------------------


def test_enum_columns_generated_as_enum():
    rng = np.random.default_rng(0)
    n = 2000
    df = pl.DataFrame({"e": pl.Series(rng.choice(["lo", "mid", "hi"], n),
                                      dtype=pl.Enum(["lo", "mid", "hi"])),
                       "v": rng.normal(size=n)})
    fp = ts.Profiler(seed=0).fit(df)
    out = ts.Generator.from_fingerprint(fp).generate(1000, seed=1)
    assert out["e"].dtype == pl.Enum(["lo", "mid", "hi"])
    assert out["e"].null_count() == 0
    assert next(c for c in ts.validate(fp, out).structural if c.name == "dtypes").passed


def test_enum_with_pooled_other_is_documented_string_downgrade():
    from ectype.compiler.plan import enum_downgrades

    rng = np.random.default_rng(0)
    n = 3000
    cats = ["lo", "mid", "hi"] + [f"r{i}" for i in range(40)]
    p = np.array([0.3, 0.3, 0.3] + [0.1 / 40] * 40)
    df = pl.DataFrame({"e": pl.Series(rng.choice(cats, n, p=p), dtype=pl.Enum(cats)),
                       "v": rng.normal(size=n)})
    fp = ts.Profiler(seed=0).fit(df)
    assert enum_downgrades(fp) == {"e": ["__other__"]}
    gen = ts.Generator.from_fingerprint(fp)
    out = gen.generate(2000, seed=1)
    assert out["e"].dtype == pl.String
    assert any("dtype downgrade" in note for note in gen.plan.notes)
    assert gen.last_manifest is not None
    assert any("dtype downgrade" in note for note in gen.last_manifest.notes)
    dtypes = next(c for c in ts.validate(fp, out).structural if c.name == "dtypes")
    assert dtypes.passed and dtypes.details["enum_downgrades"] == ["e"]
    # an undocumented String for an Enum column still fails
    plain = ts.Profiler(seed=0).fit(df.with_columns(pl.col("e").cast(pl.String)
                                                    .replace({c: "lo" for c in cats[3:]})
                                                    .cast(pl.Enum(cats))))
    assert enum_downgrades(plain) == {}
    syn = ts.Generator.from_fingerprint(plain).generate(200, seed=1)
    assert not next(c for c in ts.validate(plain, syn.with_columns(pl.col("e").cast(pl.String)))
                    .structural if c.name == "dtypes").passed


# --------------------------------------------------------------------------------------------
# 6. time_index across DST
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("start", [dt.datetime(2024, 3, 30), dt.datetime(2024, 10, 26)])
@pytest.mark.parametrize("freq", ["1h", "30m", "1d"])
def test_time_index_periods_across_dst(start, freq):
    from ectype.temporal.contract import time_index

    s = time_index(start, freq, periods=48, time_zone="Europe/Berlin")
    assert s.len() == 48
    assert s.dtype == pl.Datetime("us", "Europe/Berlin")
    assert s.is_sorted() and s.n_unique() == 48


def test_time_index_date_start_with_sub_daily_freq_and_zone():
    from ectype.temporal.contract import time_index

    s = time_index(dt.date(2024, 3, 31), "1h", periods=5, time_zone="Europe/Berlin")
    assert s.len() == 5 and s.dtype == pl.Datetime("us", "Europe/Berlin")


# --------------------------------------------------------------------------------------------
# 7. event fingerprints get temporal targets; zero targets is not a pass
# --------------------------------------------------------------------------------------------


def test_event_fingerprint_measures_time_column_and_empty_targets_fail():
    from ectype.temporal.pipeline import validate_temporal

    rng = np.random.default_rng(0)
    t = np.cumsum(rng.exponential(86400 / 50, 1500))
    ev = pl.DataFrame({"ts": [dt.datetime(2024, 1, 1) + dt.timedelta(seconds=float(s))
                              for s in t],
                       "amount": rng.gamma(2, 10, 1500)})
    fp = ts.Profiler(seed=0, temporal="auto").fit(ev)
    sec = fp.manifest.temporal.model_dump()
    assert sec["kind"] == "events" and sec["value_cols"] == ["amount"]
    ids = {t["id"] for t in sec["targets"] if "metric" in t}
    assert "temporal.interarrival:ts" in ids
    junk = pl.DataFrame({"ts": pl.datetime_range(dt.datetime(2024, 1, 1),
                                                 dt.datetime(2024, 2, 1), "1h", eager=True)})
    junk = junk.with_columns(pl.lit(1.0).alias("amount"))
    v = validate_temporal(fp, junk)
    assert v["n_targets"] >= 1 and not v["passed"]

    empty = fp.copy()
    empty.manifest.temporal = empty.manifest.temporal.model_copy(update={"targets": []})
    v0 = validate_temporal(empty, junk)
    assert v0["n_targets"] == 0 and v0["passed"] is False
    assert v0["reason"] == "no temporal targets"


# --------------------------------------------------------------------------------------------
# 8. C2ST sees variance and dependence differences
# --------------------------------------------------------------------------------------------


def test_c2st_detects_variance_and_dependence_but_not_identical_samples():
    from ectype.validation.metrics.multivariate import C2ST

    n = 3000
    cols = [ColumnSchema(name=c, logical_type=LogicalType.CONTINUOUS, physical_dtype="Float64")
            for c in ("a", "b")]
    rng = np.random.default_rng(0)

    def normal(sd: float = 1.0) -> pl.DataFrame:
        return pl.DataFrame({"a": rng.normal(0, sd, n), "b": rng.normal(0, sd, n)})

    ref = normal()
    z = rng.normal(size=n)
    corr = pl.DataFrame({"a": z, "b": 0.95 * z + np.sqrt(1 - 0.95 ** 2) * rng.normal(size=n)})
    assert C2ST().compare_samples(ref, normal(3.0), cols, np.random.default_rng(1)) > 0.05
    assert C2ST().compare_samples(ref, corr, cols, np.random.default_rng(1)) > 0.05
    same = [C2ST().compare_samples(normal(), normal(), cols, np.random.default_rng(s))
            for s in range(5)]
    assert max(same) <= 0.05, same


# --------------------------------------------------------------------------------------------
# 9. explicit entity column does not force a panel
# --------------------------------------------------------------------------------------------


def _poisson_events_per_entity(days: int = 20) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for e in range(5):
        t = 0.0
        while t < days * 86400:
            t += rng.exponential(86400 / 50)
            rows.append((f"u{e}", dt.datetime(2024, 1, 1) + dt.timedelta(seconds=t),
                         float(rng.gamma(2, 10))))
    return pl.DataFrame(rows, schema=["user", "ts", "amount"], orient="row")


def test_explicit_entity_col_with_irregular_groups_is_events():
    from ectype.temporal import detect_temporal_shape

    ev = _poisson_events_per_entity()
    s = detect_temporal_shape(ev, time_col="ts", entity_col="user")
    assert s.shape == "events" and s.entity_col == "user"
    # a regular panel with an explicit entity column is still a panel
    days = pl.date_range(dt.date(2023, 1, 1), dt.date(2023, 3, 1), eager=True)
    panel = pl.DataFrame({"eid": np.repeat(np.arange(4), days.len()),
                          "day": pl.concat([days] * 4),
                          "val": np.random.default_rng(1).normal(size=4 * days.len())})
    p = detect_temporal_shape(panel, time_col="day", entity_col="eid")
    assert p.shape == "panel" and p.entity_col == "eid"


def test_profile_events_with_explicit_entity_col():
    ev = _poisson_events_per_entity(days=10).sort("ts")
    fp = ts.Profiler(seed=0, temporal={"time_col": "ts", "entity_col": "user"}).fit(ev)
    sec = fp.manifest.temporal.model_dump()
    assert sec["kind"] == "events"
    assert sec["shape"]["entity_col"] == "user"


# --------------------------------------------------------------------------------------------
# 10. strict-bound repair on Float32
# --------------------------------------------------------------------------------------------


def test_float32_strict_bound_repair_holds():
    rng = np.random.default_rng(0)
    n = 2000
    df = pl.DataFrame({"f32": pl.Series(rng.normal(1, 1, n), dtype=pl.Float32),
                       "f64": rng.normal(1, 1, n)})
    fp = ts.Profiler(seed=0).fit(df)
    fp.manifest.constraints.confirmed = [
        ConstraintSpec(id="f32_pos", expression="f32 > 0", enforcement=Enforcement.REPAIR),
        ConstraintSpec(id="f32_lt", expression="f32 < 2.5", enforcement=Enforcement.REPAIR),
        ConstraintSpec(id="f64_pos", expression="f64 > 0", enforcement=Enforcement.REPAIR)]
    g = ts.Generator.from_fingerprint(fp)
    out = g.generate(5000, seed=3)
    assert g.last_manifest is not None
    assert all(s.violations == 0 for s in g.last_manifest.constraints.values())
    assert g.last_manifest.acceptance_rate == 1.0
    assert out["f32"].dtype == pl.Float32
    assert float(out["f32"].min()) > 0 and float(out["f32"].max()) < 2.5


# --------------------------------------------------------------------------------------------
# 12. calibration does not trade acceptance for a truncated target
# --------------------------------------------------------------------------------------------


def test_calibration_keeps_acceptance_and_reports_unreachable_targets():
    from ectype.calibration.adjustments import MAX_AFFINE_SCALE

    rng = np.random.default_rng(0)
    n = 3000
    src = pl.DataFrame({"x": rng.gamma(2, 3, n), "y": rng.normal(size=n)})
    fp = ts.Profiler(seed=1).fit(src)
    fp.manifest.constraints.confirmed = [ConstraintSpec(id="cap", expression="x < 10")]
    res = ts.calibrate(fp, budget_iterations=4, n_samples=3000, time_budget_s=60)
    acc0 = res.history[0].acceptance_rate
    assert acc0 is not None
    for h in res.history:
        assert h.acceptance_rate is not None and h.acceptance_rate >= acc0 - 0.10 - 1e-9
    for a in res.adjustments:
        if a.kind == "marginal_affine":
            assert 1 / MAX_AFFINE_SCALE <= a.after["scale"] <= MAX_AFFINE_SCALE
    assert not res.converged
    assert res.diagnostics
    assert all(d["kind"] == "target unreachable under constraint" for d in res.diagnostics)
    assert "Diagnostics:" in res.summary()
    assert res.to_dict()["diagnostics"] == res.diagnostics
