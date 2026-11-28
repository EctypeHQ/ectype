"""Unit tests for fingerprint comparison / drift (M13) with hand-built fingerprints."""

from __future__ import annotations

import json
import math

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.comparison import (
    KAPPA,
    SENSITIVITY,
    DriftReport,
    bh_cutoff,
    compare,
    noise_threshold,
    resolution_step,
    resolve_sensitivity,
)
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.disclosure import POLICIES
from ectype.fingerprint.schema import (
    ColumnSchema,
    DatasetInfo,
    Manifest,
    ModelSpec,
    Target,
    TargetSet,
    TargetsSection,
)
from ectype.types import LogicalType as LT
from ectype.validation.metrics import bivariate, univariate  # noqa: F401
from ectype.validation.metrics.base import METRICS

POL = POLICIES["standard"]


def cols(extra: bool = False, g_type: LT = LT.CATEGORICAL) -> list[ColumnSchema]:
    out = [
        ColumnSchema(name="x", logical_type=LT.CONTINUOUS, physical_dtype="Float64"),
        ColumnSchema(name="y", logical_type=LT.CONTINUOUS, physical_dtype="Float64"),
        ColumnSchema(name="z", logical_type=LT.CONTINUOUS, physical_dtype="Float64"),
        ColumnSchema(name="g", logical_type=g_type, physical_dtype="String"),
    ]
    if extra:
        out.append(ColumnSchema(name="w", logical_type=LT.CONTINUOUS, physical_dtype="Float64"))
    return out


def data(n: int = 3000, seed: int = 0, shift: float = 0.0, rho: float = 0.8,
         labels: tuple[str, ...] = ("a", "b", "c")) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    y = rho * x + np.sqrt(1 - rho ** 2) * r.normal(size=n)
    z = r.normal(size=n)
    g = np.array(labels)[r.integers(0, len(labels), n)]
    return pl.DataFrame({"x": x + shift, "y": y, "z": z, "g": g})


def build(df: pl.DataFrame, *, policy=POL, extra: bool = False, seal_pair: bool = True,
          with_marginal: bool = True, g_type: LT = LT.CATEGORICAL) -> Fingerprint:
    schemas = {c.name: c for c in cols(extra, g_type)}

    def t(kind: str, cs: list[str], tol: float = 0.1) -> Target:
        m = METRICS.get(kind)()
        return Target(id=f"{kind}:{'|'.join(cs)}", metric=kind, columns=cs,
                      value=m.measure(df, [schemas[c] for c in cs], policy),
                      tolerance=tol, family=m.family)

    calib = [t("univariate.wasserstein", ["x"]), t("univariate.wasserstein", ["y"]),
             t("univariate.wasserstein", ["z"]), t("univariate.frequencies", ["g"]),
             t("bivariate.spearman", ["y", "z"])]
    sealed = [t("univariate.mean_std", ["z"]), t("bivariate.kendall", ["x", "y"])]
    pair = t("bivariate.spearman", ["x", "y"])
    (sealed if seal_pair else calib).append(pair)
    store = ArrayStore()
    manifest = Manifest(
        dataset=DatasetInfo(name="d", source_records=df.height, source_columns=4),
        columns=list(schemas.values()), disclosure_policy=policy,
        targets=TargetsSection(seal_hash="0" * 64))
    if with_marginal:
        labels = np.array(sorted(df["g"].unique().to_list()))
        manifest.model.marginals["g"] = ModelSpec(
            kind="categorical",
            arrays={"labels": store.put("marginal.g.labels", labels),
                    "probs": store.put("marginal.g.probs", np.full(labels.size, 1 / labels.size))})
    return Fingerprint.build(manifest, store, TargetSet(kind="calibration", targets=calib),
                             TargetSet(kind="sealed", targets=sealed))


def test_identical_fingerprints_no_drift():
    a = build(data())
    rep = compare(a, a.copy())
    assert isinstance(rep, DriftReport)
    assert not rep.drifted and rep.passed
    assert len(rep.targets) == 8
    assert all(r.distance == 0 for r in rep.targets)
    assert rep.column_ranking() == [] and rep.pair_ranking() == []
    assert not rep.policy_warnings
    assert rep.summary().startswith("No drift found")


def test_fresh_sample_is_stable():
    rep = compare(build(data(seed=0)), build(data(seed=1)))
    assert not rep.drifted_targets


def test_shift_and_correlation_localised():
    a = build(data(seed=0))
    b = build(data(seed=1, shift=1.0, rho=0.1))
    rep = compare(a, b)
    assert rep.drifted
    assert rep.drifted_columns[0] == "x"
    assert "z" not in rep.drifted_columns and "g" not in rep.drifted_columns
    assert rep.drifted_pairs[0] == ("x", "y")
    assert ("y", "z") not in rep.drifted_pairs
    x = next(e for e in rep.column_ranking() if e["column"] == "x")
    assert x["score"] > 0 and x["n_drifted"] == 1
    drifted = {r.id for r in rep.drifted_targets}
    assert drifted == {"univariate.wasserstein:x", "bivariate.spearman:x|y",
                       "bivariate.kendall:x|y"}
    # matched across calibration and sealed (all ids)
    assert rep.sections["bivariate.kendall:x|y"] == "sealed"


def test_match_across_calibration_and_sealed():
    a = build(data(seed=0), seal_pair=True)
    b = build(data(seed=0, rho=0.1), seal_pair=False)
    rep = compare(a, b)
    assert rep.sections["bivariate.spearman:x|y"] == "sealed/calibration"
    assert "bivariate.spearman:x|y" in {r.id for r in rep.drifted_targets}


def test_schema_drift_and_categories():
    a = build(data(seed=0))
    b = build(data(seed=0, labels=("a", "b", "d")).with_columns(pl.lit(1.0).alias("w")),
              extra=True)
    rep = compare(a, b)
    assert rep.schema["added"] == ["w"]
    assert rep.schema["removed"] == []
    assert rep.schema["category_changes"] == {"g": {"added": ["d"], "removed": ["c"]}}
    assert rep.drifted_columns[0] == "g"
    assert "w" in rep.drifted_columns
    rev = compare(b, a)
    assert rev.schema["removed"] == ["w"]

    c = build(data(seed=0), g_type=LT.BOOLEAN)
    rep = compare(a, c)
    assert rep.schema["type_changes"]["g"] == {"a": "categorical", "b": "boolean"}


def test_missing_category_arrays_are_handled():
    a = build(data(seed=0))
    b = build(data(seed=0), with_marginal=False)
    rep = compare(a, b)
    assert rep.schema["category_changes"] == {}
    assert any("only one" in n for n in rep.schema["notes"])
    rep = compare(b, b.copy())
    assert rep.schema["notes"] == []
    # a spec whose array is missing from the store
    c = build(data(seed=0))
    c.manifest.model.marginals["g"].arrays["labels"] = "arrays/nowhere.npy"
    assert compare(a, c).schema["category_changes"] == {}


def test_policy_warning():
    a = build(data(seed=0))
    b = build(data(seed=0), policy=POLICIES["strict"])
    rep = compare(a, b)
    assert rep.policy_warnings and "strict" in rep.policy_warnings[0]


def test_unmatched_targets_listed():
    a = build(data(seed=0))
    b = build(data(seed=0))
    b.calibration.targets.pop(0)
    rep = compare(a, b)
    assert rep.unmatched["only_a"] == ["univariate.wasserstein:x"]
    assert rep.unmatched["only_b"] == []


def test_report_outputs(tmp_path):
    a = build(data(seed=0))
    b = build(data(seed=1, shift=1.0, rho=0.1, labels=("a", "b", "d")))
    rep = compare(a, b)
    d = rep.to_dict()
    assert d["report"] == "drift" and d["drifted"]
    assert d["localisation"]["columns"][0]["column"] in {"x", "g"}
    assert "reference" not in d["targets"]["results"][0]
    assert "reference" in rep.to_dict(verbose=True)["targets"]["results"][0]
    loaded = json.loads(rep.to_json(tmp_path / "d.json").read_text(encoding="utf-8"))
    assert loaded["targets"]["n_matched"] == 8
    h = rep.to_html(tmp_path / "d.html").read_text(encoding="utf-8")
    assert "prefers-color-scheme" in h and "<script" not in h and "<link" not in h
    assert a.content_hash() in h and "Where the drift is" in h
    s = rep.summary()
    assert "DETECTED" in s and "categories of g" in s


def test_uncomparable_targets_fail_closed():
    """Review finding 5: errors make the comparison inconclusive, never a silent pass."""
    a = build(data())
    b = a.copy()
    bad = TargetSet(kind="calibration", targets=[
        t.model_copy(update={"value": "garbage"}) for t in b.calibration.targets])
    sealed = TargetSet(kind="sealed", targets=[
        t.model_copy(update={"value": "garbage"}) for t in b.open_seal().targets])
    b = Fingerprint.build(b.manifest, b.arrays, bad, sealed)
    rep = compare(a, b)
    assert rep.errors and not rep.targets
    assert rep.inconclusive and not rep.passed
    assert not rep.drifted                      # nothing was *measured* as drifted
    text = rep.summary()
    assert text.splitlines()[0].startswith("Drift INCONCLUSIVE")
    assert f"{len(rep.errors)} statistic(s) could not be compared" in text
    assert rep.errors[0]["id"] in text
    d = rep.to_dict()
    assert d["passed"] is False and d["inconclusive"] is True
    assert "INCONCLUSIVE" in rep._html_body()[1]


def test_partial_errors_also_fail_closed():
    a = build(data())
    b = a.copy()
    targets = list(b.calibration.targets)
    targets[0] = targets[0].model_copy(update={"value": "garbage"})
    b = Fingerprint.build(b.manifest, b.arrays, TargetSet(kind="calibration", targets=targets),
                          b.open_seal())
    rep = compare(a, b)
    assert len(rep.errors) == 1 and len(rep.targets) == 7
    assert not rep.passed and rep.inconclusive


# ---- drift decision: two-sample noise threshold, BH multiplicity control, sensitivity ------


def _t(tol: float = 0.1, **params) -> Target:
    return Target(id="univariate.wasserstein:x", metric="univariate.wasserstein",
                  columns=["x"], value=None, tolerance=tol, params=params)


def test_noise_threshold_rescales_with_both_row_counts():
    t = _t(0.2, noise_floor=0.1, sample_size=1000, n=1000)
    # same sizes as the fit: unchanged
    assert noise_threshold(t, t, 1000, 1000) == pytest.approx(0.1)
    # four times the rows on both sides: half the noise (floored at the default tolerance)
    assert noise_threshold(t, t, 4000, 4000) == pytest.approx(0.05)
    t2 = _t(0.2, noise_floor=0.4, sample_size=1000, n=1000)
    assert noise_threshold(t2, t2, 4000, 4000) == pytest.approx(0.2)
    # unequal sizes: sqrt(1/N_a + 1/N_b)
    assert noise_threshold(t2, t2, 1000, 4000) == pytest.approx(
        0.4 / math.sqrt(2 / 1000) * math.sqrt(1 / 1000 + 1 / 4000))
    # subsampled resamples (m < n): u = nf / sqrt(1/m + 1/n)
    t3 = _t(0.2, noise_floor=0.4, sample_size=10_000, n=40_000)
    assert noise_threshold(t3, t3, 40_000, 40_000) == pytest.approx(
        0.4 / math.sqrt(1 / 10_000 + 1 / 40_000) * math.sqrt(2 / 40_000))
    # no noise floor: the stored tolerance is taken as an n-vs-n threshold
    bare = _t(0.3, n=1000)
    assert noise_threshold(bare, bare, 1000, 1000) == pytest.approx(0.3)
    assert noise_threshold(bare, bare, 4000, 4000) == pytest.approx(0.15)
    # ... with n defaulting to the fingerprint's own row count
    assert noise_threshold(_t(0.3), _t(0.3), 4000, 4000) == pytest.approx(0.3)


def test_noise_threshold_kendall_caps_rows():
    t = Target(id="k", metric="bivariate.kendall", columns=["x", "y"], value=None,
               tolerance=0.1, params={"noise_floor": 0.1, "sample_size": 2000, "n": 2000})
    assert noise_threshold(t, t, 50_000, 50_000) == pytest.approx(0.1)


def test_bh_cutoff():
    assert bh_cutoff([], 0.05) == (0, 0.05)
    assert bh_cutoff([0.5, 0.2, 0.9, 0.04], 0.05) == (0, 0.05 / 4)
    k, cut = bh_cutoff([0.001, 0.02, 0.03, 0.5], 0.1)       # 0.03 <= 0.1 * 3 / 4
    assert k == 3 and cut == pytest.approx(0.075)


def test_resolve_sensitivity():
    assert resolve_sensitivity("standard") == SENSITIVITY["standard"] == 0.05
    assert resolve_sensitivity("STRICT") == 0.20 and resolve_sensitivity("lenient") == 0.01
    assert resolve_sensitivity(0.1) == 0.1 and resolve_sensitivity("0.1") == 0.1
    for bad in ("loose", 0.0, 1.0, -1):
        with pytest.raises(ValueError):
            resolve_sensitivity(bad)


def _with_distances(dists: dict[str, float], rows_b: int = 1000
                    ) -> tuple[Fingerprint, Fingerprint]:
    """Two fingerprints whose mean_std targets sit at given distances. Tolerances are the
    hand-built kind (no noise floor): 0.1 at 1000 rows, scaled as 1/sqrt(rows)."""
    def fp(shift: bool) -> Fingerprint:
        rows = rows_b if shift else 1000
        targets = [Target(id=f"univariate.mean_std:{c}", metric="univariate.mean_std",
                          columns=[c], tolerance=0.1 * math.sqrt(1000 / rows),
                          family="univariate.mean_std",
                          value={"mean": d if shift else 0.0, "std": 1.0})
                   for c, d in dists.items()]
        manifest = Manifest(dataset=DatasetInfo(name="d", source_records=rows,
                                                source_columns=len(dists)),
                            columns=[ColumnSchema(name=c, logical_type=LT.CONTINUOUS,
                                                  physical_dtype="Float64") for c in dists],
                            disclosure_policy=POL, targets=TargetsSection(seal_hash="0" * 64))
        return Fingerprint.build(manifest, ArrayStore(), TargetSet(kind="calibration",
                                                                   targets=targets),
                                 TargetSet(kind="sealed", targets=[]))
    return fp(False), fp(True)


def test_multiplicity_single_exceedance_among_many_is_not_drift():
    """One target just past its 95% threshold among 100 is what noise looks like."""
    dists = {f"c{i}": 0.03 for i in range(99)} | {"hot": 0.11 * KAPPA}     # p ~= 0.03
    a, b = _with_distances(dists)
    rep = compare(a, b)
    assert not rep.drifted and rep.passed
    assert rep.noise_thresholds["univariate.mean_std:hot"] == pytest.approx(0.1)
    assert rep.p_values["univariate.mean_std:hot"] < 0.05
    # the reported tolerance is the decision distance, wider than the noise threshold
    hot = next(r for r in rep.targets if r.id == "univariate.mean_std:hot")
    assert hot.tolerance > 0.2 and hot.passed
    d = rep.to_dict()
    assert d["decision"]["rule"] == "benjamini-hochberg" and d["decision"]["q"] == 0.05
    assert d["decision"]["n_tests"] == 100 and d["decision"]["n_rejected"] == 0
    res = {r["id"]: r for r in d["targets"]["results"]}
    assert res["univariate.mean_std:hot"]["p_value"] < 0.05
    # a large exceedance is still drift, localised to its column
    a, b = _with_distances(dists | {"hot": 0.5})
    rep = compare(a, b)
    assert rep.drifted and not rep.passed and rep.drifted_columns == ["hot"]
    assert [r.id for r in rep.drifted_targets] == ["univariate.mean_std:hot"]
    assert all(r.ratio > 1 for r in rep.drifted_targets)
    assert all(r.ratio <= 1 for r in rep.targets if r.passed)


def test_sensitivity_changes_the_decision():
    dists = {f"c{i}": 0.03 for i in range(19)} | {"hot": 0.1 * KAPPA * 3.1 / 1.959964}
    a, b = _with_distances(dists)
    z = 1.959964 * dists["hot"] / (KAPPA * 0.1)
    p = math.erfc(z / math.sqrt(2))
    assert 0.01 / 20 < p < 0.20 / 20
    assert compare(a, b, sensitivity="strict").drifted
    assert not compare(a, b, sensitivity="lenient").drifted
    rep = compare(a, b, sensitivity=0.2)
    assert rep.drifted and rep.sensitivity == "q=0.2"
    assert "(false-discovery rate 0.2)" in rep.summary() and "q=" not in rep.summary()
    assert compare(a, b).sensitivity == "standard"
    with pytest.raises(ValueError):
        compare(a, b, sensitivity="nope")


def test_row_counts_rescale_the_decision():
    """A larger candidate adds less noise: the same distance can become drift."""
    dists = {f"c{i}": 0.03 for i in range(9)} | {"hot": 0.12 * KAPPA}
    a, b = _with_distances(dists)
    assert not compare(a, b).drifted
    a, b = _with_distances(dists, rows_b=16_000)
    rep = compare(a, b)
    assert rep.noise_thresholds["univariate.mean_std:hot"] == pytest.approx(
        0.1 / math.sqrt(2 / 1000) * math.sqrt(1 / 1000 + 1 / 16_000))
    assert rep.drifted and rep.drifted_columns == ["hot"]


def test_resolution_step_discounts_one_unit_of_integer_tails():
    ref = {"levels": [0.01, 0.99], "q_lo": 0.0, "q_hi": 8.0, "scale": 8.0}
    cand = {"levels": [0.01, 0.99], "q_lo": 0.0, "q_hi": 9.0, "scale": 9.0}
    assert resolution_step("univariate.tail", ref, cand) == pytest.approx(1 / 8)
    frac = dict(cand, q_hi=9.5)
    assert resolution_step("univariate.tail", ref, frac) == 0.0
    assert resolution_step("univariate.tail", ref, frac, integer=True) == pytest.approx(1 / 8)
    assert resolution_step("univariate.tail", ref, cand, integer=False) == 0.0
    assert resolution_step("univariate.tail", ref, None) == 0.0
    assert resolution_step("univariate.mean_std", ref, cand) == 0.0


def test_summary_is_plain_and_names_the_rate_once():
    a, b = build(data(seed=0)), build(data(seed=0, shift=0.5))
    rep = compare(a, b)
    text = rep.summary()
    for jargon in ("FDR", "q=", "score=", "drifted=", "targets drifted"):
        assert jargon not in text, jargon
    assert "(sensitivity standard: false-discovery rate 0.05)" in text
    assert "statistics moved beyond sampling noise" in text
    d = rep.to_dict()                                   # the JSON keeps its keys
    assert set(d) == {"report", "drifted", "passed", "inconclusive", "decision", "header",
                      "schema", "policy_warnings", "targets", "localisation"}
    assert d["decision"]["q"] == 0.05 and d["decision"]["sensitivity"] == "standard"
