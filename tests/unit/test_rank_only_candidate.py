"""Targets of the fourth form measure their candidate the way their reference was measured.

The ``m - 1`` most extreme values of each side of a source column enter the targets by rank
only (ADR-0031): the reference of a target of magnitude (a mean and standard deviation, a
Pearson correlation, a correlation ratio) is computed on ``rank_only`` values. A candidate is
measured the same way, at the reference's level: on each side the
``round((m - 1) * N / n)`` most extreme of its ``N`` values count by rank, ``n`` being the
row count the reference was computed on. The file says how its reference was measured (the
target's ``rank_only`` parameter): files without it (written before 0.3.2, ``research``, and
scenario targets rebuilt on a generated sample) are measured raw, as before.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.targets import evaluate_target
from ectype.generation.generator import Generator
from ectype.profiling.reference import model_view
from ectype.validation.metrics.base import METRICS
from ectype.validation.validator import validate

EPOCH = np.datetime64("2022-01-01")


def _table(n: int, *, far: bool, seed: int = 0, k: int = 9) -> pl.DataFrame:
    """``x`` normal, ``y`` and the label ``g`` depend on it, ``q`` a count, ``d`` a date.
    The ``k`` largest ``x`` and the ``k`` latest ``d`` are set far beyond the others
    (``far``) or just beyond the others' extreme (their tail control): the same ranks."""
    r = np.random.default_rng(seed)
    x = r.normal(50.0, 10.0, n)
    y = 0.6 * x + r.normal(0.0, 6.0, n)
    g = np.where(x + r.normal(0, 8, n) > 55, "hi", np.where(x > 42, "mid", "lo"))
    q = r.poisson(3.0, n).astype(np.int64)
    days = r.integers(0, 700, n)
    top = np.argsort(x)[-k:]
    rest = np.delete(x, top)
    step = 0.37 * np.arange(1, k + 1)
    x[top] = (1e6 if far else rest.max()) + step
    late = np.argsort(days, kind="stable")[-k:]
    others = np.delete(days, late)
    days[late] = (40_000 if far else others.max()) + np.arange(1, k + 1)
    return pl.DataFrame({
        "x": np.round(x, 2), "y": np.round(y, 2), "g": g, "q": q,
        "d": pl.Series(EPOCH + days.astype("timedelta64[D]")),
    })


def _all_targets(fp: ectype.Fingerprint) -> list:
    return list(fp.calibration.targets) + list(fp.open_seal().targets)


def _report_rows(rep) -> list[tuple[str, str, float, bool]]:
    """The report's results as (section, target id, distance, passed), sorted."""
    return sorted((sec.name, r.id, r.distance, r.passed) for sec in rep.sections.values()
                  for r in sec.results)


@pytest.fixture(scope="module")
def fitted() -> ectype.Fingerprint:
    return ectype.Profiler("standard", seed=0).fit(_table(400, far=True, seed=1))


# ---------------------------------------------------------------------------------------------
# The registry walk
# ---------------------------------------------------------------------------------------------


def test_a_far_candidate_value_decides_no_target_beyond_its_rank(fitted):
    """Every stored target, of every registered metric that has one on this table: a candidate
    whose most extreme values lie far out gives the same distance, bit for bit, as its tail
    control (the same rows placed just beyond the others' extreme). A target of magnitude
    whose candidate is measured raw fails here, so a new one without the candidate side does
    too. The named exception is the tail target: its levels keep at least ``m`` source rows
    beyond them, so its reference is the same on raw and rank-only values, and the
    candidate's tail is measured as it is (a far tail is a failure it should see)."""
    cols = {c.name: c for c in fitted.manifest.columns}
    pol = fitted.manifest.disclosure_policy
    # 1,200 rows against a reference of 400: 27 values on each side count by rank, so 27 far
    # rows are exactly those
    far, ctrl = _table(1200, far=True, seed=2, k=27), _table(1200, far=False, seed=2, k=27)
    seen, moved = set(), []
    for t in _all_targets(fitted):
        if getattr(METRICS.get(t.metric), "requires_data", False):
            continue
        seen.add(t.metric)
        if t.metric == "univariate.tail":
            continue
        d_far, _ = evaluate_target(t, far, cols, pol)
        d_ctrl, _ = evaluate_target(t, ctrl, cols, pol)
        if d_far != d_ctrl:
            moved.append((t.id, d_far, d_ctrl))
    assert not moved, moved
    # the tail's reference: the same whether the source's far rows are far or at the control
    tail = METRICS.get("univariate.tail")()
    src_far, src_ctrl = _table(400, far=True, seed=1), _table(400, far=False, seed=1)
    for c in ("x", "d"):
        assert tail.measure(src_far, [cols[c]], pol) == tail.measure(src_ctrl, [cols[c]], pol)
    # the walk covers the registry: every metric that measures numeric values has a target
    numeric = {k for k in METRICS if k.startswith(("univariate.", "bivariate."))}
    assert numeric - {"univariate.frequencies", "univariate.missing_rate",
                      "bivariate.cramers_v", "bivariate.contingency"} <= seen


def test_the_fourth_form_targets_are_the_ones_whose_candidate_is_brought_in(fitted):
    """The targets whose raw candidate moves with a far value carry the marker, and only
    they: the list the record gives."""
    cols = {c.name: c for c in fitted.manifest.columns}
    pol = fitted.manifest.disclosure_policy
    far, ctrl = _table(1200, far=True, seed=2, k=27), _table(1200, far=False, seed=2, k=27)
    marked = {t.metric for t in _all_targets(fitted) if "rank_only" in t.params}
    assert marked == {"univariate.mean_std", "univariate.wasserstein", "bivariate.pearson",
                      "bivariate.correlation_ratio"}
    moved_raw = set()
    for t in _all_targets(fitted):
        if getattr(METRICS.get(t.metric), "requires_data", False):
            continue
        assert ("rank_only" in t.params) == bool(getattr(METRICS.get(t.metric), "rank_only",
                                                         False))
        if "rank_only" in t.params:
            assert t.params["rank_only"] == 9 and t.params["n"] == 400
            raw = t.model_copy(update={"params": {k: v for k, v in t.params.items()
                                                  if k != "rank_only"}})
            d_far = evaluate_target(raw, far, cols, pol)[0]
            if d_far != evaluate_target(raw, ctrl, cols, pol)[0]:
                moved_raw.add(t.metric)
    # each kind on the list moves with a far value when its candidate is measured raw
    assert moved_raw == marked


def test_the_count_per_side_is_read_from_the_file_not_from_the_callers_policy(fitted):
    """900 rows against 9 of 400: 20 on each side, under the file's policy and under one whose
    minimum is 50 (from which round(49 * 900 / 400) = 110 would follow)."""
    from ectype.fingerprint.disclosure import rank_only_frame, resolve_policy

    cols = {c.name: c for c in fitted.manifest.columns}
    cand = _table(900, far=True, seed=3, k=20)
    other = {"profile": "standard", "min_category_support": 50, "rare_cell_min": 50}
    for t in _all_targets(fitted):
        if "rank_only" not in t.params:
            continue
        metric = METRICS.get(t.metric)()
        schemas = [cols[c] for c in t.columns]
        expected = rank_only_frame(cand, schemas, 20)
        for pol in ("standard", other):
            want = metric.distance(t.value, metric.measure(expected, schemas,
                                                           resolve_policy(pol)))
            assert evaluate_target(t, cand, cols, pol)[0] == want, (t.id, pol)


def test_with_n_rows_the_candidate_is_the_source_brought_in_exactly(fitted):
    """N = n: the candidate is ``rank_only`` of itself, so the source measured as a candidate
    is at distance 0 from its own references."""
    src = _table(400, far=True, seed=1)
    cols = {c.name: c for c in fitted.manifest.columns}
    for t in _all_targets(fitted):
        if "rank_only" in t.params:
            d, ok = evaluate_target(t, src, cols, fitted.manifest.disclosure_policy)
            assert d == pytest.approx(0.0, abs=2e-5) and ok, t.id


# ---------------------------------------------------------------------------------------------
# (a) item 13's table, (c) the candidate's size
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("joint", ["gaussian_copula", "chain_copula"])
def test_a_the_parents_own_samples_pass_the_total_at_the_noise_floors_rate(joint):
    """Review item 13's table (``total = qty * price``) and model (the Gaussian copula; the
    default too), samples of 4,000 rows as the scenario's. The source's own resamples pass the
    target as the noise floor promises (40 of 40 measured; 39 before the fix); the parent's
    generated samples pass 26 or more of 40 (measured: 30 of 40 with either model; before the
    fix 15 and 18). What remains is the model's, not the measure's: the source's qty and price
    correlate at -0.038 by chance and the models give -0.004, and with the two independent the
    rank-only standard deviation of the total is 64.8 where the source's is 62.3."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_scenarios_structure import _orders

    src = _orders()
    fp = ectype.Profiler(seed=0, joint=joint).fit(src)
    t = {x.id: x for x in fp.calibration.targets}["univariate.mean_std:total"]
    cols = {c.name: c for c in fp.manifest.columns}
    pol = fp.manifest.disclosure_policy
    r = np.random.default_rng(5)
    boot = [evaluate_target(t, src[r.integers(0, src.height, 4000)], cols, pol)[1]
            for _ in range(40)]
    gen = [evaluate_target(t, model_view(Generator(fp).generate(4000, seed=100 + i),
                                         fp.manifest), cols, pol)[1] for i in range(40)]
    assert sum(boot) >= 38
    assert sum(gen) >= 26


def _heavy(n: int, seed: int) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    x = 100.0 + 10.0 * r.standard_t(3, n)
    return pl.DataFrame({"x": np.round(x, 3), "y": np.round(0.5 * x + r.normal(0, 5, n), 3)})


def test_c_the_same_distribution_passes_at_n_3n_and_n_over_3():
    """Draws of the source's own distribution (Student t, 3 degrees of freedom) at N = n, 3n
    and n / 3 against a reference of n = 600 rows: the candidate's measured standard
    deviation is unbiased at every size (raw, a heavy tail makes it grow with N) and the
    mean and standard deviation pass."""
    fp = ectype.Profiler("standard", seed=0).fit(_heavy(600, 0))
    t = {x.id: x for x in fp.calibration.targets}["univariate.mean_std:x"]
    ref_std = float(t.value["std"])
    cols = {c.name: c for c in fp.manifest.columns}
    rate, ratio = {}, {}
    for size in (600, 1800, 200):
        res = [validate(fp, _heavy(size, 1000 + i), include_multivariate=False)
               for i in range(20)]
        found = [next(r for r in rep.sections["calibration"].results if r.id == t.id)
                 for rep in res]
        rate[size] = sum(f.passed for f in found) / len(found)
        ratio[size] = float(np.mean([f.candidate["std"] for f in found])) / ref_std
        assert all(evaluate_target(t, _heavy(size, 1000 + i), cols, "standard")[1] == f.passed
                   for i, f in enumerate(found[:3]))
    assert all(abs(v - 1.0) < 0.05 for v in ratio.values()), ratio
    assert max(ratio.values()) - min(ratio.values()) < 0.04, ratio
    assert rate[600] >= 0.85 and rate[1800] >= 0.85 and rate[200] >= 0.6, rate


# ---------------------------------------------------------------------------------------------
# The report, older files, research, scenarios
# ---------------------------------------------------------------------------------------------


def test_the_report_says_once_which_targets_were_measured_by_rank(fitted):
    out = Generator(fitted).generate(1200, seed=4)
    rep = validate(fitted, out, include_multivariate=False)
    for name in ("calibration", "sealed"):
        notes = [n for n in rep.sections[name].notes if "brought in by rank" in n]
        assert len(notes) == 1, rep.sections[name].notes
        assert "27 most extreme" in notes[0] and "9 of its 400 rows" in notes[0]


def test_a_file_without_the_marker_is_measured_raw(fitted):
    """A file written before 0.3.2 stores raw references and no marker: its candidate is
    measured raw, as before (the same distance as the metric on the raw frame)."""
    cols = {c.name: c for c in fitted.manifest.columns}
    pol = fitted.manifest.disclosure_policy
    cand = _table(1200, far=True, seed=2, k=27)
    for t in _all_targets(fitted):
        if "rank_only" not in t.params:
            continue
        old = t.model_copy(update={"params": {k: v for k, v in t.params.items()
                                              if k != "rank_only"}})
        metric = METRICS.get(t.metric)()
        raw = metric.distance(t.value, metric.measure(cand, [cols[c] for c in t.columns], pol))
        assert evaluate_target(old, cand, cols, pol)[0] == raw


#: the released engine's values (tag ``released-0.3.0``, Windows): ``research`` is bit for bit
#: the released engine. The values first recorded here (at 9505886) were a family commit's
#: ``research``, which still differed from the tag in places since repaired. ``fp`` is the
#: content hash with the manifest's engine version written as the tag's (``engine_version``).
RESEARCH = {
    "engine_version": "0.3.0",
    "fp": "fc054d9d3af84c01656f583478443a1b0ea43abc1f78033cc99477529a440627",
    "rows": "7cbba24b3853c66399fb121dada090b5b8d6bf53154ddf7f5b496cf6ef88f9fc",
    # the library versions the fit records in provenance when the hash was recorded
    "dependencies": {"numpy": "2.5.5", "polars": "2.2.0", "pyarrow": "26.0.1",
                     "pydantic": "2.14.4", "scipy": "1.18.1"},
}

#: the tag's report on this table under ``research``: (section, target id, distance, passed),
#: sorted; the distances as measured on Python 3.12 (numpy 2.5.5, scipy 1.18.1), the same on
#: ``released-0.3.0``, ``released-0.3.1`` and the 0.3.2 development line (box job rem-rrprobe-py312-1652262)
RESEARCH_REPORT: list[tuple[str, str, float, bool]] = [
    ("calibration", "bivariate.correlation_ratio:g|q", 0.005835592229999999, True),
    ("calibration", "bivariate.correlation_ratio:x|g", 0.0027759389999999773, True),
    ("calibration", "bivariate.pearson:x|d", 0.029491401320000006, True),
    ("calibration", "bivariate.pearson:x|q", 0.048745313629999995, True),
    ("calibration", "bivariate.pearson:x|y", 0.0935865226, True),
    ("calibration", "bivariate.pearson:y|d", 0.037772414899999995, True),
    ("calibration", "bivariate.pearson:y|q", 0.03746594577, True),
    ("calibration", "bivariate.spearman:x|d", 0.057559334936999995, True),
    ("calibration", "bivariate.spearman:x|q", 0.0547931204, True),
    ("calibration", "bivariate.spearman:x|y", 0.028844201600000008, True),
    ("calibration", "bivariate.spearman:y|d", 0.042747578599999995, True),
    ("calibration", "bivariate.spearman:y|q", 0.060740852260000006, True),
    ("calibration", "univariate.frequencies:g", 0.03949999999999999, True),
    ("calibration", "univariate.ks:d", 0.05190156599552603, True),
    ("calibration", "univariate.ks:q", 0.017609374999999927, True),
    ("calibration", "univariate.ks:x", 0.03599999999999992, True),
    ("calibration", "univariate.ks:y", 0.05804631578947378, True),
    ("calibration", "univariate.mean_std:d", 0.12613970017818515, True),
    ("calibration", "univariate.mean_std:q", 0.026495868050903267, True),
    ("calibration", "univariate.mean_std:x", 0.05598596393725449, True),
    ("calibration", "univariate.mean_std:y", 0.04625196973487742, True),
    ("calibration", "univariate.missing_rate:d", 0.0, True),
    ("calibration", "univariate.missing_rate:g", 0.0, True),
    ("calibration", "univariate.missing_rate:q", 0.0, True),
    ("calibration", "univariate.missing_rate:x", 0.0, True),
    ("calibration", "univariate.missing_rate:y", 0.0, True),
    ("calibration", "univariate.wasserstein:d", 0.8660433910034645, True),
    ("calibration", "univariate.wasserstein:q", 0.03978562499999996, True),
    ("calibration", "univariate.wasserstein:x", 214.19275410809675, True),
    ("calibration", "univariate.wasserstein:y", 0.04366053508952461, True),
    ("sealed", "bivariate.correlation_ratio:g|d", 0.008055592670000007, True),
    ("sealed", "bivariate.correlation_ratio:y|g", 0.025878315799999996, True),
    ("sealed", "bivariate.kendall:q|d", 0.034518054470000004, True),
    ("sealed", "bivariate.kendall:x|d", 0.036755646871000004, True),
    ("sealed", "bivariate.kendall:x|q", 0.04003318478, True),
    ("sealed", "bivariate.kendall:x|y", 0.025831551499999994, True),
    ("sealed", "bivariate.kendall:y|d", 0.028807098490000002, True),
    ("sealed", "bivariate.kendall:y|q", 0.044467740057, True),
    ("sealed", "bivariate.mutual_info:g|d", 0.016536859444, True),
    ("sealed", "bivariate.mutual_info:g|q", 0.0019457911860000007, True),
    ("sealed", "bivariate.mutual_info:q|d", 0.00528396079, True),
    ("sealed", "bivariate.mutual_info:x|d", 0.008036217980000003, True),
    ("sealed", "bivariate.mutual_info:x|g", 0.021636409000000023, True),
    ("sealed", "bivariate.mutual_info:x|q", 0.020598462749999998, True),
    ("sealed", "bivariate.mutual_info:x|y", 0.008767535800000004, True),
    ("sealed", "bivariate.mutual_info:y|d", 0.010697649010000004, True),
    ("sealed", "bivariate.mutual_info:y|g", 0.005950849100000016, True),
    ("sealed", "bivariate.mutual_info:y|q", 0.01943227607, True),
    ("sealed", "bivariate.pearson:q|d", 0.07324675836, True),
    ("sealed", "bivariate.spearman:q|d", 0.04740015372999999, True),
    ("sealed", "univariate.granularity:q", 0.09299999999999999, True),
    ("sealed", "univariate.granularity:x", 0.1715, True),
    ("sealed", "univariate.granularity:y", 0.1865, True),
    ("sealed", "univariate.tail:d", 0.000149526092303096, True),
    ("sealed", "univariate.tail:q", 0.125, True),
    ("sealed", "univariate.tail:x", 5.816145240778969e-07, True),
    ("sealed", "univariate.tail:y", 0.04231213082692137, True),
]

#: how far a pinned distance may be from the measured one (see the test's docstring)
DISTANCE_TOLERANCE = 1e-12


def test_d_research_targets_reports_and_rows_are_unchanged():
    """Rows and report are compared with the tag's; the content hash with the version field
    set to the tag's, because the hash carries the engine version (the manifest's
    ``provenance.engine_version``) and the version is not part of what ``research`` keeps
    bit for bit.

    The rows' hash and the content hash are exact. The report is asserted as the same
    sections and target ids in the same order and the same pass or fail, exactly, and every
    distance within ``DISTANCE_TOLERANCE`` (1e-12) of its pinned value. Restated by the
    decision for 0.3.2 from a digest of the exact distances: three sealed
    granularity distances (``q``, ``x``, ``y``) differ by about 1e-16 between numpy 2.4.6 /
    scipy 1.17.1 (Python 3.11 on the box) and numpy 2.5.5 / scipy 1.18.1 (Python 3.12), on
    ``released-0.3.0`` and ``released-0.3.1`` as on this engine (0.093 and
    0.09299999999999999; 0.1715000000000001 and 0.1715; 0.1865000000000001 and 0.1865), so
    the digest held on one library version only.

    The content hash is taken with ``provenance.dependencies`` set to the recorded set too:
    the hash carries the library versions the fit records, which are not part of what
    ``research`` keeps bit for bit; the stored arrays were equal member by member on Python
    3.11 and 3.12 on both tags and this engine (box jobs rem-fpprobe-py311-220eeb3 and
    rem-fpprobe-py312-220eeb3)."""
    src = _table(400, far=True, seed=11)
    fp = ectype.Profiler("research", seed=0).fit(src)
    assert not any("rank_only" in t.params for t in _all_targets(fp))
    out = Generator(fp).generate(500, seed=3)
    assert hashlib.sha256(out.write_csv().encode()).hexdigest() == RESEARCH["rows"]
    rep = validate(fp, out, include_multivariate=False)
    got = _report_rows(rep)
    assert [(s, i, p) for s, i, _, p in got] == [(s, i, p) for s, i, _, p in RESEARCH_REPORT]
    far = [(i, d, want) for (_, i, d, _), (_, _, want, _) in zip(got, RESEARCH_REPORT)
           if not abs(float(d) - want) <= DISTANCE_TOLERANCE]
    assert not far, far
    assert not any("brought in by rank" in n for s in rep.sections.values() for n in s.notes)
    fp.manifest.provenance.engine_version = RESEARCH["engine_version"]
    fp.manifest.provenance.dependencies = dict(RESEARCH["dependencies"])
    assert fp.content_hash() == RESEARCH["fp"]


def test_scenario_targets_rebuilt_on_a_generated_sample_carry_no_marker(fitted):
    """``retarget`` measures a generated sample raw: the targets it builds carry no
    ``rank_only`` (none inherited from the targets they replace), and they validate a sample
    raw, as in 0.3.0; the parent's own targets keep theirs."""
    from ectype.scenarios.mutate import retarget

    new, sample = retarget(fitted, n=1200, seed=7, op="mutate")
    assert not any("rank_only" in t.params for t in _all_targets(new))
    assert any("rank_only" in t.params for t in _all_targets(fitted))
    cols = {c.name: c for c in new.manifest.columns}
    pol = new.manifest.disclosure_policy
    cand = _table(1200, far=True, seed=2, k=27)
    for t in _all_targets(new):
        metric = METRICS.get(t.metric)()
        if getattr(metric, "requires_data", False) or not metric.applies_to(
                tuple(cols[c] for c in t.columns)):
            continue
        raw = metric.distance(t.value, metric.measure(cand, [cols[c] for c in t.columns], pol))
        assert evaluate_target(t, cand, cols, pol)[0] == raw, t.id
