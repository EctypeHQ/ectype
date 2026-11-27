from __future__ import annotations

from functools import partial

import numpy as np
import polars as pl
import pytest

from ectype.errors import ScenarioError
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.schema import ReservedSection
from ectype.generation.generator import Generator
from ectype.models.base import marginal_from_spec
from ectype.models.copulas import GaussianCopula
from ectype.profiler import Profiler as _Profiler
from ectype.scenarios import (
    component_proportions,
    extrapolate,
    generate_merged,
    interpolate,
    merge,
    mutate,
)
from ectype.scenarios.feasibility import min_eigenvalue, pinned_correlation
from ectype.scenarios.merge import MixtureMarginal, support_grid
from ectype.scenarios.mutate import AffineMarginal

#: These tests are about scenarios that change correlations and missing rates, which act on the
#: correlation matrix of a Gaussian copula: they fit that model by name (the default
#: joint model is the chain copula, ADR-0015).
Profiler = partial(_Profiler, joint="gaussian_copula")

N_SAMPLE = 5000


def _source(n: int = 2500, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    income = np.exp(10 + 0.5 * z)
    age = 40 + 8 * (0.6 * z + 0.8 * rng.normal(size=n))
    seg = np.where(z > 0, rng.choice(["a", "b", "c"], n, p=[0.7, 0.2, 0.1]),
                   rng.choice(["a", "b", "c"], n, p=[0.2, 0.4, 0.4]))
    grp = np.where(seg == "a", rng.choice(["x", "y"], n, p=[0.9, 0.1]),
                   rng.choice(["x", "y"], n, p=[0.15, 0.85]))
    score = rng.normal(50, 10, n)
    score = np.where(rng.random(n) < 0.1, np.nan, score)
    return pl.DataFrame({"income": income, "age": age, "seg": seg, "grp": grp,
                         "score": score, "visits": rng.poisson(4, n)}
                        ).with_columns(pl.col("score").fill_nan(None))


@pytest.fixture(scope="module")
def fp() -> Fingerprint:
    return Profiler(seed=0, constraints=["income > 0"]).fit(_source())


def _mean(fp: Fingerprint, col: str, seed: int = 7, n: int = N_SAMPLE) -> float:
    return float(Generator(fp).generate(n, seed=seed)[col].mean())


# -- marginal mutations -------------------------------------------------------------------------


def test_shift_achieved_lineage_and_targets(fp):
    parent_hash = fp.content_hash()
    r = mutate(fp, shift={"income": 2000.0}, n_sample=N_SAMPLE)
    c = r.checks["shift[income]"]
    assert c["within_tolerance"] and abs(c["achieved"] - 2000.0) < 50
    assert r.requested == {"shift[income]": 2000.0}
    assert r.infeasible == []
    new = r.fingerprint
    assert new.manifest.model.marginals["income"].kind == "affine"
    assert fp.manifest.model.marginals["income"].kind != "affine"      # parent untouched
    assert fp.content_hash() == parent_hash
    lin = new.manifest.provenance.lineage[-1]
    assert lin["op"] == "mutate" and lin["parent"] == parent_hash
    assert lin["changes"] == {"shift[income]": 2000.0}
    src = new.manifest.diagnostics["targets_source"]
    assert src["kind"] == "generated_sample" and src["op"] == "mutate"
    # targets were recomputed: the mean_std target now describes the shifted population
    old = {t.id: t for t in fp.calibration.targets}["univariate.mean_std:income"]
    tnew = {t.id: t for t in new.calibration.targets}["univariate.mean_std:income"]
    assert tnew.value["mean"] - old.value["mean"] == pytest.approx(2000.0, rel=0.1)
    assert new.manifest.targets.n_sealed > 0 and new.open_seal().targets
    # affine dependence is preserved exactly -> nothing is expected to move
    assert r.expected_to_move == []
    assert "scenario" in new.diagnostics


def test_scale_and_mean_multiplier(fp):
    r = mutate(fp, scale={"age": 1.5}, n_sample=N_SAMPLE)
    assert r.checks["scale[age]"]["within_tolerance"]
    assert r.checks["scale[age]"]["achieved"] == pytest.approx(1.5, rel=0.02)
    base = Generator(fp).generate(N_SAMPLE, seed=3)["age"]
    new = Generator(r.fingerprint).generate(N_SAMPLE, seed=3)["age"]
    assert float(new.mean()) == pytest.approx(float(base.mean()), abs=0.3)

    r2 = mutate(fp, column="income", mean_multiplier=1.15, n_sample=N_SAMPLE)
    assert r2.checks["mean_multiplier[income]"]["achieved"] == pytest.approx(1.15, rel=0.01)
    assert _mean(r2.fingerprint, "income") / _mean(fp, "income") == pytest.approx(1.15,
                                                                                  rel=0.01)


def test_drift_is_compounded_mean_multiplier(fp):
    r = mutate(fp, drift={"income": {"periods": 12, "mean_rate": 0.01}}, n_sample=N_SAMPLE)
    spec = r.fingerprint.manifest.model.marginals["income"]
    assert spec.kind == "affine"
    assert spec.params["b"] == pytest.approx(1.01 ** 12)
    assert any("whole population" in n for n in r.notes)
    assert r.checks["mean_multiplier[income]"]["within_tolerance"]


def test_affine_marginal_round_trip(fp):
    from ectype.fingerprint.core import ArrayStore

    inner = marginal_from_spec(fp.manifest.model.marginals["age"], fp.arrays)
    m = AffineMarginal(AffineMarginal(inner, 1.0, 2.0), 3.0, 0.5)
    store = ArrayStore()
    spec = m.to_spec(store, "x.")
    back = marginal_from_spec(spec, store)
    u = np.linspace(0.01, 0.99, 50)
    np.testing.assert_allclose(back.ppf(u), m.ppf(u))
    np.testing.assert_allclose(m.cdf(m.ppf(u)), u, atol=1e-9)


# -- categorical / missingness ----------------------------------------------------------------


def test_category_probs_and_collateral(fp):
    r = mutate(fp, category_probs={"seg": {"a": 0.8}}, n_sample=N_SAMPLE)
    c = r.checks["category_probs[seg][a]"]
    assert c["within_tolerance"] and c["achieved"] == pytest.approx(0.8, abs=0.02)
    out = Generator(r.fingerprint).generate(N_SAMPLE, seed=1)
    shares = out["seg"].value_counts(normalize=True)
    other = {k: v for k, v in zip(shares["seg"], shares["proportion"]) if k != "a"}
    # unspecified labels are rescaled proportionally
    p_old = marginal_from_spec(fp.manifest.model.marginals["seg"], fp.arrays)
    old = dict(zip(p_old.labels, p_old.probs / p_old.probs.sum()))
    ratio = old["b"] / old["c"]
    assert other["b"] / other["c"] == pytest.approx(ratio, rel=0.15)
    # grp depends on seg: its frequencies move and are reported as collateral
    assert any(t["columns"] == ["grp"] for t in r.collateral)
    assert "univariate.frequencies:grp" in r.expected_to_move


def test_category_probs_on_conditional_child(fp):
    enc = fp.manifest.model.encodings
    child = next((c for c, s in enc.items() if isinstance(s.params.get("conditional"), dict)),
                 None)
    if child is None:
        pytest.skip("no conditional categorical tree in this fingerprint")
    m = marginal_from_spec(fp.manifest.model.marginals[child], fp.arrays)
    lab = str(m.labels[0])
    r = mutate(fp, category_probs={child: {lab: 0.5}}, n_sample=N_SAMPLE)
    assert r.checks[f"category_probs[{child}][{lab}]"]["within_tolerance"]


def test_missing_rate_existing_and_new(fp):
    r = mutate(fp, missing_rate={"score": 0.3, "age": 0.2}, n_sample=N_SAMPLE)
    assert r.checks["missing_rate[score]"]["within_tolerance"]
    assert r.checks["missing_rate[age]"]["within_tolerance"]
    m = r.fingerprint.manifest
    assert m.model.missingness["age"].params["rate"] == 0.2
    assert "__missing__age" in m.model.joint.params["columns"]
    assert m.column("age").null_fraction == 0.2
    r0 = mutate(fp, missing_rate={"score": 0.0}, n_sample=N_SAMPLE)
    assert Generator(r0.fingerprint).generate(2000, seed=1)["score"].null_count() == 0


# -- correlation -------------------------------------------------------------------------------


def test_correlation_set_and_reported(fp):
    r = mutate(fp, correlation={("income", "age"): 0.1}, n_sample=N_SAMPLE)
    c = r.checks["correlation[income,age]"]
    assert c["latent"] == pytest.approx(0.1, abs=1e-6)
    assert c["within_tolerance"]
    cop = GaussianCopula.from_spec(r.fingerprint.manifest.model.joint, r.fingerprint.arrays)
    assert min_eigenvalue(cop.corr) > 0
    assert r.collateral or r.expected_to_move          # dependence targets were analysed


def test_correlation_infeasible_raises(fp):
    with pytest.raises(ScenarioError, match="income"):
        mutate(fp, correlation={("income", "age"): 0.95, ("income", "score"): 0.95,
                                ("age", "score"): -0.95}, n_sample=N_SAMPLE)
    with pytest.raises(ScenarioError, match="strictly inside"):
        mutate(fp, correlation={("income", "age"): 1.0}, n_sample=N_SAMPLE)
    with pytest.raises(ScenarioError, match="not in the copula"):
        mutate(fp, correlation={("income", "nope"): 0.2}, n_sample=N_SAMPLE)


def test_pinned_projection_keeps_requested_entries():
    r = np.array([[1.0, 0.8, 0.8], [0.8, 1.0, 0.8], [0.8, 0.8, 1.0]])
    out = pinned_correlation(r, {(0, 1): -0.5}, preserve=True)
    assert out[0, 1] == pytest.approx(-0.5, abs=1e-6)
    assert min_eigenvalue(out) > 0
    free = pinned_correlation(r, {(0, 1): -0.5}, preserve=False)
    assert min_eigenvalue(free) > 0


# -- infeasible requests -----------------------------------------------------------------------


@pytest.mark.parametrize("kwargs, match", [
    ({"category_probs": {"seg": {"zzz": 0.5}}}, "does not exist"),
    ({"category_probs": {"seg": {"a": 0.7, "b": 0.6}}}, "sum to"),
    ({"missing_rate": {"score": 1.0}}, r"\[0, 1\)"),
    ({"mean_multiplier": {"income": -1.0}}, "> 0"),
    ({"scale": {"age": 0.0}}, "> 0"),
    ({"shift": {"seg": 1.0}}, "category_probs"),
    ({"shift": {"nope": 1.0}}, "unknown column"),
    ({"shift": 5.0}, "needs a column"),
    ({}, "no change"),
    ({"drift": {"income": {"speed": 1}}}, "unknown keys"),
])
def test_invalid_requests_raise(fp, kwargs, match):
    with pytest.raises(ScenarioError, match=match):
        mutate(fp, n_sample=N_SAMPLE, **kwargs)


def test_shift_violating_hard_constraint_raises(fp):
    with pytest.raises(ScenarioError, match="violates hard constraint"):
        mutate(fp, shift={"income": -1e6}, n_sample=N_SAMPLE)


# -- temporal ------------------------------------------------------------------------------------


def test_seasonality_requires_temporal_section(fp):
    with pytest.raises(ScenarioError, match="temporal section"):
        mutate(fp, temporal="income", seasonality_strength=1.25, n_sample=N_SAMPLE)
    with pytest.raises(ScenarioError, match="temporal section"):
        extrapolate(fp, periods=3)


def _with_temporal(fp: Fingerprint, kind: str) -> Fingerprint:
    f = fp.copy()
    coef = np.array([[1.0, 2.0], [0.5, -0.5]])
    ref = f.arrays.put("temporal.income.seasonal.12", coef)
    f.manifest.temporal = ReservedSection(
        enabled=True, kind=kind, format=1, value_cols=["income"],
        columns={"income": {"seasonal": [{"period": 12.0, "harmonics": 2,
                                          "coefficients": ref, "amplitude": 2.0}]}})
    return f


def test_seasonality_scales_fourier_coefficients(fp):
    f = _with_temporal(fp, "regular_series")
    r = mutate(f, temporal="income", seasonality_strength=1.25, n_sample=N_SAMPLE)
    sec = r.fingerprint.manifest.temporal.model_dump()
    s = sec["columns"]["income"]["seasonal"][0]
    np.testing.assert_allclose(r.fingerprint.arrays.get(s["coefficients"]),
                               1.25 * np.array([[1.0, 2.0], [0.5, -0.5]]))
    assert s["amplitude"] == pytest.approx(2.5)
    # the parent's coefficients are untouched
    ps = f.manifest.temporal.model_dump()["columns"]["income"]["seasonal"][0]
    np.testing.assert_allclose(f.arrays.get(ps["coefficients"]), [[1.0, 2.0], [0.5, -0.5]])
    with pytest.raises(ScenarioError, match="not supported for this temporal model"):
        mutate(_with_temporal(fp, "event_stream"), temporal="income",
               seasonality_strength=1.25, n_sample=N_SAMPLE)


# -- persistence ---------------------------------------------------------------------------------


def test_mutated_round_trip(fp, tmp_path):
    r = mutate(fp, shift={"income": 500.0}, category_probs={"seg": {"b": 0.5}},
               missing_rate={"age": 0.1}, n_sample=N_SAMPLE)
    p = r.fingerprint.save(tmp_path / "m.dfp")
    back = Fingerprint.load(p)
    assert back.content_hash() == r.fingerprint.content_hash()
    assert back.manifest.provenance.lineage[-1]["op"] == "mutate"
    a = Generator(back).generate(500, seed=2)
    b = Generator(r.fingerprint).generate(500, seed=2)
    assert a.equals(b)
    # mutations chain and accumulate lineage
    r2 = mutate(back, shift={"income": 500.0}, n_sample=N_SAMPLE)
    assert len(r2.fingerprint.manifest.provenance.lineage) == 2
    assert r2.fingerprint.manifest.model.marginals["income"].params["a"] == pytest.approx(1000.0)


# -- merge / interpolate --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pair() -> tuple[Fingerprint, Fingerprint]:
    def src(seed: int, mu: float, p: list[float], miss: float) -> pl.DataFrame:
        rng = np.random.default_rng(seed)
        n = 1500
        x = rng.normal(mu, 1, n)
        y = 2 * x + rng.normal(0, 1, n)
        y = np.where(rng.random(n) < miss, np.nan, y)
        return pl.DataFrame({"x": x, "y": y, "k": rng.poisson(2 + mu / 2, n),
                             "seg": rng.choice(["a", "b", "c"], n, p=p),
                             "flag": rng.random(n) < 0.3}).with_columns(pl.col("y").fill_nan(None))
    a = Profiler(seed=0).fit(src(1, 0.0, [0.6, 0.3, 0.1], 0.0))
    b = Profiler(seed=0).fit(src(2, 10.0, [0.1, 0.2, 0.7], 0.2))
    return a, b


def test_merge_mixture_and_round_trip(pair, tmp_path):
    a, b = pair
    m = merge([a, b], [0.3, 0.7], n_sample=N_SAMPLE)
    assert m.manifest.model.joint.kind == "mixture_of_fingerprints"
    assert m.manifest.population is not None
    pop = m.manifest.population.model_dump()
    assert pop["kind"] == "mixture_of_fingerprints" and pop["weights"] == [0.3, 0.7]
    assert m.manifest.provenance.lineage[0]["op"] == "merge"
    assert m.manifest.model.marginals["x"].kind == "mixture"
    assert m.manifest.model.marginals["k"].kind == "discrete_mixture"
    out = generate_merged(m, 8000, seed=1)
    assert out.columns == ["x", "y", "k", "seg", "flag"]
    assert float((out["x"] > 5).mean()) == pytest.approx(0.7, abs=0.03)
    assert out["y"].null_count() / out.height == pytest.approx(0.14, abs=0.03)
    hi = out.filter(pl.col("x") > 5)
    assert float(hi.select(pl.corr("x", "y")).item()) > 0.75     # within-component dependence
    np.testing.assert_allclose(component_proportions(m, 20000), [0.3, 0.7], atol=0.02)
    p = m.save(tmp_path / "merged.dfp")
    back = Fingerprint.load(p)
    assert back.content_hash() == m.content_hash()
    assert Generator(back).generate(300, seed=4).equals(Generator(m).generate(300, seed=4))


def test_merge_rejects_incompatible(pair, fp):
    a, b = pair
    with pytest.raises(ScenarioError, match="schema"):
        merge([a, fp], n_sample=N_SAMPLE)
    with pytest.raises(ScenarioError, match="weights"):
        merge([a, b], [1.0], n_sample=N_SAMPLE)
    with pytest.raises(ScenarioError, match="weights"):
        merge([a, b], [-1.0, 2.0], n_sample=N_SAMPLE)
    strict = Profiler(seed=0, policy="strict").fit(
        Generator(a).generate(1500, seed=1))
    with pytest.raises(ScenarioError, match="polic"):
        merge([a, strict], n_sample=N_SAMPLE)


def test_interpolate_and_mutate_merged(pair):
    a, b = pair
    with pytest.raises(ScenarioError, match=r"\[0, 1\]"):
        interpolate(a, b, 1.5)
    mid = interpolate(a, b, 0.5, n_sample=N_SAMPLE)
    lin = mid.manifest.provenance.lineage[0]
    assert lin["op"] == "interpolate" and lin["t"] == 0.5
    assert "mixture" in lin["assumption"]
    x = Generator(mid).generate(4000, seed=2)["x"]
    assert float(x.mean()) == pytest.approx(5.0, abs=0.4)       # means interpolate linearly
    r = mutate(mid, shift={"x": 1.0}, n_sample=N_SAMPLE)
    assert r.checks["shift[x]"]["within_tolerance"]
    with pytest.raises(ScenarioError, match="gaussian_copula"):
        mutate(mid, correlation={("x", "y"): 0.1}, n_sample=N_SAMPLE)


def test_mixture_marginals():
    from ectype.models.marginals import NormalMarginal, PoissonMarginal

    m = MixtureMarginal([NormalMarginal(mu=0.0, sigma=1.0), NormalMarginal(mu=5.0, sigma=1.0)],
                        [0.25, 0.75])
    u = np.linspace(0.01, 0.99, 99)
    np.testing.assert_allclose(m.cdf(m.ppf(u)), u, atol=1e-9)
    from ectype.scenarios.merge import DiscreteMixtureMarginal

    d = DiscreteMixtureMarginal([PoissonMarginal(lam=2.0), AffineMarginal(
        PoissonMarginal(lam=3.0), 10.0, 1.0)], [0.5, 0.5])
    grid = support_grid(d)
    assert 0.0 in grid and 10.0 in grid
    for v in (0.0, 3.0, 12.0):
        lo, hi = float(d.cdf_left(np.array([v]))[0]), float(d.cdf(np.array([v]))[0])
        assert float(d.ppf(np.array([(lo + hi) / 2]))[0]) == v
