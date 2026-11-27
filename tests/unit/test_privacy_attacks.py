from __future__ import annotations

import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

from ectype.privacy import (
    RISK_THRESHOLDS,
    BudgetExceededError,
    PrivacyAccountant,
    PrivacyReport,
    RowEncoder,
    attribute_inference,
    dp_categorical,
    dp_correlation,
    dp_quantiles,
    membership_inference,
    nn_distance_ratio,
    run_privacy_suite,
)
from ectype.privacy.attacks import _advantage, _auc, _knn
from ectype.rng import stream


def _frame(n: int, seed: int, *, nulls: bool = False) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = 2 * x + rng.normal(size=n)
    cat = np.where(x > 0.3, "a", np.where(x < -0.5, "b", "c"))
    df = pl.DataFrame({
        "x": x, "y": y, "k": rng.integers(0, 5, n), "cat": cat, "flag": x > 0,
        "d": [dt.date(2020, 1, 1) + dt.timedelta(days=int(v)) for v in rng.integers(0, 300, n)],
    })
    if nulls:
        df = df.with_columns(
            pl.when(pl.Series(rng.random(n) < 0.2)).then(None).otherwise(pl.col("y")).alias("y"),
            pl.when(pl.Series(rng.random(n) < 0.2)).then(None).otherwise(pl.col("cat"))
            .alias("cat"))
    return df


@pytest.fixture(scope="module")
def data():
    df = _frame(900, 1)
    train, holdout, fresh = df[:300], df[300:600], df[600:]
    leak = train[np.random.default_rng(2).integers(0, 300, 300)]
    return train, holdout, fresh, leak


# --- preprocessing --------------------------------------------------------------------------


def test_encoder_mixed_types_and_nulls() -> None:
    df = _frame(50, 3, nulls=True)
    enc = RowEncoder(df.columns).fit(df)
    x = enc.transform(df)
    assert x.shape == (50, enc.width)
    assert np.all(np.isfinite(x))
    assert enc.kinds == {"x": "numeric", "y": "numeric", "k": "numeric", "cat": "categorical",
                         "flag": "numeric", "d": "numeric"}
    assert enc.null_indicator["y"] and enc.null_indicator["cat"] and not enc.null_indicator["x"]
    # standardized with train statistics
    assert abs(x[:, 0].mean()) < 1e-9 and abs(x[:, 0].std() - 1) < 1e-9


def test_encoder_top_k_and_singletons() -> None:
    df = pl.DataFrame({"id": [f"u{i}" for i in range(40)],
                       "c": [f"l{i % 25}" for i in range(40)]})
    enc = RowEncoder(["id", "c"], top_k=5).fit(df)
    assert enc.levels["id"].size == 0            # identifiers are never row keys
    assert enc.levels["c"].size == 5
    assert enc.transform(df).shape == (40, 5)


def test_knn_chunked_matches_direct() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(1100, 4)), rng.normal(size=(300, 4))
    d, i = _knn(a, b, k=3, chunk=128)
    full = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    np.testing.assert_allclose(d, np.sort(full, axis=1)[:, :3], atol=1e-8)
    assert np.array_equal(i[:, 0], full.argmin(1))


def test_auc_and_advantage() -> None:
    assert _auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert _auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    assert _advantage(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert _advantage(np.array([1.0]), np.array([1.0])) == 0.0


# --- attacks --------------------------------------------------------------------------------


def test_nn_distance_ratio_api(data) -> None:
    train, holdout, fresh, leak = data
    clean = nn_distance_ratio(train, holdout, fresh, seed=0)
    leaky = nn_distance_ratio(train, holdout, leak, seed=0)
    assert clean.n_reference == 300 and clean.n_synthetic == 300
    assert clean.exact_match_rate == 0.0 and 0.3 < clean.closer_to_train_share < 0.7
    assert leaky.exact_match_rate == 1.0 and leaky.closer_to_train_share == 1.0
    assert leaky.median_ratio == 0.0 and leaky.excess_exact_match_rate == 1.0
    assert set(clean.to_dict()) >= {"median_ratio", "exact_match_rate", "closer_to_train_share"}


def test_membership_inference_api(data) -> None:
    train, holdout, fresh, leak = data
    clean = membership_inference(train, holdout, fresh, seed=0, n_bootstrap=50)
    leaky = membership_inference(train, holdout, leak, seed=0, n_bootstrap=50)
    assert 0.4 < clean.auc < 0.6
    assert leaky.auc > 0.75 and leaky.advantage > 0.5
    lo, hi = leaky.auc_ci
    assert lo <= leaky.auc <= hi and hi - lo < 0.2
    assert clean.n_members == clean.n_nonmembers == 300


def test_attribute_inference_api(data) -> None:
    train, holdout, fresh, leak = data
    res = attribute_inference(train, holdout, leak, ["y", "cat", "nope"], ["x", "k"], seed=0)
    by = {r.column: r for r in res.results}
    assert by["y"].kind == "numeric" and by["cat"].kind == "categorical"
    assert by["y"].quasi_ids == ["x", "k"]
    assert by["y"].gap > 0.3
    assert res.skipped == {"nope": "column not present in all frames"}
    clean = attribute_inference(train, holdout, fresh, ["y", "cat"], None, seed=0, k=5)
    assert all(abs(r.gap) < 0.15 for r in clean.results)
    # cat is a deterministic function of x: synthetic kNN on x beats the majority baseline
    assert {r.column: r for r in clean.results}["cat"].nonmember_accuracy > \
        {r.column: r for r in clean.results}["cat"].baseline_accuracy


def test_attacks_are_deterministic(data) -> None:
    train, holdout, fresh, _ = data
    a = run_privacy_suite(fresh, train, holdout, sensitive=["cat"], seed=4, n_bootstrap=30)
    b = run_privacy_suite(fresh, train, holdout, sensitive=["cat"], seed=4, n_bootstrap=30)
    assert a.to_dict() == b.to_dict()
    c = membership_inference(train, holdout, fresh, seed=5, max_rows=100, n_bootstrap=30)
    d = membership_inference(train, holdout, fresh, seed=6, max_rows=100, n_bootstrap=30)
    assert c.n_members == 100 and c.auc != d.auc      # subsampling follows the seed


def test_tiny_tables() -> None:
    tr, ho, sy = _frame(3, 1), _frame(2, 2), _frame(1, 3)
    r = run_privacy_suite(sy, tr, ho, sensitive=["cat", "x"], seed=0, n_bootstrap=20)
    assert r.dcr.n_reference == 2 and r.mia.n_members == 2
    assert 0.0 <= r.mia.auc <= 1.0
    assert r.risk_level in ("low", "elevated", "high")


def test_all_categorical() -> None:
    def cats(n: int, s: int) -> pl.DataFrame:
        g = np.random.default_rng(s)
        return pl.DataFrame({"a": g.choice(["p", "q", "r"], n), "b": g.choice(["u", "v"], n)})

    train, holdout, syn = cats(200, 1), cats(200, 2), cats(200, 3)
    r = run_privacy_suite(syn, train, holdout, sensitive=["b"], seed=0, n_bootstrap=30)
    # every combination appears everywhere: exact matches are natural and not "excess"
    assert r.dcr.exact_match_rate == 1.0 and r.dcr.holdout_exact_match_rate == 1.0
    assert r.dcr.median_ratio == 1.0 and r.dcr.closer_to_train_share == 0.5
    assert r.mia.auc == 0.5 and r.risk_level == "low"


def test_nulls_in_all_frames() -> None:
    df = _frame(400, 7, nulls=True)
    r = run_privacy_suite(df[200:300], df[:100], df[100:200], sensitive=["y", "cat"], seed=0,
                          n_bootstrap=20)
    assert {x.column for x in r.attribute.results} == {"y", "cat"}
    assert np.isfinite(r.mia.auc)


def test_input_errors(data) -> None:
    train, holdout, fresh, _ = data
    with pytest.raises(ValueError, match="no rows"):
        nn_distance_ratio(train.clear(), holdout, fresh)
    with pytest.raises(ValueError, match="share no columns"):
        membership_inference(train, holdout, pl.DataFrame({"zzz": [1, 2]}))
    with pytest.raises(TypeError):
        run_privacy_suite(42, train, holdout)


def test_run_suite_from_fingerprint(data) -> None:
    from ectype.profiler import Profiler

    train, holdout, _, _ = data
    fp = Profiler(seed=0).fit(train)
    r = run_privacy_suite(fp, train, holdout, n_synthetic=200, seed=1, n_bootstrap=30)
    assert r.n_synthetic == 200 and r.attribute is None
    assert any("attribute inference not run" in n for n in r.notes)
    assert r.risk_level in ("low", "elevated")


# --- report ---------------------------------------------------------------------------------


def test_report_outputs(data, tmp_path) -> None:
    train, holdout, _, leak = data
    r = run_privacy_suite(leak, train, holdout, sensitive=["cat"], seed=0, n_bootstrap=30)
    assert isinstance(r, PrivacyReport) and r.risk_level == "high"
    d = r.to_dict(verbose=True)
    assert d["formal_guarantee"] is False and "not formal privacy guarantees" in d["disclaimer"]
    assert set(d["thresholds"]) == set(RISK_THRESHOLDS)
    assert d["risk_reasons"]
    # risk_reasons is a property, like risk_level, and lists the indicators above "low".
    assert isinstance(type(r).risk_reasons, property)
    assert r.risk_reasons == d["risk_reasons"] and all(isinstance(s, str) for s in r.risk_reasons)
    p = r.to_json(tmp_path / "privacy.json")
    assert json.loads(p.read_text(encoding="utf-8"))["risk_level"] == "high"
    html = r.to_html(tmp_path / "privacy.html").read_text(encoding="utf-8")
    assert "risk: high" in html and "not formal privacy guarantees" in html
    assert "risk HIGH" in r.summary()


# --- DP -------------------------------------------------------------------------------------


def test_dp_categorical_valid_and_unbiased() -> None:
    counts = np.array([1000, 500, 300, 200])
    p = np.mean([dp_categorical(counts, 1.0, stream(s, "dpcat")) for s in range(300)], axis=0)
    np.testing.assert_allclose(p, counts / counts.sum(), atol=2e-3)
    one = dp_categorical(np.array([0, 0, 1]), 0.1, stream(0, "x"))
    assert np.all(one >= 0) and one.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        dp_categorical(counts, 0.0, stream(0, "x"))
    with pytest.raises(ValueError):
        dp_categorical(np.array([-1, 2]), 1.0, stream(0, "x"))


def test_dp_quantiles_valid_and_unbiased() -> None:
    x = stream(1, "data").random(20000)
    levels = np.array([0.1, 0.5, 0.9])
    qs = np.array([dp_quantiles(x, levels, 1.0, (0.0, 1.0), stream(s, "dpq"), n_bins=100)
                   for s in range(100)])
    np.testing.assert_allclose(qs.mean(0), np.quantile(x, levels), atol=0.01)
    # tiny epsilon, few values: still valid (monotone, inside bounds)
    q = dp_quantiles(np.array([5.0, 7.0, 100.0]), np.linspace(0, 1, 11), 0.01, (0.0, 10.0),
                     stream(0, "q"))
    assert np.all(np.diff(q) >= 0) and q.min() >= 0 and q.max() <= 10
    with pytest.raises(ValueError):
        dp_quantiles(x, levels, 1.0, (1.0, 0.0), stream(0, "q"))


def test_dp_correlation_valid_and_unbiased() -> None:
    r_true = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.1], [-0.3, 0.1, 1.0]])
    z = stream(2, "z").standard_normal((5000, 3)) @ np.linalg.cholesky(r_true).T
    r_hat = np.corrcoef(z, rowvar=False)
    outs = [dp_correlation(z, 1.0, stream(s, "dpc"), delta=1e-5) for s in range(100)]
    for r in outs[:5]:
        assert np.allclose(r, r.T) and np.allclose(np.diag(r), 1.0)
        assert np.linalg.eigvalsh(r).min() > 0
    np.testing.assert_allclose(np.mean(outs, axis=0), r_hat, atol=0.03)
    # very small epsilon: heavy noise but still a valid PD correlation
    r = dp_correlation(z[:50], 0.05, stream(0, "c"))
    assert np.linalg.eigvalsh(r).min() > 0 and np.allclose(np.diag(r), 1.0)


def test_accountant_composition_and_overspend() -> None:
    acc = PrivacyAccountant(epsilon=1.0, delta=1e-5)
    dp_categorical(np.array([10, 20]), 0.4, stream(0, "a"), accountant=acc, label="cat:a")
    dp_quantiles(np.arange(10.0), [0.5], 0.3, (0, 10), stream(0, "b"), accountant=acc)
    dp_correlation(np.ones((10, 2)), 0.2, stream(0, "c"), delta=1e-5, accountant=acc)
    assert acc.spent_epsilon == pytest.approx(0.9) and acc.spent_delta == pytest.approx(1e-5)
    assert [e["label"] for e in acc.log] == ["cat:a", "laplace_histogram_quantiles",
                                             "gaussian_second_moment"]
    with pytest.raises(BudgetExceededError):
        dp_categorical(np.array([10, 20]), 0.2, stream(0, "d"), accountant=acc)
    with pytest.raises(BudgetExceededError):             # delta exhausted
        dp_correlation(np.ones((10, 2)), 0.05, stream(0, "e"), delta=1e-6, accountant=acc)
    assert len(acc.log) == 3                             # failed spends are not recorded
    acc.spend(0.1, label="last")                         # exactly reaches the budget
    assert acc.remaining_epsilon == pytest.approx(0.0)
    d = acc.to_dict()
    assert d["composition"] == "basic_sequential" and len(d["log"]) == 4
    with pytest.raises(ValueError):
        PrivacyAccountant(epsilon=0)


# -- regressions ------------------------------------------------------------------------------


def _discrete_pop(n: int, seed: int) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    return pl.DataFrame({"a": r.integers(0, 12, n), "b": r.choice(list("pqrstuvw"), n),
                         "c": r.integers(0, 10, n)})          # 960 possible rows


def test_exact_match_baseline_is_size_matched() -> None:
    """A large train set covers more of a small discrete domain than a small holdout: the
    exact-match rates must be compared on size-matched references (no memorization here)."""
    train, holdout, syn = _discrete_pop(20000, 1), _discrete_pop(400, 2), _discrete_pop(5000, 3)
    d = nn_distance_ratio(train, holdout, syn, seed=0)
    assert d.excess_exact_match_rate <= d.exact_match_noise
    assert d.exact_match_noise > 0
    rep = run_privacy_suite(syn, train, holdout, seed=0, n_bootstrap=50)
    assert rep.indicator_levels()["excess_exact_match_rate"] == "low"
    # equal sizes: no subsampling, no noise allowance (unchanged behaviour)
    d2 = nn_distance_ratio(_discrete_pop(400, 1), holdout, syn, seed=0)
    assert d2.exact_match_noise == 0.0
    # copying train rows is still caught when sizes differ
    r = np.random.default_rng(4)
    big = train.with_columns(pl.Series("x", r.normal(size=train.height)))
    hold = holdout.with_columns(pl.Series("x", r.normal(size=holdout.height)))
    copies = big[r.choice(big.height, 5000, replace=False)]
    d3 = nn_distance_ratio(big, hold, copies, seed=0)
    assert d3.holdout_exact_match_rate == 0.0
    assert d3.excess_exact_match_rate > max(d3.exact_match_noise, 0.01)


def test_mia_advantage_gated_on_permutation_null() -> None:
    """Leak-free tiny tables: max(TPR - FPR) is large by chance and must not raise the level
    unless it beats the label-permutation null."""
    def pop(n: int, seed: int) -> pl.DataFrame:
        r = np.random.default_rng(seed)
        return pl.DataFrame({"a": r.normal(size=n), "b": r.normal(size=n),
                             "c": r.normal(size=n)})

    flagged = 0
    for s in range(40):
        rep = run_privacy_suite(pop(60, 1000 + s), pop(60, 5000 + s), pop(60, 9000 + s),
                                seed=s, n_bootstrap=100)
        assert rep.mia.advantage_null_q95 is not None
        if rep.indicators()["mia_advantage"] is not None:
            assert rep.mia.advantage > rep.mia.advantage_null_q95
            flagged += 1
    assert flagged <= 5                 # ~5% expected under the null
    # a real leak is still flagged
    train = pop(300, 1)
    leak = run_privacy_suite(train, train, pop(300, 2), seed=0, n_bootstrap=100)
    assert leak.mia.advantage_significant and leak.indicators()["mia_advantage"] is not None
    assert "advantage_null_q95" in leak.mia.to_dict()


def test_gaussian_sigma_is_analytic_and_valid_for_large_epsilon() -> None:
    """Balle & Wang (2018) exact privacy curve: delta(eps) <= target for every eps."""
    import math

    from scipy.stats import norm

    from ectype.privacy.dp import gaussian_delta, gaussian_sigma

    def exact_delta(d: float, s: float, eps: float) -> float:
        return float(norm.cdf(d / (2 * s) - eps * s / d)
                     - math.exp(eps) * norm.cdf(-d / (2 * s) - eps * s / d))

    for eps in (0.05, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
        for delta in (1e-9, 1e-5, 1e-3, 0.1):
            for sens in (1.0, 16.0):
                s = gaussian_sigma(sens, eps, delta)
                assert exact_delta(sens, s, eps) <= delta * (1 + 1e-9)
                assert exact_delta(sens, s * 0.999, eps) > delta       # (nearly) tight
                assert gaussian_delta(sens, s, eps) <= delta
                if eps <= 1:            # never noisier than the classical bound
                    assert s <= sens * math.sqrt(2 * math.log(1.25 / delta)) / eps
    with pytest.raises(ValueError):
        gaussian_sigma(1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        gaussian_sigma(1.0, 0.0, 1e-5)
