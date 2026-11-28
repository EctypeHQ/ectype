"""Full-frame exact-match check of the privacy suite (chance matches versus copied rows)."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from ectype.privacy import RISK_THRESHOLDS, nn_distance_ratio, run_privacy_suite
from ectype.privacy.attacks import _row_hashes, exact_match_test
from ectype.privacy.report import (
    EXACT_MATCH_MAX_SUGGESTED,
    EXACT_MATCH_P,
    EXACT_MATCH_Z,
    DCRResult,
    MIAResult,
    PrivacyReport,
)


def _orders(n: int, seed: int, *, high: bool) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    df = pl.DataFrame({
        "region": r.choice(["n", "s", "e", "w"], n, p=[0.4, 0.3, 0.2, 0.1]),
        "category": r.choice(["a", "b", "c", "d", "e"], n),
        "quantity": np.minimum(1 + r.poisson(0.6, n), 5),
    })
    if high:
        df = df.with_columns(pl.Series("amount", np.round(r.lognormal(6, 1, n), 2)))
    return df


def _copies(syn: pl.DataFrame, train: pl.DataFrame, rate: float, seed: int) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    k = int(round(rate * syn.height))
    keep = np.ones(syn.height, dtype=bool)
    keep[r.choice(syn.height, k, replace=False)] = False
    return pl.concat([syn.filter(pl.Series(keep)), train[r.choice(train.height, k, replace=False)]])


def test_expected_count_formula() -> None:
    # pooled values: 1 once (train), 2 once (holdout), 3 twice (train + holdout), 4 absent
    h_tr = np.array([1, 3, 5, 6], dtype=np.uint64)
    h_ho = np.array([2, 3], dtype=np.uint64)
    h_syn = np.array([1, 2, 3, 4, 4], dtype=np.uint64)
    out = exact_match_test(h_syn, h_tr, h_ho)
    n_tr, n_ho, n = 4, 2, 6
    p1 = n_tr / n                                     # value seen once among pooled rows
    p2 = 1 - (n_ho * (n_ho - 1)) / (n * (n - 1))      # value seen twice
    assert out["train_match_count"] == 2 and out["holdout_match_count"] == 2
    assert np.isclose(out["train_match_expected"], 2 * p1 + p2)
    assert np.isclose(out["train_match_sd"] ** 2, 2 * p1 * (1 - p1) + p2 * (1 - p2))
    assert out["n_synthetic_exact"] == 5
    assert 0 < out["exact_match_detectable_rate"] <= 1


def test_integer_and_float_values_match() -> None:
    a = pl.DataFrame({"x": [1, 2, 3], "c": ["u", "v", None]})
    b = pl.DataFrame({"x": [1.0, 2.0, 3.5], "c": ["u", "v", None]})
    ha, hb = _row_hashes(a, ["x", "c"]), _row_hashes(b, ["x", "c"])
    assert list(ha[:2]) == list(hb[:2]) and ha[2] != hb[2]


def test_low_variety_chance_matches_are_not_flagged() -> None:
    train, holdout = _orders(8000, 1, high=False), _orders(2000, 2, high=False)
    syn = _orders(8000, 3, high=False)               # copies nothing
    d = nn_distance_ratio(train, holdout, syn, seed=0, n_permutations=0)
    assert d.train_match_count is not None and d.train_match_count > 0.9 * syn.height
    assert d.holdout_match_count is not None and d.holdout_match_count > 0.9 * syn.height
    assert d.exact_match_beyond_chance is None
    text = d.exact_match_statement()
    assert "within chance" in text and "holdout row" in text


def test_copied_rows_are_found_where_the_size_matched_rate_misses_them() -> None:
    train, holdout = _orders(8000, 1, high=True), _orders(2000, 2, high=True)
    fresh = _orders(8000, 3, high=True)
    clean = nn_distance_ratio(train, holdout, fresh, seed=0, n_permutations=0)
    assert clean.exact_match_beyond_chance is None
    leaky = nn_distance_ratio(train, holdout, _copies(fresh, train, 0.01, 4), seed=0,
                              n_permutations=0)
    # the size-matched train reference holds only a quarter of train: excess about 0.25%
    assert leaky.excess_exact_match_rate < 0.005
    est = leaky.exact_match_beyond_chance
    assert est is not None and 0.006 < est < 0.014
    assert "beyond chance" in leaky.exact_match_statement()
    # a larger sample detects smaller copy rates
    big = nn_distance_ratio(train, holdout, _orders(40000, 6, high=True), seed=0,
                            n_permutations=0)
    assert leaky.exact_match_detectable_rate is not None
    assert big.exact_match_detectable_rate is not None
    assert big.exact_match_detectable_rate < leaky.exact_match_detectable_rate


def test_suite_level_json_and_summary() -> None:
    train, holdout = _orders(4000, 1, high=True), _orders(1000, 2, high=True)
    leak = _copies(_orders(4000, 3, high=True), train, 0.05, 5)
    rep = run_privacy_suite(leak, train, holdout, seed=0, n_bootstrap=20)
    assert rep.indicator_levels()["exact_match_beyond_chance"] == "high"
    assert "exact_match_beyond_chance" in RISK_THRESHOLDS
    d = json.loads(json.dumps(rep.to_dict(verbose=True)))
    dcr = d["nn_distance_ratio"]
    for key in ("exact_match_rate", "holdout_exact_match_rate", "excess_exact_match_rate",
                "exact_match_noise", "n_reference", "n_synthetic"):
        assert key in dcr                                  # earlier keys kept
    assert dcr["train_match_count"] >= 200 and dcr["exact_match_z"] > EXACT_MATCH_Z
    assert dcr["exact_match_statement"].startswith(f"{dcr['train_match_count']:,} of 4,000")
    assert "exact matches, full frames:" in rep.summary()
    assert "beyond chance" in rep.to_html_string()
    clean = run_privacy_suite(_orders(4000, 3, high=True), train, holdout, seed=0,
                              n_bootstrap=20)
    assert clean.indicator_levels()["exact_match_beyond_chance"] == "low"


def test_the_level_is_one_sided_one_in_a_thousand() -> None:
    from scipy.stats import norm

    assert EXACT_MATCH_P == 0.001
    assert abs(EXACT_MATCH_Z - norm.isf(EXACT_MATCH_P)) < 5e-4      # 3.090


def _dcr(train_matches: int, expected: float, sd: float) -> DCRResult:
    return DCRResult(median_ratio=1.0, closer_to_train_share=0.5, exact_match_rate=0.0,
                     holdout_exact_match_rate=0.0, median_dcr_train=1.0,
                     median_dcr_holdout=1.0, n_reference=10_000, n_synthetic=40_000,
                     n_synthetic_exact=40_000, n_train_exact=40_000, n_holdout_exact=10_000,
                     train_match_count=train_matches, holdout_match_count=0,
                     train_match_expected=expected, train_match_sd=sd)


def test_an_excess_significant_only_at_one_percent_is_not_flagged() -> None:
    # z = 2.8: beyond the old one-sided 1% level (2.326), within the 0.1% level (3.090)
    within = _dcr(128, 100.0, 10.0)
    assert within.exact_match_z is not None and 2.326 < within.exact_match_z < EXACT_MATCH_Z
    assert within.exact_match_beyond_chance is None
    assert within.exact_match_suggestive is True
    # z = 3.2: flagged, and the statement names the level
    beyond = _dcr(132, 100.0, 10.0)
    est = beyond.exact_match_beyond_chance
    assert est is not None and abs(est - 32 / 40_000 / 0.2) < 1e-12
    assert "one-sided p < 0.001" in beyond.exact_match_statement()


def test_detectable_rate_follows_the_level() -> None:
    # copies of rows seen once: c q = (z_test + z_power) sqrt(var0 + c q (1 - q)), here var0 = 0
    rng = np.random.default_rng(0)
    h_tr = rng.choice(2**40, 40_000, replace=False).astype(np.uint64)
    h_ho = (h_tr[:10_000] + np.uint64(2**41)).astype(np.uint64)
    h_syn = (h_tr + np.uint64(2**42)).astype(np.uint64)         # equal to no real row
    out = exact_match_test(h_syn, h_tr, h_ho)
    assert out["train_match_sd"] == 0.0
    q = 10_000 / 50_000
    c = (EXACT_MATCH_Z + 1.2816) ** 2 * (1 - q) / q
    assert np.isclose(out["exact_match_detectable_rate"], c / 40_000)


@pytest.mark.parametrize(("matches", "band"), [(110, "within"), (128, "suggestive"),
                                                 (132, "beyond")])
def test_three_bands_of_the_statement_and_the_json(matches, band) -> None:
    d = _dcr(matches, 100.0, 10.0)                  # z = 1.0, 2.8, 3.2
    text, js = d.exact_match_statement(), d.to_dict()
    assert js["exact_match_beyond_chance"] == d.exact_match_beyond_chance
    assert js["exact_match_suggestive"] is (band == "suggestive")
    if band == "within":
        assert "within chance (z = 1)" in text and d.exact_match_beyond_chance is None
        assert js["exact_match_suggested_n_synthetic"] is None
    elif band == "suggestive":
        assert d.exact_match_beyond_chance is None
        assert "more than chance would usually give (z = 2.8" in text
        assert "but not enough to call at p < 0.001, so no risk is raised" in text
        n = js["exact_match_suggested_n_synthetic"]
        assert n is not None and n > 40_000 and f"n_synthetic={n:,}" in text
        # the suggested size is where the estimated share becomes the detectable rate
        r, q, v = 28 / 40_000 / 0.2, 0.2, 100.0 / 40_000
        b = (EXACT_MATCH_Z + 1.2816) ** 2
        exact = b * (v + r * q * (1 - q)) / (r * q) ** 2
        assert exact <= n < exact * 1.1
    else:
        assert "beyond chance (z = 3.2" in text and d.exact_match_beyond_chance is not None
        assert js["exact_match_suggested_n_synthetic"] is None and "n_synthetic=" not in text


def test_a_suggested_size_beyond_the_cap_is_named_not_suggested() -> None:
    # 4 excess matches in 3,000,000 synthetic rows: z = 2.5, an estimated 0.0007% of copied
    # rows, which would need about 20 million rows to be detectable
    d = _dcr(1004, 1000.0, 1.6)
    d.n_synthetic_exact = 3_000_000
    assert d.exact_match_suggestive
    text = d.exact_match_statement()
    assert d.exact_match_suggested_n_synthetic == EXACT_MATCH_MAX_SUGGESTED
    assert f"check again with n_synthetic={EXACT_MATCH_MAX_SUGGESTED:,}" in text
    assert "more than the" in text


def test_the_suggestive_band_never_changes_the_risk_level() -> None:
    mia = MIAResult(auc=0.5, advantage=0.0, auc_ci=(0.45, 0.55), n_members=1000,
                    n_nonmembers=1000, n_bootstrap=20)
    for matches in range(100, 140):                 # z from 0 to 4 in steps of 0.1
        d = _dcr(matches, 100.0, 10.0)
        rep = PrivacyReport(dcr=d, mia=mia)
        z = d.exact_match_z
        assert z is not None
        level = rep.indicator_levels()["exact_match_beyond_chance"]
        if z <= EXACT_MATCH_Z:
            assert level == "low" and rep.risk_level == "low", z
        else:
            assert level != "low"
        if d.exact_match_suggestive:
            assert "no risk is raised" in rep.summary()
