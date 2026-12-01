"""The summary marginal's scale under the fourth form (ADR-0031, "Small tables"): the standard
deviation of rank-only values divided by the exact finite-sample factor (the mean such
standard deviation of n standard normal values), so that on normal data it is unbiased."""

from __future__ import annotations

import numpy as np
import pytest

from ectype.fingerprint.disclosure import POLICIES
from ectype.models.marginals import SummaryMarginal, _winsorised_sd_factor


@pytest.mark.parametrize("policy,n", [("standard", 25), ("standard", 39), ("standard", 45),
                                      ("standard", 60), ("strict", 45), ("strict", 60)])
def test_the_corrected_scale_is_unbiased_on_normal_data(policy, n):
    pol = POLICIES[policy]
    ratios = []
    for s in range(200):
        x = np.random.default_rng(s).normal(100, 15, n)
        ratios.append(SummaryMarginal.fit(x, policy=pol).scale / 15.0)
    # within 0.02, or three standard errors of the mean of 200 where the estimate itself is
    # noisy (few rows between the rank-only ends)
    r = np.asarray(ratios)
    allowed = max(0.02, 3 * float(r.std()) / np.sqrt(r.size))
    assert abs(float(r.mean()) - 1.0) < allowed, (float(r.mean()), allowed)


def test_the_factor_is_rounded_and_depends_on_n_and_m_only():
    f = _winsorised_sd_factor(45, 10)
    assert f == round(f, 3) and f == _winsorised_sd_factor(45, 10)
    assert 0.0 < f < 1.0


@pytest.mark.parametrize("policy,n,low", [("standard", 45, 0.85), ("standard", 60, 0.9),
                                          ("standard", 99, 0.9), ("standard", 150, 0.9),
                                          ("strict", 60, 0.7), ("strict", 99, 0.9),
                                          ("strict", 150, 0.9), ("strict", 199, 0.9)])
def test_a_skewed_small_column_keeps_its_spread(policy, n, low):
    """Lognormal columns: the log scale is chosen on the ranks' own evidence; the mean ratio of
    generated to source standard deviation over 200 tables (numbers in ADR-0031)."""
    pol = POLICIES[policy]
    r = []
    for s in range(200):
        rng = np.random.default_rng(s)
        y = rng.lognormal(3, 0.6, n)
        m = SummaryMarginal.fit(y, policy=pol)
        r.append(float(m.ppf(rng.random(20_000)).std()) / float(y.std(ddof=1)))
    assert low <= float(np.mean(r)) <= 1.1, float(np.mean(r))


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("n", [45, 60, 99, 150])
def test_normal_data_is_rarely_put_on_the_log_scale(policy, n):
    pol = POLICIES[policy]
    on = sum(SummaryMarginal.fit(np.random.default_rng(s).normal(100, 15, n),
                                 policy=pol).log_scale for s in range(200))
    assert on / 200 <= 0.06, on / 200


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_zeros_or_negatives_are_never_on_the_log_scale(policy):
    """Zeros or negatives held by at least the minimum of rows keep a column off the log scale;
    fewer are none under the rule (their magnitude counts by rank only: the file is the one of
    the same rows just below the others' minimum)."""
    pol = POLICIES[policy]
    m = {"standard": 10, "strict": 20}[policy]
    for s in range(50):
        y = np.random.default_rng(s).lognormal(3, 1.0, 99)
        y[:m] = 0.0
        assert not SummaryMarginal.fit(y, policy=pol).log_scale
        y[:m] = -1.0
        assert not SummaryMarginal.fit(y, policy=pol).log_scale


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_the_log_scale_choice_gives_the_tail_controls_summary(policy):
    m = {"standard": 10, "strict": 20}[policy]
    pol = POLICIES[policy]
    y = np.random.default_rng(3).lognormal(3, 0.6, 99)
    for k in (1, m - 1):
        far, near = y.copy(), y.copy()
        far[:k] = 1e7
        near[:k] = float(np.delete(y, range(k)).max()) + 0.01
        a, b = SummaryMarginal.fit(far, policy=pol), SummaryMarginal.fit(near, policy=pol)
        assert (a.loc, a.scale, a.log_scale) == (b.loc, b.scale, b.log_scale)
