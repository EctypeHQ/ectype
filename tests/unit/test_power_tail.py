"""Power tails of a quantile grid (ADR-0032): kept where the rows beyond the clip level clearly
fall off more slowly than an exponential, decided by at least the policy's minimum of rows."""

from __future__ import annotations

import re

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import resolve_policy
from ectype.models.marginals import EmpiricalMarginal

STANDARD = resolve_policy("standard")


def _heavy(seed: int = 0, n: int = 60_000) -> np.ndarray:
    return np.exp(np.random.default_rng(seed).normal(7.0, 2.0, n))


@pytest.mark.parametrize("seed", range(4))
def test_the_total_of_a_heavy_tailed_column_is_kept(seed):
    x = _heavy(seed)
    m = EmpiricalMarginal.fit(x, policy=STANDARD)
    u = (np.arange(400_000) + 0.5) / 400_000
    truth = float(np.exp(7.0 + 2.0))                       # the distribution's own mean
    assert m.upper_shape > 0
    assert abs(m.ppf(u).mean() / truth - 1.0) < 0.12


@pytest.mark.parametrize("draw", ["exponential", "normal", "uniform"])
def test_light_tails_store_what_they_stored(draw):
    r = np.random.default_rng(1)
    for _ in range(10):
        m = EmpiricalMarginal.fit(getattr(r, draw)(size=30_000), policy=STANDARD)
        assert m.upper_shape == m.lower_shape == 0.0
        assert set(m.to_spec(ArrayStore(), "x.").params) == {
            "lower_scale", "upper_scale", "lower_bound", "upper_bound"}


def test_fewer_rows_than_the_minimum_decide_nothing_about_the_tail():
    x = np.sort(_heavy())
    far = x.copy()
    far[-(STANDARD.min_category_support - 1):] *= 1e6
    a, b = (EmpiricalMarginal.fit(v, policy=STANDARD) for v in (x, far))
    assert (a.upper_scale, a.upper_shape, a.upper_bound) == (
        b.upper_scale, b.upper_shape, b.upper_bound)


def test_a_small_table_keeps_the_exponential():
    assert EmpiricalMarginal.fit(_heavy(n=2_000), policy=STANDARD).upper_shape == 0.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("seed", range(3))
def test_research_keeps_the_total_and_the_largest_value(seed, sign):
    x = sign * _heavy(seed, 300_000)
    m = EmpiricalMarginal.fit(x, policy=resolve_policy("research"))
    u = (np.arange(400_000) + 0.5) / 400_000
    assert abs(m.ppf(u).mean() / x.mean() - 1.0) < 0.05
    far = m.ppf(np.array([1 - 1e-15 if sign > 0 else 1e-15]))[0]
    assert far == pytest.approx(x.max() if sign > 0 else x.min(), rel=0.02)
    assert m.upper_bound >= m.ppf(u).max() and m.lower_bound <= m.ppf(u).min()


@pytest.mark.parametrize("draw", ["exponential", "normal", "uniform"])
def test_research_with_light_tails_stores_its_whole_grid(draw):
    x = getattr(np.random.default_rng(2), draw)(size=30_000)
    m = EmpiricalMarginal.fit(x, policy=resolve_policy("research"))
    assert (m.levels[0], m.levels[-1]) == (0.0, 1.0)
    assert m.upper_shape == m.lower_shape == 0.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_cdf_ppf_density_and_file_agree(sign):
    m = EmpiricalMarginal.fit(sign * _heavy(), policy=STANDARD)
    assert (m.upper_shape if sign > 0 else m.lower_shape) > 0
    u = np.concatenate([np.linspace(1e-4, 1 - 1e-4, 4001), 1 - np.geomspace(1e-5, 4e-3, 200)])
    x = m.ppf(u)
    assert np.all(np.diff(m.ppf(np.sort(u))) >= 0)
    np.testing.assert_allclose(m.cdf(x), u, atol=1e-9)
    y = m.ppf(np.linspace(0.996, 0.9999, 50) if sign > 0 else np.linspace(1e-4, 0.004, 50))
    h = 1e-5 * np.abs(y)
    np.testing.assert_allclose((m.cdf(y + h) - m.cdf(y - h)) / (2 * h),
                               np.exp(m.logpdf(y)), rtol=1e-3)
    store = ArrayStore()
    back = EmpiricalMarginal.from_spec(m.to_spec(store, "x."), store)
    np.testing.assert_array_equal(back.ppf(u), x)


def test_a_file_with_a_power_tail_says_so(tmp_path):
    x = np.concatenate([_heavy(n=15_000), np.random.default_rng(3).normal(200.0, 20.0, 15_000)])
    df = pl.DataFrame({"amount": x, "k": np.arange(30_000) % 7})        # no single family fits
    fp = ectype.fit(df, temporal=None)
    fp.save(tmp_path / "a.dfp")
    assert "power_tail" in ectype.load(tmp_path / "a.dfp").manifest.requires
    light = ectype.fit(df.select("k", amount=pl.lit(np.random.default_rng(0).random(30_000))),
                       temporal=None)
    assert "power_tail" not in (light.manifest.requires or [])


@pytest.mark.parametrize("decimals", [2, 12])      # the mixed model and the grid
def test_no_power_tail_where_privacy_units_are_counted(decimals):
    """The fit censors rows: the rows of one unit could make most of a tail (ADR-0032)."""
    r = np.random.default_rng(0)
    n = 60_000                                      # two groups: no parametric family fits
    amount = np.where(r.random(n) < 0.4, r.normal(500, 20, n), 40 * (1 + r.pareto(1.6, n)))
    amount = amount.round(decimals)
    df = pl.DataFrame({"who": [f"u{i % 5000}" for i in range(n)], "amount": amount})
    shapes = {}
    for policy, unit in (("standard", None), ("entity", "who")):
        fp = ectype.Profiler(policy, seed=0, privacy_unit=unit).fit(df)
        text = fp.manifest.model.marginals["amount"].model_dump_json()
        assert '"upper_scale"' in text
        shapes[policy] = float((re.findall(r'"upper_shape": ?([0-9.e-]+)', text) or ["0"])[0])
    assert shapes["standard"] > 0
    assert shapes["entity"] == 0
