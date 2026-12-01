"""Hard bounds by kind, the spike check on rank-only values, and the tail control (ADR-0031).

* A declared bound (an override) is hard while fewer than the minimum of rows lie beyond it;
  a stored clip bound is hard only with a heap of at least the minimum at it as well.
* The spike check (ADR-0022) reads the rank-only values a family was fitted on: the pile
  rank-only makes at each end is not a point mass; a real one is still found; one of fewer
  than the minimum of rows changes nothing against its control.
* The fourth form's acceptance: a plant at a far value gives the file of its tail control
  (the same rows just beyond the none table's extreme on that side), path by path.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ectype

MINIMUM = {"standard": 10, "strict": 20}


def _file(tmp_path, name: str, df: pl.DataFrame, policy: str, **kw):
    from fingerprint_diff import flatten

    path = tmp_path / f"{name}.dfp"
    ectype.Profiler(policy=policy, seed=0, **kw).fit(df).save(path)
    return flatten(path)


def _diff(a: dict, b: dict) -> list[str]:
    from fingerprint_diff import VOLATILE, _same

    return sorted(k for k in set(a) | set(b) if not VOLATILE.search(k)
                  and not k.startswith("diagnostics/quality.json") and not _same(a.get(k), b.get(k)))


# -- a declared bound --------------------------------------------------------------------------

def _scores(n: int, k: int, low: float | None, high: float | None) -> pl.DataFrame:
    v = np.round(np.random.default_rng(2).uniform(0, 100, n), 2)
    if high is not None:
        v[:k] = high
    if low is not None:
        v[n - k:] = low
    return pl.DataFrame({"score": v})


DECLARED = {"score": {"min_value": 0.0, "max_value": 100.0}}


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_declared_bound_holds_against_fewer_than_the_minimum_beyond(policy):
    m = MINIMUM[policy]
    for k in (1, m - 1, m):
        df = _scores(2000, k, -50.0, 150.0)
        fp = ectype.Profiler(policy=policy, seed=0, overrides=DECLARED).fit(df)
        out = ectype.Generator(fp).generate(20_000, seed=1)["score"]
        beyond = int(((out < 0) | (out > 100)).sum())
        if k < m:
            assert beyond == 0, (k, beyond)
        else:
            assert beyond > 0, k                          # m rows beyond: not hard any more


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_a_declared_bound_gives_the_file_of_its_tail_control(tmp_path, policy):
    m = MINIMUM[policy]
    for k in (1, m - 1):
        far = _file(tmp_path, "far", _scores(2000, k, -50.0, 150.0), policy, overrides=DECLARED)
        near = _file(tmp_path, "near", _scores(2000, k, -0.01, 100.01), policy,
                     overrides=DECLARED)
        assert not _diff(far, near), (k, _diff(far, near)[:10])


# -- the spike check on rank-only values ---------------------------------------------------------

@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("n", [100, 797, 5000])
def test_the_pile_of_rank_only_values_is_not_a_point_mass(policy, n):
    x = np.round(np.random.default_rng(n).normal(50, 10, n), 2)
    fp = ectype.Profiler(policy=policy, seed=0).fit(pl.DataFrame({"x": x}))
    diag = fp.diagnostics["marginal_selection"]["x"]
    assert not diag.get("spike_refused"), diag.get("spike_refused")
    assert fp.manifest.model.marginals["x"].kind != "mixed"


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("n", [797, 5000])
def test_a_real_point_mass_is_still_found(policy, n):
    r = np.random.default_rng(n)
    spend = np.where(r.random(n) < 0.3, 0.0, np.round(r.gamma(2.0, 20.0, n), 2))
    fp = ectype.Profiler(policy=policy, seed=0).fit(pl.DataFrame({"spend": spend}))
    spec = fp.manifest.model.marginals["spend"]
    out = ectype.Generator(fp).generate(20_000, seed=1)["spend"]
    assert spec.kind == "mixed", spec.kind
    assert abs(float((out == 0).mean()) - 0.3) < 0.04


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("where", ["interior", "edge"])
def test_a_point_mass_of_fewer_rows_than_the_minimum_changes_nothing(tmp_path, policy, where):
    """``k < m`` rows on one value (inside the range, or at the minimum) against the same rows
    left at their own values: the file differs only as the rows move statistics (the value
    holds no stored point mass, and the family is the same)."""
    m = MINIMUM[policy]
    x = np.round(np.random.default_rng(9).normal(50, 10, 797), 2)
    for k in (1, m - 1):
        planted = x.copy()
        planted[:k] = 50.0 if where == "interior" else float(np.sort(x)[m])
        a = ectype.Profiler(policy=policy, seed=0).fit(pl.DataFrame({"x": planted}))
        b = ectype.Profiler(policy=policy, seed=0).fit(pl.DataFrame({"x": x}))
        sa, sb = a.manifest.model.marginals["x"], b.manifest.model.marginals["x"]
        assert sa.kind == sb.kind, (k, sa.kind, sb.kind)
        assert not a.diagnostics["marginal_selection"]["x"].get("spike_refused")


# -- the fourth form's acceptance: the tail control ---------------------------------------------

def _ratio(n: int, k: int, value: float | None) -> pl.DataFrame:
    r = np.random.default_rng(1)
    v = np.round(r.beta(2.0, 5.0, n), 3)
    rows = np.sort(np.random.default_rng(7).permutation(n)[:k])
    if value is None:                                    # just beyond the top, by rank
        v[rows] = float(np.delete(v, rows).max()) + 0.001
    else:
        v[rows] = value
    return pl.DataFrame({"ratio": v})


def _x(n: int, k: int, value: float | None) -> pl.DataFrame:
    r = np.random.default_rng(1)
    v = np.round(r.lognormal(3.0, 0.5, n), 2)
    rows = np.sort(np.random.default_rng(7).permutation(n)[:k])
    if value is None:                                    # just below the bottom, by rank
        v[rows] = float(np.delete(v, rows).min()) - 0.01
    else:
        v[rows] = value
    return pl.DataFrame({"x": v})


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("case", ["ratio_1.5", "ratio_1e6", "x_-1e6"])
def test_a_far_plant_gives_the_file_of_its_tail_control(tmp_path, policy, case):
    m = MINIMUM[policy]
    build, value = {"ratio_1.5": (_ratio, 1.5), "ratio_1e6": (_ratio, 1e6),
                    "x_-1e6": (_x, -1e6)}[case]
    for k in (1, m - 1):
        far = _file(tmp_path, "far", build(797, k, value), policy)
        near = _file(tmp_path, "near", build(797, k, None), policy)
        assert not _diff(far, near), (k, _diff(far, near)[:10])


# -- which grids have no tail: hard bounds only, the same on both sides ------------------------

@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_only_hard_bounds_have_no_tail_and_both_sides_alike(policy):
    """A heap of at least the minimum at both ends (values capped at 0 and 100) makes both
    bounds hard: no tail on either side, the mass beyond the outer levels is on the bounds. A
    date column without heaps has a tail on both sides, truncated at the stored bounds plus a
    pad (ADR-0031)."""
    import datetime as dt

    r = np.random.default_rng(3)
    capped = np.clip(np.round(r.normal(50, 30, 4000)), 0, 100)
    fp = ectype.Profiler(policy=policy, seed=0).fit(pl.DataFrame({"v": capped}))
    p = fp.manifest.model.marginals["v"].params
    if fp.manifest.model.marginals["v"].kind == "empirical":
        assert p.get("lower_scale", 0.0) == 0.0 and p.get("upper_scale", 0.0) == 0.0
    out = ectype.Generator(fp).generate(20_000, seed=1)["v"]
    assert out.min() == 0 and out.max() == 100
    days = [dt.date(2022, 1, 1) + dt.timedelta(days=i) for i in range(797)]
    fp = ectype.Profiler(policy=policy, seed=0).fit(pl.DataFrame({"day": days}))
    p = fp.manifest.model.marginals["day"].params
    assert p.get("lower_scale", 0.0) > 0 and p.get("upper_scale", 0.0) > 0
