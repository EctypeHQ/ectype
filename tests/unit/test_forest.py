"""Unit tests for the forest-partitioned copula (``models.forest``, kind ``"forest_copula"``)."""

from __future__ import annotations

import json
import math

import numpy as np
import polars as pl
import pytest
from scipy import special, stats

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import POLICIES, resolve_policy
from ectype.models.base import JOINTS, joint_from_spec
from ectype.models.forest import (
    LOC_QUANTUM,
    STORE_BITS,
    Z_LIMIT,
    ForestCopula,
    _binize,
    _route,
    _tn_sample,
    fit_truncnorm,
    leaf_min_for,
)
from ectype.rng import stream

POLICY = POLICIES["standard"]


def _mixture_z(n: int = 2000, seed: int = 0) -> np.ndarray:
    rng = stream(seed, "unit-forest-mixture")
    lab = rng.random(n) < 0.5
    e = rng.standard_normal((n, 3))
    c1 = np.linalg.cholesky(np.array([[1, .7, .2], [.7, 1, .1], [.2, .1, 1]]))
    c2 = np.linalg.cholesky(np.array([[1, -.7, 0], [-.7, 1, .3], [0, .3, 1]]))
    x = np.where(lab[:, None], e @ c1.T - 1.5, e @ c2.T + 1.5)
    return special.ndtri((stats.rankdata(x, axis=0) - 0.5) / n)


def _leaf_counts(model: ForestCopula, z: np.ndarray) -> np.ndarray:
    """Fit rows per stored leaf (each leaf belongs to exactly one tree)."""
    w = np.clip(z @ np.linalg.inv(model.mixing).T, -Z_LIMIT, Z_LIMIT)
    xb = _binize(w, model.edges)
    counts = np.zeros(model.n_leaves, dtype=np.int64)
    for t in range(model.n_trees):
        tree = model._tree(t)
        counts += np.bincount(tree[2][_route(tree, xb)], minlength=model.n_leaves)
    return counts


@pytest.fixture(scope="module")
def mixture_z() -> np.ndarray:
    return _mixture_z()


@pytest.fixture(scope="module")
def model(mixture_z) -> ForestCopula:
    return ForestCopula.fit(mixture_z, ["a", "b", "c"], policy=POLICY, rng=stream(1, "forest"))


def test_registered_and_a_selection_candidate():
    from ectype.profiling.multivariate import CANDIDATES, LIKELIHOOD_CANDIDATES

    assert JOINTS.get("forest_copula") is ForestCopula
    assert CANDIDATES["forest_copula"] is ForestCopula
    assert "forest_copula" not in LIKELIHOOD_CANDIDATES


def test_spec_round_trip(model):
    store = ArrayStore()
    spec = model.to_spec(store, "joint.")
    json.dumps(spec.model_dump())                       # params are plain JSON
    arrays = {k: store.get(v) for k, v in spec.arrays.items()}
    assert {a.dtype for a in arrays.values()} <= {np.dtype(np.int32), np.dtype(np.float32)}
    assert arrays["nodes"].dtype == np.int32 and arrays["leaf_loc"].dtype == np.float32
    back = joint_from_spec(spec, store)
    assert type(back) is ForestCopula
    assert back.columns == model.columns
    assert back.n_parameters == model.n_parameters
    assert back.n_leaves == model.n_leaves and back.n_trees == model.n_trees
    np.testing.assert_array_equal(back.sample(700, stream(3, "s")), model.sample(700, stream(3, "s")))
    z = _mixture_z(200, 5)
    np.testing.assert_array_equal(back.logpdf(z), model.logpdf(z))


def test_determinism(mixture_z):
    cols = ["a", "b", "c"]
    m1 = ForestCopula.fit(mixture_z, cols, policy=POLICY, rng=stream(7, "fit"))
    m2 = ForestCopula.fit(mixture_z, cols, policy=POLICY, rng=stream(7, "fit"))
    s1, s2 = ArrayStore(), ArrayStore()
    assert m1.to_spec(s1, "j.") == m2.to_spec(s2, "j.")
    for k, v in s1.as_dict().items():
        np.testing.assert_array_equal(v, s2.as_dict()[k])
    np.testing.assert_array_equal(m1.sample(400, stream(8, "x")), m2.sample(400, stream(8, "x")))
    m3 = ForestCopula.fit(mixture_z, cols, policy=POLICY, rng=stream(8, "fit"))
    assert not np.array_equal(m1.sample(50, stream(8, "x")), m3.sample(50, stream(8, "x")))


def test_output_marginals_standard_normal(model):
    s = model.sample(20000, stream(4, "marg"))
    assert s.shape == (20000, 3) and np.all(np.isfinite(s))
    for j in range(3):
        assert stats.kstest(s[:, j], "norm").pvalue > 0.01
        assert abs(s[:, j].mean()) < 0.03 and abs(s[:, j].std() - 1.0) < 0.03
    assert model.sample(0, stream(4, "empty")).shape == (0, 3)


@pytest.mark.parametrize("profile", ["standard", "strict", "research"])
def test_every_leaf_describes_at_least_leaf_min_rows(mixture_z, profile):
    policy = POLICIES[profile]
    leaf_min = leaf_min_for(policy)
    assert leaf_min == max(policy.min_category_support, 5)
    m = ForestCopula.fit(mixture_z, ["a", "b", "c"], policy=policy, rng=stream(2, profile))
    # the leaves are fitted on the scores with the m - 1 most extreme of each column brought in
    # by rank (ADR-0031): those are the rows they describe
    from ectype.fingerprint.disclosure import rank_only
    fitted = np.column_stack([rank_only(mixture_z[:, j], policy)
                              for j in range(mixture_z.shape[1])])
    counts = _leaf_counts(m, fitted)
    assert counts.min() >= leaf_min
    assert counts.sum() == m.n_trees * len(mixture_z)
    np.testing.assert_allclose(m.coverage, counts / len(mixture_z), rtol=2.0 ** -STORE_BITS)
    assert m.info["leaf_min"] == leaf_min


def test_stored_values_are_coarsened(model):
    loc = model.loc
    np.testing.assert_array_equal(np.round(loc / LOC_QUANTUM) * LOC_QUANTUM, loc)
    for arr in (model.scale, model.coverage):
        mant, _ = np.frexp(arr)
        np.testing.assert_array_equal(np.round(mant * 2 ** STORE_BITS), mant * 2 ** STORE_BITS)
    # a coarse custom policy rounds the leaf parameters to its significant digits (the binary
    # storage rounding then moves them by at most 2^-STORE_BITS relative)
    from ectype.models.forest import _coarsen

    coarse = resolve_policy({"profile": "standard", "significant_digits": 2})
    m = ForestCopula.fit(_mixture_z(800, 3), ["a", "b", "c"], policy=coarse,
                         rng=stream(0, "coarse"))
    for arr in (m.scale, m.coverage, m.mixing):
        np.testing.assert_allclose(arr, _coarsen(arr, coarse), rtol=2.0 ** -STORE_BITS, atol=0)
    assert np.all(np.diff(m.edges) > 0) and np.all(np.diff(m.quantiles, axis=1) > 0)


def test_missing_indicator_columns_carry_dependence():
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler

    rng = np.random.default_rng(0)
    n = 4000
    x = rng.standard_normal(n)
    y = x + 0.5 * rng.standard_normal(n)
    miss = rng.random(n) < np.where(x > 0.5, 0.6, 0.05)
    df = pl.DataFrame({"x": x, "y": y, "g": rng.choice(["p", "q"], n)}).with_columns(
        pl.when(pl.Series(miss)).then(None).otherwise(pl.col("y")).alias("y"))
    fp = Profiler(seed=0, joint="forest_copula").fit(df)
    joint = fp.manifest.model.joint
    assert joint is not None and joint.kind == "forest_copula"
    assert "__missing__y" in joint.params["columns"]
    syn = Generator(fp).generate(n, seed=1)
    sx, sm = syn["x"].to_numpy(), syn["y"].is_null().to_numpy()
    assert abs(sm.mean() - miss.mean()) < 0.02                       # the rate itself
    hi, lo = sm[sx > 0.5].mean(), sm[sx <= 0.5].mean()               # MAR: 0.6 vs 0.05
    assert abs(hi - miss[x > 0.5].mean()) < 0.1 and abs(lo - miss[x <= 0.5].mean()) < 0.07
    assert hi - lo > 0.35
    obs = ~sm
    assert np.corrcoef(sx[obs], syn["y"].to_numpy()[obs])[0, 1] > 0.8


def test_edge_cases():
    rng = stream(0, "edge")
    one = ForestCopula.fit(rng.standard_normal((600, 1)), ["a"], policy=POLICY, rng=rng)
    s = one.sample(3000, stream(1, "s"))
    assert s.shape == (3000, 1) and stats.kstest(s[:, 0], "norm").pvalue > 0.01
    tiny = ForestCopula.fit(rng.standard_normal((5, 3)), list("abc"), policy=POLICY, rng=rng)
    assert tiny.n_leaves == 1 and tiny.n_trees == 1             # below leaf_min: independence
    np.testing.assert_array_equal(tiny.loc, 0.0)
    np.testing.assert_array_equal(tiny.scale, 1.0)
    assert stats.kstest(tiny.sample(3000, stream(2, "s"))[:, 1], "norm").pvalue > 0.01
    empty = ForestCopula.fit(np.zeros((50, 0)), [], policy=POLICY, rng=rng)
    assert empty.sample(7, stream(3, "s")).shape == (7, 0)
    with pytest.raises(ValueError):
        ForestCopula.fit(rng.standard_normal((50, 2)), ["a"], policy=POLICY)
    with pytest.raises(ValueError):
        ForestCopula.fit(rng.standard_normal((50, 2)), ["a", "b"], policy=POLICY, n_bins=300)


def test_rank_moments_keep_identical_indicators_together():
    """With the encoder's rank moments the draws are mixed back with the de-attenuated
    correlation (as the Gaussian copula's): two always-coinciding binary columns, each
    jittered independently inside its interval, stay coincident."""
    from ectype.models.encoding import LatentMoments, mid_ranks, rank_moments

    rng = stream(0, "unit-forest-rank")
    n, p = 4000, 0.1
    flag = rng.random(n) < p
    x = rng.standard_normal(n) + 1.5 * flag
    u_x = (stats.rankdata(x) - 0.5) / n
    lo_f, hi_f = np.where(flag, 1 - p, 0.0), np.where(flag, 1.0, 1 - p)
    intervals = [(u_x, u_x), (lo_f, hi_f), (lo_f, hi_f)]
    z = np.column_stack([special.ndtri(u_x)]
                        + [special.ndtri(lo + (hi - lo) * rng.random(n)) for lo, hi in
                           intervals[1:]])
    g = np.column_stack([mid_ranks(lo, hi) - 0.5 for lo, hi in intervals])
    moments = LatentMoments(np.vstack([rank_moments(lo, hi) for lo, hi in intervals]),
                            g.T @ g / n)
    cut = special.ndtri(1 - p)
    both = {}
    for label, kw in (("sample", {}), ("rank", {"hermite": moments})):
        m = ForestCopula.fit(z, ["x", "a", "b"], policy=POLICY, rng=stream(1, "rank"), **kw)
        s = m.sample(20000, stream(2, "s"))
        both[label] = float(np.mean((s[:, 1] > cut) & (s[:, 2] > cut)))
        assert abs(np.mean(s[:, 1] > cut) - p) < 0.01             # marginal rate kept
        assert m.info["mixing_source"] == ("rank_moments" if kw else "sample_correlation")
    assert abs(both["rank"] - p) < 0.006 and both["rank"] > both["sample"] + 0.01


def test_plain_arf_without_whitening(mixture_z):
    m = ForestCopula.fit(mixture_z, ["a", "b", "c"], policy=POLICY, rng=stream(5, "plain"),
                         whiten=False, n_trees=4)
    np.testing.assert_array_equal(m.mixing, np.eye(3))
    assert m.info["whiten"] is False and m.n_trees == 4
    store = ArrayStore()
    back = joint_from_spec(m.to_spec(store, "p."), store)
    np.testing.assert_array_equal(back.sample(100, stream(1, "s")), m.sample(100, stream(1, "s")))


def test_from_spec_rejects_malformed_arrays(model):
    store = ArrayStore()
    spec = model.to_spec(store, "joint.")

    def broken(name: str, fn) -> None:
        arrays = store.as_dict()
        bad = dict(arrays)
        bad[spec.arrays[name]] = fn(arrays[spec.arrays[name]].copy())
        with pytest.raises(ValueError):
            ForestCopula.from_spec(spec, ArrayStore(bad))

    def child_points_back(a: np.ndarray) -> np.ndarray:
        inner = np.flatnonzero(a[:, 0] >= 0)
        a[inner[-1], 2] = 0
        return a

    def unknown_column(a: np.ndarray) -> np.ndarray:
        a[0, 0] = 99
        return a

    def negative_coverage(a: np.ndarray) -> np.ndarray:
        a[0] = -1.0
        return a

    def zero_scale(a: np.ndarray) -> np.ndarray:
        a[0, 0] = 0.0
        return a

    broken("nodes", child_points_back)
    broken("nodes", unknown_column)
    broken("leaf_coverage", negative_coverage)
    broken("leaf_scale", zero_scale)
    broken("marginal_quantiles", lambda a: a[:, ::-1].copy())
    broken("mixing", lambda a: np.zeros_like(a))


def test_logpdf_integrates_to_one():
    z = _mixture_z(1500, 2)[:, :2]
    m = ForestCopula.fit(z, ["a", "b"], policy=POLICY, rng=stream(2, "density"), n_trees=4)
    g = np.linspace(-6.5, 6.5, 261)
    xx, yy = np.meshgrid(g, g)
    dens = np.exp(m.logpdf(np.column_stack([xx.ravel(), yy.ravel()])))
    assert np.all(np.isfinite(dens))
    assert abs(dens.sum() * (g[1] - g[0]) ** 2 - 1.0) < 0.03


def test_truncnorm_fit_matches_moments():
    rng = stream(0, "tn")
    cases = [(-0.5, 0.7, 0.1, 0.4), (0.0, Z_LIMIT, 0.3, 1.2), (-1.0, 1.0, 0.0, 10.0),
             (-Z_LIMIT, Z_LIMIT, 0.2, 0.5), (2.0, Z_LIMIT, 0.0, 1.0), (-Z_LIMIT, -3.0, 0.0, 1.0)]
    for lo, hi, mu, sd in cases:
        k = 200_000
        full = np.full(k, 1.0)
        x = _tn_sample(lo * full, hi * full, mu * full, sd * full, rng.random(k))
        assert np.all((x >= lo) & (x <= hi))
        a, b = (lo - mu) / sd, (hi - mu) / sd
        assert abs(x.mean() - stats.truncnorm.mean(a, b, mu, sd)) < 0.01 * max(sd, 0.1)
        loc, scale = fit_truncnorm(np.array([lo]), np.array([hi]), np.array([x.mean()]),
                                   np.array([x.var()]))
        aa, bb = (lo - loc[0]) / scale[0], (hi - loc[0]) / scale[0]
        assert abs(stats.truncnorm.mean(aa, bb, loc[0], scale[0]) - x.mean()) < 1e-3 * x.std()
        assert abs(stats.truncnorm.var(aa, bb, loc[0], scale[0]) / x.var() - 1.0) < 1e-2
    # a box deep in a tail neither underflows nor leaves the box
    far = _tn_sample(np.full(100, 6.0), np.full(100, 6.5), np.zeros(100), np.full(100, 0.05),
                     rng.random(100))
    assert np.all(np.isfinite(far)) and np.all((far >= 6.0) & (far <= 6.5))


def test_auto_candidates_follow_builtin_plugins(monkeypatch):
    """joint="auto" only proposes kinds a fresh process can load (built-in plug-ins)."""
    import ectype.plugins as plugins
    from ectype.profiling.multivariate import CANDIDATES, auto_candidates

    others = tuple(m for m in plugins._BUILTIN if m != "ectype.models.forest")
    monkeypatch.setattr(plugins, "_BUILTIN", others)
    assert auto_candidates() == ("gaussian_copula", "gaussian_mixture_copula", "vine_copula",
                                 "chain_copula")
    monkeypatch.setattr(plugins, "_BUILTIN", (*others, "ectype.models.forest"))
    assert auto_candidates() == tuple(CANDIDATES)


def test_selection_accepts_the_forest_candidate():
    from ectype.profiling.multivariate import select_joint_by_targets

    rng = np.random.default_rng(1)
    n = 3000
    lab = rng.random(n) < 0.5
    xy = np.where(lab[:, None], rng.normal(-2.0, 0.5, (n, 2)), rng.normal(2.0, 0.5, (n, 2)))
    xy[:, 1] = np.where(lab, xy[:, 1], -xy[:, 1])
    z = special.ndtri((stats.rankdata(xy, axis=0) - 0.5) / n)
    kind, model, diags = select_joint_by_targets(
        z, ["x", "y"], lambda s: pl.DataFrame({"x": s[:, 0], "y": s[:, 1]}), [], {},
        seed=0, policy=POLICY, candidates=("forest_copula",), baseline="gaussian_copula")
    assert set(diags["models"]) == {"gaussian_copula", "forest_copula"}
    assert "calibration_passed" in diags["models"]["forest_copula"]
    assert kind in ("gaussian_copula", "forest_copula") and model.kind == kind


def test_runtime_and_size_are_bounded():
    import time

    rng = stream(0, "runtime")
    n, d = 6000, 12
    r = 0.5 * np.eye(d) + 0.5
    z = rng.standard_normal((n, d)) @ np.linalg.cholesky(r).T
    t0 = time.perf_counter()
    m = ForestCopula.fit(z, [f"c{j}" for j in range(d)], policy=POLICY, rng=rng)
    assert time.perf_counter() - t0 < 30.0
    assert m.n_leaves <= m.n_trees * n // leaf_min_for(POLICY)
    assert m.n_parameters < 2 * m.n_leaves * (1 + 2 * d) + d * 200 + d * d
    t0 = time.perf_counter()
    m.sample(20000, stream(1, "s"))
    assert time.perf_counter() - t0 < 5.0
    assert math.isfinite(float(m.logpdf(z[:100]).mean()))
