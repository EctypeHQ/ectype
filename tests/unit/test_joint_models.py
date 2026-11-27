"""Unit tests for the mixture and vine joint models (M23/M24)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy import integrate, special, stats

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import POLICIES
from ectype.models.base import JOINTS, joint_from_spec
from ectype.models.mixtures import GaussianMixtureCopula
from ectype.models.vines import (
    PairCopula,
    VineCopula,
    fit_pair,
    pair_lower_tail,
)
from ectype.rng import stream

POLICY = POLICIES["standard"]


def _mixture_z(n: int = 2000, seed: int = 0) -> np.ndarray:
    rng = stream(seed, "unit-mixture")
    lab = rng.random(n) < 0.5
    e = rng.standard_normal((n, 3))
    c1 = np.linalg.cholesky(np.array([[1, .7, .2], [.7, 1, .1], [.2, .1, 1]]))
    c2 = np.linalg.cholesky(np.array([[1, -.7, 0], [-.7, 1, .3], [0, .3, 1]]))
    x = np.where(lab[:, None], e @ c1.T - 1.5, e @ c2.T + 1.5)
    return special.ndtri((stats.rankdata(x, axis=0) - 0.5) / n)


def _clayton_z(n: int, theta: float, seed: int) -> np.ndarray:
    rng = stream(seed, "unit-clayton")
    v = rng.gamma(1.0 / theta, 1.0, n)
    e = rng.exponential(size=(n, 2))
    return special.ndtri((1.0 + e / v[:, None]) ** (-1.0 / theta))


@pytest.fixture(scope="module")
def mixture_z() -> np.ndarray:
    return _mixture_z()


@pytest.fixture(scope="module")
def models(mixture_z):
    cols = ["a", "b", "c"]
    return {
        "gmc": GaussianMixtureCopula.fit(mixture_z, cols, policy=POLICY, rng=stream(1, "gmc")),
        "vine": VineCopula.fit(mixture_z, cols, policy=POLICY, rng=stream(1, "vine")),
    }


def test_registered():
    assert JOINTS.get("gaussian_mixture_copula") is GaussianMixtureCopula
    assert JOINTS.get("vine_copula") is VineCopula


@pytest.mark.parametrize("name", ["gmc", "vine"])
def test_spec_round_trip(models, name):
    model = models[name]
    store = ArrayStore()
    spec = model.to_spec(store, "joint.")
    json.dumps(spec.model_dump())                      # params must be JSON
    back = joint_from_spec(spec, store)
    assert type(back) is type(model)
    assert back.columns == model.columns
    assert back.n_parameters == model.n_parameters
    a = model.sample(500, stream(3, "s"))
    b = back.sample(500, stream(3, "s"))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", ["gmc", "vine"])
def test_output_marginals_standard_normal(models, name):
    s = models[name].sample(5000, stream(4, name))
    assert s.shape == (5000, 3)
    assert np.all(np.isfinite(s))
    for j in range(3):
        assert stats.kstest(s[:, j], "norm").pvalue > 0.01


@pytest.mark.parametrize("cls", [GaussianMixtureCopula, VineCopula])
def test_determinism(mixture_z, cls):
    cols = ["a", "b", "c"]
    m1 = cls.fit(mixture_z, cols, policy=POLICY, rng=stream(7, "fit"))
    m2 = cls.fit(mixture_z, cols, policy=POLICY, rng=stream(7, "fit"))
    s1, s2 = ArrayStore(), ArrayStore()
    sp1, sp2 = m1.to_spec(s1, "j."), m2.to_spec(s2, "j.")
    assert sp1 == sp2
    for k, v in s1.as_dict().items():
        np.testing.assert_array_equal(v, s2.as_dict()[k])
    np.testing.assert_array_equal(m1.sample(300, stream(8, "x")), m2.sample(300, stream(8, "x")))


def test_mixture_accepts_attenuation_and_drops_small_components():
    rng = stream(0, "small")
    z = rng.standard_normal((400, 2))
    z[:4] = 6.0                                     # a tiny, far-away cluster
    m = GaussianMixtureCopula.fit(z, ["a", "b"], policy=POLICY, rng=stream(1, "x"),
                                  attenuation=np.ones(2), n_components=3)
    assert np.all(m.weights * 400 >= POLICY.min_category_support)


def test_mixture_logpdf_integrates_to_one():
    m = GaussianMixtureCopula.fit(_mixture_z(1500)[:, :2], ["a", "b"], policy=POLICY,
                                  rng=stream(2, "x"))
    g = np.linspace(-6, 6, 97)
    xx, yy = np.meshgrid(g, g)
    dens = np.exp(m.logpdf(np.column_stack([xx.ravel(), yy.ravel()])))
    assert abs(dens.sum() * (g[1] - g[0]) ** 2 - 1.0) < 0.02


def test_vine_logpdf_integrates_to_one():
    z = _clayton_z(1500, 2.0, 1)
    m = VineCopula.fit(z, ["a", "b"], policy=POLICY)
    g = np.linspace(-7, 7, 281)
    xx, yy = np.meshgrid(g, g)
    dens = np.exp(m.logpdf(np.column_stack([xx.ravel(), yy.ravel()])))
    assert abs(dens.sum() * (g[1] - g[0]) ** 2 - 1.0) < 0.01


def test_vine_edge_cases():
    z = stream(0, "e").standard_normal((200, 1))
    m = VineCopula.fit(z, ["a"], policy=POLICY)
    assert m.edges == [] and m.sample(10, stream(1, "s")).shape == (10, 1)
    z = stream(0, "e").standard_normal((300, 5))
    m1 = VineCopula.fit(z, list("abcde"), policy=POLICY, trunc_level=1)
    assert len(m1.edges) == 4 and all(e.tree == 1 for e in m1.edges)
    m4 = VineCopula.fit(z, list("abcde"), policy=POLICY, trunc_level=4, indep_level=None)
    assert len(m4.edges) == 10


PAIR_CASES = [("gaussian", 0, 0.6, 0.0), ("gaussian", 0, -0.7, 0.0),
              ("student_t", 0, 0.5, 4.0), ("student_t", 0, -0.3, 8.0),
              ("frank", 0, 5.0, 0.0), ("frank", 0, -5.0, 0.0),
              ("independence", 0, 0.0, 0.0)]
PAIR_CASES += [(f, r, th, 0.0) for f, th in (("clayton", 3.0), ("gumbel", 2.5))
               for r in (0, 90, 180, 270)]


@pytest.mark.parametrize("fam,rot,p1,p2", PAIR_CASES)
def test_h_function_inverse_consistency(fam, rot, p1, p2):
    pc = PairCopula(fam, rot, p1, p2)
    rng = stream(0, "h", fam, rot)
    u, v = rng.uniform(0.001, 0.999, 500), rng.uniform(0.001, 0.999, 500)
    np.testing.assert_allclose(pc.h1(pc.hinv1(u, v), v), u, atol=1e-7)
    np.testing.assert_allclose(pc.h2(pc.hinv2(v, u), u), v, atol=1e-7)
    # the forward-then-inverse direction is only identifiable where h is not within
    # floating-point/clipping distance of 0 or 1
    h1, h2 = pc.h1(u, v), pc.h2(v, u)
    assert np.all((h1 >= 0) & (h1 <= 1) & (h2 >= 0) & (h2 <= 1))
    ok1 = (h1 > 1e-9) & (h1 < 1 - 1e-9)
    ok2 = (h2 > 1e-9) & (h2 < 1 - 1e-9)
    assert ok1.mean() > 0.9 and ok2.mean() > 0.9
    np.testing.assert_allclose(pc.hinv1(h1, v)[ok1], u[ok1], atol=1e-6)
    np.testing.assert_allclose(pc.hinv2(h2, u)[ok2], v[ok2], atol=1e-6)


@pytest.mark.parametrize("fam,rot,p1,p2", PAIR_CASES)
def test_h_function_matches_density(fam, rot, p1, p2):
    """h(u|v) = int_0^u c(s, v) ds and h2(v|u) = int_0^v c(u, s) ds."""
    pc = PairCopula(fam, rot, p1, p2)
    for ui, vi in ((0.3, 0.7), (0.8, 0.2)):
        i1 = integrate.quad(lambda s: math.exp(pc.logc(np.array([s]), np.array([vi]))[0]),
                            1e-12, ui, limit=200)[0]
        i2 = integrate.quad(lambda s: math.exp(pc.logc(np.array([ui]), np.array([s]))[0]),
                            1e-12, vi, limit=200)[0]
        assert abs(i1 - pc.h1(np.array([ui]), np.array([vi]))[0]) < 1e-5
        assert abs(i2 - pc.h2(np.array([vi]), np.array([ui]))[0]) < 1e-5


def test_fit_pair_selects_clayton_and_tau():
    z = _clayton_z(2000, 3.0, 2)
    u = special.ndtr(z)
    pc = fit_pair(u[:, 0], u[:, 1])
    assert (pc.family, pc.rotation) == ("clayton", 0)
    assert abs(pc.tau - 0.6) < 0.05
    assert pair_lower_tail(pc.family, pc.rotation, pc.p1) > 0.6
    # reflected data -> survival (180-degree) rotation; negated -> 90/270
    assert fit_pair(1 - u[:, 0], 1 - u[:, 1]).rotation == 180
    assert fit_pair(1 - u[:, 0], u[:, 1]).rotation in (90, 270)


def test_vine_independent_data_is_sparse():
    z = stream(5, "ind").standard_normal((1000, 4))
    m = VineCopula.fit(z, list("abcd"), policy=POLICY)
    assert sum(e.pair.family != "independence" for e in m.edges) <= 1
