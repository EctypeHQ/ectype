"""Statistical recovery for the richer joint models (M23/M24) and the escalation rule.

* a 2-component mixture whose components have opposite correlation signs: the Gaussian
  mixture copula reproduces the within-region correlations and beats the Gaussian copula on
  energy distance;
* a Clayton copula (lower-tail dependence): a one-pair vine recovers tau and the lower tail;
* XOR: ``screen_interactions`` flags the triple;
* ``recommend_joint`` escalates only when a richer model is clearly better.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import special, stats
from scipy.spatial.distance import cdist

from ectype.fingerprint.disclosure import POLICIES
from ectype.models.copulas import GaussianCopula
from ectype.models.mixtures import GaussianMixtureCopula
from ectype.models.vines import VineCopula
from ectype.profiling.multivariate import recommend_joint, screen_interactions
from ectype.rng import stream

POLICY = POLICIES["standard"]


def _normal_scores(x: np.ndarray) -> np.ndarray:
    return special.ndtri((stats.rankdata(x, axis=0) - 0.5) / len(x))


def _energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    return float(2 * cdist(x, y).mean() - cdist(x, x).mean() - cdist(y, y).mean())


def _mixture_data(n: int, seed: int) -> np.ndarray:
    rng = stream(seed, "mixture-data")
    lab = rng.random(n) < 0.5
    e = rng.standard_normal((n, 2))
    pos = e @ np.linalg.cholesky(np.array([[1, .8], [.8, 1]])).T - 1.6
    neg = e @ np.linalg.cholesky(np.array([[1, -.8], [-.8, 1]])).T + 1.6
    return _normal_scores(np.where(lab[:, None], pos, neg))


def _region_corr(z: np.ndarray) -> tuple[float, float]:
    lo = (z[:, 0] < 0) & (z[:, 1] < 0)
    hi = (z[:, 0] > 0) & (z[:, 1] > 0)
    return (float(np.corrcoef(z[lo].T)[0, 1]), float(np.corrcoef(z[hi].T)[0, 1]))


def _clayton_z(n: int, theta: float, seed: int) -> np.ndarray:
    rng = stream(seed, "clayton-data")
    v = rng.gamma(1.0 / theta, 1.0, n)
    e = rng.exponential(size=(n, 2))
    return special.ndtri((1.0 + e / v[:, None]) ** (-1.0 / theta))


@pytest.fixture(scope="module")
def mixture_fit():
    z = _mixture_data(4000, 0)
    test = _mixture_data(1500, 1)
    gmc = GaussianMixtureCopula.fit(z, ["a", "b"], policy=POLICY, rng=stream(0, "gmc"))
    gc = GaussianCopula.fit(z, ["a", "b"], policy=POLICY)
    return z, test, gmc, gc


def test_mixture_reproduces_component_structure(mixture_fit):
    z, test, gmc, gc = mixture_fit
    s_mix = gmc.sample(6000, stream(2, "mix"))
    s_gc = gc.sample(6000, stream(2, "gc"))
    real_lo, real_hi = _region_corr(z)
    mix_lo, mix_hi = _region_corr(s_mix)
    gc_lo, gc_hi = _region_corr(s_gc)
    assert real_lo > 0.3 and real_hi < -0.3            # opposite signs by construction
    assert abs(mix_lo - real_lo) < 0.1 and abs(mix_hi - real_hi) < 0.1
    assert abs(gc_lo - real_lo) > 0.3 and abs(gc_hi - real_hi) > 0.3
    assert gmc.n_components >= 2

    ed_mix = _energy_distance(s_mix[:1500], test)
    ed_gc = _energy_distance(s_gc[:1500], test)
    ed_ref = _energy_distance(z[:1500], test)          # sampling-noise floor
    assert ed_mix < 0.5 * ed_gc
    assert ed_mix < ed_ref + 0.01


def test_mixture_beats_gaussian_on_heldout_likelihood(mixture_fit):
    from ectype.profiling.multivariate import gaussian_copula_logpdf
    _, test, gmc, gc = mixture_fit
    assert gmc.logpdf(test).mean() > gaussian_copula_logpdf(gc, test).mean() + 0.2


def test_vine_recovers_clayton_tau_and_lower_tail():
    theta, q = 3.0, 0.05
    z = _clayton_z(3000, theta, 0)
    vine = VineCopula.fit(z, ["x", "y"], policy=POLICY, rng=stream(0, "vine"))
    gc = GaussianCopula.fit(z, ["x", "y"], policy=POLICY)
    assert len(vine.edges) == 1
    edge = vine.edges[0]
    assert edge.pair.family == "clayton" and edge.pair.rotation == 0
    true_tau = theta / (theta + 2)
    assert abs(edge.pair.tau - true_tau) < 0.05

    s_vine = vine.sample(20000, stream(1, "vine"))
    s_gc = gc.sample(20000, stream(1, "gc"))
    assert abs(stats.kendalltau(s_vine[:, 0], s_vine[:, 1]).statistic - true_tau) < 0.05
    true_tail = (2 * q ** -theta - 1) ** (-1 / theta) / q   # P(V < q | U < q)

    def tail(s: np.ndarray) -> float:
        u = special.ndtr(s)
        return float(np.mean((u[:, 0] < q) & (u[:, 1] < q)) / q)

    assert abs(tail(s_vine) - true_tail) < 0.08
    assert abs(tail(s_vine) - true_tail) < 0.5 * abs(tail(s_gc) - true_tail)


def test_screen_interactions_flags_xor():
    rng = stream(0, "xor")
    n = 3000
    a, b = rng.integers(0, 2, n), rng.integers(0, 2, n)
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    values = np.column_stack([a, b, a ^ b, rng.standard_normal((n, 2)), x, y,
                              x + y + 0.3 * rng.standard_normal(n)]).astype(float)
    cols = ["a", "b", "c", "n1", "n2", "x", "y", "s"]
    found = screen_interactions(values, cols, POLICY, seed=0)
    assert [sorted(f["columns"]) for f in found] == [["a", "b", "c"]]
    top = found[0]
    assert top["interaction_information"] > 0.6           # ~ log 2
    assert top["conditional_mutual_information"]["a,b|c"] > 0.6
    assert all(abs(v) < 0.01 for v in top["mutual_information"].values())


def test_recommend_joint_escalation_rule():
    rng = stream(0, "gauss")
    r = np.array([[1, .5, .3], [.5, 1, .2], [.3, .2, 1]])
    z = rng.standard_normal((3000, 3)) @ np.linalg.cholesky(r).T
    kind, diags = recommend_joint(z, ["a", "b", "c"], seed=0)
    assert kind == "gaussian_copula"
    assert not any(m.get("eligible") for m in diags["models"].values())

    kind, diags = recommend_joint(_mixture_data(3000, 3), ["a", "b"], seed=0)
    assert kind == "gaussian_mixture_copula"
    assert diags["models"][kind]["improvement"] > diags["models"][kind]["threshold"]

    kind, _ = recommend_joint(_clayton_z(3000, 3.0, 4), ["a", "b"], seed=0)
    assert kind == "vine_copula"
