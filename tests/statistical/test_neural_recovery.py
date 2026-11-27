"""Statistical recovery for the pure-NumPy latent VAE (M31).

A ring (in normal-score space) has near-zero linear correlation, so a Gaussian copula reduces
to independence; the VAE must reproduce the hole and beat it on energy distance against an
independent test sample. The approximate (IWAE) ``logpdf`` must also favour the VAE on held-out
rows, so ``recommend_joint``-style comparisons are meaningful.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import special, stats
from scipy.spatial.distance import cdist

from ectype.fingerprint.disclosure import POLICIES
from ectype.models.copulas import GaussianCopula
from ectype.models.neural import LatentVAE
from ectype.profiling.multivariate import gaussian_copula_logpdf
from ectype.rng import stream

POLICY = POLICIES["standard"]


def _normal_scores(x: np.ndarray) -> np.ndarray:
    return special.ndtri((stats.rankdata(x, axis=0) - 0.5) / len(x))


def _ring(n: int, seed: int) -> np.ndarray:
    rng = stream(seed, "ring-data")
    t = rng.random(n) * 2 * np.pi
    r = 1.0 + 0.1 * rng.standard_normal(n)
    return _normal_scores(np.column_stack([r * np.cos(t), r * np.sin(t)]))


def _energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    return float(2 * cdist(x, y).mean() - cdist(x, x).mean() - cdist(y, y).mean())


@pytest.fixture(scope="module")
def ring_fit():
    z, test = _ring(3000, 0), _ring(1500, 1)
    vae = LatentVAE.fit(z, ["x", "y"], policy=POLICY, rng=stream(0, "vae"), max_epochs=300,
                        time_limit=30.0)
    gc = GaussianCopula.fit(z, ["x", "y"], policy=POLICY)
    return z, test, vae, gc


def test_vae_beats_gaussian_copula_on_ring(ring_fit):
    z, test, vae, gc = ring_fit
    s_vae = vae.sample(1500, stream(2, "vae"))
    s_gc = gc.sample(1500, stream(2, "gc"))
    ed_vae = _energy_distance(s_vae, test)
    ed_gc = _energy_distance(s_gc, test)
    ed_floor = _energy_distance(_ring(1500, 5), test)   # sampling-noise floor
    print(f"\nring energy distance: vae={ed_vae:.5f} gaussian_copula={ed_gc:.5f} "
          f"real-vs-real={ed_floor:.5f}  training={vae.training}")
    assert ed_vae < 0.5 * ed_gc
    # the hole: the real ring has almost no mass near the origin
    def hole(a: np.ndarray) -> float:
        return float(np.mean(np.hypot(a[:, 0], a[:, 1]) < 0.4))
    print(f"mass within r<0.4: real={hole(test):.3f} vae={hole(s_vae):.3f} "
          f"gc={hole(s_gc):.3f}")
    assert hole(s_vae) < 0.5 * hole(s_gc)


def test_vae_margins_exact_on_ring(ring_fit):
    _, _, vae, _ = ring_fit
    s = vae.sample(20_000, stream(3, "vae"))
    for j in range(2):
        assert stats.kstest(s[:, j], "norm").statistic < 0.02


def test_vae_approximate_logpdf_prefers_vae(ring_fit):
    _, test, vae, gc = ring_fit
    ll_vae = float(np.mean(vae.logpdf(test)))
    ll_gc = float(np.mean(gaussian_copula_logpdf(gc, test)))
    print(f"\nheld-out mean log density: vae(IWAE approx)={ll_vae:.4f} gc={ll_gc:.4f}")
    assert ll_vae > ll_gc + 0.1
