"""Statistical recovery for the forest-partitioned copula (``models.forest``).

* a 2-component mixture whose components have opposite correlation signs: the forest copula
  reproduces the within-region correlations and beats the Gaussian copula on energy distance
  and on held-out likelihood;
* XOR (``c = a xor b`` on binary columns, ``sign(y) = sign(x1 * x2)``): every pair is
  independent, so the Gaussian copula generates the parity at chance; the forest keeps it,
  in latent space and end to end through ``Profiler(joint="forest_copula")``;
* strong linear chains (latent correlations up to 0.9) are not attenuated;
* fit time on a credit-sized latent table (24k rows x 30 columns) stays well inside budget.
"""

from __future__ import annotations

import time

import numpy as np
import polars as pl
import pytest
from scipy import special, stats
from scipy.spatial.distance import cdist

from ectype.fingerprint.disclosure import POLICIES
from ectype.models.copulas import GaussianCopula
from ectype.models.forest import ForestCopula
from ectype.rng import stream

POLICY = POLICIES["standard"]


def _normal_scores(x: np.ndarray) -> np.ndarray:
    return special.ndtri((stats.rankdata(x, axis=0) - 0.5) / len(x))


def _energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    return float(2 * cdist(x, y).mean() - cdist(x, x).mean() - cdist(y, y).mean())


def _mixture_data(n: int, seed: int) -> np.ndarray:
    rng = stream(seed, "forest-mixture-data")
    lab = rng.random(n) < 0.5
    e = rng.standard_normal((n, 2))
    pos = e @ np.linalg.cholesky(np.array([[1, .8], [.8, 1]])).T - 1.6
    neg = e @ np.linalg.cholesky(np.array([[1, -.8], [-.8, 1]])).T + 1.6
    return _normal_scores(np.where(lab[:, None], pos, neg))


def _region_corr(z: np.ndarray) -> tuple[float, float]:
    lo = (z[:, 0] < 0) & (z[:, 1] < 0)
    hi = (z[:, 0] > 0) & (z[:, 1] > 0)
    return (float(np.corrcoef(z[lo].T)[0, 1]), float(np.corrcoef(z[hi].T)[0, 1]))


def _jitter_binary(bits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Frequency-interval encoding of a fair binary column (0 -> [0, .5), 1 -> [.5, 1))."""
    return special.ndtri((bits + rng.random(bits.size)) / 2.0)


@pytest.fixture(scope="module")
def mixture_fit():
    z = _mixture_data(4000, 0)
    test = _mixture_data(1500, 1)
    forest = ForestCopula.fit(z, ["a", "b"], policy=POLICY, rng=stream(0, "forest"))
    gc = GaussianCopula.fit(z, ["a", "b"], policy=POLICY)
    return z, test, forest, gc


def test_forest_reproduces_mixture_structure(mixture_fit):
    z, test, forest, gc = mixture_fit
    s_f = forest.sample(6000, stream(2, "forest"))
    s_gc = gc.sample(6000, stream(2, "gc"))
    real_lo, real_hi = _region_corr(z)
    f_lo, f_hi = _region_corr(s_f)
    assert real_lo > 0.3 and real_hi < -0.3                # opposite signs by construction
    assert abs(f_lo - real_lo) < 0.12 and abs(f_hi - real_hi) < 0.12
    ed_f = _energy_distance(s_f[:1500], test)
    ed_gc = _energy_distance(s_gc[:1500], test)
    ed_ref = _energy_distance(z[:1500], test)              # sampling-noise floor
    assert ed_f < 0.25 * ed_gc
    assert ed_f < ed_ref + 0.01


def test_forest_beats_gaussian_on_heldout_likelihood(mixture_fit):
    from ectype.profiling.multivariate import gaussian_copula_logpdf

    _, test, forest, gc = mixture_fit
    assert forest.logpdf(test).mean() > gaussian_copula_logpdf(gc, test).mean() + 0.2


def test_forest_captures_xor_in_latent_space():
    rng = stream(0, "forest-xor")
    n = 6000
    a, b = rng.integers(0, 2, n), rng.integers(0, 2, n)
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    y = np.abs(rng.standard_normal(n)) * np.sign(x1 * x2)
    z = np.column_stack([_jitter_binary(a, rng), _jitter_binary(b, rng),
                         _jitter_binary(a ^ b, rng), _normal_scores(x1), _normal_scores(x2),
                         _normal_scores(y)])
    cols = ["a", "b", "c", "x1", "x2", "y"]
    forest = ForestCopula.fit(z, cols, policy=POLICY, rng=stream(1, "forest-xor"))
    gc = GaussianCopula.fit(z, cols, policy=POLICY)

    def parity(s: np.ndarray) -> tuple[float, float]:
        bits = s[:, :3] > 0
        return (float(np.mean(bits[:, 2] == (bits[:, 0] ^ bits[:, 1]))),
                float(np.mean(np.sign(s[:, 5]) == np.sign(s[:, 3] * s[:, 4]))))

    f_bits, f_sign = parity(forest.sample(8000, stream(2, "f")))
    g_bits, g_sign = parity(gc.sample(8000, stream(2, "g")))
    assert abs(g_bits - 0.5) < 0.05 and abs(g_sign - 0.5) < 0.05     # pairwise: chance
    assert f_bits > 0.72
    assert f_sign > 0.7


def test_forest_xor_end_to_end():
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler

    rng = np.random.default_rng(3)
    n = 4000
    a, b = rng.random(n) < 0.5, rng.random(n) < 0.5
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    df = pl.DataFrame({"a": a, "b": b, "c": a ^ b, "x1": x1, "x2": x2,
                       "y": np.abs(rng.standard_normal(n)) * np.sign(x1 * x2)})
    def parity(joint: str) -> tuple[float, float]:
        fp = Profiler(seed=1, joint=joint).fit(df)
        syn = Generator(fp).generate(n, seed=2)
        bits = syn["c"].to_numpy() == (syn["a"].to_numpy() ^ syn["b"].to_numpy())
        sign = (np.sign(syn["y"].to_numpy())
                == np.sign(syn["x1"].to_numpy() * syn["x2"].to_numpy()))
        return float(bits.mean()), float(sign.mean())

    f_bits, f_sign = parity("forest_copula")
    g_bits, g_sign = parity("gaussian_copula")
    assert abs(g_bits - 0.5) < 0.05 and abs(g_sign - 0.5) < 0.05     # pairwise: chance
    assert f_bits > 0.65 and f_sign > 0.65


def test_forest_keeps_strong_linear_dependence():
    rng = stream(0, "forest-chain")
    n, d = 8000, 6
    x = np.empty((n, d))
    x[:, 0] = rng.standard_normal(n)
    for j in range(1, d):                                # AR(1) chain, rho = 0.9
        x[:, j] = 0.9 * x[:, j - 1] + np.sqrt(1 - 0.81) * rng.standard_normal(n)
    z = _normal_scores(x)
    forest = ForestCopula.fit(z, [f"c{j}" for j in range(d)], policy=POLICY,
                              rng=stream(1, "forest-chain"))
    s = forest.sample(n, stream(2, "s"))
    iu = np.triu_indices(d, 1)
    real, syn = np.corrcoef(z.T)[iu], np.corrcoef(s.T)[iu]
    assert np.max(np.abs(real - syn)) < 0.05
    rs = stats.spearmanr(z).statistic[iu]
    ss = stats.spearmanr(s).statistic[iu]
    assert np.max(np.abs(rs - ss)) < 0.05


def test_fit_time_on_a_credit_sized_table():
    rng = stream(0, "forest-runtime")
    n, d = 24_000, 30
    r = np.full((d, d), 0.3)
    r[:10, :10] = 0.8
    np.fill_diagonal(r, 1.0)
    z = rng.standard_normal((n, d)) @ np.linalg.cholesky(r).T
    z[:, -5:] = np.where(z[:, -5:] > 1.0, z[:, -5:], -z[:, -5:])   # non-Gaussian structure
    z = _normal_scores(z)
    t0 = time.perf_counter()
    m = ForestCopula.fit(z, [f"c{j}" for j in range(d)], policy=POLICY, rng=rng)
    elapsed = time.perf_counter() - t0
    assert elapsed < 90.0, f"forest fit took {elapsed:.1f}s"
    t0 = time.perf_counter()
    m.sample(n, stream(1, "s"))
    assert time.perf_counter() - t0 < 5.0
