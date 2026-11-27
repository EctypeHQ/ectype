"""Statistical recovery for the chain copula (``models.chain``).

* a 2-component mixture whose components have opposite correlation signs: the chain
  reproduces the within-region correlations and beats the Gaussian copula on energy distance;
* XOR (``c = a xor b`` on binary columns, ``sign(y) = sign(x1 * x2)``): every pair is
  independent, so the Gaussian copula generates the parity at chance; the chain keeps it, in
  latent space (with and without the encoder's atoms) and on the benchmark suite's ``xor`` and
  ``mixture`` tables through the real encoder;
* a deterministic chain (``b = a`` + small noise, then ``c = b`` + small noise) is recovered
  as tightly as it is in the data, and a strong linear chain is not attenuated;
* rows that copy another column inside some leaves only (a ridge) stay on it, and rows that
  equal an earlier column exactly (a payment equal to the bill) come back within half a
  percent of it, through the real encoder (a copy is as exact as the quantile tables it is
  drawn through, not to the unit);
* fit time on a credit-sized latent table (24k rows x 30 columns) stays well inside budget.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import special, stats
from scipy.spatial.distance import cdist

from ectype.fingerprint.disclosure import POLICIES
from ectype.models.chain import ChainCopula
from ectype.models.copulas import GaussianCopula
from ectype.models.encoding import LatentAtoms, MixedEncoder
from ectype.rng import stream

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.synthetic_suite import SUITE  # noqa: E402

POLICY = POLICIES["standard"]


def _normal_scores(x: np.ndarray) -> np.ndarray:
    return special.ndtri((stats.rankdata(x, axis=0) - 0.5) / len(x))


def _energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    return float(2 * cdist(x, y).mean() - cdist(x, x).mean() - cdist(y, y).mean())


def _mixture_data(n: int, seed: int) -> np.ndarray:
    rng = stream(seed, "chain-mixture-data")
    lab = rng.random(n) < 0.5
    e = rng.standard_normal((n, 2))
    pos = e @ np.linalg.cholesky(np.array([[1, .8], [.8, 1]])).T - 1.6
    neg = e @ np.linalg.cholesky(np.array([[1, -.8], [-.8, 1]])).T + 1.6
    return _normal_scores(np.where(lab[:, None], pos, neg))


def _region_corr(z: np.ndarray) -> tuple[float, float]:
    lo = (z[:, 0] < 0) & (z[:, 1] < 0)
    hi = (z[:, 0] > 0) & (z[:, 1] > 0)
    return (float(np.corrcoef(z[lo].T)[0, 1]), float(np.corrcoef(z[hi].T)[0, 1]))


def _binary(bits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Frequency-interval encoding of a fair binary column (0 -> [0, .5), 1 -> [.5, 1))."""
    return special.ndtri((bits + rng.uniform(1e-6, 1 - 1e-6, bits.size)) / 2.0)


HALVES = LatentAtoms(np.array([[0.0, 0.5]]), np.array([[0.5, 1.0]]), True)


def _encode(df: pl.DataFrame, seed: int = 0) -> tuple[MixedEncoder, np.ndarray]:
    """What ``Profiler.fit`` does before the joint model: marginals, encoder, latent scores."""
    from ectype.io.values import column_to_values
    from ectype.profiling.structural import profile_structure
    from ectype.profiling.univariate import fit_categorical, fit_marginal
    from ectype.types import LogicalType

    cols = profile_structure(df, policy=POLICY)
    marginals = {}
    for c in cols:
        if c.logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            marginals[c.name] = fit_categorical(df[c.name], c, POLICY)
        else:
            v = column_to_values(df[c.name], c)
            marginals[c.name], _ = fit_marginal(v[~np.isnan(v)], c, POLICY,
                                                stream(seed, "marginal", c.name))
    enc = MixedEncoder.fit(df, cols, marginals, POLICY, stream(seed, "encoder"))
    return enc, enc.encode(df, stream(seed, "encode"))


@pytest.fixture(scope="module")
def mixture_fit():
    z = _mixture_data(4000, 0)
    test = _mixture_data(1500, 1)
    chain = ChainCopula.fit(z, ["a", "b"], policy=POLICY, rng=stream(0, "chain"))
    gc = GaussianCopula.fit(z, ["a", "b"], policy=POLICY)
    return z, test, chain, gc


def test_chain_reproduces_mixture_structure(mixture_fit):
    z, test, chain, gc = mixture_fit
    s_c = chain.sample(6000, stream(2, "chain"))
    s_gc = gc.sample(6000, stream(2, "gc"))
    real_lo, real_hi = _region_corr(z)
    c_lo, c_hi = _region_corr(s_c)
    assert real_lo > 0.3 and real_hi < -0.3                # opposite signs by construction
    assert abs(c_lo - real_lo) < 0.12 and abs(c_hi - real_hi) < 0.12
    ed_c = _energy_distance(s_c[:1500], test)
    ed_gc = _energy_distance(s_gc[:1500], test)
    ed_ref = _energy_distance(z[:1500], test)              # sampling-noise floor
    assert ed_c < 0.25 * ed_gc
    assert ed_c < ed_ref + 0.01


def test_chain_captures_xor_in_latent_space():
    rng = stream(0, "chain-xor")
    n = 6000
    a, b = rng.integers(0, 2, n), rng.integers(0, 2, n)
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    y = np.abs(rng.standard_normal(n)) * np.sign(x1 * x2)
    z = np.column_stack([_binary(a, rng), _binary(b, rng), _binary(a ^ b, rng),
                         _normal_scores(x1), _normal_scores(x2), _normal_scores(y)])
    cols = ["a", "b", "c", "x1", "x2", "y"]

    def parity(s: np.ndarray) -> tuple[float, float]:
        bits = s[:, :3] > 0
        return (float(np.mean(bits[:, 2] == (bits[:, 0] ^ bits[:, 1]))),
                float(np.mean(np.sign(s[:, 5]) == np.sign(s[:, 3] * s[:, 4]))))

    g_bits, g_sign = parity(GaussianCopula.fit(z, cols, policy=POLICY).sample(
        8000, stream(2, "g")))
    assert abs(g_bits - 0.5) < 0.05 and abs(g_sign - 0.5) < 0.05     # pairwise: chance
    atoms = {name: HALVES for name in ("a", "b", "c")}
    chain = ChainCopula.fit(z, cols, policy=POLICY, rng=stream(1, "chain-xor"), atoms=atoms)
    c_bits, c_sign = parity(chain.sample(8000, stream(2, "c")))
    assert c_bits > 0.995                                  # the atoms: an exact parity
    assert c_sign > 0.9
    # without the encoder's atoms the binary scores are just bimodal continuous columns
    plain = ChainCopula.fit(z, cols, policy=POLICY, rng=stream(1, "chain-xor"))
    p_bits, p_sign = parity(plain.sample(8000, stream(2, "c")))
    assert p_bits > 0.9 and p_sign > 0.9


def test_chain_recovers_the_suite_xor_table():
    df, _ = SUITE["xor"](6000, 0)
    enc, z = _encode(df)
    cols = list(enc.latent_columns)
    chain = ChainCopula.fit(z, cols, policy=POLICY, rng=stream(1, "joint"),
                            atoms=enc.latent_atoms)

    def parity(frame: pl.DataFrame) -> tuple[float, float]:
        bits = frame["c"].to_numpy() == (frame["a"].to_numpy() ^ frame["b"].to_numpy())
        sign = np.sign(frame["y"].to_numpy()) == np.sign(
            frame["x1"].to_numpy() * frame["x2"].to_numpy())
        return float(bits.mean()), float(sign.mean())

    c_bits, c_sign = parity(enc.decode(chain.sample(6000, stream(2, "s"))))
    g_bits, g_sign = parity(enc.decode(GaussianCopula.fit(
        z, cols, policy=POLICY, attenuation=enc.latent_attenuation).sample(
            6000, stream(2, "s"))))
    assert abs(g_bits - 0.5) < 0.05 and abs(g_sign - 0.5) < 0.05
    assert c_bits > 0.995 and c_sign > 0.88


def test_chain_recovers_the_suite_mixture_table():
    df, truth = SUITE["mixture"](8000, 0)
    hold, _ = SUITE["mixture"](2000, 1)
    enc, z = _encode(df)
    cols = list(enc.latent_columns)
    chain = ChainCopula.fit(z, cols, policy=POLICY, rng=stream(1, "joint"),
                            atoms=enc.latent_atoms)
    gc = GaussianCopula.fit(z, cols, policy=POLICY, attenuation=enc.latent_attenuation)
    syn = enc.decode(chain.sample(8000, stream(2, "s")))
    syn_g = enc.decode(gc.sample(8000, stream(2, "s")))

    def xy(frame: pl.DataFrame, n: int = 1500) -> np.ndarray:
        return frame.select(["x", "y"]).to_numpy()[:n]

    ed_c, ed_g = _energy_distance(xy(syn), xy(hold)), _energy_distance(xy(syn_g), xy(hold))
    assert ed_c < 0.25 * ed_g
    assert ed_c < _energy_distance(xy(df), xy(hold)) + 0.02
    # the three modes carry the right mass (nearest true mean), not just the right spread
    means = np.array(truth["means"])

    def mass(frame: pl.DataFrame) -> np.ndarray:
        d = cdist(frame.select(["x", "y"]).to_numpy(), means)
        return np.bincount(d.argmin(axis=1), minlength=3) / frame.height

    np.testing.assert_allclose(mass(syn), mass(df), atol=0.02)
    assert np.max(np.abs(mass(syn_g) - mass(df))) > 0.03    # the copula blurs the modes
    # the weakly informative categorical keeps its link to the mode
    for ch in truth["channel_categories"]:
        r = mass(df.filter(pl.col("channel") == ch))
        s = mass(syn.filter(pl.col("channel") == ch))
        np.testing.assert_allclose(s, r, atol=0.05)


def test_deterministic_chain_is_recovered_tightly():
    """``b = a`` + small noise and ``c = b`` + small noise, with a skewed ``a``."""
    rng = stream(0, "chain-deterministic")
    n = 6000
    a = rng.lognormal(0.0, 1.0, n)
    b = a + 0.02 * rng.standard_normal(n)
    c = b + 0.02 * rng.standard_normal(n)
    other = rng.standard_normal(n)
    z = _normal_scores(np.column_stack([a, other, b, c]))
    chain = ChainCopula.fit(z, ["a", "other", "b", "c"], policy=POLICY,
                            rng=stream(1, "chain-deterministic"))
    s = chain.sample(20000, stream(2, "s"))
    for i, j in ((0, 2), (2, 3), (0, 3)):
        real = np.abs(z[:, i] - z[:, j])
        syn = np.abs(s[:, i] - s[:, j])
        # as tight as the data: the typical and the 90th-percentile distance from the line
        assert np.median(syn) < 1.3 * np.median(real) + 0.005
        assert np.quantile(syn, 0.9) < 1.3 * np.quantile(real, 0.9) + 0.01
        assert stats.spearmanr(s[:, i], s[:, j]).statistic > 0.995
        assert abs(np.corrcoef(s[:, i], s[:, j])[0, 1] - np.corrcoef(z[:, i], z[:, j])[0, 1]
                   ) < 0.005
    assert abs(np.corrcoef(s[:, 0], s[:, 1])[0, 1]) < 0.05     # and nothing invented
    for j in range(4):
        assert stats.kstest(s[:10000, j], "norm").pvalue > 0.01


def test_chain_keeps_strong_linear_dependence():
    rng = stream(0, "chain-linear")
    n, d = 8000, 6
    x = np.empty((n, d))
    x[:, 0] = rng.standard_normal(n)
    for j in range(1, d):                                # AR(1) chain, rho = 0.9
        x[:, j] = 0.9 * x[:, j - 1] + np.sqrt(1 - 0.81) * rng.standard_normal(n)
    z = _normal_scores(x)
    chain = ChainCopula.fit(z, [f"c{j}" for j in range(d)], policy=POLICY,
                            rng=stream(1, "chain-linear"))
    s = chain.sample(n, stream(2, "s"))
    iu = np.triu_indices(d, 1)
    real, syn = np.corrcoef(z.T)[iu], np.corrcoef(s.T)[iu]
    assert np.max(np.abs(real - syn)) < 0.05
    rs = stats.spearmanr(z).statistic[iu]
    ss = stats.spearmanr(s).statistic[iu]
    assert np.max(np.abs(rs - ss)) < 0.05


def test_chain_keeps_a_partial_ridge():
    """Half of the rows copy an earlier column (which half depends on a flag), the others do
    not: the copies stay copies instead of being blurred into the rest."""
    rng = stream(0, "chain-ridge")
    n = 8000
    a = rng.standard_normal(n)
    flag = rng.integers(0, 2, n)
    b = np.where(flag == 1, a + 0.01 * rng.standard_normal(n),
                 0.3 * a + rng.standard_normal(n))
    z = np.column_stack([_normal_scores(a), _binary(flag, rng), _normal_scores(b)])
    chain = ChainCopula.fit(z, ["a", "flag", "b"], policy=POLICY, rng=stream(1, "chain-ridge"),
                            atoms={"flag": HALVES})
    s = chain.sample(20000, stream(2, "s"))

    def near(v: np.ndarray, f: int) -> float:
        """Share of the rows with this flag whose ``b`` rank is within 2% of the copy line."""
        rows = (v[:, 1] > 0) == bool(f)
        fit = np.polyfit(z[flag == 1, 0], z[flag == 1, 2], 1)        # the ridge, from the data
        return float(np.mean(np.abs(v[rows, 2] - np.polyval(fit, v[rows, 0])) < 0.05))

    assert near(z, 1) > 0.8 and near(z, 0) < 0.1
    assert near(s, 1) > 0.9 * near(z, 1)
    assert near(s, 0) < near(z, 0) + 0.03


def test_chain_keeps_copies_through_the_encoder():
    """A third of the payments equal the bill, more often for one segment; zero-inflated,
    integer amounts. The chain returns as many payments within half a percent of the bill
    (through the two marginals' quantile tables, so not all of them to the unit); the
    Gaussian copula returns almost none."""
    rng = np.random.default_rng(5)
    n = 8000
    seg = rng.choice(["duly", "revolving"], n, p=[0.4, 0.6])
    bill = np.round(rng.lognormal(8.0, 1.0, n))
    full = rng.random(n) < np.where(seg == "duly", 0.7, 0.08)
    part = np.round(bill * rng.uniform(0.02, 0.6, n))
    paid = np.where(full, bill, np.where(rng.random(n) < 0.15, 0.0, part))
    df = pl.DataFrame({"seg": seg, "bill": bill.astype(np.int64), "paid": paid.astype(np.int64)})
    enc, z = _encode(df)
    cols = list(enc.latent_columns)
    chain = ChainCopula.fit(z, cols, policy=POLICY, rng=stream(1, "joint"),
                            atoms=enc.latent_atoms, values=enc.latent_values)
    # one ridge between the two amounts (the later one in the order copies the earlier)
    owner = int(np.flatnonzero(np.diff(chain.ridge_offsets))[0])
    assert chain.ridge_col.size == 1
    assert {cols[owner], cols[int(chain.ridge_col[0])]} == {"bill", "paid"}
    syn = enc.decode(chain.sample(20000, stream(2, "s")))
    gau = enc.decode(GaussianCopula.fit(z, cols, policy=POLICY,
                                        attenuation=enc.latent_attenuation).sample(
                                            20000, stream(2, "s")))

    def close(frame: pl.DataFrame, segment: str) -> float:
        f = frame.filter((pl.col("seg") == segment) & (pl.col("bill") > 0))
        return float(((f["paid"] - f["bill"]).abs() <= 0.005 * f["bill"]).mean())

    for segment, want in (("duly", 0.7), ("revolving", 0.08)):
        assert abs(close(df, segment) - want) < 0.03
        assert abs(close(syn, segment) - close(df, segment)) < 0.05
        assert close(gau, segment) < 0.03
    assert abs((syn["paid"] == 0).mean() - (df["paid"] == 0).mean()) < 0.02
    assert abs(stats.spearmanr(syn["bill"], syn["paid"]).statistic
               - stats.spearmanr(df["bill"], df["paid"]).statistic) < 0.05


@pytest.mark.slow
def test_fit_time_on_a_credit_sized_table():
    rng = stream(0, "chain-runtime")
    n, d = 24_000, 30
    r = np.full((d, d), 0.3)
    r[:10, :10] = 0.8
    np.fill_diagonal(r, 1.0)
    z = rng.standard_normal((n, d)) @ np.linalg.cholesky(r).T
    z[:, -5:] = np.where(z[:, -5:] > 1.0, z[:, -5:], -z[:, -5:])   # non-Gaussian structure
    z = _normal_scores(z)
    t0 = time.perf_counter()
    m = ChainCopula.fit(z, [f"c{j}" for j in range(d)], policy=POLICY, rng=rng)
    elapsed = time.perf_counter() - t0
    assert elapsed < 90.0, f"chain fit took {elapsed:.1f}s"
    t0 = time.perf_counter()
    m.sample(n, stream(1, "s"))
    assert time.perf_counter() - t0 < 5.0
