"""Gaussian copula recovery on mixed-type data generated from a known Gaussian copula.

Columns: normal, gamma, poisson, a 4-level categorical (latent order differs from the label
sort order, so the data-informed category ordering has to find it), and a boolean with ~10%
MAR missingness driven by the normal column.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import special, stats

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import POLICIES
from ectype.fingerprint.schema import ColumnSchema
from ectype.io.values import column_to_values
from ectype.models.base import MarginalModel, joint_from_spec
from ectype.models.copulas import GaussianCopula, IndependentJoint
from ectype.models.encoding import MixedEncoder
from ectype.rng import stream
from ectype.types import LogicalType

univariate = pytest.importorskip("ectype.profiling.univariate")

POLICY = POLICIES["standard"]
N = 5000
TRUE_R = np.array([
    [1.0, 0.6, 0.4, 0.5, 0.3],
    [0.6, 1.0, 0.3, 0.2, 0.1],
    [0.4, 0.3, 1.0, 0.2, 0.0],
    [0.5, 0.2, 0.2, 1.0, 0.2],
    [0.3, 0.1, 0.0, 0.2, 1.0],
])
CAT_LATENT_ORDER = ["delta", "bravo", "alpha", "charlie"]   # low -> high latent score
CAT_PROBS = [0.4, 0.3, 0.2, 0.1]


def _make_data(seed: int) -> pl.DataFrame:
    rng = stream(seed, "copula-recovery")
    z = rng.standard_normal((N, 5)) @ np.linalg.cholesky(TRUE_R).T
    u = special.ndtr(z)
    x = 10 + 2 * z[:, 0]
    g = stats.gamma.ppf(u[:, 1], a=2.0, scale=1.5)
    p = stats.poisson.ppf(u[:, 2], 3.0)
    cat = np.array(CAT_LATENT_ORDER)[np.searchsorted(np.cumsum(CAT_PROBS), u[:, 3])]
    flag = u[:, 4] > 0.6
    # MAR: flag is missing with prob 0.2 when x is above its median, else never (~10% overall)
    miss = (x > np.median(x)) & (rng.random(N) < 0.2)
    return pl.DataFrame({
        "x": x, "g": g, "p": pl.Series(p.astype(np.int64)), "cat": cat,
        "flag": pl.Series([None if m else bool(f) for m, f in zip(miss, flag)],
                          dtype=pl.Boolean),
    })


def _schema(df: pl.DataFrame) -> list[ColumnSchema]:
    types = {"x": LogicalType.CONTINUOUS, "g": LogicalType.CONTINUOUS,
             "p": LogicalType.DISCRETE, "cat": LogicalType.CATEGORICAL,
             "flag": LogicalType.BOOLEAN}
    return [ColumnSchema(name=c, logical_type=types[c], physical_dtype=str(df[c].dtype),
                         nullable=df[c].null_count() > 0,
                         null_fraction=df[c].null_count() / df.height,
                         integer_valued=c == "p") for c in df.columns]


def _marginals(df: pl.DataFrame, cols: list[ColumnSchema]) -> dict[str, MarginalModel]:
    out: dict[str, MarginalModel] = {}
    for col in cols:
        s = df.get_column(col.name)
        if col.logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            out[col.name] = univariate.fit_categorical(s, col, POLICY)
        else:
            v = column_to_values(s, col)
            out[col.name], _ = univariate.fit_marginal(v[np.isfinite(v)], col, POLICY,
                                                       stream(0, "marginal", col.name))
    return out


def _numeric(df: pl.DataFrame) -> dict[str, np.ndarray]:
    """Numeric views for Spearman: the categorical as its latent-order rank."""
    rank = {lab: i for i, lab in enumerate(CAT_LATENT_ORDER)}
    return {
        "x": df["x"].to_numpy().astype(float),
        "g": df["g"].to_numpy().astype(float),
        "p": df["p"].cast(pl.Float64).to_numpy(),
        "cat": np.array([rank[c] for c in df["cat"].to_list()], dtype=float),
        "flag": df["flag"].cast(pl.Float64).fill_null(np.nan).to_numpy(),
    }


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(stats.spearmanr(a[ok], b[ok]).statistic)


def _eta(df: pl.DataFrame) -> float:
    """Correlation ratio of x given cat."""
    x = df["x"].to_numpy().astype(float)
    cat = np.array(df["cat"].to_list())
    grand = x.mean()
    between = sum((cat == c).sum() * (x[cat == c].mean() - grand) ** 2
                  for c in np.unique(cat))
    return float(np.sqrt(between / np.sum((x - grand) ** 2)))


@pytest.fixture(scope="module")
def pipeline():
    df = _make_data(2024)
    cols = _schema(df)
    margs = _marginals(df, cols)
    enc = MixedEncoder.fit(df, cols, margs, POLICY, stream(0, "encoder"))
    z = enc.encode(df, stream(0, "encode"))
    cop = GaussianCopula.fit(z, enc.latent_columns, policy=POLICY, rng=stream(0, "joint"),
                             attenuation=enc.latent_attenuation)
    synth = enc.decode(cop.sample(N, stream(0, "sample")))
    ind = IndependentJoint.fit(z, enc.latent_columns, policy=POLICY, rng=stream(0, "joint"))
    indep = enc.decode(ind.sample(N, stream(0, "sample")))
    return df, cols, margs, enc, z, cop, synth, indep


def test_category_order_is_recovered(pipeline):
    _, _, margs, enc, *_ = pipeline
    labels = np.asarray(margs["cat"].labels).astype(str)
    assert labels[enc.category_orders["cat"]].tolist() == CAT_LATENT_ORDER


def test_latent_correlation_recovered_for_continuous_pairs(pipeline):
    cop = pipeline[5]
    i, j = cop.columns.index("x"), cop.columns.index("g")
    assert abs(cop.corr[i, j] - TRUE_R[0, 1]) < 0.05
    # the mixed pairs are attenuated by randomized PIT but keep their sign and rough size
    k = cop.columns.index("cat")
    assert abs(cop.corr[i, k] - TRUE_R[0, 3]) < 0.1
    np.linalg.cholesky(cop.corr)


def test_pipeline_reproduces_spearman(pipeline):
    df, *_, synth, _ = pipeline
    real, fake = _numeric(df), _numeric(synth)
    names = list(real)
    worst = 0.0
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            r = _spearman(real[names[a]], real[names[b]])
            s = _spearman(fake[names[a]], fake[names[b]])
            worst = max(worst, abs(r - s))
            assert abs(r - s) < 0.06, (names[a], names[b], r, s)
    assert worst < 0.06


def test_categorical_association_beats_independence(pipeline):
    df, *_, synth, indep = pipeline
    real = _eta(df)
    assert real > 0.3
    assert abs(_eta(synth) - real) < 0.05
    assert abs(_eta(synth) - real) < abs(_eta(indep) - real)
    # conditional frequencies follow the source
    for frame in (df, synth):
        top = frame.filter(pl.col("x") > 12)["cat"].value_counts(normalize=True)
        assert top.filter(pl.col("cat") == "charlie")["proportion"].item() > 0.15


def test_missingness_rate_and_mar_dependence(pipeline):
    df, *_, synth, indep = pipeline
    med = float(np.median(df["x"].to_numpy()))
    def rates(frame):
        null = frame["flag"].is_null().to_numpy()
        hi = frame["x"].to_numpy() > med
        return null.mean(), null[hi].mean(), null[~hi].mean()
    overall, hi, lo = rates(synth)
    assert abs(overall - df["flag"].null_count() / N) < 0.015
    assert hi > lo + 0.05      # MAR dependence on x survives through the copula
    _, ihi, ilo = rates(indep)
    assert abs(ihi - ilo) < 0.03


def test_dtypes_and_specs_round_trip(pipeline):
    df, cols, margs, enc, z, cop, synth, _ = pipeline
    assert synth.schema == df.schema
    store = ArrayStore()
    enc2 = MixedEncoder.from_specs(enc.to_specs(store), margs, cols, store)
    cop2 = joint_from_spec(cop.to_spec(store, "joint/"), store)
    again = enc2.decode(cop2.sample(N, stream(0, "sample")))
    assert again.equals(synth)


def test_deterministic_with_fixed_rng(pipeline):
    df, cols, margs, *_ = pipeline
    def run():
        enc = MixedEncoder.fit(df, cols, margs, POLICY, stream(1, "encoder"))
        z = enc.encode(df, stream(1, "encode"))
        cop = GaussianCopula.fit(z, enc.latent_columns, policy=POLICY, rng=stream(1, "joint"))
        return z, cop.corr, enc.decode(cop.sample(500, stream(1, "sample")))
    z1, c1, s1 = run()
    z2, c2, s2 = run()
    np.testing.assert_array_equal(z1, z2)
    np.testing.assert_array_equal(c1, c2)
    assert s1.equals(s2)
