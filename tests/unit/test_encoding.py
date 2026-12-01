"""Unit tests for models/encoding.py (MixedEncoder) and models/copulas.py."""

from __future__ import annotations

import datetime as dt
import importlib.util

import numpy as np
import polars as pl
import pytest
from scipy import special, stats

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import POLICIES, coarsen_array
from ectype.fingerprint.schema import ColumnSchema, ModelSpec
from ectype.io.values import column_to_values
from ectype.models.base import JOINTS, MarginalModel, joint_from_spec
from ectype.models.copulas import (
    GaussianCopula,
    IndependentJoint,
    ledoit_wolf_correlation,
    nearest_correlation,
)
from ectype.models.encoding import (
    KIND_FREQUENCY,
    KIND_MISSING,
    KIND_PIT,
    KIND_RANDOMIZED,
    MixedEncoder,
    order_categories_by,
    split_specs,
)
from ectype.types import LogicalType

POLICY = POLICIES["standard"]


# ---------------------------------------------------------------------------------------------
# Local stub marginals (independent of models/marginals.py)
# ---------------------------------------------------------------------------------------------


class _Stub(MarginalModel):
    kind = "stub"

    def to_spec(self, store, prefix):  # pragma: no cover - not used
        return ModelSpec(kind=self.kind)

    @classmethod
    def from_spec(cls, spec, store):  # pragma: no cover - not used
        raise NotImplementedError


class StubNormal(_Stub):
    def __init__(self, mu: float, sd: float) -> None:
        self.mu, self.sd = mu, sd

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None):
        return cls(float(np.mean(x)), float(np.std(x)) or 1.0)

    def cdf(self, x):
        return special.ndtr((np.asarray(x, float) - self.mu) / self.sd)

    def ppf(self, u):
        return self.mu + self.sd * special.ndtri(u)


class StubPoisson(_Stub):
    discrete = True

    def __init__(self, lam: float) -> None:
        self.lam = lam

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None):
        return cls(float(np.mean(x)))

    def cdf(self, x):
        return stats.poisson.cdf(np.floor(x), self.lam)

    def cdf_left(self, x):
        return stats.poisson.cdf(np.ceil(x) - 1, self.lam)

    def ppf(self, u):
        return stats.poisson.ppf(u, self.lam)


class StubCategorical(_Stub):
    discrete = True

    def __init__(self, labels, probabilities) -> None:
        self.labels = np.asarray(labels).astype(str)
        self.probabilities = np.asarray(probabilities, float)
        self._cum = np.cumsum(self.probabilities)

    @classmethod
    def from_series(cls, s: pl.Series) -> StubCategorical:
        if s.dtype == pl.Boolean:
            labels = np.array(["False", "True"])
        else:
            labels = np.array(sorted(s.drop_nulls().cast(pl.String).unique().to_list()))
        col = ColumnSchema(name=s.name, logical_type=LogicalType.CATEGORICAL,
                           physical_dtype="String")
        codes = column_to_values(s, col, labels)
        codes = codes[np.isfinite(codes)].astype(int)
        p = np.bincount(codes, minlength=len(labels)) / len(codes)
        return cls(labels, p)

    @classmethod
    def fit(cls, x, *, column=None, policy=None, rng=None):  # pragma: no cover
        raise NotImplementedError

    def cdf(self, x):
        i = np.floor(np.asarray(x, float)).astype(int)
        return np.where(i < 0, 0.0, self._cum[np.clip(i, 0, len(self._cum) - 1)])

    def cdf_left(self, x):
        return self.cdf(np.ceil(np.asarray(x, float)) - 1)

    def ppf(self, u):
        return np.minimum(np.searchsorted(self._cum, u), len(self._cum) - 1).astype(float)


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------


def _schema(df: pl.DataFrame) -> list[ColumnSchema]:
    types = {"x": LogicalType.CONTINUOUS, "k": LogicalType.DISCRETE,
             "cat": LogicalType.CATEGORICAL, "flag": LogicalType.BOOLEAN,
             "ts": LogicalType.DATETIME, "day": LogicalType.DATETIME}
    out = []
    for name in df.columns:
        s = df.get_column(name)
        out.append(ColumnSchema(
            name=name, logical_type=types[name], physical_dtype=str(s.dtype),
            nullable=s.null_count() > 0, null_fraction=s.null_count() / len(s),
            integer_valued=name == "k", datetime_unit="d" if name == "day" else
            ("us" if name == "ts" else None), is_date=name == "day"))
    return out


def _marginals(df: pl.DataFrame, columns: list[ColumnSchema]) -> dict[str, MarginalModel]:
    out: dict[str, MarginalModel] = {}
    for col in columns:
        s = df.get_column(col.name)
        if col.logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            out[col.name] = StubCategorical.from_series(s)
            continue
        v = column_to_values(s, col)
        v = v[np.isfinite(v)]
        out[col.name] = (StubPoisson if col.logical_type == LogicalType.DISCRETE
                         else StubNormal).fit(v)
    return out


@pytest.fixture(scope="module")
def table() -> pl.DataFrame:
    rng = np.random.default_rng(1)
    n = 600
    x = rng.normal(5, 2, n)
    k = rng.poisson(3, n)
    cat = rng.choice(np.array(["red", "green", "blue", "amber"]), n, p=[.4, .3, .2, .1])
    flag = rng.random(n) < 0.3
    base = dt.datetime(2020, 1, 1)
    ts = [base + dt.timedelta(seconds=float(s)) for s in rng.normal(1e7, 1e6, n)]
    day = [dt.date(2021, 1, 1) + dt.timedelta(days=int(d)) for d in rng.integers(0, 400, n)]
    df = pl.DataFrame({
        "x": x, "k": pl.Series(k, dtype=pl.Int64), "cat": cat, "flag": flag,
        "ts": pl.Series(ts, dtype=pl.Datetime("us")), "day": pl.Series(day, dtype=pl.Date),
    })
    # punch nulls into some columns
    masks = {c: rng.random(n) < r for c, r in [("x", .1), ("k", .05), ("cat", .15), ("flag", .2)]}
    return df.with_columns([
        pl.when(pl.Series(m)).then(None).otherwise(pl.col(c)).alias(c) for c, m in masks.items()
    ])


@pytest.fixture(scope="module")
def fitted(table):
    cols = _schema(table)
    margs = _marginals(table, cols)
    enc = MixedEncoder.fit(table, cols, margs, POLICY, np.random.default_rng(0))
    return cols, margs, enc


# ---------------------------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------------------------


def test_latent_columns_and_shape(table, fitted):
    _, _, enc = fitted
    assert enc.latent_columns == ["x", "k", "cat", "flag", "ts", "day", "__missing__x",
                                  "__missing__k", "__missing__cat", "__missing__flag"]
    z = enc.encode(table, np.random.default_rng(3))
    assert z.shape == (table.height, 10)
    assert np.all(np.isfinite(z))
    # each latent column is approximately standard normal
    assert np.all(np.abs(z.mean(axis=0)) < 0.15)
    assert np.all(np.abs(z.std(axis=0) - 1) < 0.15)


def test_round_trip_preserves_values_dtypes_and_nulls(table, fitted):
    _, _, enc = fitted
    z = enc.encode(table, np.random.default_rng(3))
    out = enc.decode(z, np.random.default_rng(4))
    assert out.columns == table.columns
    assert out.schema == table.schema
    for c in table.columns:
        assert out.get_column(c).is_null().to_list() == table.get_column(c).is_null().to_list()
    # discrete / categorical / boolean / date decode exactly to their own value
    for c in ["k", "cat", "flag", "day"]:
        assert out.get_column(c).to_list() == table.get_column(c).to_list(), c
    a = out.get_column("x").to_numpy()
    b = table.get_column("x").to_numpy()
    ok = ~np.isnan(b)
    np.testing.assert_allclose(a[ok], b[ok], rtol=1e-6, atol=1e-6)
    dts = (out.get_column("ts").cast(pl.Int64) - table.get_column("ts").cast(pl.Int64)).abs()
    assert dts.max() < 1_000  # within a millisecond


def test_category_codes_stay_in_their_interval(fitted):
    cols, margs, enc = fitted
    col = next(c for c in cols if c.name == "cat")
    labels = margs["cat"].labels
    s = pl.Series("cat", np.repeat(labels, 200))
    df = pl.DataFrame({c.name: (s if c.name == "cat" else None) for c in [col]})
    one = MixedEncoder.fit(df, [col], {"cat": margs["cat"]}, POLICY, np.random.default_rng(0))
    for seed in range(5):
        z = one.encode(df, np.random.default_rng(seed))
        assert one.decode(z).get_column("cat").to_list() == s.to_list()


def test_missing_indicator_threshold(fitted, table):
    _, _, enc = fitted
    z = np.zeros((4, len(enc.latent_columns)))
    j = enc.latent_columns.index("__missing__x")
    rate = enc.missing_rates["x"]
    thr = special.ndtri(1 - rate)
    z[:, j] = [thr - 1e-6, thr + 1e-6, -5, 5]
    out = enc.decode(z)
    assert out.get_column("x").is_null().to_list() == [False, True, False, True]
    # sampled indicators reproduce the rate
    zz = np.random.default_rng(0).standard_normal((20000, len(enc.latent_columns)))
    frac = enc.decode(zz).get_column("x").is_null().mean()
    assert abs(frac - rate) < 0.01


def test_encode_is_deterministic(table, fitted):
    _, _, enc = fitted
    a = enc.encode(table, np.random.default_rng(11))
    b = enc.encode(table, np.random.default_rng(11))
    c = enc.encode(table, np.random.default_rng(12))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_specs_round_trip(table, fitted):
    cols, margs, enc = fitted
    store = ArrayStore()
    specs = enc.to_specs(store)
    assert specs["x"].kind == KIND_PIT and specs["ts"].kind == KIND_PIT
    assert specs["k"].kind == KIND_RANDOMIZED
    assert specs["cat"].kind == KIND_FREQUENCY and specs["flag"].kind == KIND_FREQUENCY
    assert sorted(specs["cat"].params["category_order"]) == [0, 1, 2, 3]
    assert specs["__missing__x"].kind == KIND_MISSING
    assert specs["__missing__x"].params["column"] == "x"
    encs, miss = split_specs(specs)
    assert set(miss) == {"x", "k", "cat", "flag"} and "ts" in encs
    # JSON round-trip through pydantic
    specs2 = {k: ModelSpec.model_validate_json(v.model_dump_json()) for k, v in specs.items()}
    enc2 = MixedEncoder.from_specs(specs2, margs, cols, store)
    assert enc2.latent_columns == enc.latent_columns
    assert enc2.missing_rates == enc.missing_rates
    assert enc2.category_orders == enc.category_orders
    z = enc.encode(table, np.random.default_rng(5))
    np.testing.assert_array_equal(enc2.encode(table, np.random.default_rng(5)), z)
    assert enc2.decode(z).equals(enc.decode(z))
    # also accepts {**encodings, **missingness} keyed by plain column names
    enc3 = MixedEncoder.from_specs({**{f"m:{k}": v for k, v in miss.items()}, **encs},
                                   margs, cols, store)
    assert enc3.latent_columns == enc.latent_columns


def test_missing_rate_is_coarsened(table):
    cols = _schema(table)
    margs = _marginals(table, cols)
    strict = POLICIES["strict"]
    enc = MixedEncoder.fit(table, cols, margs, strict, np.random.default_rng(0))
    for rate in enc.missing_rates.values():
        digits = len(f"{rate:.12g}".replace("0.", "").lstrip("0"))
        assert digits <= strict.significant_digits


def test_order_categories_by():
    rng = np.random.default_rng(0)
    n = 900
    labels = np.array(["a", "b", "c"])
    cat = rng.choice(labels, n)
    shift = {"a": 3.0, "b": 1.0, "c": 2.0}
    strong = np.array([shift[c] for c in cat]) + rng.normal(0, 0.3, n)
    noise = rng.normal(0, 1, n)
    df = pl.DataFrame({"cat": cat, "noise": noise, "strong": strong})
    perm, by = order_categories_by(df, "cat", ["noise", "strong"], return_column=True)
    assert by == "strong"
    assert labels[perm].tolist() == ["b", "c", "a"]
    perm2 = order_categories_by(df, "cat", ["strong"], categories=np.array(["c", "b", "a"]))
    assert perm2.tolist() == [1, 0, 2]
    assert order_categories_by(df, "cat", []).tolist() == [0, 1, 2]


def test_encoder_records_data_informed_order():
    rng = np.random.default_rng(2)
    n = 800
    cat = rng.choice(np.array(["a", "b", "c", "d"]), n)
    y = np.array([{"a": 2, "b": 0, "c": 3, "d": 1}[c] for c in cat]) + rng.normal(0, .5, n)
    df = pl.DataFrame({"cat": cat, "y": y})
    cols = [ColumnSchema(name="cat", logical_type=LogicalType.CATEGORICAL, physical_dtype="String"),
            ColumnSchema(name="y", logical_type=LogicalType.CONTINUOUS, physical_dtype="Float64")]
    margs = {"cat": StubCategorical.from_series(df["cat"]), "y": StubNormal.fit(y)}
    enc = MixedEncoder.fit(df, cols, margs, POLICY, np.random.default_rng(0))
    spec = enc.to_specs(ArrayStore())["cat"]
    assert spec.params["category_order"] == [1, 3, 0, 2]
    assert spec.params["order_by"] == "y"
    z = enc.encode(df, np.random.default_rng(0))
    # monotone order -> strong latent correlation
    assert np.corrcoef(z.T)[0, 1] > 0.8
    unordered = MixedEncoder.fit(df, cols, margs, POLICY, np.random.default_rng(0),
                                 order_categories=False)
    assert unordered.category_orders["cat"] == [0, 1, 2, 3]


def test_latent_attenuation_factors(fitted):
    _, _, enc = fitted
    a = dict(zip(enc.latent_columns, enc.latent_attenuation))
    assert a["ts"] == 1.0 and a["day"] == 1.0                   # continuous, no nulls
    assert a["x"] == pytest.approx(1 - enc.missing_rates["x"])  # imputed missing scores
    assert 0 < a["flag"] < a["cat"] < a["k"] < 1                # coarser -> more attenuated
    specs = enc.to_specs(ArrayStore())
    assert specs["k"].params["attenuation"] == pytest.approx(a["k"] / (1 - enc.missing_rates["k"]))
    # a fair coin: Var(E[z | half]) = 2 / pi
    coin = StubCategorical(["False", "True"], [0.5, 0.5])
    col = ColumnSchema(name="b", logical_type=LogicalType.BOOLEAN, physical_dtype="Boolean")
    e = MixedEncoder.fit(pl.DataFrame({"b": [True, False]}), [col], {"b": coin}, POLICY,
                         np.random.default_rng(0))
    assert e.latent_attenuation[0] == pytest.approx(2 / np.pi, rel=1e-5)


def test_unencodable_type_raises():
    col = ColumnSchema(name="t", logical_type=LogicalType.TEXT, physical_dtype="String")
    with pytest.raises(ValueError):
        MixedEncoder.fit(pl.DataFrame({"t": ["a"]}), [col], {"t": StubNormal(0, 1)}, POLICY,
                         np.random.default_rng(0))


# ---------------------------------------------------------------------------------------------
# Copulas
# ---------------------------------------------------------------------------------------------


def test_nearest_correlation_fixes_non_pd():
    r = np.array([[1, .9, -.9], [.9, 1, .9], [-.9, .9, 1.0]])
    assert np.linalg.eigvalsh(r).min() < 0
    c = nearest_correlation(r)
    assert np.linalg.eigvalsh(c).min() > 0
    np.testing.assert_allclose(np.diag(c), 1.0)
    np.testing.assert_allclose(c, c.T)
    np.linalg.cholesky(c)


def test_ledoit_wolf_shrinks_more_for_small_n():
    rng = np.random.default_rng(0)
    true = np.full((8, 8), 0.5) + 0.5 * np.eye(8)
    chol = np.linalg.cholesky(true)
    big = rng.standard_normal((5000, 8)) @ chol.T
    small = rng.standard_normal((15, 8)) @ chol.T
    _, lam_big = ledoit_wolf_correlation(big)
    _, lam_small = ledoit_wolf_correlation(small)
    assert 0 <= lam_big < lam_small <= 1
    assert lam_big < 0.05


def test_gaussian_copula_fit_sample_and_spec():
    rng = np.random.default_rng(0)
    true = np.array([[1, .6, -.3], [.6, 1, 0], [-.3, 0, 1.0]])
    z = rng.standard_normal((4000, 3)) @ np.linalg.cholesky(true).T
    cop = GaussianCopula.fit(z, ["a", "b", "c"], policy=POLICIES["strict"], rng=rng)
    assert np.max(np.abs(cop.corr - true)) < 0.05
    # coarsened to 4 significant digits
    np.testing.assert_array_equal(coarsen_array(cop.corr, POLICIES["strict"]), cop.corr)
    assert cop.n_parameters == 3
    s1 = cop.sample(1000, np.random.default_rng(7))
    s2 = cop.sample(1000, np.random.default_rng(7))
    np.testing.assert_array_equal(s1, s2)
    assert s1.shape == (1000, 3)
    store = ArrayStore()
    spec = cop.to_spec(store, "joint/")
    assert spec.kind == "gaussian_copula" and spec.params["columns"] == ["a", "b", "c"]
    spec = ModelSpec.model_validate_json(spec.model_dump_json())
    cop2 = joint_from_spec(spec, store)
    assert isinstance(cop2, GaussianCopula)
    np.testing.assert_array_equal(cop2.corr, cop.corr)
    np.testing.assert_array_equal(cop2.sample(50, np.random.default_rng(1)),
                                  cop.sample(50, np.random.default_rng(1)))


def test_gaussian_copula_shrinkage_options_and_degenerate_input():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((20, 4))
    z[:, 3] = 0.0  # constant column
    for sh in ("ledoit_wolf", "dn", 0.5):
        cop = GaussianCopula.fit(z, list("abcd"), policy=POLICY, rng=rng, shrinkage=sh)
        np.testing.assert_allclose(np.diag(cop.corr), 1.0)
        np.testing.assert_allclose(cop.corr[3, :3], 0.0)
        np.linalg.cholesky(cop.corr)
    with pytest.raises(ValueError):
        GaussianCopula.fit(np.full((3, 2), np.nan), ["a", "b"], policy=POLICY, rng=rng)


def test_independent_joint():
    assert "independent" in JOINTS and "gaussian_copula" in JOINTS
    ind = IndependentJoint.fit(np.zeros((5, 2)), ["a", "b"], policy=POLICY,
                               rng=np.random.default_rng(0))
    store = ArrayStore()
    ind2 = joint_from_spec(ind.to_spec(store, "j/"), store)
    assert ind2.columns == ["a", "b"]
    np.testing.assert_array_equal(ind2.sample(10, np.random.default_rng(3)),
                                  np.random.default_rng(3).standard_normal((10, 2)))


# ---------------------------------------------------------------------------------------------
# Integration with the real marginals (M7), when available
# ---------------------------------------------------------------------------------------------


@pytest.mark.skipif(importlib.util.find_spec("ectype.profiling.univariate") is None,
                    reason="profiling.univariate (M7) not available yet")
def test_round_trip_with_real_marginals(table):
    from ectype.profiling.univariate import fit_categorical, fit_marginal

    cols = _schema(table)
    margs: dict[str, MarginalModel] = {}
    for col in cols:
        s = table.get_column(col.name)
        if col.logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            margs[col.name] = fit_categorical(s, col, POLICY)
        else:
            v = column_to_values(s, col)
            margs[col.name], _ = fit_marginal(v[np.isfinite(v)], col, POLICY,
                                              np.random.default_rng(0))
    enc = MixedEncoder.fit(table, cols, margs, POLICY, np.random.default_rng(0))
    z = enc.encode(table, np.random.default_rng(1))
    assert np.all(np.isfinite(z))
    out = enc.decode(z)
    assert out.schema == table.schema
    for c in table.columns:
        assert out.get_column(c).is_null().to_list() == table.get_column(c).is_null().to_list()
    for c in ["cat", "flag"]:
        assert out.get_column(c).to_list() == table.get_column(c).to_list(), c
    # discrete values inside the marginal's support decode to themselves (tails may be pooled)
    k_in = table.get_column("k").to_numpy().astype(float)
    k_out = out.get_column("k").to_numpy().astype(float)
    m = margs["k"]
    ok = np.isfinite(k_in)
    ok[ok] = (m.cdf(k_in[ok]) - m.cdf_left(k_in[ok])) > 0
    assert ok.sum() > 0.9 * np.isfinite(k_in).sum()
    np.testing.assert_array_equal(k_out[ok], k_in[ok])
    store = ArrayStore()
    enc2 = MixedEncoder.from_specs(enc.to_specs(store), margs, cols, store)
    assert enc2.decode(z).equals(out)


# ---------------------------------------------------------------------------------------------
# Conditional categoricals (M17): Chow-Liu forest + conditional-interval decode
# ---------------------------------------------------------------------------------------------


def _cat_schema(df: pl.DataFrame) -> list[ColumnSchema]:
    out = []
    for name in df.columns:
        s = df.get_column(name)
        lt = (LogicalType.CATEGORICAL if s.dtype == pl.String else LogicalType.BOOLEAN
              if s.dtype == pl.Boolean else LogicalType.CONTINUOUS)
        out.append(ColumnSchema(name=name, logical_type=lt, physical_dtype=str(s.dtype),
                                nullable=s.null_count() > 0,
                                null_fraction=s.null_count() / len(s)))
    return out


def _marginals_any(df: pl.DataFrame, cols: list[ColumnSchema]) -> dict[str, MarginalModel]:
    out: dict[str, MarginalModel] = {}
    for col in cols:
        s = df.get_column(col.name)
        if col.logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            out[col.name] = StubCategorical.from_series(s)
        else:
            out[col.name] = StubNormal.fit(s.drop_nulls().to_numpy())
    return out


@pytest.fixture(scope="module")
def chain() -> pl.DataFrame:
    """a - b - c with non-monotone tables, a numeric x driven by b, nulls in a."""
    rng = np.random.default_rng(5)
    n = 4000
    a = rng.choice(3, n, p=[.5, .3, .2])
    pb = np.array([[.8, .1, .1, 0.], [.05, .05, .1, .8], [.1, .8, .05, .05]])
    b = np.array([rng.choice(4, p=pb[i]) for i in a])
    pc = np.array([[.9, .1], [.1, .9], [.9, .1], [.2, .8]])
    c = np.array([rng.choice(2, p=pc[i]) for i in b])
    x = np.array([0.0, 2.0, -1.0, 1.0])[b] + rng.normal(0, 1, n)
    df = pl.DataFrame({"a": np.array(["p", "q", "r"])[a], "b": np.array(list("wxyz"))[b],
                       "c": c.astype(bool), "x": x})
    miss = pl.Series(rng.random(n) < 0.1)
    return df.with_columns(pl.when(miss).then(None).otherwise(pl.col("a")).alias("a"))


@pytest.fixture(scope="module")
def chain_fit(chain):
    cols = _cat_schema(chain)
    margs = _marginals_any(chain, cols)
    enc = MixedEncoder.fit(chain, cols, margs, POLICY, np.random.default_rng(0))
    return cols, margs, enc


def test_chow_liu_recovers_chain(chain_fit):
    _, _, enc = chain_fit
    # a - b - c is a chain; b has the strongest numeric association (via x), so it is the root
    assert enc.conditional_parents == {"a": "b", "c": "b"}
    assert enc.latent_columns[:4] == ["a", "b", "c", "x"]


def test_conditional_off_keeps_old_behaviour(chain):
    cols = _cat_schema(chain)
    margs = _marginals_any(chain, cols)
    off = MixedEncoder.fit(chain, cols, margs, POLICY, np.random.default_rng(0),
                           conditional=False)
    assert off.conditional_parents == {}
    specs = off.to_specs(ArrayStore())
    assert all("conditional" not in s.params and not s.arrays for s in specs.values())


def test_conditional_round_trip_is_exact(chain, chain_fit):
    _, _, enc = chain_fit
    out = enc.decode(enc.encode(chain, np.random.default_rng(3)))
    for c in ["a", "b", "c"]:
        assert out.get_column(c).to_list() == chain.get_column(c).to_list(), c


def test_conditional_decode_reproduces_contingency(chain, chain_fit):
    _, _, enc = chain_fit
    zz = np.random.default_rng(1).standard_normal((40000, len(enc.latent_columns)))
    syn = enc.decode(zz)
    for a, b in (("a", "b"), ("b", "c")):
        real = chain.drop_nulls([a, b]).group_by(a, b).len()
        fake = syn.drop_nulls([a, b]).group_by(a, b).len()
        m = real.join(fake, on=[a, b], how="full", coalesce=True).fill_null(0)
        p = m["len"].to_numpy() / m["len"].sum()
        q = m["len_right"].to_numpy() / m["len_right"].sum()
        assert 0.5 * np.abs(p - q).sum() < 0.03, (a, b)


def test_conditional_null_parent_falls_back_to_marginal(chain_fit):
    _, _, enc = chain_fit
    codec = next(c for c in enc._codecs if c.col.name == "a")
    z = special.ndtri(np.linspace(0.01, 0.99, 50))
    np.testing.assert_array_equal(codec.decode(z, parent=np.full(50, np.nan)), codec.decode(z))
    # with an observed parent the decode follows that parent's row of the table
    assert not np.array_equal(codec.decode(z, parent=np.full(50, 0.0)), codec.decode(z))


def test_conditional_specs_round_trip(chain_fit):
    cols, margs, enc = chain_fit
    store = ArrayStore()
    specs = enc.to_specs(store)
    s = specs["a"]
    assert s.kind == KIND_FREQUENCY
    assert s.params["conditional"]["kind"] == "cpt_tree"
    assert s.params["conditional"]["parent"] == "b"
    assert set(s.arrays) == {"cpt", "cpt_parent_labels", "cpt_child_labels"}
    assert list(store.get(s.arrays["cpt_child_labels"])) == list(margs["a"].labels)
    assert list(store.get(s.arrays["cpt_parent_labels"])) == list(margs["b"].labels)
    enc_specs, miss_specs = split_specs(specs)
    # survives a JSON round trip (manifest) and the generator's re-keying of missingness
    enc_specs = {k: ModelSpec.model_validate_json(v.model_dump_json())
                 for k, v in enc_specs.items()}
    merged = {**enc_specs, **{f"__missing__{k}": v for k, v in miss_specs.items()}}
    back = MixedEncoder.from_specs(merged, margs, cols, store)
    assert back.conditional_parents == enc.conditional_parents
    np.testing.assert_allclose(back.latent_attenuation, enc.latent_attenuation)
    zz = np.random.default_rng(2).standard_normal((500, len(enc.latent_columns)))
    assert back.decode(zz).equals(enc.decode(zz))
    with pytest.raises(ValueError, match="ArrayStore"):
        MixedEncoder.from_specs(merged, margs, cols, None)


def test_conditional_attenuation_recomputed(chain_fit):
    from ectype.models.encoding import _interval_factor
    _, _, enc = chain_fit
    a = dict(zip(enc.latent_columns, enc.latent_attenuation, strict=True))
    codec = next(c for c in enc._codecs if c.col.name == "c")
    # given b, c is nearly determined: its conditional score is far less informative
    assert 0 < a["c"] < _interval_factor(codec.lower, codec.upper)


def test_fit_cpt_suppresses_rare_cells_and_backs_off():
    from ectype.profiling.conditional import fit_cpt
    rng = np.random.default_rng(0)
    parent = np.r_[np.zeros(500), np.ones(5), np.full(300, 2.0)]
    child = np.r_[rng.choice(2, 500, p=[.7, .3]), np.zeros(5), np.full(300, 2.0)]
    child[:4] = 2.0                                   # 4 rare (parent 0, child 2) cells
    child[-3:] = np.nan
    marg = np.array([.5, .3, .2])
    probs, backed = fit_cpt(child, parent, marg, 3, POLICY)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert backed.tolist() == [False, True, False]
    np.testing.assert_allclose(probs[1], marg)          # parent level with 5 rows
    # the 4 rare cells are below rare_cell_min together: dropped, so (parent 0, child 2) is
    # stored as it is when no row holds it (the marginal's pseudo-count share of a level of
    # 500 rows), not rounded up to rare_cell_min (ADR-0031)
    expected = marg[2] / (500 + 1)
    assert probs[0, 2] == pytest.approx(expected, rel=1e-4)
    assert probs[2, 2] > 0.99


def test_chow_liu_respects_max_parent_levels():
    from ectype.profiling.conditional import chow_liu_parents
    rng = np.random.default_rng(0)
    n = 3000
    hi = rng.integers(0, 60, n).astype(float)
    lo = (hi % 3).astype(float)
    other = np.where(rng.random(n) < 0.9, lo, rng.integers(0, 3, n)).astype(float)
    codes = {"hi": hi, "lo": lo, "other": other}
    parents, mi = chow_liu_parents(codes, {"hi": 60, "lo": 3, "other": 3},
                                   max_parent_levels=50)
    assert parents["hi"] == "lo"            # a high-cardinality column is only ever a leaf
    assert "hi" not in parents.values()
    assert set(parents) | set(parents.values()) == {"hi", "lo", "other"}
    assert all(v > 0 for v in mi.values())
    # independent columns are not linked
    ind = {"u": rng.integers(0, 3, n).astype(float), "v": rng.integers(0, 4, n).astype(float)}
    assert chow_liu_parents(ind, {"u": 3, "v": 4})[0] == {}


def test_conditional_labels_include_other():
    from ectype.profiling.univariate import fit_categorical
    rng = np.random.default_rng(0)
    n = 3000
    a = rng.choice(["s", "t"], n)
    b = np.where(a == "s", rng.choice(["k", "l"], n), rng.choice(["m", "n"], n)).astype(object)
    b[:15] = [f"rare{i}" for i in range(5)] * 3     # a pool of at least the minimum
    df = pl.DataFrame({"a": a, "b": b.astype(str)})
    cols = _cat_schema(df)
    margs = {c.name: fit_categorical(df[c.name], c, POLICY) for c in cols}
    assert "__other__" in [str(x) for x in margs["b"].labels]
    enc = MixedEncoder.fit(df, cols, margs, POLICY, np.random.default_rng(0))
    assert enc.conditional_parents
    store = ArrayStore()
    specs = enc.to_specs(store)
    child = next(iter(enc.conditional_parents))
    labels = list(store.get(specs[child].arrays["cpt_child_labels"]))
    assert labels == [str(x) for x in margs[child].labels]
    out = enc.decode(enc.encode(df, np.random.default_rng(1)))
    assert out["a"].to_list() == df["a"].to_list()
