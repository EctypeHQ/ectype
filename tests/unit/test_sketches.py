"""Streaming sketches (M32): accuracy, merge correctness, stream_profile."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import quantile_levels, resolve_policy
from ectype.fingerprint.schema import ColumnSchema
from ectype.models.base import marginal_from_spec
from ectype.models.marginals import EmpiricalMarginal
from ectype.profiling.sketches import (
    ColumnSketch,
    FrequencySketch,
    HyperLogLog,
    Moments,
    QuantileSketch,
    empirical_spec_from_sketch,
    stream_profile,
)
from ectype.types import LogicalType

LEVELS = np.linspace(0.001, 0.999, 999)


@pytest.fixture(scope="module")
def big() -> np.ndarray:
    return np.random.default_rng(1).lognormal(0.0, 1.0, size=1_000_000)


def _max_rank_error(sketch: QuantileSketch, x_sorted: np.ndarray) -> float:
    est = sketch.quantile(LEVELS)
    ranks = np.searchsorted(x_sorted, est, side="right") / x_sorted.size
    return float(np.abs(ranks - LEVELS).max())


def test_quantile_accuracy_and_bounded_memory(big):
    sk = QuantileSketch()
    for i in range(0, big.size, 50_000):
        sk.update(big[i:i + 50_000])
    assert sk.n == big.size
    assert sk.size < 3_000  # bounded: a few thousand items for 1e6 values
    assert _max_rank_error(sk, np.sort(big)) < 0.005
    assert sk.quantile(0.0) == big.min() and sk.quantile(1.0) == big.max()
    assert abs(sk.rank(float(np.median(big))) - 0.5) < 0.005


def test_quantile_merge_matches_accuracy(big):
    parts = [QuantileSketch(seed=s) for s in range(4)]
    for j, chunk in enumerate(np.array_split(big, 4)):
        for i in range(0, chunk.size, 30_000):
            parts[j].update(chunk[i:i + 30_000])
    merged = parts[0]
    for p in parts[1:]:
        merged.merge(p)
    assert merged.n == big.size
    assert _max_rank_error(merged, np.sort(big)) < 0.005


def test_quantile_deterministic_and_ignores_nonfinite():
    x = np.random.default_rng(2).normal(size=20_000)
    a = QuantileSketch(k=64).update(x).update([np.nan, np.inf])
    b = QuantileSketch(k=64).update(x)
    assert a.n == b.n == x.size
    np.testing.assert_array_equal(a.quantile(LEVELS), b.quantile(LEVELS))
    assert math.isnan(QuantileSketch().quantile(0.5))


def test_hyperloglog_error_and_merge():
    rng = np.random.default_rng(3)
    x = rng.integers(0, 10**12, size=300_000)
    true = np.unique(x).size
    h = HyperLogLog(12).update(x[:150_000])
    h2 = HyperLogLog(12).update(x[150_000:])
    whole = HyperLogLog(12).update(x)
    assert abs(whole.estimate() / true - 1) < 0.03
    h.merge(h2)
    assert np.array_equal(h.registers, whole.registers)  # merge is exact
    small = HyperLogLog(12).update(np.arange(500))
    assert abs(small.estimate() - 500) < 10  # linear-counting regime
    strings = HyperLogLog(12).update(pl.Series([f"user-{i}" for i in range(50_000)]))
    assert abs(strings.estimate() / 50_000 - 1) < 0.03
    with pytest.raises(ValueError):
        h.merge(HyperLogLog(10))


def test_moments_exact_and_mergeable():
    from scipy import stats

    x = np.random.default_rng(4).gamma(2.0, size=100_001)
    m = Moments()
    for part in np.array_split(x, 7):
        m.update(part)
    a, b = Moments().update(x[:30_000]), Moments().update(x[30_000:])
    a.merge(b)
    for mm in (m, a):
        assert mm.n == x.size
        assert mm.mean == pytest.approx(x.mean(), rel=1e-12)
        assert mm.variance == pytest.approx(x.var(ddof=1), rel=1e-10)
        assert mm.skewness == pytest.approx(stats.skew(x), rel=1e-8)
        assert mm.kurtosis == pytest.approx(stats.kurtosis(x), rel=1e-8)
        assert (mm.min, mm.max) == (x.min(), x.max())


def test_frequency_top_k_and_merge():
    rng = np.random.default_rng(5)
    p = np.array([0.3, 0.2, 0.1] + [0.4 / 2000] * 2000)
    labels = np.array(["a", "b", "c"] + [f"r{i}" for i in range(2000)])
    x = rng.choice(labels, size=200_000, p=p)
    f1, f2 = FrequencySketch(capacity=50), FrequencySketch(capacity=50)
    for i in range(0, 100_000, 20_000):
        f1.update(pl.Series(x[i:i + 20_000]))
    f2.update(pl.Series(x[100_000:]))
    f1.merge(f2)
    top = f1.top_k(3)
    assert [t[0] for t in top] == ["a", "b", "c"]
    true = {k: int((x == k).sum()) for k in ("a", "b", "c")}
    for lab, est in top:  # count-min: never under, over by at most e*n/width (whp)
        assert true[lab] <= est <= true[lab] + int(math.e * x.size / f1.width) + 1
    assert f1.n == x.size


@pytest.fixture(scope="module")
def parquet_200k(tmp_path_factory):
    rng = np.random.default_rng(6)
    n = 200_000
    y = rng.exponential(2.0, size=n)
    df = pl.DataFrame({
        "x": rng.normal(50, 10, size=n),
        "y": pl.Series(np.where(rng.random(n) < 0.05, np.nan, y)).fill_nan(None),
        "cat": rng.choice(["u", "v", "w"], size=n, p=[0.6, 0.3, 0.1]),
        "k": rng.integers(0, 1000, size=n),
        "day": pl.Series(rng.integers(0, 3650, size=n)).cast(pl.Date),
    })
    path = tmp_path_factory.mktemp("sk") / "big.parquet"
    df.write_parquet(path, row_group_size=25_000)
    return path, df


def test_stream_profile_parquet(parquet_200k):
    path, df = parquet_200k
    sketches = stream_profile(path, ["x", "y", "cat", "k"], batch_size=30_000)
    assert set(sketches) == {"x", "y", "cat", "k"}
    x = df.get_column("x").to_numpy()
    sx = sketches["x"].summary("standard")
    assert sx["count"] == 200_000 and sx["null_count"] == 0
    assert sx["mean"] == pytest.approx(x.mean(), rel=1e-12)
    levels = quantile_levels(200_000, resolve_policy("standard"))
    np.testing.assert_array_equal(sx["quantile_levels"], levels)
    ranks = np.searchsorted(np.sort(x), sx["quantiles"], side="right") / x.size
    assert np.abs(ranks - levels).max() < 0.005
    sy = sketches["y"].summary()
    assert sy["null_count"] == df.get_column("y").null_count() > 0
    assert sy["count"] == 200_000
    sc = sketches["cat"].summary(top_k=3)
    assert [t[0] for t in sc["top_k"]] == ["u", "v", "w"]
    assert sc["distinct_estimate"] == pytest.approx(3, abs=0.5)
    assert sketches["k"].summary()["distinct_estimate"] == pytest.approx(1000, rel=0.03)
    assert not sketches["cat"].numeric


def test_stream_profile_csv_lazy_and_merge(parquet_200k, tmp_path):
    _, df = parquet_200k
    small = df.head(20_000).select("x", "cat", "day")
    csv = tmp_path / "s.csv"
    small.write_csv(csv)
    from_csv = stream_profile(csv, batch_size=7_000)
    from_lazy = stream_profile(small.lazy(), batch_size=7_000)
    assert from_csv["x"].count == 20_000
    assert from_csv["x"].moments.mean == pytest.approx(from_lazy["x"].moments.mean, rel=1e-9)
    assert from_lazy["day"].numeric and from_lazy["day"].count == 20_000
    halves = [stream_profile(small.slice(o, 10_000), batch_size=4_000) for o in (0, 10_000)]
    merged = halves[0]["x"].merge(halves[1]["x"])
    assert merged.count == 20_000
    assert merged.moments.mean == pytest.approx(small.get_column("x").mean(), rel=1e-12)
    with pytest.raises(FileNotFoundError):
        stream_profile(tmp_path / "missing.parquet")


def test_empirical_spec_from_sketch_round_trips(parquet_200k):
    path, df = parquet_200k
    sk = stream_profile(path, ["y"], batch_size=50_000)["y"]
    col = ColumnSchema(name="y", logical_type=LogicalType.CONTINUOUS, physical_dtype="Float64")
    store = ArrayStore()
    spec = empirical_spec_from_sketch(sk, col, "standard", store)
    assert spec.kind == "empirical"
    model = marginal_from_spec(spec, store)
    assert isinstance(model, EmpiricalMarginal)
    y = df.get_column("y").drop_nulls().to_numpy()
    exact = EmpiricalMarginal.fit(y, column=col, policy="standard")
    exact_spec = exact.to_spec(ArrayStore(), "marginal.y")
    assert set(spec.params) == set(exact_spec.params)
    assert spec.arrays == exact_spec.arrays
    np.testing.assert_array_equal(model.levels, exact.levels)
    assert model.lower_bound == exact.lower_bound == 0.0
    # sketch quantiles are within the sketch rank error of the exact grid
    ranks = np.searchsorted(np.sort(y), model.quantiles, side="right") / y.size
    assert np.abs(ranks - model.levels).max() < 0.006
    u = np.random.default_rng(0).random(1000)
    assert np.all(np.isfinite(model.ppf(u)))
    with pytest.raises(ValueError):
        empirical_spec_from_sketch(ColumnSketch.new("s", pl.String), "s", None, store)
