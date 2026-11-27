from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

import ectype as ts
from ectype.errors import FingerprintError
from ectype.temporal.pipeline import generate_temporal, validate_temporal


def _series(n=3 * 365, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(n)
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.6 * e[i - 1] + r.normal()
    y = 10 + 0.05 * t + 3 * np.sin(2 * np.pi * t / 7) + e
    return pl.DataFrame({"date": [dt.date(2022, 1, 1) + dt.timedelta(days=int(i)) for i in t],
                         "sales": y})


def test_series_fit_save_generate_validate(tmp_path):
    fp = ts.Profiler(temporal="auto").fit(_series())
    assert fp.manifest.temporal is not None and fp.manifest.temporal.enabled
    fp = ts.load(fp.save(tmp_path / "s.dfp"))
    syn = generate_temporal(fp, start="2025-01-01", periods=365, freq="1d", seed=3)
    assert syn.height == 365 and {"date", "sales"} <= set(syn.columns)
    rep = validate_temporal(fp, syn)
    assert rep["n_targets"] >= 3 and rep["n_passed"] >= rep["n_targets"] - 1


def test_temporal_deterministic():
    fp = ts.Profiler(temporal="auto").fit(_series())
    a = generate_temporal(fp, start="2025-01-01", periods=60, freq="1d", seed=1)
    b = generate_temporal(fp, start="2025-01-01", periods=60, freq="1d", seed=1)
    assert a.equals(b)


def test_cross_sectional_has_no_temporal_section():
    r = np.random.default_rng(0)
    df = pl.DataFrame({"x": r.normal(size=500), "g": r.choice(["a", "b"], 500)})
    fp = ts.Profiler(temporal="auto").fit(df)
    assert fp.manifest.temporal is None
    with pytest.raises(FingerprintError):
        generate_temporal(fp, periods=10, freq="1d")


def test_events_pipeline():
    r = np.random.default_rng(2)
    gaps = r.exponential(3600, 3000)
    ts_us = (np.cumsum(gaps) * 1e6).astype("int64")
    df = pl.DataFrame({"ts": pl.Series(ts_us).cast(pl.Datetime("us")),
                       "kind": r.choice(["view", "click", "buy"], 3000, p=[.7, .25, .05])})
    fp = ts.Profiler(temporal={"time_col": "ts"}).fit(df)
    sec = fp.manifest.temporal.model_dump(mode="json")
    assert sec["kind"] == "events"
    syn = generate_temporal(fp, start="2030-01-01", end="2030-01-15", count_policy="natural",
                            seed=4)
    assert syn.height > 100 and "ts" in syn.columns
