"""Tests for profiling.bivariate.association_matrix (M9)."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from ectype.fingerprint.schema import ColumnSchema
from ectype.profiling.bivariate import association_matrix
from ectype.types import LogicalType as LT


def col(name, lt, dtype="Float64"):
    return ColumnSchema(name=name, logical_type=lt, physical_dtype=dtype)


def data(n=4000, seed=0):
    r = np.random.default_rng(seed)
    z = r.normal(size=n)
    g = np.array(["a", "b", "c"])[r.integers(0, 3, n)]
    df = pl.DataFrame({
        "x": z,
        "y": z * 0.9 + r.normal(size=n) * 0.3,           # strong numeric-numeric
        "noise": r.normal(size=n),                        # independent of everything
        "g": g,
        "v": (g == "a") * 2.0 + r.normal(size=n),          # categorical-numeric
        "h": np.where(r.random(n) < 0.8, g, "a"),          # categorical-categorical
        "flag": r.random(n) < 0.5,
        "txt": [f"t{i}" for i in range(n)],
    })
    cols = [col("x", LT.CONTINUOUS), col("y", LT.CONTINUOUS), col("noise", LT.CONTINUOUS),
            col("g", LT.CATEGORICAL, "String"), col("v", LT.CONTINUOUS),
            col("h", LT.CATEGORICAL, "String"), col("flag", LT.BOOLEAN, "Boolean"),
            col("txt", LT.TEXT, "String")]
    return df, cols


def test_strengths_and_ranking():
    df, cols = data()
    res = association_matrix(df, cols, "standard")
    json.dumps(res)
    assert res["columns"] == ["x", "y", "noise", "g", "v", "h", "flag"]
    assert res["diagnostics"]["skipped_columns"] == ["txt"]
    pairs = {tuple(p["columns"]): p for p in res["pairs"]}
    assert all(0.0 <= p["strength"] <= 1.0 for p in res["pairs"])
    assert pairs[("x", "y")]["measure"] == "spearman"
    assert pairs[("g", "v")]["measure"] == "correlation_ratio"
    assert pairs[("g", "h")]["measure"] == "cramers_v"
    assert pairs[("x", "flag")]["measure"] == "spearman"
    assert pairs[("h", "flag")]["measure"] == "cramers_v"
    # sorted by strength, strongest dependency first
    s = [p["strength"] for p in res["pairs"]]
    assert s == sorted(s, reverse=True)
    assert tuple(res["pairs"][0]["columns"]) == ("x", "y")
    cand = {tuple(p["columns"]) for p in res["candidates"]}
    assert {("x", "y"), ("g", "v"), ("g", "h")} <= cand
    assert not any("noise" in c for c in cand)
    assert pairs[("x", "noise")]["strength"] < res["diagnostics"]["threshold"]


def test_matrix_symmetric_unit_diagonal():
    df, cols = data()
    m = np.array(association_matrix(df, cols, "standard")["matrix"])
    assert np.allclose(m, m.T) and np.allclose(np.diag(m), 1.0)
    assert ((m >= 0) & (m <= 1)).all()


def test_nulls_max_pairs_and_determinism():
    df, cols = data()
    df = df.with_columns(pl.when(pl.col("noise") > 1).then(None).otherwise(pl.col("y"))
                         .alias("y"))
    r1 = association_matrix(df, cols, "standard", max_pairs=2)
    r2 = association_matrix(df, cols, "standard", max_pairs=2)
    assert r1 == r2
    assert len(r1["candidates"]) == 2
    p = {tuple(q["columns"]): q["strength"] for q in r1["pairs"]}
    assert p[("x", "y")] > 0.8


def test_subsampling_large_input():
    df, cols = data(n=30000)
    res = association_matrix(df, cols, "standard", max_rows=5000)
    assert res["diagnostics"]["n_rows_used"] == 5000
    assert tuple(res["pairs"][0]["columns"]) == ("x", "y")
