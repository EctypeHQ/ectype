"""Findings that must read right (second review of ADR-0027)."""

from __future__ import annotations

import numpy as np
import polars as pl
from quality_tables import clean_orders

import ectype


def _findings(df: pl.DataFrame) -> list[dict]:
    return ectype.Profiler(policy="research", seed=0).fit(df).quality.to_dict()["findings"]


def test_net_below_gross_with_planted_breaks_is_found():
    rng = np.random.default_rng(7)
    n = 3000
    gross = np.round(rng.lognormal(6, 0.5, n), 2)
    net = np.round(gross * rng.uniform(0.6, 0.95, n), 2)
    net[:30] = gross[:30] * 1.3                                  # 30 rows with net above gross
    df = pl.DataFrame({"order": np.arange(n), "gross": gross, "net": net,
                       "region": rng.choice(["n", "s"], n)})
    hits = [f for f in _findings(df) if f["check"] == "ordering_breaks"
            and set(f["columns"]) == {"net", "gross"}]
    assert hits and hits[0]["count"] == 30


def test_sibling_measures_of_a_wide_table_are_not_ordered():
    """Twelve branches' monthly counts: some pairs happen to be ordered with a few breaks."""
    rng = np.random.default_rng(8)
    n = 200
    level = np.exp(np.linspace(np.log(500), np.log(20000), 12))
    cols = {f"BRANCH {chr(65 + j)}": np.round(level[j] * rng.lognormal(0, 0.25, n))
            for j in range(12)}
    df = pl.DataFrame({"month": np.arange(n), **cols})
    assert not [f for f in _findings(df) if f["check"] == "ordering_breaks"]


def test_a_file_loaded_three_times_has_duplicates():
    df = clean_orders(0, n=1500)
    tripled = pl.concat([df, df, df])
    fs = _findings(tripled)
    dup = [f for f in fs if f["check"] == "duplicate_rows"]
    assert dup and dup[0]["count"] == 3000
    assert not [f for f in fs if f["check"] == "natural_repeats"]


def test_a_keyless_category_table_repeats_by_construction():
    rng = np.random.default_rng(9)
    n = 4000
    df = pl.DataFrame({c: rng.choice(["yes", "no", "unknown"], n) for c in "abcd"})
    fs = _findings(df)
    assert not [f for f in fs if f["check"] == "duplicate_rows"]
    assert [f for f in fs if f["check"] == "natural_repeats"]


def test_constant_columns_are_not_duplicates_of_each_other():
    rng = np.random.default_rng(10)
    n = 1500
    df = pl.DataFrame({"x": rng.normal(size=n), "flag_a": np.zeros(n, dtype=int),
                       "flag_b": np.zeros(n, dtype=int), "copy_x": None}).with_columns(
        pl.col("x").alias("copy_x"))
    fs = _findings(df)
    dup = [f["columns"] for f in fs if f["check"] == "duplicate_columns"]
    assert dup == [["copy_x", "x"]], dup
    assert {tuple(f["columns"]) for f in fs if f["check"] == "constant_column"} == {
        ("flag_a",), ("flag_b",)}
