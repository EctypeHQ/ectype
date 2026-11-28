"""Plumbing of the engine-side scripts (prepare_samples, sdnist_fit, make_tables).

Runs in the engine environment::

    .venv/Scripts/python -m pytest benchmarks/compete/reference/tests -p no:cacheprovider -o addopts="" -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import make_tables  # noqa: E402
import prepare_samples  # noqa: E402
import sdnist_fit  # noqa: E402


def test_split_holdout_is_seeded_disjoint_and_complete() -> None:
    h = pl.DataFrame({"i": np.arange(101)})
    a, b = prepare_samples.split_holdout(h, 0)
    a2, _ = prepare_samples.split_holdout(h, 0)
    assert a.height == 50 and b.height == 51
    assert a.equals(a2)
    assert set(a["i"]).isdisjoint(set(b["i"])) and set(a["i"]) | set(b["i"]) == set(range(101))


def test_align_restores_order_and_dtypes() -> None:
    like = pl.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    syn = pl.DataFrame({"b": ["y", "x"], "a": [3.0, 4.0]})
    out = prepare_samples.align(syn, like)
    assert out.columns == ["a", "b"] and out.schema["a"] == pl.Int64


def test_sdnist_csv_round_trip(tmp_path: Path) -> None:
    csv = tmp_path / "t.csv"
    csv.write_text("PUMA,AGEP,NOC,PINCP,DVET\n25-1,18,N,5000.0,N\n25-2,40,2,N,1\n",
                   encoding="utf-8")
    t = sdnist_fit.read_target(csv)
    assert t.schema["AGEP"] == pl.Int64 and t.schema["PINCP"] == pl.Float64
    assert t["NOC"].to_list() == [None, 2] and t.schema["DVET"] == pl.Utf8
    back = sdnist_fit.to_csv_frame(t.with_columns(pl.col("AGEP").cast(pl.Float64) + 0.4),
                                   t.columns)
    assert back.row(0) == ("25-1", "18", "N", "5000.0", "N")
    assert back.row(1) == ("25-2", "40", "2", "N", "1")


def test_compare_intervals() -> None:
    ref = {"ci": [0.05, 0.10]}
    assert make_tables.compare({"ci": [0.11, 0.2]}, ref) == "above holdout"
    assert make_tables.compare({"ci": [0.0, 0.04]}, ref) == "below holdout"
    assert make_tables.compare({"ci": [0.09, 0.2]}, ref) == "not distinguishable"


def test_benchmark_split_recovered_from_seed0_files() -> None:
    import prepare_seeds

    table = pl.DataFrame({"i": np.arange(57), "x": np.arange(57) * 2.0})
    train0, hold0 = prepare_seeds.benchmark_split(table, 0)
    assert prepare_seeds.original_order(train0, hold0).equals(table)
    tr1, ho1 = prepare_seeds.benchmark_split(table, 1)
    assert tr1.height == 46 and ho1.height == 11
    assert not tr1.equals(train0)


def test_seeds_residual_and_classification() -> None:
    import seeds_tables

    r = {"attack_rate": 0.3, "control_rate": 0.1, "attack_rate_err": 0.0196,
         "control_rate_err": 0.0196}
    value, se = seeds_tables.residual(r)
    assert abs(value - 0.2 / 0.9) < 1e-12 and se > 0
    assert seeds_tables.classify([(0.1, 0.01)] * 3)[3] == "above"
    assert seeds_tables.classify([(-0.1, 0.01), (-0.12, 0.01), (-0.09, 0.01)])[3] == "below"
    # a large spread over seeds keeps a mean difference "not distinguishable"
    assert seeds_tables.classify([(0.3, 0.01), (-0.2, 0.01), (0.05, 0.01)])[3] \
        == "not distinguishable"
