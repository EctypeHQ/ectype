"""Tests for fingerprint.targets (M8): build, partition, evaluate, compare."""

from __future__ import annotations

import json
import time

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.disclosure import OTHER, POLICIES
from ectype.fingerprint.schema import ColumnSchema
from ectype.fingerprint.targets import (
    CALIBRATION_FAMILIES,
    SEALED_FAMILIES,
    build_targets,
    compare_values,
    evaluate_target,
)
from ectype.types import LogicalType as LT
from ectype.types import Role
from ectype.validation.metrics.base import METRICS

POL = POLICIES["standard"]


def make(n: int, seed: int, shift: float = 0.0, decor: bool = False) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    z = r.normal(size=n)
    y = (r.normal(size=n) if decor else 0.8 * z + 0.6 * r.normal(size=n)) + shift
    g = np.array(["a", "b", "c", "d"])[np.clip((z + 2 + r.normal(size=n)).astype(int), 0, 3)]
    w = np.where(r.random(n) < 0.15, np.nan, r.gamma(2.0, 3.0, n) + shift)
    v = np.where(r.random(n) < 0.15, np.nan, z + r.normal(size=n))
    return pl.DataFrame({
        "id": np.arange(n),
        "x": z + shift,
        "y": y,
        "g": g,
        "flag": (z + r.normal(size=n)) > (0.5 if shift == 0 else -0.5),
        "w": pl.Series(w).fill_nan(None),
        "v": pl.Series(v).fill_nan(None),
        "k": r.poisson(3 + shift, n).astype(np.int64),
        "const": np.ones(n),
    })


COLS = [
    ColumnSchema(name="id", logical_type=LT.DISCRETE, role=Role.IDENTIFIER, physical_dtype="Int64"),
    ColumnSchema(name="x", logical_type=LT.CONTINUOUS, physical_dtype="Float64"),
    ColumnSchema(name="y", logical_type=LT.CONTINUOUS, physical_dtype="Float64"),
    ColumnSchema(name="g", logical_type=LT.CATEGORICAL, physical_dtype="String"),
    ColumnSchema(name="flag", logical_type=LT.BOOLEAN, physical_dtype="Boolean"),
    ColumnSchema(name="w", logical_type=LT.CONTINUOUS, physical_dtype="Float64"),
    ColumnSchema(name="v", logical_type=LT.CONTINUOUS, physical_dtype="Float64"),
    ColumnSchema(name="k", logical_type=LT.DISCRETE, physical_dtype="Int64"),
    ColumnSchema(name="const", logical_type=LT.CONTINUOUS, role=Role.CONSTANT,
                 physical_dtype="Float64"),
]
CMAP = {c.name: c for c in COLS}


@pytest.fixture(scope="module")
def built():
    df = make(6000, 1)
    return df, build_targets(df, COLS, POL, seed=7)


def all_targets(built):
    _, (cal, sea) = built
    return cal.targets + sea.targets


def test_target_ids_families_and_columns(built):
    ts = all_targets(built)
    ids = [t.id for t in ts]
    assert len(ids) == len(set(ids))
    assert "bivariate.spearman:x|y" in ids
    assert "univariate.wasserstein:x" in ids
    assert "univariate.frequencies:g" in ids
    assert "missingness.co_missing:w|v" in ids
    used = {c for t in ts for c in t.columns}
    assert not used & {"id", "const"}
    for t in ts:
        assert t.family == t.metric == METRICS.get(t.metric).family
        assert t.id == f"{t.metric}:{'|'.join(t.columns)}"
        assert not getattr(METRICS.get(t.metric), "requires_data", False)
        assert t.tolerance >= METRICS.get(t.metric).default_tolerance
    json.dumps([t.model_dump(mode="json") for t in ts])


def test_ci_for_scalar_targets(built):
    for t in all_targets(built):
        if isinstance(t.value, float):
            assert t.ci is not None and t.ci[0] <= t.ci[1]
            assert t.ci[0] - 1e-6 <= t.value <= t.ci[1] + 1e-6 or t.ci[1] - t.ci[0] < 1e-6
        else:
            assert t.ci is None


def test_partition_rules(built):
    _, (cal, sea) = built
    cal_f = {t.family for t in cal.targets}
    sea_f = {t.family for t in sea.targets}
    assert not cal_f & set(SEALED_FAMILIES)
    assert not sea_f & set(CALIBRATION_FAMILIES)
    assert {"univariate.tail", "univariate.granularity"} <= sea_f
    assert {"univariate.wasserstein", "univariate.frequencies"} <= cal_f
    assert {"bivariate.kendall", "bivariate.mutual_info"} <= sea_f
    # pair groups are sealed whole: no remaining-family pair is split across the sets
    rest = lambda ts: {tuple(t.columns) for t in ts if t.family not in SEALED_FAMILIES  # noqa
                       and len(t.columns) == 2}
    assert not rest(cal.targets) & rest(sea.targets)
    assert rest(sea.targets)  # sealed_fraction 0.3 seals some pairs


def test_granularity_targets_are_sealed_for_numeric_columns(built):
    """How a column's values repeat (ADR-0007) is evidence, never an objective: one sealed
    target per numeric column, none visible to calibration."""
    df, (cal, sea) = built
    assert "univariate.granularity" in SEALED_FAMILIES
    assert not [t for t in cal.targets if t.metric == "univariate.granularity"]
    got = {t.columns[0]: t for t in sea.targets if t.metric == "univariate.granularity"}
    assert set(got) == {"x", "y", "w", "v", "k"}             # not the category, flag or id
    for name, t in got.items():
        assert t.id == f"univariate.granularity:{name}" and t.ci is None
        assert t.tolerance >= METRICS.get(t.metric).default_tolerance
        assert set(t.value) == {"sizes", "distinct", "atoms", "atom_shares", "atom_mass",
                                "exponents", "round"}
        d, ok = evaluate_target(t, df, CMAP, POL)
        assert d == 0.0 and ok
    counts = df["k"].value_counts()
    support = dict(zip(counts["k"].to_list(), counts["count"].to_list()))
    assert all(support[int(a)] >= POL.min_category_support for a in got["k"].value["atoms"])
    # a fresh sample passes; one whose counts are spread over ten times the values does not
    fresh = make(6000, 2)
    assert all(evaluate_target(t, fresh, CMAP, POL)[1] for t in got.values())
    spread = fresh.with_columns((pl.col("k") * 10 + pl.int_range(pl.len()) % 10).alias("k"))
    d, ok = evaluate_target(got["k"], spread, CMAP, POL)
    assert not ok and d > 0.1


def test_partition_deterministic_and_seed_dependent():
    df = make(2000, 3)
    a = build_targets(df, COLS, POL, seed=11)
    b = build_targets(df, COLS, POL, seed=11)
    assert [t.model_dump() for t in a[0].targets] == [t.model_dump() for t in b[0].targets]
    assert [t.id for t in a[1].targets] == [t.id for t in b[1].targets]
    sealed_sets = {frozenset(t.id for t in build_targets(df, COLS, POL, seed=s,
                                                         metrics=["bivariate.spearman"])[1]
                             .targets) for s in range(6)}
    assert len(sealed_sets) > 1


def test_sealed_fraction_and_metric_subset():
    df = make(2000, 3)
    cal, sea = build_targets(df, COLS, POL, seed=1, sealed_fraction=0.0,
                             metrics=["bivariate.spearman", "univariate.tail"])
    assert {t.metric for t in cal.targets} == {"bivariate.spearman"}
    assert {t.metric for t in sea.targets} == {"univariate.tail"}
    cal, sea = build_targets(df, COLS, POL, seed=1, sealed_fraction=1.0,
                             metrics=["bivariate.spearman"])
    assert not cal.targets and sea.targets


def test_max_pairs_cap_prioritises_strong_pairs():
    df = make(2000, 3)
    cal, sea = build_targets(df, COLS, POL, seed=1, max_pairs=4, metrics=["bivariate.mutual_info"])
    pairs = {tuple(t.columns) for t in cal.targets + sea.targets}
    assert len(pairs) == 4
    assert ("x", "y") in pairs


def test_evaluate_passes_fresh_and_fails_shifted(built):
    ts = all_targets(built)
    fresh = make(6000, 2)
    fails = [t.id for t in ts if not evaluate_target(t, fresh, CMAP, POL)[1]]
    # tolerances are 95% noise floors; allow an occasional borderline miss
    assert len(fails) <= max(1, len(ts) // 20), fails
    shifted = make(6000, 2, shift=1.0)
    by_id = {t.id: t for t in ts}
    for tid in ("univariate.wasserstein:x", "univariate.mean_std:k", "univariate.tail:x"):
        d, ok = evaluate_target(by_id[tid], shifted, CMAP, POL)
        assert not ok and d > by_id[tid].tolerance
    decor = make(6000, 2, decor=True)
    for tid in ("bivariate.spearman:x|y", "bivariate.pearson:x|y", "bivariate.kendall:x|y"):
        assert not evaluate_target(by_id[tid], decor, CMAP, POL)[1]


def test_evaluate_missing_column(built):
    t = next(t for t in all_targets(built) if t.columns == ["x"])
    d, ok = evaluate_target(t, pl.DataFrame({"y": [1.0]}), CMAP, POL)
    assert not ok and d == float("inf")


def test_compare_values(built):
    _, (cal, _) = built
    t = next(t for t in cal.targets if t.id == "univariate.wasserstein:x")
    assert compare_values(t, t) == 0.0
    other = build_targets(make(6000, 5, shift=0.5), COLS, POL, seed=7,
                          metrics=["univariate.wasserstein"])[0]
    t2 = next(x for x in other.targets if x.id == t.id)
    assert compare_values(t, t2) > 0.2
    s = next(x for x in cal.targets if x.metric != t.metric)
    with pytest.raises(ValueError):
        compare_values(t, s)


def test_policy_compliance_in_stored_targets():
    r = np.random.default_rng(0)
    n = 3000
    labs = np.array([f"L{i}" for i in range(40)])
    p = np.r_[np.full(4, 0.2), np.full(36, 0.2 / 36)]
    df = pl.DataFrame({"a": labs[r.choice(40, n, p=p)], "b": labs[r.choice(40, n, p=p)]})
    cols = [ColumnSchema(name=c, logical_type=LT.CATEGORICAL, physical_dtype="String")
            for c in ("a", "b")]
    for pol in (POLICIES["standard"], POLICIES["strict"]):
        cal, sea = build_targets(df, cols, pol, seed=0)
        for t in cal.targets + sea.targets:
            if t.metric == "univariate.frequencies":
                for lab in t.value["labels"]:
                    if lab != OTHER:
                        assert int((df[t.columns[0]] == lab).sum()) >= pol.min_category_support
            if t.metric == "bivariate.contingency":
                for _, _, pr in t.value["cells"]:
                    assert pr * n >= pol.rare_cell_min * (1 - 1e-4)


@pytest.mark.slow
def test_build_time_50k_by_15():
    r = np.random.default_rng(0)
    n = 50_000
    z = r.normal(size=n)
    data, cols = {}, []
    for i in range(10):
        data[f"x{i}"] = z * (i / 10) + r.normal(size=n)
        cols.append(ColumnSchema(name=f"x{i}", logical_type=LT.CONTINUOUS,
                                 physical_dtype="Float64"))
    for i in range(5):
        data[f"c{i}"] = np.array(list("abcdef"))[r.integers(0, 6, n)]
        cols.append(ColumnSchema(name=f"c{i}", logical_type=LT.CATEGORICAL,
                                 physical_dtype="String"))
    df = pl.DataFrame(data)
    t0 = time.perf_counter()
    build_targets(df, cols, POL, seed=0)
    assert time.perf_counter() - t0 < 20.0
