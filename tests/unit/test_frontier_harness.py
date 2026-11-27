"""Fast checks of the M28 frontier harness (benchmarks/frontier.py) on a tiny table."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import frontier  # noqa: E402


def test_pareto_mask_min_max() -> None:
    # columns: size (min), fidelity (max), leakage (min)
    pts = np.array([
        [100, 0.9, 0.05],   # front: smallest
        [200, 0.95, 0.05],  # front: best fidelity
        [200, 0.85, 0.05],  # dominated by row 0
        [300, 0.95, 0.01],  # front: least leakage
        [300, 0.95, 0.01],  # duplicate of row 3: neither strictly dominates
        [np.nan, 1.0, 0.0],  # NaN never on the front and never dominates
    ])
    mask = frontier.pareto_mask(pts, ["min", "max", "min"])
    assert mask.tolist() == [True, True, False, True, True, False]
    with pytest.raises(ValueError):
        frontier.pareto_mask(pts, ["min", "up", "min"])


def test_add_pareto_is_per_dataset_and_skips_errors() -> None:
    rows = [
        {"dataset": "a", "status": "ok", "size_bytes": 10, "holdout_pass_rate": 0.5,
         "mia_advantage": 0.1},
        {"dataset": "a", "status": "ok", "size_bytes": 20, "holdout_pass_rate": 0.4,
         "mia_advantage": 0.2},
        {"dataset": "a", "status": "error", "size_bytes": None, "holdout_pass_rate": None,
         "mia_advantage": None},
        {"dataset": "b", "status": "ok", "size_bytes": 20, "holdout_pass_rate": 0.4,
         "mia_advantage": 0.2},
    ]
    out = frontier.add_pareto(frontier.to_frame(rows))
    assert out["pareto"].to_list() == [True, False, False, True]


def test_grid_design() -> None:
    full = frontier.build_grid("full")
    assert 20 <= len(full) <= 30
    assert len({c.name for c in full}) == len(full)
    assert {c.joint for c in full} == set(frontier.JOINTS)
    assert {c.policy_label for c in full} == {"strict", "standard", "research", "custom"}
    q = {c.effective_resolution() for c in full if c.quantile_resolution is not None}
    assert q == {10, 50, 200}
    spec = frontier.Config("standard", "independent", quantile_resolution=10).policy_spec()
    assert spec.profile == "custom" and spec.quantile_resolution == 10
    assert spec.min_category_support == frontier.POLICIES["standard"].min_category_support


def test_harness_end_to_end_schema(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)

    def table(n: int) -> pl.DataFrame:
        x = rng.normal(size=n)
        return pl.DataFrame({
            "x": x,
            "y": np.round(2 * x + rng.normal(size=n), 3),
            "grp": np.where(x + rng.normal(size=n) > 0, "hi", "lo"),
        })

    ds = frontier.Dataset("tiny", "synthetic", table(400), table(150), ["grp"])
    configs = frontier.build_grid("small")
    assert len(configs) == 3
    df = frontier.run_dataset(ds, configs, n_bootstrap=5, verbose=False)

    assert df.height == 3
    expected = dict(frontier.SCHEMA)
    expected["pareto"] = pl.Boolean
    assert dict(df.schema) == expected
    assert df["status"].to_list() == ["ok"] * 3, df["error"].to_list()
    for col in ("size_bytes", "bytes_manifest", "bytes_arrays", "bytes_targets"):
        assert (df[col] > 0).all(), col
    assert (df["size_bytes"] >= df.select(
        sum(pl.col(f"bytes_{s}") for s in frontier.SECTIONS)).to_series()).all()
    for col in ("sealed_pass_rate", "holdout_pass_rate", "mia_auc", "dcr_closer_to_train"):
        assert df[col].is_between(0.0, 1.0).all(), col
    assert df["mia_advantage"].is_between(0.0, 1.0).all()
    assert df["fit_s"].min() > 0 and df["generate_s"].min() >= 0
    assert df["n_sealed"].min() > 0 and df["n_holdout_targets"].min() > 0
    assert df["pareto"].any()
    # front is consistent with the standalone mask
    pts = df.select([c for c, _ in frontier.OBJECTIVES]).to_numpy().astype(float)
    mask = frontier.pareto_mask(pts, [s for _, s in frontier.OBJECTIVES])
    assert df["pareto"].to_list() == mask.tolist()
    svg = frontier.scatter_svg(df, "size_bytes", "holdout_pass_rate", title="t", xlabel="x",
                               ylabel="y", logx=True)
    assert svg.startswith("<svg") and svg.count("<title>") == 3 + 5
