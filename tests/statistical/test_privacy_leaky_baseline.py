"""The privacy attack suite against a deliberately leaky baseline (M29 "done when").

A "synthesizer" that bootstraps train rows must be flagged (high MIA AUC, high exact-match
rate, risk "high"); Profiler + Generator output on the same data must look like chance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ectype.generation.generator import Generator
from ectype.privacy import run_privacy_suite
from ectype.profiler import Profiler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

import synthetic_suite  # noqa: E402

N = 3000
SENSITIVE = ["income", "segment"]


@pytest.fixture(scope="module")
def split() -> tuple[pl.DataFrame, pl.DataFrame]:
    df, _ = synthetic_suite.generate("mixed_types", N, 11)
    return df[: N // 2], df[N // 2:]


@pytest.fixture(scope="module")
def leaky(split):
    train, holdout = split
    rng = np.random.default_rng(5)
    boot = train[rng.integers(0, train.height, train.height)]
    return run_privacy_suite(boot, train, holdout, sensitive=SENSITIVE, seed=3)


@pytest.fixture(scope="module")
def ours(split):
    train, holdout = split
    gen = Generator.from_fingerprint(Profiler(seed=0).fit(train))
    return run_privacy_suite(gen, train, holdout, sensitive=SENSITIVE, seed=3)


def test_bootstrap_baseline_is_flagged(leaky) -> None:
    assert leaky.mia.auc > 0.7
    assert leaky.mia.auc_ci[0] > 0.7
    assert leaky.mia.advantage > 0.4
    assert leaky.dcr.exact_match_rate > 0.95
    assert leaky.dcr.holdout_exact_match_rate < 0.01
    assert leaky.dcr.closer_to_train_share > 0.9
    assert leaky.dcr.median_ratio < 0.1
    assert leaky.attribute is not None and leaky.attribute.max_gap > 0.25
    assert leaky.risk_level == "high"


def test_generator_output_is_near_chance(ours, leaky) -> None:
    assert 0.4 < ours.mia.auc < 0.6
    assert ours.mia.auc < leaky.mia.auc - 0.2
    assert ours.mia.advantage < 0.1
    assert ours.dcr.exact_match_rate < 0.01
    assert 0.4 < ours.dcr.closer_to_train_share < 0.6
    assert 0.85 < ours.dcr.median_ratio < 1.2
    assert ours.attribute is not None and abs(ours.attribute.max_gap) < 0.1
    assert ours.risk_level in ("low", "elevated")
    assert "not formal privacy guarantees" in ours.summary()
